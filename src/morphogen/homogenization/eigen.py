"""The lowest eigenvalues of ``K x = λ M x``, for the vibrations of a finite element model:
``K`` symmetric and positive semidefinite, ``M`` symmetric and positive definite.

The method is the locally optimal block preconditioned conjugate gradient (LOBPCG, Knyazev
2001): the Rayleigh quotient is minimized over the space of the present vectors, of their
residuals once preconditioned and of the last changes, in a block that holds a few vectors
more than those asked for (modes of the same frequency come together). A preconditioner
close to ``K⁻¹`` (the factorization of ``K``, or a cycle of algebraic multigrid: those of
:class:`~morphogen.homogenization.solvers.LinearSolver`) makes the number of iterations
independent of the mesh. The basis is orthonormalized in the product of ``M`` at each
iteration, and its nearly dependent vectors dropped (Stathopoulos and Wu 2002), which
keeps the iterations stable down to the round-off.

**Rigid motions.** The vectors ``x`` with ``K x = 0`` (a part that its supports do not
hold entirely) are given (``null``): the iterations stay orthogonal to them, and only the
eigenvalues above zero are looked for.

**Accuracy.** For a preconditioner ``T ≈ K⁻¹`` and the residual ``r = K x - λ M x`` of a
vector of unit mass, ``rᵀ T r / λ`` is the square of the error of ``x`` in the energy
norm, relative to its energy, up to the ratio of the gap between the eigenvalues to ``λ``:
the relative error of the eigenvalue. The iterations stop when it is below the tolerance
for every eigenvalue asked for. Unlike the norm of the residual, it is not swamped by the
round-off of the stiff high modes of a fine mesh.

**Modes missed.** Vectors started from the modes of another model can be exact while a lower
mode has come. The vectors of the block beyond those asked for are therefore drawn at random, and
the iterations go on too while one of them, of value ``θ``, may hold some of that mode: the modes
up to the last one asked, ``λ``, have at most ``λ θ / (θ - λ)²`` times its ``rᵀ T r / θ`` of its
mass. Of two modes of one frequency that come at once, one can still be missed.

**Buckling** (:func:`largest_ratios`): the same iterations for ``G x = μ K x``, ``G`` symmetric,
of any sign: the ``μ`` of the largest ``|μ|`` are at both ends of the spectrum. The basis is
orthonormal for ``K``, and the relative error of ``μ`` is ``rᵀ T r / μ²``, ``r = G x - μ K x``.
"""

from __future__ import annotations

import logging
import time

import numpy as np
from scipy.linalg import eigh

from morphogen.settings import without_blas_threads
from morphogen.stopping import checkpoint

log = logging.getLogger("morphogen")

#: The tolerance on the relative error of the eigenvalues (see the module)
TOLERANCE = 1e-10
#: The directions of a basis whose squared length is below this share of the largest are
#: dropped (they repeat the others to the round-off)
DEPENDENT = 1e-12
#: The share of the mass of two vectors beyond those asked for that a lower mode may still hold (a
#: mode missed holds that little of both by chance: of more vectors, a larger share is as rare)
HIDDEN = 1e-2


def _columns(function, x: np.ndarray) -> np.ndarray:
    """A function of vectors applied to each column of ``x``."""
    return np.column_stack([function(np.ascontiguousarray(c)) for c in x.T])


def _orthonormalized(v, kv, mv):
    """The span of ``v`` made orthonormal for ``M`` (with its products by ``K`` and ``M``),
    its dependent directions dropped."""
    for _ in range(2):  # (the second pass takes the round-off of the first away)
        gram = v.T @ mv
        gram = 0.5 * (gram + gram.T)
        squares = np.diag(gram)  # (a vector of no length counts for nothing)
        scale = np.where(squares > 0.0, 1.0 / np.sqrt(np.maximum(squares, 1e-300)), 0.0)
        lengths, turns = eigh(gram * scale[:, None] * scale[None, :])
        kept = lengths > DEPENDENT * lengths.max(initial=1e-300)
        change = (scale[:, None] * turns[:, kept]) / np.sqrt(lengths[kept])
        v, kv, mv = v @ change, kv @ change, mv @ change
    return v, kv, mv


@without_blas_threads  # (small dense products between the kernels on threads)
def lowest_modes(stiffness, mass, count: int, precondition, *, null=None, start=None,
                 tolerance: float = TOLERANCE, maxiter: int = 300,
                 guard: int | None = None, seed: int = 0):  # fmt: skip
    """The ``count`` lowest eigenvalues above zero of ``K x = λ M x`` (see the module),
    their vectors (n x count, of unit mass: ``xᵀ M x = 1``) and the course of the solution
    (``iterations``, ``error``: the largest relative error of the eigenvalues, ``time_s``).

    ``stiffness``: the matrix ``K``, or a function that multiplies a block of vectors by it;
    ``mass``: the same of ``M``; ``precondition``: a function of a vector, symmetric positive
    definite and close to ``K⁻¹`` (or to the inverse of ``K + s M`` with a small ``s`` when
    there are rigid motions); ``null``: the vectors of ``K x = 0``; ``start``: vectors
    to start from (those of a model close to this one: the first ``count`` of them); ``guard``:
    the vectors of the block beyond ``count`` (by default as many as ``count``, between 2 and
    5)."""
    t0 = time.perf_counter()
    apply_k = stiffness if callable(stiffness) else (lambda x: stiffness @ x)
    apply_m = mass if callable(mass) else (lambda x: mass @ x)
    count = int(count)
    if count < 1:
        raise ValueError("lowest_modes: one mode at least")
    if null is None:
        if callable(stiffness) and start is None:
            raise ValueError("lowest_modes: null (n x 0 without rigid motions) gives the size")
        n = stiffness.shape[0] if not callable(stiffness) else len(start)
        z = np.zeros((n, 0))
    else:
        z = np.asarray(null, dtype=float)
        n = len(z)
    if z.shape[1]:
        z, _, mz = _orthonormalized(z, z, apply_m(z))
    else:
        mz = z
    room = n - z.shape[1]
    if count > room:
        raise ValueError(f"lowest_modes: {count} modes of a model of {room} unknowns")
    guard = min(max(count, 2), 5) if guard is None else int(guard)
    block, hidden = min(count + guard, room), HIDDEN ** (2.0 / max(guard, 1))

    def apart(v, mv=None):  # orthogonal to the rigid motions
        return v - z @ (mz.T @ v) if z.shape[1] else v

    rng = np.random.default_rng(seed)
    x = np.zeros((n, 0)) if start is None else np.asarray(start, dtype=float)[:, :count]
    if x.shape[1] < block:  # random forces, answered by the model
        forces = apply_m(rng.standard_normal((n, block - x.shape[1])))
        x = np.column_stack([x, _columns(precondition, forces)])
    x = apart(x)
    x, kx, mx = _orthonormalized(x, apply_k(x), apply_m(x))
    for _ in range(3):
        # a heavy point mass draws nearly the same answers to all these forces, or the vectors
        # given repeat one another: others, to forces drawn alike on all the unknowns
        if x.shape[1] >= block:
            break
        more = _columns(precondition, rng.standard_normal((n, block - x.shape[1])))
        for _ in range(2):
            more = apart(more)
            more = more - x @ (mx.T @ more)
        more = _orthonormalized(more, apply_k(more), apply_m(more))
        x, kx, mx = (np.column_stack(pair) for pair in zip((x, kx, mx), more, strict=True))
    if x.shape[1] < count:
        raise ValueError(f"lowest_modes: {count} modes of a mass that gives {x.shape[1]} only")
    values, turn = eigh(x.T @ kx)
    x, kx, mx = x @ turn, kx @ turn, mx @ turn
    p = kp = mp = np.zeros((n, 0))
    error, iterations = np.inf, 0
    for step in range(int(maxiter) + 1):
        checkpoint()
        r = kx - mx * values
        w = _columns(precondition, r)
        errors = np.einsum("ij,ij->j", r, w) / np.maximum(values, 1e-300)
        last = max(values[count - 1], 1e-300)  # (beyond it, those that may still hide a lower mode)
        ratio = last / np.maximum(values, last)
        watched = np.abs(errors) * ratio > hidden * (1.0 - ratio) ** 2
        watched[:count] = True
        iterations, error = step, float(np.abs(errors[watched]).max())
        if error <= tolerance or step == maxiter:
            break
        w = w[:, np.abs(errors) > 1e-3 * tolerance]
        for _ in range(2):
            w = apart(w)
            w = w - x @ (mx.T @ w)
        w, kw, mw = _orthonormalized(w, apply_k(w), apply_m(w))
        if p.shape[1]:
            for _ in range(2):
                for v, kv, mv in ((x, kx, mx), (w, kw, mw)):
                    c = mv.T @ p
                    p, kp, mp = p - v @ c, kp - kv @ c, mp - mv @ c
            p, kp, mp = _orthonormalized(p, kp, mp)
            # (nearly in the span of the others, what is left of them is round-off made larger:
            # so are their products)
            p, kp, mp = _orthonormalized(p, apply_k(p), apply_m(p))
        s = np.column_stack([x, w, p])
        ks = np.column_stack([kx, kw, kp])
        ms = np.column_stack([mx, mw, mp])
        small = s.T @ ks
        lengths = s.T @ ms
        size = x.shape[1]
        try:
            values, c = eigh(0.5 * (small + small.T), 0.5 * (lengths + lengths.T),
                             subset_by_index=[0, size - 1])  # fmt: skip
        except np.linalg.LinAlgError as e:
            raise ValueError("lowest_modes: unknowns without a mass, or nearly so") from e
        rest = c.copy()
        rest[:size] = 0.0
        p, kp, mp = s @ rest, ks @ rest, ms @ rest
        if step % 10 == 9:  # (the products recomputed: their round-off grows)
            x = apart(s @ c)
            x, kx, mx = _orthonormalized(x, apply_k(x), apply_m(x))
            values, turn = eigh(x.T @ kx)
            x, kx, mx = x @ turn, kx @ turn, mx @ turn
        else:
            x, kx, mx = s @ c, ks @ c, ms @ c
    if error > tolerance:
        log.warning("the modes: relative error %.1e of the eigenvalues after %d iterations "
                    "(tolerance %.1e)", error, iterations, tolerance)  # fmt: skip
    info = {"unknowns": int(n), "iterations": int(iterations), "error": error,
            "time_s": round(time.perf_counter() - t0, 4)}  # fmt: skip
    return values[:count], x[:, :count], info


@without_blas_threads
def largest_ratios(numerator, stiffness, count: int, precondition, *, tolerance: float = 1e-8,
                   maxiter: int = 300, guard: int | None = None, seed: int = 0):  # fmt: skip
    """The ``count`` eigenvalues of ``G x = μ K x`` of the largest ``|μ|`` (see the module), the
    largest first, their vectors (n x count, ``xᵀ K x = 1``) and the course of the solution; fewer,
    with a warning, where ``G`` gives no others, or only some a million times smaller.
    ``numerator``: a function that multiplies a block of vectors by ``G``, symmetric;
    ``stiffness``: the matrix ``K``, positive definite; ``precondition``, ``guard``: as for
    :func:`lowest_modes`."""
    t0 = time.perf_counter()
    n, count = stiffness.shape[0], int(count)
    if not 1 <= count <= n:
        raise ValueError(f"largest_ratios: {count} eigenvalues of a model of {n} unknowns")
    guard = min(max(count, 2), 5) if guard is None else int(guard)
    block = min(count + guard, n)

    def ritz(s, ks, gs):  # the vectors of a basis orthonormal for K, by |μ|
        small = s.T @ gs
        values, c = eigh(0.5 * (small + small.T))
        first = np.argsort(-np.abs(values))[:block]
        return values[first], c[:, first]

    forces = np.random.default_rng(seed).standard_normal((n, block))
    # two steps of the power method: forces that the loads themselves put on a bent part
    x = _columns(precondition, numerator(_columns(precondition, forces)))
    x, kx, _ = _orthonormalized(x, *(2 * (stiffness @ x,)))
    if not x.shape[1]:
        raise ValueError("largest_ratios: G is zero")
    gx = numerator(x)
    values, c = ritz(x, kx, gx)
    x, kx, gx = x @ c, kx @ c, gx @ c
    p = kp = gp = np.zeros((n, 0))
    error, iterations = np.inf, 0
    for step in range(int(maxiter) + 1):
        checkpoint()
        r = gx - kx * values
        w = _columns(precondition, r)
        errors = np.einsum("ij,ij->j", r, w) / np.maximum(values**2, 1e-300)
        iterations, error = step, float(np.abs(errors[:count]).max())
        if error <= tolerance or step == maxiter:
            break
        w = w[:, np.abs(errors) > 1e-3 * tolerance]
        for _ in range(2):
            w = w - x @ (kx.T @ w)
        w, _, kw = _orthonormalized(w, *(2 * (stiffness @ w,)))
        gw = numerator(w)
        if p.shape[1]:
            for _ in range(2):
                for v, kv, gv in ((x, kx, gx), (w, kw, gw)):
                    c = kv.T @ p
                    p, kp, gp = p - v @ c, kp - kv @ c, gp - gv @ c
            p, gp, kp = _orthonormalized(p, gp, kp)
            p, gp, kp = _orthonormalized(p, numerator(p), stiffness @ p)  # (as in lowest_modes)
        s, ks = np.column_stack([x, w, p]), np.column_stack([kx, kw, kp])
        gs = np.column_stack([gx, gw, gp])
        size = x.shape[1]
        values, c = ritz(s, ks, gs)
        rest = c.copy()
        rest[:size] = 0.0
        p, kp, gp = s @ rest, ks @ rest, gs @ rest
        x = s @ c
        if step % 10 == 9:  # (the products recomputed: their round-off grows)
            x, _, kx = _orthonormalized(x, *(2 * (stiffness @ x,)))
            gx = numerator(x)
            values, c = ritz(x, kx, gx)
            x, kx, gx = x @ c, kx @ c, gx @ c
        else:
            kx, gx = ks @ c, gs @ c
    if error > tolerance:
        log.warning("the buckling: relative error %.1e of the factors after %d iterations "
                    "(tolerance %.1e)", error, iterations, tolerance)  # fmt: skip
    if len(values) < count:
        log.warning("the buckling: %d values of the %d asked, the others zero or a millionth of "
                    "the first", len(values), count)  # fmt: skip
    info = {"unknowns": int(n), "iterations": int(iterations), "error": error,
            "time_s": round(time.perf_counter() - t0, 4)}  # fmt: skip
    return values[:count], x[:, :count], info


__all__ = ["DEPENDENT", "TOLERANCE", "largest_ratios", "lowest_modes"]
