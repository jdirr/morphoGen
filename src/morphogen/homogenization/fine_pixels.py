"""The stiffness and the conductivity of periodic plane cells of pixels, thousands at once.

The cells are images of phases, ``(cells, nx, ny)``, as the generators of designs and the data sets
of surrogates hold them (:mod:`morphogen.homogenization.pixels` takes coarse quadrants, a few
pixels a side, by elements of high degree). Every pixel is ``refine x refine`` square elements of
four nodes. The displacement is ``u = E x + w``, and the stiffness is the least energy of ``w``:

* a cell with two **mirrors** through its middle (``pmm``, ``p4m``...) is solved on its quadrant,
  where ``w`` is known on the sides: under strains along the axes, its normal component is zero
  there; under a shear, its tangential one. Two systems of ``2 (n/2 + 1)²`` unknowns;
* any other cell is solved whole, ``w`` periodic: the rows and the columns of nodes are *folded*
  (0, n-1, 1, n-2, ...), so that the neighbours across the faces are two apart and the matrix keeps
  a narrow band.

The matrices are factorized by a compiled Cholesky of their band, one cell per thread. On four
cores, a cell of 50 x 50 pixels takes 0.5 ms with its mirrors and 5 to 7 ms without, on one mesh,
and 4 and 90 ms extrapolated.

**The solid.** In the plane, the stiffness of a porous cell for one solid gives that for any other
(:mod:`morphogen.homogenization.any_solid`). The cells are therefore solved with the solid for
which the elements are at their best, without lateral contraction in the plane, and moved to the
one asked: nothing locks when it is nearly incompressible. The same move serves cells of several
solids, whose ratios are brought as near to zero as they can be together.

**The mesh.** The displacements of the elements are among those that the medium may have: the
stiffness is above the exact one (in the order of the quadratic forms). The stresses are singular
at the corners of the pixels, so that the error falls as the size of the elements to the power
``2 λ``, with ``λ`` the exponent of the displacements there (:func:`corner_exponent`): 1.089 at a
corner of a solid in a void, 4/3 for the conductivity. ``extrapolate`` (by default) solves each cell
on two meshes and removes this term from its compliance. On cells of 50 x 50 pixels, the stiffness
of one element per pixel is 4 % too high along the axes and 9 % in shear (medians; up to 19 and
55 %); extrapolated with two per pixel, it is within 0.1 and 0.3 % (up to 0.3 and 3 %; theory notes,
§510). Pixels that meet at a corner alone make a hinge, whose stiffness falls without end as the
mesh is refined: a warning tells how many cells have some.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
from numba import get_num_threads, njit, prange

from morphogen.homogenization.any_solid import SHIFT, _isotropic, plane_constants
from morphogen.homogenization.materials import Material
from morphogen.stopping import checkpoint

__all__ = ["corner_exponent", "pixel_conductivity", "pixel_stiffness"]

log = logging.getLogger("morphogen")

#: The stiffness of a void over that of the stiffest phase
VOID = 1e-9
#: The largest matrix of a thread (bytes)
_LARGEST = 2_000_000_000


@njit(cache=True, fastmath=True)
def _factorize(a, n, b):
    """Cholesky in place of a symmetric matrix of ``n`` unknowns and half-width ``b``, its lower
    band by columns in ``a[j, i - j]`` (eight more entries a row, zero)."""
    for j in range(0, n, 8):
        w = min(8, n - j)
        for k in range(w):
            c = j + k
            pivot, size = a[c], min(b, n - 1 - c) + 1
            pivot[0] = np.sqrt(pivot[0])
            inverse = 1.0 / pivot[0]
            for i in range(1, size):
                pivot[i] *= inverse
            for m in range(k + 1, w):
                shift = m - k
                f, target = pivot[shift], a[j + m]
                if f != 0.0:
                    for i in range(shift, size):
                        target[i - shift] -= f * pivot[i]
        if w < 8:
            break
        last = min(j + 7 + b, n - 1)
        for c in range(j + 8, last + 1):  # eight pivots at once: one pass over each column
            o, m = c - j, last - c + 1  # (the entries beyond the band are the zeros kept there)
            p0, p1, p2, p3 = a[j], a[j + 1, :], a[j + 2], a[j + 3]
            p4, p5, p6, p7 = a[j + 4], a[j + 5], a[j + 6], a[j + 7]
            f0, f1, f2, f3 = p0[o], p1[o - 1], p2[o - 2], p3[o - 3]
            f4, f5, f6, f7 = p4[o - 4], p5[o - 5], p6[o - 6], p7[o - 7]
            p0, p1, p2, p3 = p0[o:], p1[o - 1 :], p2[o - 2 :], p3[o - 3 :]
            p4, p5, p6, p7 = p4[o - 4 :], p5[o - 5 :], p6[o - 6 :], p7[o - 7 :]
            target = a[c]
            for i in range(m):
                target[i] -= (f0 * p0[i] + f1 * p1[i] + f2 * p2[i] + f3 * p3[i]
                              + f4 * p4[i] + f5 * p5[i] + f6 * p6[i] + f7 * p7[i])  # fmt: skip


@njit(cache=True, fastmath=True)
def _substitute(a, n, b, x):
    """The solution in place of ``L Lᵀ x = x`` with the factor of :func:`_factorize`."""
    for j in range(n):
        x[j] /= a[j, 0]
        for i in range(1, min(b, n - 1 - j) + 1):
            x[j + i] -= a[j, i] * x[j]
    for j in range(n - 1, -1, -1):
        total = x[j]
        for i in range(1, min(b, n - 1 - j) + 1):
            total -= a[j, i] * x[j + i]
        x[j] = total / a[j, 0]


@njit(cache=True, parallel=True)
def _energies(images, elements, dofs, affine, held, case, n, b):
    """``∫ σ_a : ε_b`` over each of the ``images`` (cells x elements, the phase of each), for the
    unit strains whose displacements of the corners of an element are ``affine`` (strains x
    k): ``elements`` the matrices of the phases, ``dofs`` the unknowns of each element, ``held``
    (cases x n) those that do not fluctuate, ``case`` that of each strain."""
    cells, count, (strains, k) = len(images), images.shape[1], affine.shape
    out = np.zeros((cells, strains, strains))
    loads = np.zeros((len(elements), strains, k))
    for p in range(len(elements)):
        for s in range(strains):
            for i in range(k):
                for j in range(k):
                    loads[p, s, i] -= elements[p, i, j] * affine[s, j]
    for cell in prange(cells):
        matrix = np.empty((n, b + 1 + 8))
        w = np.zeros((strains, n))
        for e in range(count):
            load = loads[images[cell, e]]
            for s in range(strains):
                for i in range(k):
                    w[s, dofs[e, i]] += load[s, i]
        for one in range(len(held)):
            fixed = held[one]
            matrix[:] = 0.0
            for e in range(count):
                own = elements[images[cell, e]]
                for i in range(k):
                    row = dofs[e, i]
                    if fixed[row]:
                        continue
                    for j in range(k):
                        column = dofs[e, j]
                        if row >= column and not fixed[column]:
                            matrix[column, row - column] += own[i, j]
            for i in range(n):
                if fixed[i]:
                    matrix[i, 0] = 1.0
            _factorize(matrix, n, b)
            for s in range(strains):
                if case[s] == one:
                    for i in range(n):
                        if fixed[i]:
                            w[s, i] = 0.0
                    _substitute(matrix, n, b, w[s])
        u, f = np.empty((strains, k)), np.empty((strains, k))
        for e in range(count):
            own = elements[images[cell, e]]
            for s in range(strains):
                for i in range(k):
                    u[s, i] = affine[s, i] + w[s, dofs[e, i]]
            for s in range(strains):
                for i in range(k):
                    f[s, i] = 0.0
                    for j in range(k):
                        f[s, i] += own[i, j] * u[s, j]
            for s in range(strains):
                for t in range(strains):
                    if case[s] == case[t]:  # (the other products cancel between mirror images)
                        for i in range(k):
                            out[cell, s, t] += f[s, i] * u[t, i]
    return out


#: The corners of a square element, in turn
_CORNERS = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
#: The displacements of the corners in the unit strains along 1, along 2 and in shear
_STRAINS = np.zeros((3, 8))
_STRAINS[0, 0::2], _STRAINS[1, 1::2] = _CORNERS.T
_STRAINS[2, 0::2], _STRAINS[2, 1::2] = _CORNERS[:, 1] / 2, _CORNERS[:, 0] / 2


def _element(young: float, poisson: float) -> np.ndarray:
    """The stiffness (8 x 8) of a square of four nodes in plane stress, integrated exactly."""
    c = young / (1.0 - poisson**2)
    law = c * np.array([[1.0, poisson, 0.0], [poisson, 1.0, 0.0], [0.0, 0.0, 0.5 * (1 - poisson)]])
    out, signs = np.zeros((8, 8)), 2.0 * _CORNERS - 1.0
    for x in (-1 / np.sqrt(3.0), 1 / np.sqrt(3.0)):
        for y in (-1 / np.sqrt(3.0), 1 / np.sqrt(3.0)):
            b = np.zeros((3, 8))
            b[0, 0::2] = b[2, 1::2] = 0.5 * signs[:, 0] * (1 + signs[:, 1] * y)
            b[1, 1::2] = b[2, 0::2] = 0.5 * signs[:, 1] * (1 + signs[:, 0] * x)
            out += 0.25 * b.T @ law @ b
    return out


#: The conductivity matrix (4 x 4) of a square of unit conductivity
_SQUARE = np.array([[4, -1, -2, -1], [-1, 4, -1, -2], [-2, -1, 4, -1], [-1, -2, -1, 4]]) / 6.0


def _folded(n: int) -> np.ndarray:
    """The ranks of ``n`` points of a circle such that neighbours are at most two apart."""
    i = np.arange(n)
    return np.where(2 * i < n, 2 * i, 2 * (n - 1 - i) + 1)


@lru_cache(maxsize=32)
def _grid(nx: int, ny: int, mirrors: bool, fields: int):
    """The unknowns of the elements of a grid of ``nx x ny`` elements (``fields`` per node), those
    held in each case, the case of each strain, the number of unknowns and the half-width."""
    i, j = np.indices((nx, ny)).reshape(2, -1)
    x, y = i[:, None] + _CORNERS[:, 0], j[:, None] + _CORNERS[:, 1]
    if mirrors:
        nodes = (nx + 1) * (ny + 1)
        rank = y * (nx + 1) + x if nx < ny else x * (ny + 1) + y
        x, y = np.indices((nx + 1, ny + 1))
        number = y * (nx + 1) + x if nx < ny else x * (ny + 1) + y
        across = [number[(x == 0) | (x == nx)], number[(y == 0) | (y == ny)]]
        held = np.zeros((2, nodes * fields), dtype=bool)
        if fields == 2:  # 0: the normal displacement; 1: the tangential one
            held[0, 2 * across[0]] = held[0, 2 * across[1] + 1] = True
            held[1, 2 * across[0] + 1] = held[1, 2 * across[1]] = True
            case = np.array([0, 0, 1])
        else:
            held[0, across[0]] = held[1, across[1]] = True
            case = np.array([0, 1])
    else:
        nodes = nx * ny
        x, y = _folded(nx)[x % nx], _folded(ny)[y % ny]
        rank = y * nx + x if nx < ny else x * ny + y
        held = np.zeros((1, nodes * fields), dtype=bool)
        held[0, :fields] = True
        case = np.zeros(3 if fields == 2 else 2, dtype=int)
    dofs = (fields * rank[:, :, None] + np.arange(fields)).reshape(len(rank), -1)
    width = int((dofs.max(axis=1) - dofs.min(axis=1)).max())
    return dofs, held, case, nodes * fields, width


def _on_mesh(images, quadrants: bool, elements, affine, refine: int, done) -> np.ndarray:
    """The matrices of the energies of the unit strains per unit area, the pixels divided in
    ``refine x refine`` elements; the cells that have mirrors are solved on their quadrants."""
    fields = affine.shape[1] // 4
    half = np.ones(len(images), dtype=bool) if quadrants else _mirrored(images, refine)
    out = np.empty((len(images), len(affine), len(affine)))
    for mirrors in (True, False):
        rows = np.flatnonzero(half == mirrors)
        if not len(rows):
            continue
        cut = 2 if mirrors and not quadrants else 1
        nx, ny = (refine * size // cut for size in images.shape[1:])
        dofs, held, case, n, b = _grid(nx, ny, mirrors, fields)
        if n * (b + 9) * 8 > _LARGEST:
            raise ValueError(f"cells of {images.shape[1]} x {images.shape[2]} pixels in {refine} "
                             f"x {refine} elements are too fine for a matrix in a band: take "
                             "FFTElasticProblem or FFTThermalProblem")  # fmt: skip
        block = get_num_threads() * max(1, min(64, 30_000_000 // (n * b)))
        for first in range(0, len(rows), block):
            checkpoint()
            some = rows[first : first + block]
            fine = np.repeat(np.repeat(images[some], refine, axis=1), refine, axis=2)
            if cut == 2:
                fine = fine[:, nx:, ny:]
            fine = np.ascontiguousarray(fine).reshape(len(some), -1)
            out[some] = _energies(fine, elements, dofs, affine, held, case, n, b) / (nx * ny)
            done(len(some) * refine**4)
    return out


def _images(cells, quadrants: bool) -> np.ndarray:
    images = np.asarray(cells)
    if images.ndim == 2:
        images = images[None]
    if images.ndim != 3 or not images.size:
        raise ValueError("cells: images of phases (cells, nx, ny)"
                         + (", the quadrants" if quadrants else ""))  # fmt: skip
    if images.dtype.kind not in "biu":
        whole = np.rint(images)
        if images.dtype.kind != "f" or not np.array_equal(whole, images):
            raise ValueError("cells: images of phases, whole numbers")
        images = whole
    return images.astype(np.int64)


def _around(images, quadrants: bool) -> np.ndarray:
    """The four pixels around each corner of the pixels, in turn (4 x cells x corners); of a
    quadrant, those inside it."""
    a = images
    if quadrants:
        four = a[:, :-1, :-1], a[:, 1:, :-1], a[:, 1:, 1:], a[:, :-1, 1:]
    else:
        b = np.roll(a, -1, axis=1)
        four = a, b, np.roll(b, -1, axis=2), np.roll(a, -1, axis=2)
    return np.stack([x.reshape(len(a), -1) for x in four])


def hinges(cells, quadrants: bool = False) -> np.ndarray:
    """Which cells have pixels of a solid (phases other than 0) that meet at a corner alone, where
    the two others are void."""
    a, b, c, d = _around(_images(cells, quadrants) > 0, quadrants)
    return ((a == c) & (b == d) & (a != b)).any(axis=1)


def _mirrored(images, refine: int) -> np.ndarray:
    """Which images are their own mirror images across the middles of both sides."""
    if refine * images.shape[1] % 2 or refine * images.shape[2] % 2:
        return np.zeros(len(images), dtype=bool)
    same = (images == images[:, ::-1]).all(axis=(1, 2))
    return same & (images == images[:, :, ::-1]).all(axis=(1, 2))


def _solved(images, quadrants, elements, affine, refine, extrapolate, order, progress):
    """The matrices of the cells on one mesh, or extrapolated from two with the ``order`` of the
    error of each. Their inverses are extrapolated, which grow as the mesh is refined: the result is
    positive definite whatever the error."""
    if int(refine) != refine or refine < 1:
        raise ValueError("refine: the elements along the side of a pixel, 1 or more")
    meshes = (int(refine), 2 * int(refine)) if extrapolate else (int(refine),)
    total, solved = len(images) * sum(r**4 for r in meshes), [0]

    def done(work):
        solved[0] += work
        if progress is not None:
            progress(solved[0] / total)

    found = [_on_mesh(images, quadrants, elements, affine, r, done) for r in meshes]
    if not extrapolate:
        return 0.5 * (found[0] + found[0].transpose(0, 2, 1))
    coarse, fine = (np.linalg.inv(0.5 * (c + c.transpose(0, 2, 1))) for c in found)
    out = np.linalg.inv(fine + (fine - coarse) / (2.0**order - 1.0)[:, None, None])
    return 0.5 * (out + out.transpose(0, 2, 1))


def _wedge(exponent: complex, kappa: float, shear: float, angle: float) -> np.ndarray:
    """The displacement times ``2 μ`` over that modulus, its conjugate, the resultant of the
    stresses and its conjugate (rows) on the ray of an ``angle`` at unit distance, for the four
    constants of the fields ``r^λ`` of a wedge (Kolosov and Muskhelishvili: ``a z^λ`` and ``b
    z^λ``, these and their conjugates taken apart, analytic in ``λ``)."""
    k, e = exponent, 1j * angle
    a, b, turned = np.exp(k * e), np.exp(-k * e), np.exp((2 - k) * e)
    back = 1.0 / turned
    moved = np.array([[kappa * a, -k * turned, 0, -b], [-k * back, kappa * b, -a, 0]])
    pulled = np.array([[a, k * turned, 0, b], [k * back, b, a, 0]])
    return np.concatenate([moved / (2.0 * shear), pulled])


@lru_cache(maxsize=256)
def _exponent(constants: tuple, others: tuple | None) -> float:
    """The least real part, 1 at the most, of the exponents of a corner of 270 degrees of a solid
    of plane ``constants`` (E', ν') whose other quarter is another solid (None: a void)."""

    def parts(pair):
        young, poisson = pair
        return (3.0 - poisson) / (1.0 + poisson), 0.5 * young / (1.0 + poisson)

    turn = 1.5 * np.pi

    def system(k):
        own = [_wedge(k, *parts(constants), angle) for angle in (0.0, turn)]
        if others is None:
            return np.concatenate([own[0][2:], own[1][2:]])
        other = [_wedge(k, *parts(others), angle) for angle in (2 * np.pi, turn)]
        rows = [np.concatenate([a, -b], axis=1) for a, b in zip(own, other, strict=True)]
        return np.concatenate(rows)

    def value(k):
        m = system(k)
        return np.linalg.det(m / np.abs(m).max(axis=1, keepdims=True))

    found = [1.0]
    for start in np.linspace(0.3, 0.95, 14):
        for tilt in (0.0, 0.1j):
            a, b = start + tilt, start + tilt + 1e-3
            fa, fb = value(a), value(b)
            for _ in range(60):  # the secant method, from real and complex starts
                if fb == fa or abs(b - a) < 1e-13:
                    break
                a, fa, b = b, fb, b - fb * (b - a) / (fb - fa)
                if not (0.0 < b.real < 1.2 and abs(b.imag) < 1.0):
                    break
                fb = value(b)
            if abs(b - a) < 1e-9 and 0.05 < b.real < 1.0 - 1e-6:
                found.append(float(b.real))
    return min(found)


def corner_exponent(solid, other=None, *, plane: str = "stress") -> float:
    """The exponent ``λ`` of the displacements, ``r^λ``, at a corner of 270 degrees of a ``solid``
    (a :class:`~morphogen.homogenization.Material`, or its Young's modulus and its Poisson's ratio)
    whose last quarter is an ``other`` one bonded to it, or a void (None): the real part of the
    least root of the equations of the two wedges, 1 when nothing is singular. 0.5445 at a corner
    in a void, whatever the solid (Williams 1952). The error of the stiffness of a mesh of
    elements of size ``h`` falls as ``h^(2 λ)``."""
    pair = [None if s is None else tuple(float(v) for v in plane_constants(*_isotropic(s), plane))
            for s in (solid, other)]  # fmt: skip
    return _exponent(*pair)


def _conduction_exponent(first: float, second: float) -> float:
    """That of a potential, at a corner of 270 degrees of a phase of conductivity ``first`` whose
    other quarter has the ``second``."""
    from scipy.optimize import brentq

    if first == second:
        return 1.0
    # odd about the bisector of the corner, or even when the other phase conducts more
    ratio = second / first if second < first else first / second

    def balance(k):
        a, b = 0.75 * np.pi * k, 0.25 * np.pi * k
        return np.cos(a) * np.sin(b) + ratio * np.sin(a) * np.cos(b)

    return float(brentq(balance, 2 / 3 - 1e-9, 1.0))


def _indexed(images, given: dict, what: str) -> tuple[np.ndarray, list[int]]:
    """The images of the ranks of their phases, and the phases."""
    phases = [int(p) for p in np.unique(images)]
    if missing := [p for p in phases if p != 0 and p not in given]:
        raise ValueError(f"no {what} for phase(s) {missing}; phases present: {phases}")
    if len(phases) > 100:
        raise ValueError("cells: a hundred phases at the most")
    return np.searchsorted(phases, images).astype(np.int8), phases


def _orders(images, quadrants: bool, exponent) -> np.ndarray:
    """The order of the error of each cell: twice the least of the exponents (``exponent(i, j)``)
    of its corners, three pixels of a phase around one of another, or 2 without any."""
    four = np.sort(_around(images, quadrants), axis=0).astype(int)
    alone, size = four[0] != four[3], int(images.max()) + 1
    pairs = np.where(alone & (four[0] == four[2]), four[0] * size + four[3], 0)
    pairs = np.where(alone & (four[1] == four[3]), four[3] * size + four[0], pairs)
    table = np.ones(size * size)
    for k in np.unique(pairs):
        if k:
            table[k] = exponent(*divmod(int(k), size))
    return 2.0 * table[pairs].min(axis=1, initial=1.0)


def _least_ratios(solids) -> float:
    """The change ``t`` of ``ν'/E'`` that brings the ratios of all the ``solids`` nearest to
    zero."""
    young, poisson = np.array(solids).T
    tried = -(poisson[:, None] + poisson) / (young[:, None] + young)
    largest = np.abs(poisson + tried.reshape(-1, 1) * young).max(axis=1)
    return float(tried.ravel()[np.argmin(largest)])


def pixel_stiffness(
    cells,
    materials=None,
    *,
    plane: str = "stress",
    quadrants: bool = False,
    refine: int = 1,
    extrapolate: bool = True,
    progress=None,
) -> np.ndarray:
    """The effective stiffness of periodic plane cells of square pixels, all at once: an array
    ``(cells, 3, 3)``, Voigt order 11, 22, 12 with engineering shears.

    ``cells``: images of phases ``(cells, nx, ny)``, integers or booleans, the pixels ``[i, j]``
    along the axes 1 and 2 (or one image); with ``quadrants``, each is the quarter of a cell whose
    sides are mirrors (:func:`morphogen.design.pixel_quadrants`). Cells with two mirrors through
    their middle are found and solved on their quadrants, much faster. ``materials``: the isotropic
    :class:`~morphogen.homogenization.Material` of each phase (1 alone by default, of Young's
    modulus 1 and Poisson's ratio 0.3); the phase 0 is a void unless it has one. ``plane``:
    ``"stress"`` or ``"strain"``. ``refine``: the elements along the side of a pixel;
    ``extrapolate``: solve again with twice as many and remove the error of the corners of the
    pixels (False: one mesh, whose stiffness is above the exact one). ``progress``: called with the
    share done.

    The cells that do not hold in some direction have there the stiffness of their void, a
    thousand-millionth of that of the solid."""
    materials = {1: Material(young=1.0, poisson=0.3)} if materials is None else dict(materials)
    images, phases = _indexed(_images(cells, quadrants), materials, "material")
    own = [materials.get(p, Material(void=True)) for p in phases]
    solids = [None if m.void else tuple(float(v) for v in plane_constants(*_isotropic(m), plane))
              for m in own]  # fmt: skip
    there = [s for s in solids if s is not None]
    if not there:
        raise ValueError("cells: no solid")
    shift, scale = _least_ratios(there), max(young for young, _ in there)
    solids = [None if s is None else (s[0] / scale, s[1] + shift * s[0]) for s in solids]
    elements = np.array([VOID * _element(1.0, 0.0) if s is None else _element(*s) for s in solids])

    def exponent(i, j):
        return 1.0 if solids[i] is None else _exponent(solids[i], solids[j])

    if None in solids and (loose := int(hinges(images != solids.index(None), quadrants).sum())):
        log.warning("%d of %d cells have pixels of solid that meet at a corner alone: their "
                    "stiffness depends on the mesh", loose, len(images))  # fmt: skip
    c = _solved(images, quadrants, elements, _STRAINS, refine, extrapolate,
                _orders(images, quadrants, exponent), progress)  # fmt: skip
    s = np.linalg.inv(c) - shift * scale * SHIFT
    out = scale * np.linalg.inv(s)
    return 0.5 * (out + out.transpose(0, 2, 1))


def pixel_conductivity(cells, conductivities=None, *, quadrants: bool = False, refine: int = 1,
                       extrapolate: bool = True, progress=None) -> np.ndarray:  # fmt: skip
    """The effective conductivity of periodic plane cells of square pixels, all at once: an array
    ``(cells, 2, 2)``. ``conductivities``: that of each phase (1 for the phase 1 alone by default;
    the phase 0 is an insulator unless it has one); the other arguments are those of
    :func:`pixel_stiffness`. It is also the shear stiffness out of the plane, for shear moduli in
    place of the conductivities."""
    given = {1: 1.0} if conductivities is None else dict(conductivities)
    images, phases = _indexed(_images(cells, quadrants), given, "conductivity")
    values = np.array([float(given.get(p, 0.0)) for p in phases])
    if np.any(values < 0) or not values.max() > 0:
        raise ValueError("conductivities: positive, or zero")
    scale = values.max()
    values = np.maximum(values / scale, VOID)

    def exponent(i, j):
        return _conduction_exponent(values[i], values[j])

    affine = _CORNERS.T.astype(float)
    return scale * _solved(images, quadrants, values[:, None, None] * _SQUARE, affine, refine,
                           extrapolate, _orders(images, quadrants, exponent), progress)  # fmt: skip
