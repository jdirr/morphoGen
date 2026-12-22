"""Higher-order homogenization of scalar transport (heat conduction, diffusion, electric
conduction): the correctors of the first and second orders of a periodic cell, the tensors
of the second gradient of the macroscopic field, and the dispersion of the Bloch modes that
they predict (theory.md §191).

**Correctors** (on the quadratic triangles and tetrahedra of
:mod:`morphogen.continua.space`, the conductivity ``k`` of each phase a number or a
tensor). The two-scale expansion ``Θ = U + N¹_r U,r + N²_rs U,rs`` (Bakhvalov & Panasenko
1984; Boutin 1996; Smyshlyaev & Cherednichenko 2000) of ``div(k ∇Θ) = f`` gives, the
correctors periodic and of zero mean:

* ``div(k (e_r + ∇N¹_r)) = 0`` and ``k^h_sr = <e_s · k (e_r + ∇N¹_r)>``;
* ``div(k (N¹_r e_s + ∇N²_rs)) + e_s · k (e_r + ∇N¹_r) - k^h_sr = 0``, symmetrized in
  ``rs``: the scalar counterpart of the second-order correctors of
  :func:`~morphogen.continua.homogenization.strain_gradient`.

The gradient of the field of a macroscopic gradient varying linearly over the cell, ``G +
H y`` (``H = ∇∇U`` symmetric), is ``g = (e_r + ∇N¹_r) (G + H y)_r + N¹_r H_rs e_s + ∇N²_rs
H_rs``; the energy of the cell less that of the homogenized medium under the same field is
``G · B · H + ½ H · A · H`` (:func:`transport_gradient`): ``B`` vanishes in a centrosymmetric
cell, and ``A``, like the strain gradient tensors of elasticity, depends on the choice of
the cell among those that tile the medium. Along the normal of a laminate ``A = (k^h)² <y²
/ k> - k^h <y²>`` (``y`` from the centre of the cell), negative when the cell is centred on
its least conductive layer (:func:`laminate_transport_gradient`).

**Dispersion** (:func:`dispersion`). The lowest Bloch mode of ``-div(k ∇u) = λ c u`` (``c``
the capacity), ``u = e^(i q n · y) φ``, ``φ`` periodic, has ``λ = λ₂ q² + λ₄ q⁴ + ...``: the
expansion of ``φ = 1 + (iq) φ₁ + (iq)² φ₂ + ...`` gives ``φ₁ = N¹_n``, ``λ₂ = k^h_nn /
<c>`` and, the Bloch corrector ``φ₂`` solving ``div(k (∇φ₂ + n φ₁)) + n · k (n + ∇φ₁) - λ₂ c
= 0`` (``N²_nn`` when ``c`` is uniform),

``<c> λ₄ = <(n · k · n) φ₁²> - <∇φ₂ · k · ∇φ₂> - λ₂ <c φ₁²>``,

independent of the constants of the correctors and of the choice of the cell, and never
positive (Conca, Orive & Vanninathan 2006). In a laminate of uniform capacity ``λ₄ = -k^h
Var(N¹) / c``: ``-(k^h)³ a² b² (1/k₁ - 1/k₂)² / (12 L² c)`` for two layers ``a``, ``b`` of
period ``L``. :func:`laminate_dispersion` gives the exact branch of a laminate (the transfer
matrices of its layers, Rytov 1956) and :func:`bloch_eigenvalues` the Bloch modes of a cell
by its elements: the checks of these coefficients.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from morphogen._utils import as_tensor
from morphogen.continua.space import GeneralizedSpace


def _tensor(value, d: int) -> np.ndarray:
    """The conductivity of a phase in the ``d`` axes of its mesh (of a tensor in space, that
    in the plane of a mesh of triangles)."""
    given = d if np.shape(value) in ((d,), (d, d)) else 3
    return as_tensor(value, "conductivity", sign="non-negative", d=given)[:d, :d]


def _reference_mass(corners: int, edges) -> np.ndarray:
    """``∫ N_a N_b`` over a simplex of unit size for its quadratic functions (corners
    ``λ_i (2 λ_i - 1)``, middles ``4 λ_a λ_b``): ``∫ Π λ_k^(n_k) = d! Π n_k! / (Σ n_k +
    d)!`` per unit size."""
    from math import factorial

    d = corners - 1
    functions = []
    for i in range(corners):
        two, one = [0] * corners, [0] * corners
        two[i], one[i] = 2, 1
        functions.append({tuple(two): 2.0, tuple(one): -1.0})
    for a, b in edges:
        e = [0] * corners
        e[a] += 1
        e[b] += 1
        functions.append({tuple(e): 4.0})

    def integral(exponents):
        num = factorial(d) * np.prod([factorial(k) for k in exponents])
        return num / factorial(sum(exponents) + d)

    n = len(functions)
    out = np.zeros((n, n))
    for i, fi in enumerate(functions):
        for j, fj in enumerate(functions):
            out[i, j] = sum(ci * cj * integral(tuple(p + q for p, q in zip(ei, ej, strict=True)))
                            for ei, ci in fi.items() for ej, cj in fj.items())  # fmt: skip
    return out


class ScalarProblem:
    """A scalar field on the quadratic triangles or tetrahedra of a mesh (made quadratic if
    linear): its conductivity (one for all the phases or ``{phase: conductivity}``, each a
    number, its principal values or a symmetric tensor) and capacity (a number, or one per
    phase), their matrices, loads and periodic reduction."""

    def __init__(self, mesh, conductivities, capacities=1.0):
        space = GeneralizedSpace(mesh, 0)
        self.space = space
        self.mesh = space.mesh
        self.dimension = d = space.dimension
        phases = [int(p) for p in np.unique(self.mesh.phase)]

        def per_phase(values, kind):
            if isinstance(values, dict):
                missing = [p for p in phases if p not in values]
                if missing:
                    raise ValueError(f"no {kind} for phase(s) {missing}")
                return {p: values[p] for p in phases}
            if np.ndim(values) == 1:  # (the principal values of all the phases, or one each?)
                raise ValueError(f"{kind}: one value for all the phases or {{phase: value}}")
            return {p: values for p in phases}

        self.conductivities = {p: _tensor(v, d) for p, v in
                               per_phase(conductivities, "conductivity").items()}  # fmt: skip
        self.capacities = {p: float(v) for p, v in per_phase(capacities, "capacity").items()}
        index = {p: k for k, p in enumerate(phases)}
        self._mat = np.array([index[int(p)] for p in self.mesh.phase], dtype=np.int64)
        self._k = np.array([self.conductivities[p] for p in phases])
        self._c = np.array([self.capacities[p] for p in phases])
        self.n_nodes = self.mesh.n_nodes
        grads, _, _, weights = space.shape()
        self.gradients = grads  # (m, q, nodes, d)
        self.weights = weights  # (m, q)
        from morphogen.continua.problem import _quadratic_values

        self.values = _quadratic_values(space.points[0], space.edges)  # (q, nodes)

    def size(self) -> float:
        lengths = np.asarray(self.mesh.upper, float) - np.asarray(self.mesh.lower, float)
        return float(np.prod(lengths[: self.dimension]))

    def _assemble(self, element: np.ndarray) -> sp.csr_matrix:
        el = self.space.elements
        nn = el.shape[1]
        rows = np.repeat(el, nn, axis=1).ravel()
        cols = np.tile(el, (1, nn)).ravel()
        return sp.csr_matrix((element.ravel(), (rows, cols)), shape=(self.n_nodes,) * 2)

    def conduction(self) -> sp.csr_matrix:
        """``∫ ∇N_a · k · ∇N_b``."""
        k = self._k[self._mat]
        ke = np.einsum("mq,mqai,mij,mqbj->mab", self.weights, self.gradients, k, self.gradients)
        return self._assemble(ke)

    def capacity(self) -> sp.csr_matrix:
        """``∫ c N_a N_b``, integrated exactly on straight elements (the integrals of the
        monomials of the barycentric coordinates; the rule of the stiffness, of degree two,
        would leave the matrix singular)."""
        c = self._c[self._mat]
        size = self.weights.sum(axis=1)
        me = (c * size)[:, None, None] * _reference_mass(self.space.n_corners, self.space.edges)
        return self._assemble(me)

    def flux_load(self, flux) -> np.ndarray:
        """``-∫ ∇N_a · s`` of a field ``s`` (m, q, d) at the integration points."""
        fe = -np.einsum("mq,mqad,mqd->ma", self.weights, self.gradients, flux)
        return np.bincount(self.space.elements.ravel(), fe.ravel(), minlength=self.n_nodes)

    def source_load(self, source) -> np.ndarray:
        """``∫ N_a f`` of a field ``f`` (m, q) at the integration points."""
        fe = np.einsum("mq,qa,mq->ma", self.weights, self.values, source)
        return np.bincount(self.space.elements.ravel(), fe.ravel(), minlength=self.n_nodes)

    def at_points(self, nodal) -> tuple[np.ndarray, np.ndarray]:
        """The values (m, q) and gradients (m, q, d) of a nodal field at the points."""
        el = self.space.elements
        nodal = np.asarray(nodal)
        return (np.einsum("qa,ma->mq", self.values, nodal[el]),
                np.einsum("mqad,ma->mqd", self.gradients, nodal[el]))  # fmt: skip

    def mean(self, field_at_points) -> float:
        return float(np.einsum("mq,mq->", self.weights, field_at_points)) / float(
            self.weights.sum()
        )

    def reduction(self, periodic=None) -> sp.csr_matrix:
        """``T`` (nodes x unknowns): the nodes of the upper sides take the unknowns of their
        translates (every axis by default)."""
        d = self.dimension
        axes = tuple(range(d)) if periodic is None else tuple(periodic)
        master = np.arange(self.n_nodes)
        for axis in axes:
            pairs = self.mesh.periodic_pairs(axis)
            master[pairs[:, 1]] = pairs[:, 0]
        for _ in range(4):
            master = master[master]
        heads, cols = np.unique(master, return_inverse=True)
        return sp.csr_matrix((np.ones(self.n_nodes), (np.arange(self.n_nodes), cols)),
                             shape=(self.n_nodes, len(heads)))  # fmt: skip

    def periodic_solve(self, matrix, loads) -> np.ndarray:
        """Periodic solutions of zero mean (nodes x cases) of ``matrix u = loads``, the loads
        of zero sum (a multiplier holds the mean)."""
        t = self.reduction()
        loads = np.asarray(loads, dtype=float).reshape(self.n_nodes, -1)
        kr = (t.T @ matrix @ t).tocsc()
        ones = t.T @ self.source_load(np.ones_like(self.weights))  # the mean
        a = sp.bmat([[kr, sp.csc_matrix(ones[:, None])], [sp.csc_matrix(ones[None, :]), None]],
                    format="csc")  # fmt: skip
        rhs = np.vstack([t.T @ loads, np.zeros((1, loads.shape[1]))])
        sol = spla.splu(a).solve(rhs)
        return t @ sol[:-1]


def _pairs(d: int) -> tuple:
    return ((0, 0), (0, 1), (1, 1)) if d == 2 else ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


@dataclass
class TransportGradientTensors:
    """The effective tensors of a cell (:func:`transport_gradient`): the conductivity
    ``k^h``, the coupling ``B`` (d x the components of ``H``) and the matrix ``A`` of the
    second gradient (``W = ½ G · k^h · G + G · B · H + ½ H · A · H`` over that of the
    homogenized medium; the components of ``H`` the pairs :attr:`components`, ``H_rs =
    H_sr`` counted twice in the energy), the origin of the cell and its dimension."""

    conductivity: np.ndarray
    coupling: np.ndarray
    gradient: np.ndarray
    origin: np.ndarray
    dimension: int
    correctors: dict = field(default_factory=dict, repr=False)

    @property
    def components(self) -> tuple:
        return _pairs(self.dimension)


def _correctors(problem: ScalarProblem):
    """The first-order correctors (nodes x d), the conductivity and the fluxes ``k (e_r +
    ∇N¹_r)`` at the points (d, m, q, d)."""
    d = problem.dimension
    k = problem._k[problem._mat]  # (m, d, d)
    kmat = problem.conduction()
    loads = np.column_stack([problem.flux_load(np.broadcast_to(k[:, None, :, r],
                                                               (*problem.weights.shape, d)))
                             for r in range(d)])  # fmt: skip
    n1 = problem.periodic_solve(kmat, loads)
    fluxes, values = [], []
    for r in range(d):
        v, g = problem.at_points(n1[:, r])
        g = g.copy()
        g[..., r] += 1.0
        fluxes.append(np.einsum("mij,mqj->mqi", k, g))
        values.append(v)
    w = problem.weights
    size = float(w.sum())
    kh = np.array([[np.einsum("mq,mq->", w, fluxes[r][..., s]) / size for r in range(d)]
                   for s in range(d)])  # fmt: skip
    return n1, kh, fluxes, values, kmat


def transport_gradient(mesh, conductivities, origin=None, *,
                       keep: bool = False) -> TransportGradientTensors:  # fmt: skip
    """The conductivity, the coupling and the second gradient tensor of a periodic cell
    (see the module), the moments about ``origin`` (the centre of the box by default), the
    correctors of zero mean; ``keep``: the nodal correctors in ``correctors``."""
    problem = ScalarProblem(mesh, conductivities)
    d = problem.dimension
    n1, kh, fluxes, values, kmat = _correctors(problem)
    lo = np.asarray(problem.mesh.lower, float)[:d]
    hi = np.asarray(problem.mesh.upper, float)[:d]
    o = 0.5 * (lo + hi) if origin is None else np.asarray(origin, dtype=float)[:d]
    k = problem._k[problem._mat]
    w = problem.weights
    size = problem.size()
    # second-order correctors: N2_rs + N2_sr for each pair (r, s), the field of the unit
    # H_rs = H_sr = 1
    pairs = _pairs(d)
    loads = []
    for r, s in pairs:
        load = np.zeros(problem.n_nodes)
        for a, b in {(r, s), (s, r)}:
            prestress = np.einsum("mi,mq->mqi", k[:, :, b], values[a])  # k e_b N1_a
            source = fluxes[a][..., b] - kh[b, a]
            load += problem.flux_load(prestress) + problem.source_load(source)
        loads.append(load)
    n2 = problem.periodic_solve(kmat, np.column_stack(loads))
    y = problem.space.point_positions() - o  # (m, q, d)
    unit_g = []
    for r in range(d):
        _, g = problem.at_points(n1[:, r])
        g = g.copy()
        g[..., r] += 1.0
        unit_g.append(g)  # e_r + grad N1_r
    fields = []
    for c, (r, s) in enumerate(pairs):
        h = np.zeros((d, d))
        h[r, s] = h[s, r] = 1.0
        hy = y @ h  # (m, q, d): the macroscopic gradient H y
        g = sum(unit_g[a] * hy[..., a, None] for a in range(d))
        for a in range(d):
            for b in range(d):
                if h[a, b]:
                    g = g + values[a][..., None] * np.eye(d)[b]
        _, g2 = problem.at_points(n2[:, c])
        fields.append(g + g2)
    # the homogenized medium: moments of y over the box
    m1 = 0.5 * (hi - o) ** 2 / (hi - lo) - 0.5 * (lo - o) ** 2 / (hi - lo)
    m2 = np.outer(m1, m1)
    m2[np.diag_indices(d)] = ((hi - o) ** 3 - (lo - o) ** 3) / (3 * (hi - lo))
    n_h = len(pairs)
    gradient = np.zeros((n_h, n_h))
    hs = []
    for r, s in pairs:
        h = np.zeros((d, d))
        h[r, s] = h[s, r] = 1.0
        hs.append(h)
    for c1 in range(n_h):
        for c2 in range(c1, n_h):
            micro = np.einsum("mq,mqi,mij,mqj->", w, fields[c1], k, fields[c2]) / size
            macro = float(np.einsum("ai,bj,ij,ab->", hs[c1], hs[c2], m2, kh))
            gradient[c1, c2] = gradient[c2, c1] = micro - macro
    coupling = np.zeros((d, n_h))
    for r in range(d):
        for c in range(n_h):
            micro = np.einsum("mq,mqi,mij,mqj->", w, unit_g[r], k, fields[c]) / size
            coupling[r, c] = micro - float(kh[r] @ hs[c] @ m1)
    out = TransportGradientTensors(kh, coupling, gradient, o, d)
    if keep:
        out.correctors = {"first": n1, "second": n2}
    return out


def laminate_transport_gradient(conductivities, thicknesses, origin=None) -> tuple:
    """The conductivity across a laminate and its second gradient modulus along its
    normal, ``k^h = <1/k>⁻¹`` and ``A = (k^h)² <y² / k> - k^h <y²>`` (``y`` from ``origin``,
    the centre of the stack by default; see the module)."""
    k = np.asarray(conductivities, dtype=float)
    t = np.asarray(thicknesses, dtype=float)
    edges = np.concatenate([[0.0], np.cumsum(t)])
    o = 0.5 * edges[-1] if origin is None else float(origin)
    period = edges[-1]
    kh = period / np.sum(t / k)
    third = ((edges[1:] - o) ** 3 - (edges[:-1] - o) ** 3) / 3.0
    y2k = np.sum(third / k) / period
    y2 = np.sum(third) / period
    return float(kh), float(kh**2 * y2k - kh * y2)


def dispersion(mesh, conductivities, capacities=1.0, direction=(1.0, 0.0)) -> tuple:
    """The coefficients ``λ₂`` and ``λ₄`` of the lowest Bloch branch ``λ = λ₂ q² + λ₄ q⁴``
    of a periodic cell along the unit ``direction`` (see the module), from its correctors of
    the first and second orders."""
    problem = ScalarProblem(mesh, conductivities, capacities)
    d = problem.dimension
    n = np.asarray(direction, dtype=float)[:d]
    n = n / np.linalg.norm(n)
    n1, kh, fluxes, _, kmat = _correctors(problem)
    k = problem._k[problem._mat]
    c = problem._c[problem._mat]  # (m,)
    w = problem.weights
    size = float(w.sum())
    phi1 = n1 @ n
    v1, _ = problem.at_points(phi1)
    cmean = float(np.einsum("mq,m->", w, c)) / size
    lam2 = float(n @ kh @ n) / cmean
    # the Bloch corrector of the second order
    prestress = np.einsum("mij,j,mq->mqi", k, n, v1)  # k n phi1
    flux_n = np.einsum("mqi,i->mq", sum(fluxes[r] * n[r] for r in range(d)), n)
    source = flux_n - lam2 * c[:, None]
    phi2 = problem.periodic_solve(kmat, problem.flux_load(prestress) + problem.source_load(source))
    _, g2 = problem.at_points(phi2[:, 0])
    knn = np.einsum("i,mij,j->m", n, k, n)
    term = (np.einsum("mq,m,mq->", w, knn, v1**2) - np.einsum("mq,mqi,mij,mqj->", w, g2, k, g2)
            - lam2 * np.einsum("mq,m,mq->", w, c, v1**2)) / size  # fmt: skip
    return lam2, float(term / cmean)


def bloch_eigenvalues(mesh, conductivities, capacities, wavevectors, count: int = 1) -> np.ndarray:
    """The lowest ``count`` eigenvalues of ``-div(k ∇u) = λ c u`` for the Bloch wave
    vectors ``wavevectors`` (k x d) of a periodic cell, by its quadratic elements (complex
    Hermitian matrices of the periodic part of the modes)."""
    problem = ScalarProblem(mesh, conductivities, capacities)
    d = problem.dimension
    k = problem._k[problem._mat]
    t = problem.reduction()
    k0 = problem.conduction()
    mass = problem.capacity()
    w, gr, nv = problem.weights, problem.gradients, problem.values
    out = []
    for q in np.atleast_2d(np.asarray(wavevectors, dtype=float))[:, :d]:
        kq = np.einsum("mij,j->mi", k, q)  # k q
        cross = np.einsum("mq,mqai,mi,qb->mab", w, gr, kq, nv)  # int (dN_a . k q) N_b
        qkq = np.einsum("i,mij,j->m", q, k, q)
        zero = np.einsum("mq,m,qa,qb->mab", w, qkq, nv, nv)
        a = (k0 + 1j * (problem._assemble(cross) - problem._assemble(cross).T)
             + problem._assemble(zero))  # fmt: skip
        ar = (t.T @ a @ t).tocsc()
        mr = (t.T @ mass @ t).tocsc()
        if ar.shape[0] <= 2500:
            from scipy.linalg import eigh

            vals = eigh(ar.toarray(), mr.toarray(), eigvals_only=True)[:count]
        else:
            vals = np.sort(spla.eigsh(ar, k=count, M=mr, sigma=-1e-9 * abs(ar).max(),
                                      return_eigenvectors=False).real)  # fmt: skip
        out.append(np.real(vals))
    return np.array(out)


def laminate_dispersion(conductivities, capacities, thicknesses, wavenumber) -> np.ndarray:
    """The lowest Bloch eigenvalue of a laminate along its normal for the wave numbers
    ``wavenumber`` (exact: ``cos(q L) = ½ tr Π T_i(λ)``, ``T_i`` the transfer matrices of
    ``(u, k u')`` across the layers; Rytov 1956)."""
    from scipy.optimize import brentq

    k = np.asarray(conductivities, dtype=float)
    c = np.asarray(capacities, dtype=float) * np.ones_like(k)
    t = np.asarray(thicknesses, dtype=float)
    period = float(t.sum())

    def half_trace(lam):
        m = np.eye(2)
        for ki, ci, ti in zip(k, c, t, strict=True):
            s = np.sqrt(lam * ci / ki)
            m = np.array([[np.cos(s * ti), np.sin(s * ti) / (ki * s)],
                          [-ki * s * np.sin(s * ti), np.cos(s * ti)]]) @ m  # fmt: skip
        return 0.5 * np.trace(m)

    kh = period / np.sum(t / k)
    cm = float(np.sum(c * t) / period)
    out = []
    for q in np.atleast_1d(np.asarray(wavenumber, dtype=float)):
        target = np.cos(q * period)
        guess = kh * q * q / cm
        hi = 1.5 * guess
        while half_trace(hi) > target:
            hi *= 1.5
        out.append(brentq(lambda lam, target=target: half_trace(lam) - target, 1e-3 * guess,
                          hi, xtol=1e-300, rtol=1e-15))  # fmt: skip
    return np.array(out)


__all__ = [
    "ScalarProblem",
    "TransportGradientTensors",
    "bloch_eigenvalues",
    "dispersion",
    "laminate_dispersion",
    "laminate_transport_gradient",
    "transport_gradient",
]
