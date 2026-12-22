"""Boundary value problems of linear generalized continua (:mod:`morphogen.continua.space`).

**Unknowns.** The degrees of freedom ``U = T w + g``: ``g`` a given vector (the
macroscopic part of a periodic problem, ``u = E x + ...``), ``w`` the unknowns of the
fluctuation, ``T`` the identity or, with ``periodic`` axes, the map that gives the nodes of
the upper sides the unknowns of their translates on the lower sides (every component, the
generalized ones too). Prescribed degrees of freedom take their total values; the rest
minimize the energy ``½ Uᵀ K U - fᵀ U`` (``K`` assembled from ``Tᵀ D T`` of the laws,
:mod:`morphogen.continua.elasticity`; ``f`` the nodal loads of tractions, couples and
body forces).

**Second gradient by Lagrange multipliers** (``second_gradient`` laws without penalty).
The relaxed strain ``ψ`` (the generalized degrees of freedom, linear on the corners) is tied
to the strain by multipliers ``ρ`` of the same space: ``∫ ρ : (ε(u) - ψ) = 0`` for every
``ρ``, so that ``ψ`` is the projection of ``ε`` on the continuous linear fields, and the
energy of ``K = ψ ⊗ ∇`` the energy of the strain gradient (the mixed elements of Shu, King
& Fleck 1999 and of Amanatidou & Aravas 2002 relax the displacement gradient the same
way). The saddle-point system is solved by a sparse LU factorization. With a ``penalty``,
the relative strain ``ε - ψ`` is penalized instead (Forest's micromorphic approach); the
second gradient is the limit of large penalties. The multipliers tie the first generalized
degrees of freedom of a law (:meth:`~morphogen.continua.elasticity.Elasticity.
relaxed_strains`): all of them for the second gradient, the relaxed strain only when other
fields follow it (the electric potential of the flexoelectric theory,
:mod:`morphogen.continua.electric`).

**Eigen-measures.** A field of measures ``M*`` given at the integration points (thermal
strains and curvatures, :mod:`morphogen.continua.thermal`) makes the energy ``½ (M - M*) ·
D · (M - M*)``: its nodal loads ``∫ Bᵀ Tᵀ D M*`` (:meth:`GeneralizedProblem.eigen_load`),
and the stresses ``D (M - M*)`` of the solution.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from morphogen._sparse import spd_lu
from morphogen.continua.elasticity import Elasticity, SecondGradientElasticity
from morphogen.continua.space import GeneralizedSpace
from morphogen.continua.theories import Theory


def _materials(mesh, materials) -> dict[int, Elasticity]:
    phases = [int(p) for p in np.unique(mesh.phase)]
    if isinstance(materials, Elasticity):
        return {p: materials for p in phases}
    out = {int(k): v for k, v in dict(materials).items()}
    missing = [p for p in phases if p not in out]
    if missing:
        raise ValueError(f"no law for phase(s) {missing}; phases present: {phases}")
    return out


@dataclass
class Solution:
    """A solved problem: the degrees of freedom ``values``, the multipliers of the second
    gradient (or ``None``), the reactions of the prescribed sets (each the sum over its
    nodes, one value per component), the solving time and the eigen-measures at the
    integration points (or ``None``)."""

    problem: GeneralizedProblem = field(repr=False)
    values: np.ndarray = field(repr=False)
    multipliers: np.ndarray | None = field(default=None, repr=False)
    reactions: list = field(default_factory=list)
    time_s: float = 0.0
    eigen: np.ndarray | None = field(default=None, repr=False)

    def displacement(self) -> np.ndarray:
        return self.problem.space.displacement(self.values)

    def generalized(self) -> np.ndarray:
        return self.problem.space.generalized(self.values)

    def primary(self) -> np.ndarray:
        """The primary gradients at the integration points (m, q, n_primary)."""
        return self.problem.primary(self.values)

    def measures(self) -> np.ndarray:
        """The measures at the integration points (m, q, n_measures; space components)."""
        return self.problem.measures(self.values)

    def stresses(self) -> np.ndarray:
        """The stresses ``D (M - M*)`` at the integration points (m, q, n_measures)."""
        return self.problem.stresses(self.values, self.eigen)

    def average(self, over: str = "box") -> dict[str, np.ndarray]:
        """The means of the measures and stresses (by their names) and of the energy density
        (``energy``), over the box (``over="box"``: pores count as zero) or the mesh."""
        return self.problem.average(self.values, over=over, eigen=self.eigen)

    def energy(self) -> float:
        """The total energy ``½ Uᵀ K U`` (``½ ∫ (M - M*) · D · (M - M*)`` with
        eigen-measures)."""
        u = self.values
        if self.eigen is None:
            return 0.5 * float(u @ (self.problem.stiffness() @ u))
        return self.problem.energy(u, self.eigen)


class GeneralizedProblem:
    """The linear elasticity of a generalized continuum on a mesh of triangles (plane
    strain) or tetrahedra: ``materials`` a law of :mod:`morphogen.continua.elasticity` (every
    phase) or a dict of the phases of the mesh, all of the same theory."""

    def __init__(self, mesh, materials):
        laws = _materials(mesh, materials)
        names = {law.theory.name for law in laws.values()}
        if len(names) != 1:
            raise ValueError(f"the phases of a problem follow one theory, got {sorted(names)}")
        self.theory: Theory = next(iter(laws.values())).theory
        dim = 2 if hasattr(mesh, "box_area") else 3
        self.space = GeneralizedSpace(mesh, self.theory.n_g(dim))
        self.mesh = self.space.mesh
        self.dimension = self.space.dimension
        phases = sorted(laws)
        index = {p: k for k, p in enumerate(phases)}
        self.laws = laws
        self._mat = np.array([index[int(p)] for p in self.mesh.phase], dtype=np.int64)
        self._d = np.array([laws[p].matrix for p in phases])
        self._h = np.array([laws[p].primary_matrix(self.dimension) for p in phases])
        sg = [isinstance(law, SecondGradientElasticity) for law in laws.values()]
        if any(sg) and not all(sg):
            raise ValueError("second gradient: every phase a SecondGradientElasticity")
        penalties = {float(law.penalty) for law in laws.values()} if all(sg) else set()
        if any(sg) and (0.0 in penalties) and len(penalties) > 1:
            raise ValueError("second gradient: penalties for every phase, or none")
        relaxed = {int(law.relaxed_strains(dim)) for law in laws.values()}
        if len(relaxed) != 1:
            raise ValueError("relaxed strains: multipliers for every phase, or none")
        #: the generalized degrees of freedom (the first ones) tied to the strain by
        #: Lagrange multipliers
        self.relaxed = relaxed.pop()
        self.lagrange = self.relaxed > 0
        self._k = None
        self._c = None

    # -- assembly ------------------------------------------------------------------------

    def stiffness(self) -> sp.csr_matrix:
        """The stiffness matrix of the degrees of freedom."""
        if self._k is None:
            space = self.space
            data = space.new_matrix_data()
            rhs = np.zeros(space.n_dofs)
            n_el = self.mesh.n_elements
            for first in range(0, n_el, self.space.chunk):
                part = slice(first, min(first + self.space.chunk, n_el))
                b, w = space.operators(part)
                h = self._h[self._mat[part]]
                ke = np.einsum("mq,mqai,mab,mqbj->mij", w, b, h, b, optimize=True)
                space.add(first, ke, np.zeros(ke.shape[:2]), data, rhs)
            self._k = space.matrix(data)
        return self._k

    def constraint(self) -> sp.csr_matrix:
        """The multipliers' constraints ``∫ ρ : (ε(u) - ψ)`` of the second gradient: rows the
        multipliers (corner by corner, :attr:`relaxed` each), columns the degrees of
        freedom."""
        if self._c is None:
            space, d = self.space, self.dimension
            g = self.relaxed
            kept = self.theory.plane if d == 2 else tuple(range(len(self.theory.dofs)))
            kept = kept[:g]
            pairs = [((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1))[k] for k in kept]
            corners = space.corners
            rho = np.full(self.mesh.n_nodes, -1, dtype=np.int64)
            rho[corners] = np.arange(len(corners))
            rows, cols, vals = [], [], []
            n_el = self.mesh.n_elements
            for first in range(0, n_el, self.space.chunk):
                part = slice(first, min(first + self.space.chunk, n_el))
                b, w = space.operators(part)
                nvals = space.points[0]  # the linear functions of the corners at the points
                el = space.elements[part]
                dofs = space.element_dofs()[part]
                for k, (i, j) in enumerate(pairs):
                    eps = 0.5 * (b[:, :, d * i + j] + b[:, :, d * j + i])
                    rel = eps - b[:, :, d * d + k]  # (m, q, n_local)
                    for c in range(space.n_corners):
                        ce = np.einsum("mq,q,mqi->mi", w, nvals[:, c], rel)
                        r = rho[el[:, c]] * g + k
                        rows.append(np.repeat(r, ce.shape[1]))
                        cols.append(dofs.ravel())
                        vals.append(ce.ravel())
            n_rho = len(corners) * g
            self._c = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows),
                                                            np.concatenate(cols))),
                                    shape=(n_rho, space.n_dofs)).tocsr()  # fmt: skip
        return self._c

    def body_load(self, force) -> np.ndarray:
        """The nodal loads of body forces ``force(x)`` (points (..., d) -> (..., d + n_g):
        the force, then the generalized body forces conjugate to the generalized degrees of
        freedom, such as body couples), integrated at the points of the elements."""
        space = self.space
        d, g = self.dimension, space.n_g
        out = np.zeros(space.n_dofs)
        n_el = self.mesh.n_elements
        for first in range(0, n_el, self.space.chunk):
            part = slice(first, min(first + self.space.chunk, n_el))
            _, vals, _, w = space.shape(part)
            x = space.point_positions(part)
            f = np.asarray(force(x), dtype=float).reshape(*x.shape[:2], d + g)
            pts = space.points[0]
            # quadratic functions of the nodes at the points
            nq = _quadratic_values(pts, space.edges)  # (q, n_nodes_el)
            fe = np.zeros((x.shape[0], space.n_local))
            nn = space.n_nodes_el
            for i in range(d):
                fe[:, i : nn * d : d] = np.einsum("mq,qa,mq->ma", w, nq, f[..., i])
            for k in range(g):
                fe[:, nn * d + k :: g] = np.einsum("mq,qc,mq->mc", w, vals, f[..., d + k])
            space.add(first, np.zeros((len(fe), 1, 1)), fe, np.zeros(0), out)
        return out

    def point_load(self, primary=None, force=None) -> np.ndarray:
        """The nodal loads ``-∫ Bᵀ s + ∫ Nᵀ f`` of fields given at the integration points:
        ``primary`` (m, q, n_primary) stresses conjugate to the primary gradients (a
        prestress: ``-∫ ∇v : s``), ``force`` (m, q, d + n_g) body forces and generalized body
        forces."""
        space = self.space
        d, g = self.dimension, space.n_g
        out = np.zeros(space.n_dofs)
        n_el = self.mesh.n_elements
        pts = space.points[0]
        nq = _quadratic_values(pts, space.edges)
        nn = space.n_nodes_el
        for first in range(0, n_el, self.space.chunk):
            part = slice(first, min(first + self.space.chunk, n_el))
            b, w = space.operators(part)
            fe = np.zeros((b.shape[0], space.n_local))
            if primary is not None:
                fe -= np.einsum("mq,mqai,mqa->mi", w, b, np.asarray(primary)[part])
            if force is not None:
                f = np.asarray(force)[part]
                for i in range(d):
                    fe[:, i : nn * d : d] += np.einsum("mq,qa,mq->ma", w, nq, f[..., i])
                for k in range(g):
                    fe[:, nn * d + k :: g] += np.einsum("mq,qc,mq->mc", w, pts, f[..., d + k])
            space.add(first, np.zeros((len(fe), 1, 1)), fe, np.zeros(0), out)
        return out

    def eigen_load(self, eigen) -> np.ndarray:
        """The nodal loads ``∫ Bᵀ Tᵀ D M*`` of eigen-measures ``M*`` (m, q, n_measures) given
        at the integration points: the energy becomes ``½ (M - M*) · D · (M - M*)``."""
        eigen = np.asarray(eigen, dtype=float)
        t = self.theory.operator(self.dimension)  # (n_measures, n_primary)
        stress = np.einsum("mab,mqb->mqa", self._d[self._mat], eigen)
        return self.point_load(primary=-np.einsum("ap,mqa->mqp", t, stress))

    def point_values(self, values) -> np.ndarray:
        """The displacement and generalized degrees of freedom at the integration points
        (m, q, d + n_g)."""
        space = self.space
        d, g = self.dimension, space.n_g
        pts = space.points[0]
        nq = _quadratic_values(pts, space.edges)
        el = space.elements
        u = space.displacement(values)[el]  # (m, nodes, d)
        out = np.empty((self.mesh.n_elements, len(pts), d + g))
        out[..., :d] = np.einsum("qa,mad->mqd", nq, u)
        if g:
            phi = space.generalized(values)[el[:, : space.n_corners]]
            out[..., d:] = np.einsum("qc,mcg->mqg", pts, phi)
        return out

    # -- solution ------------------------------------------------------------------------

    def reduction(self, periodic=()) -> tuple[sp.csr_matrix, np.ndarray]:
        """``T`` (degrees of freedom x unknowns) of the fluctuation periodic along the axes
        ``periodic``, and the master node of every node."""
        n = self.mesh.n_nodes
        master = np.arange(n)
        for axis in periodic:
            pairs = self.mesh.periodic_pairs(axis)
            master[pairs[:, 1]] = pairs[:, 0]
        for _ in range(4):  # the corners and edges of the box: one node
            master = master[master]
        space = self.space
        heads = np.unique(master)
        red_offset = np.full(n, -1, dtype=np.int64)
        red_offset[heads] = np.concatenate([[0], np.cumsum(space.nd[heads])[:-1]])
        n_red = int(space.nd[heads].sum())
        rows = np.arange(space.n_dofs)
        node_of = np.repeat(np.arange(n), space.nd)
        comp_of = rows - space.offset[node_of]
        cols = red_offset[master[node_of]] + comp_of
        t = sp.csr_matrix((np.ones(space.n_dofs), (rows, cols)), shape=(space.n_dofs, n_red))
        return t, master

    def solve(self, prescribed=(), load=None, *, periodic=(), macro=None,
              eigen=None) -> Solution:  # fmt: skip
        """Solve: ``prescribed`` entries ``(nodes, components, values)`` (components
        ``0...d-1`` for ``u``, ``d...`` the generalized ones; values a number or an array
        of the nodes x components: total values), ``load`` a vector of nodal loads,
        ``periodic`` the axes along which the fluctuation is periodic, ``macro`` the vector
        ``g`` of the macroscopic part (:meth:`GeneralizedSpace.vector`), ``eigen`` the
        eigen-measures at the integration points (m, q, n_measures; their loads added, the
        stresses of the solution ``D (M - M*)``). A periodic problem with no prescribed
        displacement has the translation of one node held."""
        t0 = time.perf_counter()
        space = self.space
        k = self.stiffness()
        t, master = self.reduction(tuple(periodic))
        g = np.zeros(space.n_dofs) if macro is None else np.asarray(macro, dtype=float)
        f = np.zeros(space.n_dofs) if load is None else np.asarray(load, dtype=float)
        if eigen is not None:
            eigen = np.asarray(eigen, dtype=float)
            f = f + self.eigen_load(eigen)
        n_red = t.shape[1]
        # the prescribed unknowns
        fixed = np.full(n_red, np.nan)
        sets = []
        for nodes, comps, value in prescribed:
            dofs = space.dofs(nodes, comps)
            vals = np.asarray(value, dtype=float)
            if vals.ndim == 1 and vals.size == dofs.shape[0] != dofs.shape[1]:
                vals = vals[:, None]  # one value per node
            vals = np.broadcast_to(vals, dofs.shape)
            red = t[dofs.ravel()].indices
            target = vals.ravel() - g[dofs.ravel()]
            clash = ~np.isnan(fixed[red]) & ~np.isclose(fixed[red], target, rtol=1e-12,
                                                        atol=1e-14)  # fmt: skip
            if np.any(clash):
                raise ValueError("prescribed: a degree of freedom (or its periodic image) "
                                 "is given two values")  # fmt: skip
            fixed[red] = target
            sets.append(dofs)
        d = self.dimension
        u_fixed = any(np.any(np.asarray(c) < d) for _, c, _ in prescribed)
        if not u_fixed and periodic:  # the translation of the fluctuation
            red = t[space.dofs([0], np.arange(d)).ravel()].indices
            fixed[red] = np.where(np.isnan(fixed[red]), 0.0, fixed[red])
        known = ~np.isnan(fixed)
        free = np.flatnonzero(~known)
        kr = (t.T @ k @ t).tocsr()
        fr = t.T @ (f - k @ g)
        wk = np.where(known, fixed, 0.0)
        rhs = fr[free] - kr[free][:, known] @ wk[known]
        kff = kr[free][:, free]
        multipliers = None
        if self.lagrange:
            c = self.constraint()
            corners = space.corners
            rho_master = np.searchsorted(corners, master[corners])
            n_rho = len(corners)
            gg = self.relaxed
            heads = np.unique(rho_master)
            pos = np.searchsorted(heads, rho_master)
            tr = sp.csr_matrix((np.ones(n_rho * gg), (np.arange(n_rho * gg),
                                                      (pos[:, None] * gg + np.arange(gg)).ravel())),
                               shape=(n_rho * gg, len(heads) * gg))  # fmt: skip
            cr = (tr.T @ c @ t).tocsr()
            rc = -(tr.T @ (c @ g)) - cr[:, known] @ wk[known]
            cf = cr[:, free]
            a = sp.bmat([[kff, cf.T], [cf, None]], format="csc")
            b = np.concatenate([rhs, rc])
            sol = _checked_solve(a, b)
            wf = sol[: len(free)]
            multipliers = tr @ sol[len(free) :]
        else:
            wf = _checked_solve(kff.tocsc(), rhs) if len(free) else np.zeros(0)
        w = wk.copy()
        w[free] = wf
        u = t @ w + g
        residual = k @ u - f
        if multipliers is not None:
            residual = residual + self.constraint().T @ multipliers
        reactions = [residual[s].sum(axis=0) for s in sets]
        return Solution(self, u, multipliers, reactions, time.perf_counter() - t0, eigen)

    def mean_weights(self, component: int) -> np.ndarray:
        """The vector ``w`` of the degrees of freedom such that ``w · U`` is the integral
        of the component ``component`` (``0...d-1``: ``u``; ``d...``: a generalized one)
        over the mesh."""
        space = self.space
        d = self.dimension
        out = np.zeros(space.n_dofs)
        w = self.weights()
        pts = space.points[0]
        el = space.elements
        if component < d:
            nq = _quadratic_values(pts, space.edges)
            per_node = np.einsum("mq,qa->ma", w, nq)
            np.add.at(out, space.offset[el] + component, per_node)
        else:
            per_node = np.einsum("mq,qc->mc", w, pts)
            np.add.at(out, space.offset[el[:, : space.n_corners]] + component, per_node)
        return out

    def periodic_solutions(self, macros, loads=None, axes=None, held=None,
                           stiffness=None, means=()) -> np.ndarray:  # fmt: skip
        """The degrees of freedom (n_dofs x cases) of periodic problems, the fluctuation
        periodic along every axis (or ``axes``), zero on the degrees of freedom ``held`` (a
        mask; by default the translation of the first node) and of zero mean for the
        components ``means`` (:meth:`mean_weights`, by Lagrange multipliers): one
        factorization for every case, ``macros`` (n_dofs x cases) their macroscopic parts
        and ``loads`` (n_dofs x cases) their nodal loads. ``stiffness``: another matrix of
        the same degrees of freedom (a part of the energy)."""
        space = self.space
        d = self.dimension
        axes = tuple(range(d)) if axes is None else tuple(axes)
        macros = np.asarray(macros, dtype=float).reshape(space.n_dofs, -1)
        n = macros.shape[1]
        loads = (
            np.zeros_like(macros)
            if loads is None
            else np.asarray(loads, dtype=float).reshape(space.n_dofs, n)
        )
        k = self.stiffness() if stiffness is None else stiffness
        t, master = self.reduction(axes)
        if held is None:
            held = np.zeros(space.n_dofs, dtype=bool)
            held[space.dofs([0], np.arange(d)).ravel()] = True
        fixed = np.zeros(t.shape[1], dtype=bool)
        fixed[t[np.flatnonzero(held)].indices] = True
        free = np.flatnonzero(~fixed)
        kr = (t.T @ k @ t).tocsr()
        rhs = (t.T @ (loads - k @ macros))[free]
        kff = kr[free][:, free]
        constraints, extra = [], []
        if means:
            rows = np.stack([t.T @ self.mean_weights(c) for c in means])[:, free]
            constraints.append(sp.csr_matrix(rows))
            extra.append(np.zeros((len(means), n)))
        if self.lagrange:
            c = self.constraint()
            corners = space.corners
            rho_master = np.searchsorted(corners, master[corners])
            gg = self.relaxed
            heads = np.unique(rho_master)
            pos = np.searchsorted(heads, rho_master)
            n_rho = len(corners) * gg
            tr = sp.csr_matrix((np.ones(n_rho), (np.arange(n_rho),
                                                 (pos[:, None] * gg + np.arange(gg)).ravel())),
                               shape=(n_rho, len(heads) * gg))  # fmt: skip
            constraints.append((tr.T @ c @ t).tocsr()[:, free])
            extra.append(-(tr.T @ (c @ macros)))
        if constraints:
            cmat = sp.vstack(constraints).tocsr()
            a = sp.bmat([[kff, cmat.T], [cmat, None]], format="csc")
            sol = _checked_solve(a, np.vstack([rhs, *extra]))[: len(free)]
        else:
            sol = _checked_solve(kff.tocsc(), rhs)
        w = np.zeros((t.shape[1], n))
        w[free] = sol.reshape(len(free), n)
        return t @ w + macros

    def assemble_with(self, matrices) -> sp.csr_matrix:
        """The stiffness of other primary matrices of the phases (n_phases x n_primary x
        n_primary, in the order of the phases): a part of the energy."""
        space = self.space
        data = space.new_matrix_data()
        rhs = np.zeros(space.n_dofs)
        n_el = self.mesh.n_elements
        h_all = np.asarray(matrices, dtype=float)
        for first in range(0, n_el, self.space.chunk):
            part = slice(first, min(first + self.space.chunk, n_el))
            b, w = space.operators(part)
            ke = np.einsum("mq,mqai,mab,mqbj->mij", w, b, h_all[self._mat[part]], b, optimize=True)
            space.add(first, ke, np.zeros(ke.shape[:2]), data, rhs)
        return space.matrix(data)

    # -- fields --------------------------------------------------------------------------

    def primary(self, values) -> np.ndarray:
        space = self.space
        dofs = space.element_dofs()
        out = np.empty((self.mesh.n_elements, len(space.points[1]), space.n_primary))
        for first in range(0, self.mesh.n_elements, self.space.chunk):
            part = slice(first, min(first + self.space.chunk, self.mesh.n_elements))
            b, _ = space.operators(part)
            out[part] = np.einsum("mqai,mi->mqa", b, np.asarray(values)[dofs[part]])
        return out

    def measures(self, values) -> np.ndarray:
        return self.theory.measures(self.primary(values), self.dimension)

    def fields_at(self, values, elements, points) -> tuple[np.ndarray, np.ndarray]:
        """The measures and stresses (k, n_measures) at barycentric ``points`` (k x corners)
        of ``elements`` (k indices): the values of the fields of each element at a point of
        it, its nodes included (stress concentrations at a boundary)."""
        elements = np.atleast_1d(np.asarray(elements, dtype=np.int64))
        points = np.atleast_2d(np.asarray(points, dtype=float))
        out_m = np.empty((len(elements), self.theory.n_measures))
        dofs = self.space.element_dofs()
        for k, (e, lam) in enumerate(zip(elements, points, strict=True)):
            b, _ = self.space.operators(np.array([e]), lam[None, :])
            g = np.einsum("ai,i->a", b[0, 0], np.asarray(values)[dofs[e]])
            out_m[k] = self.theory.measures(g, self.dimension)
        out_s = np.einsum("kab,kb->ka", self._d[self._mat[elements]], out_m)
        return out_m, out_s

    def stresses(self, values, eigen=None) -> np.ndarray:
        """The stresses ``D (M - M*)`` at the integration points (m, q, n_measures);
        ``eigen``: the eigen-measures ``M*`` (zero by default)."""
        m = self.measures(values)
        if eigen is not None:
            m = m - np.asarray(eigen, dtype=float)
        return np.einsum("mab,mqb->mqa", self._d[self._mat], m)

    def energy(self, values, eigen=None) -> float:
        """The energy ``½ ∫ (M - M*) · D · (M - M*)`` of degrees of freedom ``values``
        (``eigen``: the eigen-measures ``M*``, zero by default)."""
        m = self.measures(values)
        if eigen is not None:
            m = m - np.asarray(eigen, dtype=float)
        s = np.einsum("mab,mqb->mqa", self._d[self._mat], m)
        return 0.5 * float(np.einsum("mq,mqa,mqa->", self.weights(), m, s))

    def weights(self) -> np.ndarray:
        """The weights of the integration points (m, q)."""
        out = np.empty((self.mesh.n_elements, len(self.space.points[1])))
        for first in range(0, self.mesh.n_elements, self.space.chunk):
            part = slice(first, min(first + self.space.chunk, self.mesh.n_elements))
            out[part] = self.space.shape(part)[3]
        return out

    def size(self, over: str = "box") -> float:
        """The area (volume) of the box, or of the mesh (``over="mesh"``)."""
        if over == "mesh":
            return float(self.weights().sum())
        lengths = np.asarray(self.mesh.upper, dtype=float) - np.asarray(
            self.mesh.lower, dtype=float
        )
        return float(np.prod(lengths[: self.dimension]))

    def average(self, values, over: str = "box", eigen=None) -> dict[str, np.ndarray]:
        """The means of the measures (named after them), of the stresses (named after the
        theory's stresses) and of the energy density ``energy``; with ``eigen``, the
        stresses ``D (M - M*)`` and the energy of ``M - M*``."""
        w = self.weights()
        m = self.measures(values)
        elastic = m if eigen is None else m - np.asarray(eigen, dtype=float)
        s = np.einsum("mab,mqb->mqa", self._d[self._mat], elastic)
        size = self.size(over)
        mm = np.einsum("mq,mqa->a", w, m) / size
        ss = np.einsum("mq,mqa->a", w, s) / size
        out = self.theory.unpack(mm)
        out.update(self.theory.unpack(ss, names=list(self.theory.stresses)))
        out["energy"] = 0.5 * float(np.einsum("mq,mqa,mqa->", w, elastic, s)) / size
        return out


def _checked_solve(a: sp.spmatrix, b: np.ndarray) -> np.ndarray:
    """``a⁻¹ b`` by a sparse LU factorization, refused when the system is singular (the
    residual of the solution not small: a rigid motion left free, or multipliers that
    constrain nothing). The matrix of a formulation without multipliers, symmetric with a
    positive diagonal, is factorized as a positive definite one, several times faster."""
    a, b = a.tocsc(), np.asarray(b, dtype=float)
    largest = float(abs(a).max())

    def residual(x):
        scale = max(float(np.linalg.norm(b)), largest * float(np.linalg.norm(x)), 1e-300)
        return np.linalg.norm(a @ x - b) / scale if np.all(np.isfinite(x)) else np.inf

    if a.diagonal().min() > 0.0 and abs(a - a.T).max() <= 1e-12 * largest:
        with contextlib.suppress(RuntimeError):  # (exactly singular: said below)
            x = spd_lu(a).solve(b)
            if residual(x) <= 1e-12:
                return x
    try:
        x = spla.splu(a).solve(b)
    except RuntimeError as exc:  # exactly singular
        raise RuntimeError("generalized continuum: singular system (a rigid motion or a "
                           "generalized degree of freedom left free)") from exc  # fmt: skip
    if residual(x) > 1e-8:
        raise RuntimeError(
            "generalized continuum: singular system (a rigid motion or a generalized "
            "degree of freedom left free, or redundant multipliers)"
        )
    return x


def _quadratic_values(points: np.ndarray, edges) -> np.ndarray:
    """The values (q, nodes) of the quadratic functions (corners, then the middles of
    ``edges``) at barycentric points (q, corners)."""
    cols = [lam * (2 * lam - 1) for lam in points.T]
    for a, b in edges:
        cols.append(4 * points[:, a] * points[:, b])
    return np.stack(cols, axis=1)


__all__ = ["GeneralizedProblem", "Solution"]
