"""Assemblies of fibres and the quasi-static solution of their equilibrium.

The nodal vectors of all the fibres are numbered one after another: node ``n`` of the
assembly carries ``(r, g1, g2)``, its nine degrees of freedom ``9 n + 3 f + k`` (field
``f``, component ``k``). The unknowns are the displacements ``u = q - q0`` of the free
degrees of freedom: the others are prescribed (:class:`Constraints`: given values, or
affine functions of free ones, ``u_s = T u_m + b``, as the ends of the wires of a
periodic cell that the screw motion of a macroscopic strain relates to the ends of
others). Newton's method solves ``T' (f_int(q) + f_c(q) - f_ext) = 0`` on the free
degrees of freedom (``T`` the map from the free ones to all of them), the tangent ``T' K
T`` by SuperLU, the steps of Newton cut back when the residual grows.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from morphogen.beams.elements import Fibre, fibre_forces
from morphogen.stopping import checkpoint


class Assembly:
    """Fibres numbered one after another: :meth:`dof` gives the degree of freedom of a
    node of a fibre, a field (0 the centre, 1 and 2 the directors) and a component."""

    def __init__(self, fibres: list[Fibre]) -> None:
        self.fibres = list(fibres)
        self.first = np.cumsum([0] + [f.n_nodes for f in self.fibres])
        self.n_nodes = int(self.first[-1])
        self.n_dofs = 9 * self.n_nodes

    def node(self, fibre: int, node: int) -> int:
        n = self.fibres[fibre].n_nodes
        return int(self.first[fibre] + (node % n if node < 0 else node))

    def dof(self, fibre: int, node: int, field_: int, component: int) -> int:
        return 9 * self.node(fibre, node) + 3 * field_ + component

    def initial(self) -> np.ndarray:
        """The initial nodal vectors of all the nodes (n x 3 fields x 3)."""
        return np.concatenate([f.initial() for f in self.fibres])

    def fibre_slice(self, k: int) -> slice:
        return slice(int(self.first[k]), int(self.first[k + 1]))

    def internal(self, q: np.ndarray, tangent: bool = True):
        """The internal energy, forces (n_dofs) and tangent (sparse) of the fibres at the
        nodal vectors ``q`` (nodes x 3 x 3)."""
        energy = 0.0
        forces = np.zeros((self.n_nodes, 3, 3))
        rows, cols, vals = [], [], []
        for k, fibre in enumerate(self.fibres):
            part = q[self.fibre_slice(k)]
            e, f, kt = fibre_forces(fibre, part, tangent)
            energy += e
            forces[self.fibre_slice(k)] += f
            if tangent:
                mats, index = kt
                nodes = self.first[k] + index  # (e, 3)
                d = (9 * nodes[:, :, None] + np.arange(9)[None, None, :]).reshape(len(nodes), 27)
                rows.append(np.repeat(d, 27, axis=1).ravel())
                cols.append(np.tile(d, (1, 27)).ravel())
                vals.append(mats.ravel())
        if not tangent:
            return energy, forces.ravel(), None
        k = sparse.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(self.n_dofs, self.n_dofs),
        )
        return energy, forces.ravel(), k


@dataclass
class Constraints:
    """The prescribed degrees of freedom: ``fixed`` (dof -> displacement) and the affine
    ones, ``slaves`` (dof -> ([master dofs], [coefficients], constant)): ``u_s = Σ c u_m +
    b``. The masters must be free. ``springs`` holds the soft springs that hold the rigid
    modes of a cell: rows ``(dofs, coefficients, stiffness)`` of the energy ``k (c · u)² /
    2``."""

    fixed: dict[int, float] = field(default_factory=dict)
    slaves: dict[int, tuple[list[int], list[float], float]] = field(default_factory=dict)
    springs: list[tuple[list[int], list[float], float]] = field(default_factory=list)
    #: linear conditions ``Σ c u = 0`` on free degrees of freedom, held by Lagrange's
    #: multipliers: rows ``(dofs, coefficients)``
    linear: list[tuple[list[int], list[float]]] = field(default_factory=list)

    def maps(self, n_dofs: int):
        """The map ``T`` from the free degrees of freedom to all of them, the constant part
        ``b`` (``u = T v + b``) and the indices of the free ones."""
        prescribed = set(self.fixed) | set(self.slaves)
        free = np.array([d for d in range(n_dofs) if d not in prescribed], dtype=np.int64)
        position = -np.ones(n_dofs, dtype=np.int64)
        position[free] = np.arange(len(free))
        rows = list(free)
        cols = list(range(len(free)))
        vals = [1.0] * len(free)
        b = np.zeros(n_dofs)
        for d, value in self.fixed.items():
            b[d] = value
        for d, (masters, coefs, const) in self.slaves.items():
            for m, c in zip(masters, coefs, strict=True):
                if position[m] < 0:
                    raise ValueError(f"constraint of dof {d}: its master {m} is not free")
                rows.append(d)
                cols.append(int(position[m]))
                vals.append(float(c))
            b[d] = const
        t = sparse.csr_matrix((vals, (rows, cols)), shape=(n_dofs, len(free)))
        return t, b, free

    def linear_matrix(self, n_dofs: int):
        """The matrix of the linear conditions (rows x all the degrees of freedom)."""
        rows, cols, vals = [], [], []
        for k, (dofs, coefs) in enumerate(self.linear):
            rows += [k] * len(dofs)
            cols += list(dofs)
            vals += [float(c) for c in coefs]
        return sparse.csr_matrix((vals, (rows, cols)), shape=(len(self.linear), n_dofs))

    def spring_terms(self, u: np.ndarray, n_dofs: int):
        """The energy, forces and stiffness of the springs at the displacement ``u``."""
        energy = 0.0
        forces = np.zeros(n_dofs)
        rows, cols, vals = [], [], []
        for dofs, coefs, k in self.springs:
            dofs = np.asarray(dofs)
            c = np.asarray(coefs, dtype=float)
            s = float(c @ u[dofs])
            energy += 0.5 * k * s * s
            forces[dofs] += k * s * c
            rows.append(np.repeat(dofs, len(dofs)))
            cols.append(np.tile(dofs, len(dofs)))
            vals.append(k * np.outer(c, c).ravel())
        if rows:
            mat = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows),
                                     np.concatenate(cols))), shape=(n_dofs, n_dofs))  # fmt: skip
        else:
            mat = sparse.csr_matrix((n_dofs, n_dofs))
        return energy, forces, mat


@dataclass
class Solution:
    """The state of an assembly after a step: the nodal vectors, the displacements, the
    internal forces (the reactions on the prescribed degrees of freedom), the iterations
    of Newton and the norms of the residual."""

    q: np.ndarray
    u: np.ndarray
    forces: np.ndarray
    iterations: int
    residuals: list[float]
    converged: bool


def solve(assembly: Assembly, constraints: Constraints, u0: np.ndarray | None = None,
          external: np.ndarray | None = None, extra=None, tolerance: float = 1e-9,
          max_iterations: int = 40) -> Solution:  # fmt: skip
    """Newton's method on the free degrees of freedom (see the module), with the linear
    conditions of ``constraints`` held by Lagrange's multipliers. ``extra`` adds forces and
    a tangent of the displacement (contact, friction): a callable ``u -> (forces,
    matrix)``. The residual is measured against the internal forces' scale."""
    n = assembly.n_dofs
    q0 = assembly.initial().ravel()
    t, b, free = constraints.maps(n)
    u = np.zeros(n) if u0 is None else np.array(u0, dtype=float)
    v = u[free].copy()
    u = t @ v + b
    fext = np.zeros(n) if external is None else np.asarray(external, dtype=float)
    residuals = []
    cl = constraints.linear_matrix(n) if constraints.linear else None
    cv = (cl @ t).tocsr() if cl is not None else None
    cb = cl @ b if cl is not None else None
    lam = np.zeros(cv.shape[0]) if cv is not None else None

    def evaluate(u, tangent=True):
        _, f, k = assembly.internal((q0 + u).reshape(-1, 3, 3), tangent)
        _, fs, ks = constraints.spring_terms(u, n)
        f = f + fs
        if tangent:
            k = k + ks
        if extra is not None:
            fc, kc = extra(u, tangent)
            f = f + fc
            if tangent and kc is not None:
                k = k + kc
        return f, k

    def residual(v, f, lam):
        r = t.T @ (f - fext)
        if cv is None:
            return r
        return np.concatenate([r + cv.T @ lam, cv @ v + cb])

    f, k = evaluate(u)
    scale = max(float(np.linalg.norm(f)), float(np.linalg.norm(fext)), 1e-30)
    r = residual(v, f, lam)
    norm = float(np.linalg.norm(r))
    residuals.append(norm)
    converged = norm <= tolerance * scale
    it = 0
    nv = len(v)
    while not converged and it < max_iterations:
        checkpoint()
        it += 1
        kr = t.T @ k @ t
        if cv is not None:
            kr = sparse.bmat([[kr, cv.T], [cv, None]])
        d = spsolve(kr.tocsc(), -r, permc_spec="MMD_AT_PLUS_A")
        step = 1.0
        for _ in range(12):
            v_try = v + step * d[:nv]
            lam_try = lam + step * d[nv:] if cv is not None else None
            u_try = t @ v_try + b
            f_try, k_try = evaluate(u_try)
            r_try = residual(v_try, f_try, lam_try)
            norm_try = float(np.linalg.norm(r_try))
            if norm_try < norm or step < 1e-3:
                break
            step *= 0.5
        v, lam, u, f, k, r, norm = v_try, lam_try, u_try, f_try, k_try, r_try, norm_try
        scale = max(scale, float(np.linalg.norm(f)))
        residuals.append(norm)
        converged = norm <= tolerance * scale
    return Solution((q0 + u).reshape(-1, 3, 3), u, f, it, residuals, converged)
