"""The decomposition of a lattice structure into its cells: each cell a subdomain condensed on
its interface by its Schur complement, the interface problem solved by preconditioned
conjugate gradients (or directly), the Schur complements exact or given by surrogates
(:mod:`morphogen.lattices.reduced`) — the primal, BDD-like method of Cadart et al. (2026)
(Mandel 1993; Gosselet & Rey 2006).

**The cells.** A strut is *inner* to a cell when that cell alone holds it and its middle
lies strictly inside the box of the cell (reference positions); the others (on the faces
of the cells, or shared) are *interface struts*, assembled directly in the interface
problem. A node is on the *interface* when it lies on the box of a cell it belongs to,
belongs to struts of two cells or to an interface strut, or carries a condition; the
others are *interior* to their cell. The inner struts of a cell give its stiffness on its
interface (``b``) and interior (``i``) nodes, condensed as

    S = K_bb - K_bi K_ii⁻¹ K_ib,     g_b = f_b - K_bi K_ii⁻¹ f_i,

and the interface problem ``(Σ_c B_cᵀ S_c B_c + K_Γ) u_B = Σ_c B_cᵀ g_b + f_Γ`` (``B_c``
the assembly of the interface of cell ``c``, ``K_Γ`` the interface struts), whose
prescribed dofs are eliminated, is solved for ``u_B``; the interior nodes then follow,
``u_i = K_ii⁻¹ (f_i - K_ib u_b)``. With exact Schur complements the solution is that of the
whole frame (:mod:`morphogen.lattices.analysis`) to the tolerance of the solver.

**Surrogates.** The interface of a cell holds the nodes of its box, ordered by their
position in it: the cells of the same families have the same interface, so that the
Schur complement of a cubic cell of edge ``a``, Young's modulus ``E`` and radii ``r`` is
``E a D S̃(r / a) D`` with ``D = diag(1, 1, 1, a, a, a)`` on each node, ``S̃`` that of the
unit cell of unit modulus. A surrogate of ``S̃`` (:class:`~morphogen.lattices.reduced.
SchurSurrogate`) stands for the Schur complements of the cells it covers (the same
families, Poisson's ratio, joints and shear; a cubic box; no interior load; radii the
cell's own), the others exact. The joints of a surrogate's cell are those of the cell in a
periodic lattice of its own radii.

**Sensitivities.** Without interior loads, the compliance's derivative with respect to a
parameter ``μ`` of cell ``c`` is ``-u_bᵀ (∂S_c/∂μ) u_b`` (Cadart et al. 2026, eq. 5) plus
the part of the interface struts: :meth:`DecompositionResult.cell_gradient` gives it with
respect to the radii of the families in the cells, exactly for the exact cells.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from morphogen.lattices.analysis import BeamModel, Elements
from morphogen.lattices.conditions import loads_of
from morphogen.lattices.structure import _cell_radii

#: The solvers of the interface problem
SOLVERS = ("cg", "direct")
#: The preconditioners of the conjugate gradients
PRECONDITIONERS = ("jacobi", "none")
#: The tolerance of the positions in a cell, relative to its smallest width
POSITION_TOLERANCE = 1e-7


def _canonical(relative: np.ndarray) -> np.ndarray:
    """The order of points by their relative positions in a cell (rounded, x then y then
    z)."""
    keys = np.round(relative / POSITION_TOLERANCE**0.5).astype(np.int64)
    return np.lexsort(keys.T[::-1]) if len(keys) else np.zeros(0, dtype=np.int64)


@dataclass
class CellBlock:
    """A cell of the decomposition: its ``index``, its inner ``struts``, its ``interface``
    and ``interior`` nodes (global indices, in the canonical order of their positions in
    the cell), the local node pairs of its struts (``local``: interface nodes first), the
    relative positions of its interface nodes in its box (``positions``) and the
    signature of its layout (cells of the same signature are condensed together)."""

    index: int
    struts: np.ndarray
    interface: np.ndarray
    interior: np.ndarray
    local: np.ndarray
    positions: np.ndarray
    signature: tuple


class Decomposition:
    """The decomposition of the frame of a lattice structure into its cells (see the
    module): ``model`` a :class:`~morphogen.lattices.analysis.BeamModel` of a structure,
    ``extra`` nodes forced onto the interface (those of the conditions are)."""

    def __init__(self, model: BeamModel, extra=None):
        s = model.structure
        if s is None:
            raise ValueError("decomposition: the frame of a lattice structure")
        self.model = model
        self.structure = s
        n = model.n_nodes
        lower, upper = s.cell_boxes()
        widths = upper - lower
        tol = POSITION_TOLERANCE * float(widths.min())
        owner = s.owner
        middle = 0.5 * (s.reference[s.struts[:, 0]] + s.reference[s.struts[:, 1]])
        safe = np.maximum(owner, 0)
        inside = np.all((middle > lower[safe] + tol) & (middle < upper[safe] - tol), axis=1)
        self.inner = (owner >= 0) & inside
        self.cell_of = np.where(self.inner, owner, -1)
        # the interface nodes: those of the interface struts, of inner struts of two cells,
        # on the box of their cell, or of the conditions
        interface = np.zeros(n, dtype=bool)
        interface[s.struts[~self.inner].ravel()] = True
        low = np.full(n, np.iinfo(np.int64).max)
        high = np.full(n, -1, dtype=np.int64)
        for end in (0, 1):
            np.minimum.at(low, s.struts[self.inner, end], self.cell_of[self.inner])
            np.maximum.at(high, s.struts[self.inner, end], self.cell_of[self.inner])
        has_cell = high >= 0
        interface |= has_cell & (low != high)
        first = np.where(has_cell, low, 0)
        ref = s.reference
        on_box = np.any(
            (np.abs(ref - lower[first]) <= tol) | (np.abs(ref - upper[first]) <= tol), axis=1
        )
        interface |= has_cell & on_box
        if extra is not None:
            interface[np.asarray(extra, dtype=np.int64)] = True
        used = np.zeros(n, dtype=bool)
        used[s.struts.ravel()] = True
        self.interface = interface & used
        self.interface_nodes = np.flatnonzero(self.interface)
        self.interface_index = np.full(n, -1, dtype=np.int64)
        self.interface_index[self.interface_nodes] = np.arange(len(self.interface_nodes))
        self.interface_struts = np.flatnonzero(~self.inner)
        # the cells
        self.cells: list[CellBlock] = []
        order = np.argsort(self.cell_of, kind="stable")
        counts = np.bincount(self.cell_of[self.inner], minlength=s.n_cells)
        start = np.searchsorted(self.cell_of[order], np.arange(s.n_cells))
        for c in np.flatnonzero(counts):
            struts = order[start[c] : start[c] + counts[c]]
            nodes = np.unique(s.struts[struts])
            b = nodes[self.interface[nodes]]
            i = nodes[~self.interface[nodes]]
            rel_b = (ref[b] - lower[c]) / widths[c]
            rel_i = (ref[i] - lower[c]) / widths[c]
            b = b[_canonical(rel_b)]
            i = i[_canonical(rel_i)]
            local_index = np.full(n, -1, dtype=np.int64)
            local_index[b] = np.arange(len(b))
            local_index[i] = len(b) + np.arange(len(i))
            local = local_index[s.struts[struts]]
            signature = (len(b), len(i), tuple(map(tuple, np.sort(local, axis=1))))
            self.cells.append(
                CellBlock(int(c), struts, b, i, local, (ref[b] - lower[c]) / widths[c], signature)
            )
        self._lower, self._widths = lower, widths

    @property
    def n_interface(self) -> int:
        return len(self.interface_nodes)

    def summary(self) -> dict:
        return {
            "cells": len(self.cells),
            "interface_nodes": int(self.n_interface),
            "interior_nodes": int(sum(len(c.interior) for c in self.cells)),
            "interface_struts": len(self.interface_struts),
            "inner_struts": int(self.inner.sum()),
            "layouts": len({c.signature for c in self.cells}),
        }

    # -- the Schur complements ---------------------------------------------------------------

    def condense(self, elements: Elements, cells=None) -> dict:
        """The exact condensation of ``cells`` (indices into :attr:`cells`; all by default)
        at the struts ``elements``: for each, ``S`` (6b x 6b), ``X = K_ii⁻¹ K_ib`` and
        ``K_ii`` (for the loads and the interior nodes), the cells of the same layout
        condensed together."""
        ke = elements.matrices()
        chosen = range(len(self.cells)) if cells is None else cells
        groups: dict[tuple, list[int]] = {}
        for k in chosen:
            groups.setdefault(self.cells[k].signature, []).append(k)
        out = {}
        for signature, members in groups.items():
            nb, ni = signature[0], signature[1]
            size = 6 * (nb + ni)
            batch = np.zeros((len(members), size, size))
            for row, k in enumerate(members):
                block = self.cells[k]
                dofs = (6 * block.local[:, :, None] + np.arange(6)).reshape(-1, 12)
                rows = np.repeat(dofs, 12, axis=1)
                cols = np.tile(dofs, (1, 12))
                np.add.at(batch[row], (rows.ravel(), cols.ravel()), ke[block.struts].ravel())
            b = 6 * nb
            kbb, kbi = batch[:, :b, :b], batch[:, :b, b:]
            kii = batch[:, b:, b:]
            if ni:
                x = np.linalg.solve(kii, np.transpose(kbi, (0, 2, 1)))
                schur = kbb - kbi @ x
            else:
                x = np.zeros((len(members), 0, b))
                schur = kbb
            schur = 0.5 * (schur + np.transpose(schur, (0, 2, 1)))
            for row, k in enumerate(members):
                out[k] = {"S": schur[row], "X": x[row], "K_ii": kii[row]}
        return out

    def interface_operator(self, schur: dict, elements: Elements) -> sp.csr_matrix:
        """``Σ_c B_cᵀ S_c B_c + K_Γ`` on the dofs of the interface nodes (6 per node)."""
        nb = 6 * self.n_interface
        rows, cols, vals = [], [], []
        for k, block in enumerate(self.cells):
            dofs = (6 * self.interface_index[block.interface][:, None] + np.arange(6)).ravel()
            s_c = schur[k]["S"]
            rows.append(np.repeat(dofs, len(dofs)))
            cols.append(np.tile(dofs, len(dofs)))
            vals.append(s_c.ravel())
        struts = self.interface_struts
        if len(struts):
            ke = np.einsum(
                "mia,mij,mjb->mab", elements.B[struts], elements.K_tip[struts], elements.B[struts]
            )
            nodes = self.interface_index[self.model.struts[struts]]
            dofs = (6 * nodes[:, :, None] + np.arange(6)).reshape(-1, 12)
            rows.append(np.repeat(dofs, 12, axis=1).ravel())
            cols.append(np.tile(dofs, (1, 12)).ravel())
            vals.append(ke.ravel())
        if not rows:
            return sp.csr_matrix((nb, nb))
        return sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nb, nb)
        )

    # -- the solution ------------------------------------------------------------------------

    def solve(
        self,
        conditions,
        *,
        radii=None,
        cell_radii=None,
        surrogate=None,
        solver: str = "cg",
        preconditioner: str = "jacobi",
        tol: float = 1e-10,
        maxiter: int | None = None,
    ) -> DecompositionResult:
        """The static analysis of the structure by its cells (see the module): its
        ``conditions`` (those of :func:`~morphogen.lattices.analysis.analyze`), the
        ``radii`` of its struts or the ``cell_radii`` of its families in its cells (those of
        the structure by default; a surrogate covers a cell at its own radii), a
        ``surrogate`` of the
        Schur complements of the cells it covers (the others exact), the ``solver`` of the
        interface problem (``cg``: conjugate gradients with the ``preconditioner`` of the
        blocks of its nodes, ``jacobi``, or ``none``; ``direct``) and its tolerance on the
        relative residual."""
        if solver not in SOLVERS:
            raise ValueError(f"solver: one of {', '.join(SOLVERS)}")
        if preconditioner not in PRECONDITIONERS:
            raise ValueError(f"preconditioner: one of {', '.join(PRECONDITIONERS)}")
        model = self.model
        s = self.structure
        if radii is not None and cell_radii is not None:
            raise ValueError("decomposition: the radii of the struts or those of the cells")
        if cell_radii is not None:
            own = _cell_radii(cell_radii, s.n_cells, s.n_families)
            radii = s.radii_of(own)
        else:
            own = s.cell_radii
        t0 = time.perf_counter()
        e = model.elements(radii)
        f, values = model.loads(conditions, e.radii)
        held = np.zeros(model.n_dofs, dtype=bool)
        dofs = np.fromiter(values, dtype=np.int64, count=len(values))
        held[dofs] = True
        loaded = (np.abs(f) > 0) | held
        nodes_with = np.flatnonzero(loaded.reshape(-1, 6).any(axis=1))
        if np.any(~self.interface[nodes_with] & ~self._interior_load_allowed(nodes_with, held)):
            raise ValueError("decomposition: a condition holds an interior node")
        model._check_supported(held)
        covered = self._covered(surrogate, e.radii, f, own)
        exact = [k for k in range(len(self.cells)) if k not in covered]
        t1 = time.perf_counter()
        schur = self.condense(e, exact)
        t2 = time.perf_counter()
        if covered:
            schur.update(self._surrogate_schur(surrogate, covered))
        t3 = time.perf_counter()
        op = self.interface_operator(schur, e)
        nb = 6 * self.n_interface
        g = np.zeros(nb)
        gi = (6 * self.interface_nodes[:, None] + np.arange(6)).ravel()
        g += f[gi]
        for k in exact:
            block = self.cells[k]
            if not len(block.interior):
                continue
            fi = f[(6 * block.interior[:, None] + np.arange(6)).ravel()]
            if np.any(fi):
                local = (6 * self.interface_index[block.interface][:, None] + np.arange(6)).ravel()
                g[local] -= schur[k]["X"].T @ fi
        ubar = np.zeros(nb)
        fixed = held[gi]
        ubar[fixed] = [values[int(d)] for d in gi[fixed]]
        free = np.flatnonzero(~fixed)
        rhs = g[free] - op[free] @ ubar
        a = op[free][:, free].tocsr()
        history: list[float] = []
        if solver == "direct":
            x = spla.splu(
                a.tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}
            ).solve(rhs)
            iterations = 0
        else:
            x, iterations, history = _pcg(
                a,
                rhs,
                _block_jacobi(a, gi[free] // 6) if preconditioner == "jacobi" else None,
                tol,
                maxiter or 10 * len(rhs) + 100,
            )
        u_b = ubar.copy()
        u_b[free] = x
        t4 = time.perf_counter()
        u = np.full((model.n_nodes, 6), np.nan)
        u[self.interface_nodes] = u_b.reshape(-1, 6)
        unused = np.ones(model.n_nodes, dtype=bool)
        unused[model.struts.ravel()] = False
        u[unused] = 0.0
        for k in exact:
            block = self.cells[k]
            if not len(block.interior):
                continue
            ub = u[block.interface].ravel()
            fi = f[(6 * block.interior[:, None] + np.arange(6)).ravel()]
            ui = np.linalg.solve(schur[k]["K_ii"], fi) - schur[k]["X"] @ ub
            u[block.interior] = ui.reshape(-1, 6)
        reactions = np.zeros(nb)
        reactions[fixed] = (op @ u_b - g)[fixed]
        t5 = time.perf_counter()
        info = {
            "solver": solver,
            "preconditioner": preconditioner if solver == "cg" else None,
            "iterations": iterations,
            "interface_dofs": len(free),
            "exact_cells": len(exact),
            "surrogate_cells": len(covered),
            "assembly_s": t1 - t0,
            "schur_s": t2 - t1,
            "surrogate_s": t3 - t2,
            "solve_s": t4 - t3,
            "recovery_s": t5 - t4,
        }
        return DecompositionResult(
            self,
            e,
            u,
            f.reshape(-1, 6),
            u_b,
            g,
            reactions,
            fixed,
            schur,
            covered,
            surrogate,
            history,
            info,
            loads_of(conditions),
        )

    def _interior_load_allowed(self, nodes, held) -> np.ndarray:
        """Interior nodes may bear forces (gravity), not prescribed components."""
        return ~held.reshape(-1, 6)[nodes].any(axis=1)

    def _covered(self, surrogate, radii, f, cell_radii) -> dict:
        """The cells a surrogate covers (at their own radii, ``cell_radii``) and their
        parameters ``(relative radii, scale, modulus)``."""
        if surrogate is None:
            return {}
        s, model = self.structure, self.model
        if surrogate.families != tuple(s.families) or not surrogate.compatible(model):
            return {}
        out = {}
        for k, block in enumerate(self.cells):
            c = block.index
            w = self._widths[c]
            if not np.allclose(w, w[0], rtol=1e-9):
                continue
            if not surrogate.matches(block):
                continue
            nodes = np.concatenate([block.interface, block.interior])
            if not np.allclose(s.nodes[nodes], s.reference[nodes], atol=1e-9 * w[0]):
                continue
            if np.any(f.reshape(-1, 6)[block.interior] != 0):
                continue
            struts = block.struts
            if np.any(s.scatter[struts] != 1.0):
                continue
            young = model.young[struts]
            if np.ptp(young) > 0 or np.any(
                np.abs(model.poisson[struts] - surrogate.poisson) > 1e-12
            ):
                continue
            own = cell_radii[c]
            if not np.allclose(radii[struts], own[s.family[struts]], rtol=1e-12):
                continue
            mu = own / w[0]
            if not surrogate.contains(mu):
                continue
            out[k] = (mu, float(w[0]), float(young[0]))
        return out

    def _surrogate_schur(self, surrogate, covered: dict) -> dict:
        keys = list(covered)
        mu = np.array([covered[k][0] for k in keys])
        values = surrogate.evaluate(mu)
        out = {}
        for row, k in enumerate(keys):
            _, a, young = covered[k]
            d = np.tile([1.0, 1.0, 1.0, a, a, a], surrogate.n_interface)
            out[k] = {"S": young * a * values[row] * d[:, None] * d[None, :]}
        return out


def _block_jacobi(matrix: sp.csr_matrix, node_of: np.ndarray):
    """The inverse of the diagonal blocks of the dofs of each node (a sparse matrix)."""
    n = matrix.shape[0]
    order = np.argsort(node_of, kind="stable")
    _, start, counts = np.unique(node_of[order], return_index=True, return_counts=True)
    block = np.empty(n, dtype=np.int64)
    block[order] = np.repeat(np.arange(len(counts)), counts)
    local = np.empty(n, dtype=np.int64)
    local[order] = np.arange(n) - np.repeat(start, counts)
    coo = matrix.tocoo()
    keep = block[coo.row] == block[coo.col]
    r, c, v = coo.row[keep], coo.col[keep], coo.data[keep]
    rows, cols, vals = [], [], []
    for size in np.unique(counts):
        members = np.flatnonzero(counts == size)
        position = np.full(len(counts), -1, dtype=np.int64)
        position[members] = np.arange(len(members))
        chosen = counts[block[r]] == size
        blocks = np.zeros((len(members), size, size))
        np.add.at(
            blocks,
            (position[block[r[chosen]]], local[r[chosen]], local[c[chosen]]),
            v[chosen],
        )
        idx = order[start[members][:, None] + np.arange(size)]
        rows.append(np.repeat(idx, size, axis=1).ravel())
        cols.append(np.tile(idx, (1, size)).ravel())
        vals.append(np.linalg.inv(blocks).ravel())
    inverse = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    )
    return inverse.__matmul__


def _pcg(a, b, precondition, tol: float, maxiter: int):
    """Preconditioned conjugate gradients on ``a x = b`` from zero, to the relative
    residual ``tol``: ``x``, the iterations and the relative residuals."""
    x = np.zeros_like(b)
    norm_b = float(np.linalg.norm(b))
    if norm_b == 0.0:
        return x, 0, [0.0]
    r = b.copy()
    z = precondition(r) if precondition else r.copy()
    p = z.copy()
    rz = float(r @ z)
    history = [1.0]
    for k in range(1, maxiter + 1):
        q = a @ p
        alpha = rz / float(p @ q)
        x += alpha * p
        r -= alpha * q
        res = float(np.linalg.norm(r)) / norm_b
        history.append(res)
        if res <= tol:
            return x, k, history
        z = precondition(r) if precondition else r.copy()
        rz_new = float(r @ z)
        p = z + (rz_new / rz) * p
        rz = rz_new
    raise ValueError(f"cg: no convergence in {maxiter} iterations (residual {history[-1]:.2e})")


@dataclass
class DecompositionResult:
    """The solution of the decomposition: the ``u`` of the nodes (n x 6; NaN on the interior
    nodes of the cells of a surrogate), the applied ``forces``, the interface
    displacements ``u_b``, loads ``g`` and ``reactions`` (6 per interface node, the
    reactions on the prescribed ones), the mask of those, the condensed cells
    (``schur``), those of the surrogate (``covered``), the residuals of the conjugate
    gradients (``history``) and ``info``."""

    decomposition: Decomposition
    elements: Elements
    u: np.ndarray
    forces: np.ndarray
    u_b: np.ndarray
    g: np.ndarray
    reactions: np.ndarray
    fixed: np.ndarray
    schur: dict
    covered: dict
    surrogate: object = None
    history: list = field(default_factory=list)
    info: dict = field(default_factory=dict)
    conditions: list = field(default_factory=list)

    @property
    def compliance(self) -> float:
        """``fᵀu - ūᵀr̄`` (as :attr:`BeamResult.compliance
        <morphogen.lattices.analysis.BeamResult.compliance>`)."""
        u = np.nan_to_num(self.u.ravel())
        work = float(self.forces.ravel() @ u)
        return work - float(self.reactions[self.fixed] @ self.u_b[self.fixed])

    def interface_displacements(self) -> np.ndarray:
        return self.u_b.reshape(-1, 6)

    def cell_gradient(self) -> np.ndarray:
        """The derivative of the compliance with respect to the radius of each family in
        each cell (cells x families): ``-u_bᵀ (∂S/∂r) u_b`` for the cells of the
        surrogate, the struts of the others and the interface struts exactly (through
        their joints too)."""
        d = self.decomposition
        model, s, e = d.model, d.structure, self.elements
        u = np.nan_to_num(self.u)
        tips = model.tip_loads(u.ravel(), e)
        covered_struts = np.zeros(model.n_struts, dtype=bool)
        for k in self.covered:
            covered_struts[d.cells[k].struts] = True
        tips[covered_struts] = 0.0
        per_strut = model.gradient(tips, None, e)
        per_strut += 2.0 * model.weight_gradient(self.conditions, u, e.radii)
        out = (s.radius_weights().T @ per_strut).reshape(s.n_cells, s.n_families)
        if self.covered:
            keys = list(self.covered)
            mu = np.array([self.covered[k][0] for k in keys])
            _, derivative = self.surrogate.evaluate(mu, derivatives=True)
            for row, k in enumerate(keys):
                _, a, young = self.covered[k]
                block = d.cells[k]
                ub = self.u[block.interface].ravel()
                dd = np.tile([1.0, 1.0, 1.0, a, a, a], self.surrogate.n_interface)
                for f in range(s.n_families):
                    ds = young * derivative[row, f] * dd[:, None] * dd[None, :]
                    out[block.index, f] += -float(ub @ ds @ ub)
        return out

    def summary(self) -> dict:
        out = {"compliance": self.compliance}
        out.update(self.decomposition.summary())
        out.update(self.info)
        return out


def decompose(
    structure,
    material=None,
    *,
    units=None,
    shear="cowper",
    joints="penalized",
    rule="angle",
    factor=None,
    fraction=None,
    conditions=None,
) -> Decomposition:
    """The decomposition of a lattice structure into its cells (its frame as
    :func:`~morphogen.lattices.analysis.analyze` makes it), the nodes of ``conditions`` on
    the interface."""
    from morphogen.lattices.joints import END_FRACTION, PENALTY_FACTOR

    model = BeamModel.from_structure(
        structure,
        material,
        units=units,
        shear=shear,
        joints=joints,
        rule=rule,
        factor=PENALTY_FACTOR if factor is None else factor,
        fraction=END_FRACTION if fraction is None else fraction,
    )
    extra = []
    for load in loads_of(conditions):
        if load.where is not None and load.kind in ("fixed", "displacement", "force", "moment"):
            extra.append(load.where.select(structure))
    return Decomposition(model, np.concatenate(extra) if extra else None)
