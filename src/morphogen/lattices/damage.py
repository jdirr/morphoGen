"""Strut structures with lost joints or struts: which losses they survive under many load
cases, with exact statics and an exact test of buckling (theory notes §462).

**The frame.** One beam per strut from joint to joint (circular sections, solid or tubes;
Timoshenko's beams with Cowper's coefficient by default), rigid joints, no stiffened ends:
:class:`LoadedFrame` holds a :class:`~morphogen.lattices.buckling.StrutFrame` or a lattice
structure, its supports and its load cases.

**A lost joint** takes its struts with it (:func:`joint_hits`; with a ``radius``, the
joints near it too), **a lost strut** only itself (:func:`strut_hits`). What the loss cuts
off from the supports is lost as well and, if asked, the joints left with fewer than
``least`` struts, until nothing more is. The loads of the lost joints go to the surviving
joints around them, with their resultant force and moment: the force shared equally, the
moment about their centroid ``c`` by ``w x (x_i - c)``, ``w = J⁻¹ M``, ``J = Σ |d|² I - d dᵀ``
(or they vanish with the joint).

**The statics of a damaged frame** follow from the flexibility ``G = K⁻¹`` of the whole one
without a new factorization (Woodbury's identity; Hager 1989): the unknowns are the forces
that hold the lost joints still, ``g``, and those that the lost struts no longer exert on
their surviving ends ``S``, ``h = D u_S`` (``D`` the end blocks of these struts),

    G_RR g + G_RS h = -v_R,    -D G_SR g + (1 - D G_SS) h = D v_S,    u = v + G (g + h),

with ``v`` the motion of the whole frame under the same loads. This is exact; the forces
that are left out of balance are measured (:data:`BALANCE`), and the frame is factorized
anew when they are not negligible.

**Buckling.** Under the loads times a required factor, a damaged frame is stable when none
of its struts exceeds its clamped load and the exact stiffness of its joints has a Cholesky
factorization (:mod:`~morphogen.lattices.stability`). A strut is the stiffer the more it is
pulled, so that one factorization with the lowest axial force of each strut over a group
of load cases clears the whole group; a group that fails is split.
:meth:`LoadedFrame.critical_factor` finds the factor itself by bisection.

**Which cases count.** Stress, displacement and stability all define convex sets of loads,
for every damaged state, so that the load cases inside the convex hull of the others are
left out (:func:`~morphogen.lattices.stability.governing_cases`) without any change of the
result.

**Two counts of the bare graph** go with these: the mechanisms of the pin-jointed truss
with the same bars (Pellegrino & Calladine 1986), for each state from the self-stresses of
the whole truss alone; and the number of routes without a common strut from each joint
to the supports (:func:`support_paths`; Menger's theorem, by maximum flow).

Typical use::

    from morphogen.lattices import lattice_structure, fixed, force
    from morphogen.lattices.damage import Limits, damage_check

    lattice = lattice_structure((8, 2, 2), 10.0, ("cubic", "bcc"), 0.8)
    tip = {"plane": {"x": "max"}}
    report = damage_check(
        lattice,
        fixed({"plane": {"x": "min"}}),
        [[force(tip, [0, 0, -300.0])], [force(tip, [0, 200.0, 0])]],
        {"young": 70e3, "poisson": 0.33},
        limits=Limits(stress=250.0, factor=1.5, displacement=5.0),
    )
    report.summary()      # the share of the joints whose loss it does not survive
    report.critical()     # these joints, the worst first
"""

from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.optimize import brentq
from scipy.sparse.csgraph import connected_components, maximum_flow

from morphogen._utils import check_positive
from morphogen.lattices.buckling import StrutFrame, as_frame, section_stiffness
from morphogen.lattices.conditions import NodeSelection, loads_of
from morphogen.lattices.stability import (
    StrutAssembly,
    clamped_load,
    governing_cases,
    strut_terms,
)
from morphogen.settings import without_blas_threads

#: The degrees of freedom up to which the flexibility of the whole frame is kept as a dense
#: matrix (above, the columns that a state needs are solved for)
DENSE = 6000
#: The forces out of balance, relative to the largest load, above which a damaged frame is
#: factorized anew
BALANCE = 1e-7
#: The pivot of a factorization, relative to the diagonal, and the reciprocal condition of an
#: update, below which the frame is taken as free to move (or checked anew)
LOOSE = 1e-13
#: The relative accuracy of the critical load factors found by bisection
BISECTION = 1e-4
#: The motions turned towards the buckling modes together: more than the modes of nearly the
#: same load that symmetry or repeated cells give
BLOCK = 4
#: What happens to the loads of a lost joint
TRANSFERS = ("neighbours", "lost")
#: The singular values of the truss below this fraction of the largest count as zero
RANK = 1e-9


@dataclass(frozen=True)
class Limits:
    """What a frame must keep under each load case: ``stress``, the largest von Mises
    stress of its struts (axial force, bending and torsion at their ends); ``factor``, the
    least load factor at which it buckles (1.5: it bears 1.5 times each load case without
    buckling); ``displacement``, the largest displacement of the joints ``where`` (a
    :class:`~morphogen.lattices.conditions.NodeSelection` or its mapping; None: all), its
    magnitude or one ``component`` (``x``, ``y`` or ``z``). None: no such limit."""

    stress: float | None = None
    factor: float | None = None
    displacement: float | None = None
    where: object = None
    component: str | None = None

    def __post_init__(self):
        for name in ("stress", "factor", "displacement"):
            if getattr(self, name) is not None:
                check_positive(getattr(self, name), name)
        if self.component is not None and self.component not in ("x", "y", "z"):
            raise ValueError("limits: a component x, y or z (None: the magnitude)")
        if self.where is not None:
            object.__setattr__(self, "where", NodeSelection.from_config(self.where))

    def to_dict(self) -> dict:
        out = {
            k: getattr(self, k)
            for k in ("stress", "factor", "displacement", "component")
            if getattr(self, k) is not None
        }
        if self.where is not None:
            out["where"] = self.where.to_dict()
        return out


@dataclass(frozen=True)
class Hit:
    """A loss: the ``joints`` and the ``struts`` (indices) it takes, and its ``name``."""

    joints: tuple = ()
    struts: tuple = ()
    name: str = ""

    def __post_init__(self):
        object.__setattr__(self, "joints", tuple(int(j) for j in np.ravel(self.joints)))
        object.__setattr__(self, "struts", tuple(int(s) for s in np.ravel(self.struts)))
        if not self.joints and not self.struts:
            raise ValueError("a hit loses at least one joint or strut")
        if not self.name:
            parts = [f"joint {self.joints[0]}"] if self.joints else [f"strut {self.struts[0]}"]
            object.__setattr__(self, "name", parts[0])


@dataclass(frozen=True)
class DamagedState:
    """What a :class:`Hit` leaves of a frame: the joints ``lost`` and the struts ``kept``
    (masks), and the ``loads`` (cases x n x 6) on what is left."""

    hit: Hit
    lost: np.ndarray
    kept: np.ndarray
    loads: np.ndarray


def _supports(frame: StrutFrame, supports) -> np.ndarray:
    """The held degrees of freedom (n x 6) of conditions ``fixed`` or of a mask."""
    n = frame.n_nodes
    if isinstance(supports, np.ndarray) and supports.dtype == bool:
        if supports.shape == (n,):
            return np.repeat(supports[:, None], 6, axis=1)
        if supports.shape == (n, 6):
            return supports.copy()
        raise ValueError(f"supports: a mask of the joints ({n}) or of their dofs ({n} x 6)")
    held = np.zeros((n, 6), dtype=bool)
    where = frame.base if frame.base is not None else frame
    for load in loads_of(supports):
        if load.kind != "fixed":
            raise ValueError(f"supports: conditions fixed or pinned, not {load.kind}")
        nodes = load.where.select(where)
        if not len(nodes):
            raise ValueError(f"supports: {load.where.describe()} selects no joint")
        held[np.ix_(nodes, load.components)] = True
    if not held[:, :3].any():
        raise ValueError("supports: nothing holds the frame")
    return held


def _case(frame: StrutFrame, specs) -> np.ndarray:
    """The forces and moments (n x 6) of the conditions of one load case."""
    out = np.zeros((frame.n_nodes, 6))
    where = frame.base if frame.base is not None else frame
    for load in loads_of(specs):
        if load.kind not in ("force", "moment"):
            raise ValueError(f"cases: conditions force or moment, not {load.kind}")
        nodes = load.where.select(where)
        if not len(nodes):
            raise ValueError(f"cases: {load.where.describe()} selects no joint")
        share = np.asarray(load.value, dtype=float)
        share = share if load.per_node else share / len(nodes)
        start = 0 if load.kind == "force" else 3
        out[nodes, start : start + 3] += share
    return out


def _cases(frame: StrutFrame, cases) -> np.ndarray:
    """The forces and moments of the load cases (cases x n x 6): an array (n x 3, n x 6, or
    these for each case), the conditions of one case, or a list of those of each."""
    n = frame.n_nodes
    if isinstance(cases, np.ndarray) and cases.dtype.kind in "fi":
        f = np.asarray(cases, dtype=float)
        f = f[None] if f.ndim == 2 else f
        if f.ndim != 3 or f.shape[1] != n or f.shape[2] not in (3, 6):
            raise ValueError(f"cases: nodal forces of cases x {n} x 3, or x 6 with moments")
        out = np.zeros((len(f), n, 6))
        out[:, :, : f.shape[2]] = f
    else:
        items = list(cases) if isinstance(cases, (list, tuple)) else [cases]
        several = bool(items) and all(isinstance(x, (list, tuple)) for x in items)
        out = np.array([_case(frame, c) for c in (items if several else [items])])
    if not len(out) or not np.all(np.isfinite(out)):
        raise ValueError("cases: finite loads of at least one load case")
    if not np.any(out):
        raise ValueError("cases: at least one load")
    used = np.zeros(n, dtype=bool)
    used[frame.struts.ravel()] = True
    if np.any(out[:, ~used]):
        raise ValueError("cases: a load at a joint without struts")
    return out


@dataclass
class Response:
    """The response of a frame, whole or damaged, to its load cases: the ``motion`` of its
    joints (cases x n x 6, zero at the lost ones), the axial ``force`` of its struts
    (positive in tension), their ``torque``, the larger bending ``moment`` of their two ends
    and their von Mises ``stress`` (cases x m, zero for the lost ones); ``rebuilt``, whether
    the frame was factorized anew."""

    motion: np.ndarray
    force: np.ndarray
    torque: np.ndarray
    moment: np.ndarray
    stress: np.ndarray
    rebuilt: bool = False


class StateSolver:
    """The statics of a :class:`LoadedFrame` in a damaged state (None: whole) under any loads:
    from the flexibility of the whole frame by Woodbury's identity (see the module), or from
    the factors of the damaged one (``rebuilt``) where the update is ill-conditioned or
    leaves forces out of balance. A ``ValueError`` when what is left is free to move."""

    def __init__(self, frame: LoadedFrame, state: DamagedState | None):
        self.frame, self.state = frame, state
        self._factors = None
        self.rebuilt = False
        self._rows = np.zeros(0, dtype=np.int64)
        if state is None:
            self._factors = frame.factors
        elif not self._prepare():
            self._rebuild()

    def _prepare(self) -> bool:
        """The system of the unknown forces, False when it is ill-conditioned."""
        frame, state = self.frame, self.state
        a, struts = frame.assembly, frame.frame.struts
        gone = np.flatnonzero(~state.kept)
        ends = np.unique(struts[gone])
        ends = ends[~state.lost[ends]]
        held, free = a.place[state.lost].ravel(), a.place[ends].ravel()
        self._held, self._free = held[held >= 0], free[free >= 0]
        r, k = len(self._held), len(self._free)
        self._rows = np.concatenate([self._held, self._free])
        if r + k == 0:
            return True
        place = np.full(a.size + 1, -1, dtype=np.int64)
        place[self._free] = np.arange(k)
        where = place[a.place[struts[gone]].reshape(-1, 12)]
        d = np.zeros((k + 1, k + 1))  # (the last row and column: what is held)
        np.add.at(d, (where[:, :, None], where[:, None, :]), a.blocks(frame.terms, gone))
        self._ends = d[:-1, :-1]
        self._g = frame.flexibility(self._rows)
        gxx = self._g[:, self._rows]
        m = np.empty_like(gxx)
        m[:r] = gxx[:r]
        m[r:] = -self._ends @ gxx[r:]
        m[r:, r:] += np.eye(k)
        # the two sets of unknowns, forces and motions, brought to one scale
        self._scale = np.sqrt(np.abs(np.diag(gxx)))
        m[:r] /= self._scale[:r, None]
        m[r:] *= self._scale[r:, None]
        m = m / self._scale[None]
        norm = float(np.abs(m).sum(axis=0).max())
        self._lu, self._pivots, _ = sla.lapack.dgetrf(m)
        return bool(sla.lapack.dgecon(self._lu, norm)[0] > LOOSE)

    def _rebuild(self) -> None:
        frame, state = self.frame, self.state
        self.rebuilt = True
        factors = frame.assembly.factorize(frame.terms, state.kept, state.lost)
        if factors is None or getattr(factors, "pivot", 1.0) < LOOSE:
            raise ValueError("what is left of the frame is free to move")
        self._factors = factors

    def _correct(self, v) -> np.ndarray:
        """The motion of the damaged frame from that, ``v``, of the whole one under the same
        loads."""
        if not len(self._rows):
            return v
        r = len(self._held)
        rhs = np.vstack([-v[:, self._held].T, self._ends @ v[:, self._free].T])
        rhs[:r] /= self._scale[:r, None]
        rhs[r:] *= self._scale[r:, None]
        q = sla.lapack.dgetrs(self._lu, self._pivots, rhs)[0] / self._scale[:, None]
        out = v + q.T @ self._g
        out[:, self._held] = 0.0
        return out

    def solve(self, loads) -> np.ndarray:
        """The motions (k x size) under ``loads`` on the rows of the assembly (k x size; those
        on the lost joints do nothing)."""
        b = np.array(loads, dtype=float)
        if self.state is not None:
            rows = self.frame.assembly.place[self.state.lost].ravel()
            b[:, rows[rows >= 0]] = 0.0
        if self._factors is not None:
            return self._factors.solve(b.T).T
        whole = self.frame._flexible
        return self._correct(self.frame.factors.solve(b.T).T if whole is None else b @ whole)

    def statics(self) -> np.ndarray | None:
        """The motions (cases x size) under the governing cases of the state; None when what is
        left is free to move."""
        frame, state = self.frame, self.state
        if state is None:
            return frame._whole_rows
        a = frame.assembly
        loads = a.loads(state.loads)
        if self._factors is None:
            change = loads - a.loads(frame.loads[frame.governing])
            change[:, self._held] = 0.0  # the lost joints are held: their loads do no more
            moved = np.flatnonzero(change.any(axis=0))
            v = frame._whole_rows
            if len(moved):
                v = v + change[:, moved] @ frame.flexibility(moved)
            rows = self._correct(v)
            if frame._balanced(rows, state):
                return rows
            try:
                self._rebuild()
            except ValueError:
                return None
        return self._factors.solve(loads.T).T


class LoadedFrame:
    """A frame of struts with its supports and its load cases (see the module):
    ``structure`` a :class:`~morphogen.lattices.buckling.StrutFrame` or a lattice structure
    (its ``material`` as in :func:`~morphogen.lattices.analysis.analyze`), ``supports`` the
    conditions ``fixed`` or ``pinned`` (or a mask of the joints, or of their six degrees of
    freedom), ``cases`` the conditions ``force`` and ``moment`` of one load case or a list
    of those of each (or nodal forces: cases x n x 3, or x 6 with the moments), ``shear``
    Cowper's coefficient, a number, or None (Euler and Bernoulli's beams)."""

    #: What is computed once from the sections of the struts
    _OF_SECTIONS = ("terms", "factors", "_flexible", "_whole_rows", "whole", "_tree")

    def __init__(self, structure, supports, cases, material=None, *, units=None, shear="cowper"):
        self.frame = as_frame(structure, material, units=units)
        if self.frame.links:
            raise ValueError("damage: a frame without rigid nodes (links)")
        self.shear = shear
        self.held = _supports(self.frame, supports)
        #: The forces and moments of the load cases (cases x n x 6)
        self.loads = _cases(self.frame, cases)
        self._set_sections()
        self.assembly = StrutAssembly(self.frame.nodes, self.frame.struts, ~self.held)
        #: The load cases that can govern (indices)
        self.governing = governing_cases(self.loads)

    def _set_sections(self) -> None:
        f = self.frame
        bore = np.zeros(f.n_struts) if f.bores is None else f.bores
        ea, ei, gj, ga, polar = section_stiffness(f.radii, bore, f.young, f.poisson, self.shear)
        self.axial, self.bending, self.torsion, self.transverse, self.polar = ea, ei, gj, ga, polar
        #: The sections of the struts
        self.areas = ea / f.young

    def resized(self, radii) -> LoadedFrame:
        """The same frame with other outer ``radii`` (the bores in proportion)."""
        old = self.frame
        radii = np.broadcast_to(np.asarray(radii, dtype=float), (old.n_struts,)).copy()
        out = object.__new__(LoadedFrame)
        out.__dict__.update({k: v for k, v in self.__dict__.items() if k not in self._OF_SECTIONS})
        bores = None if old.bores is None else old.bores * radii / old.radii
        out.frame = replace(old, radii=radii, bores=bores)
        out._set_sections()
        return out

    # -- the whole frame ------------------------------------------------------------------

    @property
    def n_cases(self) -> int:
        return len(self.loads)

    @property
    def n_joints(self) -> int:
        return self.frame.n_nodes

    @property
    def lengths(self) -> np.ndarray:
        return self.assembly.lengths

    @property
    def supported(self) -> np.ndarray:
        """The joints held in some direction (a mask)."""
        return self.held[:, :3].any(axis=1)

    @property
    def used(self) -> np.ndarray:
        """The joints with struts (a mask)."""
        out = np.zeros(self.n_joints, dtype=bool)
        out[self.frame.struts.ravel()] = True
        return out

    def mass(self) -> float:
        """The mass of the struts, ``Σ ρ A L`` from joint to joint."""
        return float(np.sum(self.frame.density * self.areas * self.lengths))

    def volume(self) -> float:
        """The volume of the struts, ``Σ A L`` from joint to joint."""
        return float(np.sum(self.areas * self.lengths))

    def strut_terms(self, force=None) -> np.ndarray:
        """The stiffness numbers of the struts (:func:`.stability.strut_terms`) under the
        axial forces ``force``."""
        return strut_terms(
            self.lengths, self.axial, self.bending, self.torsion, self.transverse, force, self.polar
        )

    @cached_property
    def terms(self) -> np.ndarray:
        """The stiffness numbers of the struts without axial force."""
        return self.strut_terms()

    @cached_property
    def factors(self):
        """The factors of the stiffness of the whole frame."""
        out = self.assembly.factorize(self.terms)
        if out is None or getattr(out, "pivot", 1.0) < LOOSE:
            raise ValueError("the supports leave the frame, or a part of it, free to move")
        return out

    @cached_property
    def _flexible(self) -> np.ndarray | None:
        """The flexibility of the whole frame, None above :data:`DENSE`."""
        n = self.assembly.size
        return None if n > DENSE else self.factors.solve(np.eye(n))

    def flexibility(self, rows) -> np.ndarray:
        """The motions (k x size) of unit loads on ``rows``."""
        if self._flexible is not None:
            return self._flexible[rows]
        rhs = np.zeros((self.assembly.size, len(rows)))
        rhs[rows, np.arange(len(rows))] = 1.0
        return self.factors.solve(rhs).T

    @cached_property
    def whole(self) -> Response:
        """The response of the whole frame to its governing cases."""
        return self._response(self._whole_rows)

    @cached_property
    def _whole_rows(self) -> np.ndarray:
        """Its motion on the rows (cases x size)."""
        rhs = self.assembly.loads(self.loads[self.governing])
        return self.factors.solve(rhs.T).T

    # -- the damaged states -----------------------------------------------------------------

    def damaged(self, hit: Hit, *, least: int = 1, transfer: str = "neighbours") -> DamagedState:
        """What ``hit`` leaves of the frame (see the module): the joints left with fewer
        than ``least`` struts are lost too (a support only once none is left there), and what
        is no longer tied to a support; the loads of the lost joints ``transfer`` to the
        ``neighbours``, or are ``lost`` with them. ``loads`` of the state: those of the
        governing cases."""
        if transfer not in TRANSFERS:
            raise ValueError(f"transfer: one of {', '.join(TRANSFERS)}")
        n, struts = self.n_joints, self.frame.struts
        if any(not 0 <= j < n for j in hit.joints) or any(
            not 0 <= s < len(struts) for s in hit.struts
        ):
            raise ValueError("hit: indices of the joints and of the struts of the frame")
        lost = np.zeros(n, dtype=bool)
        lost[list(hit.joints)] = True
        cut = np.zeros(len(struts), dtype=bool)
        cut[list(hit.struts)] = True
        used, root = self.used, self.supported
        while True:
            kept = ~cut & ~lost[struts].any(axis=1)
            degree = np.bincount(struts[kept].ravel(), minlength=n)
            graph = sp.coo_matrix((np.ones(int(kept.sum())), struts[kept].T), shape=(n, n))
            piece = connected_components(graph, directed=False)[1]
            tied = np.isin(piece, piece[root & ~lost])
            few = np.where(root, degree == 0, (degree < int(least)) | ~tied)
            more = used & ~lost & few
            if not more.any():
                break
            lost |= more
        loads = self.loads[self.governing].copy()
        empty = lost & root & ~np.isin(np.arange(n), hit.joints)  # (supports without struts)
        if transfer == "neighbours":
            self._move_loads(loads, lost, empty)
        loads[:, lost & ~empty] = 0.0
        return DamagedState(hit, lost, kept, loads)

    def _move_loads(self, loads, lost, empty) -> None:
        """The loads of the ``lost`` joints moved to the surviving ones around them (in
        place; to the supports that are ``empty`` of struts too): their neighbours through the
        struts of the whole frame, then the neighbours of these, until three that are not
        aligned survive."""
        nodes, neighbours = self.frame.nodes, self._neighbours
        borne = self.held[:, :3].all(axis=1)  # (by the support itself)
        for r in np.flatnonzero(lost & ~borne & loads.any(axis=(0, 2))):
            ring = np.zeros(self.n_joints, dtype=bool)
            ring[r] = True
            while True:
                wider = ring | (neighbours @ ring)
                s = np.flatnonzero(wider & (~lost | empty))
                if len(s) >= 3:
                    d = nodes[s] - nodes[s].mean(axis=0)
                    j = np.sum(d**2) * np.eye(3) - d.T @ d
                    if np.linalg.cond(j) < 1e6:
                        break
                if np.array_equal(wider, ring):
                    raise ValueError("no three joints, not aligned, are left to bear the loads")
                ring = wider
            force, couple = loads[:, r, :3], loads[:, r, 3:]
            couple = couple + np.cross(nodes[r] - nodes[s].mean(axis=0), force)
            w = np.linalg.solve(j, couple.T).T
            loads[:, s, :3] += force[:, None] / len(s) + np.cross(w[:, None], d[None])

    @cached_property
    def _neighbours(self) -> sp.csr_matrix:
        i, j = self.frame.struts.T
        n = self.n_joints
        g = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
        return ((g + g.T) > 0).tocsr()

    def solver(self, state: DamagedState | None = None) -> StateSolver | None:
        """The statics of a damaged ``state`` (None: of the whole frame) under any loads, a
        :class:`StateSolver`; None when what is left is free to move (a piece that hangs
        from one pinned support, say)."""
        try:
            return StateSolver(self, state)
        except ValueError:
            if state is None:
                raise
            return None

    def respond(self, state: DamagedState | None = None, solver=None) -> Response | None:
        """The response to the governing cases of a damaged ``state`` (None: of the whole
        frame), exact, with its ``solver`` if it is at hand; None when what is left is free
        to move."""
        if state is None:
            return self.whole
        solver = self.solver(state) if solver is None else solver
        if solver is None:
            return None
        rows = solver.statics()
        if rows is None:
            return None
        out = self._response(rows, state.kept)
        out.rebuilt = solver.rebuilt
        return out

    def _balanced(self, rows, state: DamagedState) -> bool:
        """Whether the forces of the struts balance the loads of one combination of the
        cases within :data:`BALANCE`."""
        a = self.assembly
        weights = np.cos(np.arange(len(rows)) * 2.399963)  # (no case cancels another)
        motion = a.motion(weights @ rows)
        load = np.einsum("c,cnk->nk", weights, state.loads)
        left = a.resisting(self.terms, motion, state.kept) - load
        left[state.lost] = 0.0
        left[~a.free] = 0.0
        size = np.abs(load[:, :3]).max()
        span = float(self.lengths.max())
        out = max(np.abs(left[:, :3]).max(), np.abs(left[:, 3:]).max() / span)
        return bool(out <= BALANCE * max(size, 1e-300))

    def _response(self, rows, kept=None) -> Response:
        motion = self.assembly.motion(rows)
        n, t, m1, m2 = self.assembly.end_forces(self.terms, motion)
        m = np.maximum(m1, m2)
        if kept is not None:
            n, t, m = (np.where(kept, x, 0.0) for x in (n, t, m))
        return Response(motion, n, t, m, self.stress(n, t, m))

    def stress(self, force, torque, moment) -> np.ndarray:
        """The von Mises stress at the surface of struts, ``√((|N|/A + M r/I)² + 3 (T
        r/J)²)``."""
        r = self.frame.radii
        inertia = self.bending / self.frame.young
        normal = np.abs(force) / self.areas + moment * r / inertia
        return np.sqrt(normal**2 + 3.0 * (torque * r / (2.0 * inertia)) ** 2)

    # -- stability ---------------------------------------------------------------------------

    @cached_property
    def _tree(self) -> tuple:
        """The governing cases as a binary tree of groups with alike axial forces (nested
        pairs of tuples of positions)."""
        from scipy.cluster.hierarchy import linkage, to_tree

        n = self.whole.force / clamped_load(self.lengths, self.bending, self.transverse)
        if len(n) == 1:
            return ((0,), None, None)

        def build(node):
            if node.is_leaf():
                return ((node.id,), None, None)
            return (tuple(node.pre_order()), build(node.left), build(node.right))

        return build(to_tree(linkage(n, "average")))

    def unstable_cases(
        self, force, factor: float, state: DamagedState | None = None, *, among=None,
        first: bool = False,
    ) -> np.ndarray:  # fmt: skip
        """The governing cases (positions, among ``among``) under which the frame, whole or
        in a damaged ``state``, buckles below ``factor`` times the loads; ``force`` the axial
        forces of the struts (cases x m). ``first``: the first one found only."""
        kept = None if state is None else state.kept
        lost = None if state is None else state.lost
        limit = clamped_load(self.lengths, self.bending, self.transverse)
        over = (-factor * force > limit).any(axis=1)
        chosen = np.ones(len(force), dtype=bool)
        if among is not None:
            chosen[:] = False
            chosen[np.asarray(among, dtype=np.int64)] = True
        out = list(np.flatnonzero(over & chosen))
        if first and out:
            return np.array(out[:1])
        todo = [self._tree]
        while todo:
            group, left, right = todo.pop()
            cases = [c for c in group if chosen[c] and not over[c]]
            if not cases:
                continue
            lowest = factor * force[cases].min(axis=0)
            if not (lowest < 0).any():
                continue  # no strut in compression
            if np.all(-lowest <= limit) and (
                self.assembly.factorize(self.strut_terms(lowest), kept, lost) is not None
            ):
                continue
            if len(cases) == 1:
                out.append(cases[0])
                if first:
                    break
            else:
                todo += [right, left]
        return np.sort(np.array(out, dtype=np.int64))

    def critical_factor(
        self, response: Response | None = None, state: DamagedState | None = None, *,
        ceiling: float = math.inf, tolerance: float = BISECTION,
    ) -> tuple[float, int]:  # fmt: skip
        """The least factor on the loads at which the frame (whole, or in a damaged
        ``state`` with its ``response``) buckles under a governing case, and this case (its
        position): a factor at which every case is stable, within ``tolerance`` of the
        critical one; ``inf`` and -1 when no case buckles it below ``ceiling``."""
        response = self.whole if response is None else response
        force = response.force
        limit = clamped_load(self.lengths, self.bending, self.transverse)
        ratio = (-force / limit).max(axis=1)
        if not (ratio > 0).any():
            return math.inf, -1
        high = min(float(ceiling), (1.0 + 1e-9) / float(ratio.max()))
        cases = self.unstable_cases(force, high, state)
        if not len(cases):
            return math.inf, -1
        low = 0.5 * high
        while True:
            below = self.unstable_cases(force, low, state, among=cases)
            if not len(below):
                break
            high, low, cases = low, 0.5 * low, below
            if high < 1e-12 * ceiling and high < 1e-12:
                return 0.0, int(cases[0])
        while high - low > tolerance * high:
            middle = 0.5 * (low + high)
            below = self.unstable_cases(force, middle, state, among=cases)
            if len(below):
                high, cases = middle, below
            else:
                low = middle
        return low, int(cases[0])

    def buckling_mode(self, force, factor: float, state: DamagedState | None = None) -> np.ndarray:
        """The motion of the joints (n x 6, of largest displacement 1) that the frame resists
        the least under ``factor`` times the axial forces ``force`` (m) of one case: its
        buckling mode at the critical factor. By inverse iteration."""
        kept = None if state is None else state.kept
        lost = None if state is None else state.lost
        a = self.assembly
        factors = a.factorize(self.strut_terms(factor * force), kept, lost)
        if factors is None:
            raise ValueError("buckling_mode: a factor at which the frame is stable")
        x = np.random.default_rng(0).standard_normal(a.size)
        if lost is not None:
            rows = a.place[lost].ravel()
            x[rows[rows >= 0]] = 0.0
        for _ in range(60):
            y = factors.solve(x)
            y /= np.linalg.norm(y)
            done = np.linalg.norm(y - np.sign(y @ x) * x) < 1e-9
            x = y
            if done:
                break
        motion = a.motion(x)
        top = np.abs(motion[:, :3]).max()
        return motion / (top if top > 1e-9 * np.abs(motion).max() else np.abs(motion).max())

    def _energy_bound(self, force, motions, kept, low, high, tolerance):
        """The least factor on the axial forces ``force`` (m) between ``low`` and ``high`` at
        which a combination of the ``motions`` (k x n x 6) has no energy any more (or
        ``high``), and this combination (k)."""
        k = len(motions)
        pairs = self.assembly.energy_forms(motions)
        if kept is not None:
            pairs = pairs * kept[:, None]
        pairs = pairs.reshape(k * k, -1)

        def form(factor):
            return (pairs @ self.strut_terms(factor * force).ravel()).reshape(k, k)

        def least(factor):
            return np.linalg.eigvalsh(form(factor))[0]

        if least(high) < 0 < least(low):
            high = float(brentq(least, low, high, xtol=tolerance * high))
        return high, np.linalg.eigh(form(high))[1][:, 0]

    def mode_factor(self, force, motion, state: DamagedState | None = None) -> float:
        """The factor on the axial forces ``force`` (m) of a case at which the frame resists a
        ``motion`` (n x 6) no longer, above the critical factor of the case, or equal to it
        when the motion is its buckling mode."""
        limit = clamped_load(self.lengths, self.bending, self.transverse)
        ratio = float((-force / limit).max())
        if not ratio > 0:
            return math.inf
        kept = None if state is None else state.kept
        motions = np.asarray(motion, dtype=float)[None]
        return self._energy_bound(force, motions, kept, 0.0, (1.0 - 1e-9) / ratio, 1e-6)[0]

    def buckling_pair(
        self, force, guess: float, state: DamagedState | None = None, *, tolerance: float = 1e-6,
        start=None,
    ) -> tuple[float, np.ndarray]:  # fmt: skip
        """The critical factor on the axial forces ``force`` (m) of one case and its mode (n x
        6), from a ``guess`` of the factor or the mode of a like case (``start``). Inverse
        iterations at a factor where the frame is stable turn a block of motions towards the
        modes; the least factor at which the energy ``φᵀ K(λ N) φ`` of one of their
        combinations vanishes is above the critical one, and the factorizations give one
        below; once the first settles, a factorization just under it shows that no lower mode
        was missed."""
        kept = None if state is None else state.kept
        lost = None if state is None else state.lost
        limit = clamped_load(self.lengths, self.bending, self.transverse)
        ratio = float((-force / limit).max())
        if not ratio > 0:
            raise ValueError("buckling_pair: a case with struts in compression")
        cap = (1.0 - 1e-9) / ratio
        a = self.assembly

        def stable(factor):
            return a.factorize(self.strut_terms(factor * force), kept, lost)

        def bound(motions, low, high):
            return self._energy_bound(force, motions, kept, low, high, 0.01 * tolerance)

        x = np.random.default_rng(0).standard_normal((a.size, BLOCK))
        high, low, back = cap, min(float(guess), cap), 0.15
        if start is not None:
            x[:, 0] = a.loads(start)
            high, _ = bound(a.motion(x[:, :1].T), 0.0, cap)
            low, back = (1.0 - 1e-3) * high, 1e-2
        if lost is not None:
            rows = a.place[lost].ravel()
            x[rows[rows >= 0]] = 0.0
        while (factors := stable(low)) is None:
            high, low, back = low, (1.0 - back) * low, 0.15
            if low < 1e-12 * cap:
                raise ValueError("buckling_pair: the frame is not stable without load")
        before = math.inf
        for _ in range(60):
            for _ in range(2):
                x = np.linalg.qr(factors.solve(x))[0]
            motions = a.motion(x.T)
            high, weights = bound(motions, low, high)
            motion = np.tensordot(weights, motions, axes=1)
            if high - low <= tolerance * high:
                break
            settled = before - high < tolerance * high
            before = high
            middle = high - (tolerance * high if settled else 0.1 * (high - low))
            new = stable(middle)
            if new is None:
                high, before = middle, math.inf
                middle = 0.5 * (low + high)
                new = stable(middle)
                if new is None:
                    high = middle
                    continue
            low, factors = middle, new
        return high, motion

    # -- the graph ------------------------------------------------------------------------------

    def _equilibrium(self) -> np.ndarray:
        """The equilibrium matrix of the pin-jointed truss (free translations x struts)."""
        m, n = self.frame.n_struts, self.n_joints
        out = np.zeros((3 * n, m))
        first, second = self.frame.struts.T
        for k in range(3):
            out[3 * first + k, np.arange(m)] = -self.assembly.axes[:, k]
            out[3 * second + k, np.arange(m)] = self.assembly.axes[:, k]
        free = (~self.held[:, :3] & self.used[:, None]).ravel()
        return out[free]

    @cached_property
    def _self_stresses(self) -> np.ndarray:
        """An orthonormal basis (m x s) of the self-stresses of the pin-jointed truss."""
        _, s, vt = sla.svd(self._equilibrium(), full_matrices=True, lapack_driver="gesdd")
        rank = int(np.count_nonzero(s > RANK * s[0]))
        return vt[rank:].T

    def mechanisms(self, state: DamagedState | None = None) -> int:
        """The mechanisms of the pin-jointed truss with the struts left: its free
        displacements less the rank of its equilibrium matrix, ``3 j - b + s`` (Calladine),
        its self-stresses ``s`` those of the whole truss that leave the lost struts
        unloaded."""
        free = ~self.held[:, :3] & self.used[:, None]
        basis = self._self_stresses
        s = basis.shape[1]
        if state is None:
            return int(free.sum()) - self.frame.n_struts + s
        gone = basis[~state.kept]
        if gone.size:
            values = np.linalg.svd(gone, compute_uv=False)
            s -= int(np.count_nonzero(values > 1e-7))
        return int(free[~state.lost].sum()) - int(state.kept.sum()) + s


def joint_hits(frame, *, radius: float = 0.0, joints=None) -> list[Hit]:
    """The loss of each joint of a :class:`LoadedFrame` (of ``joints``; by default all but
    its supports), with those within ``radius`` of it (a support excepted)."""
    nodes, root = frame.frame.nodes, frame.supported
    chosen = np.flatnonzero(frame.used & ~root) if joints is None else np.ravel(joints)
    out = []
    for j in chosen:
        near = np.linalg.norm(nodes - nodes[j], axis=1) <= radius if radius > 0 else []
        others = [k for k in np.flatnonzero(near) if k != j and not root[k] and frame.used[k]]
        out.append(Hit((j, *others), (), f"joint {int(j)}"))
    return out


def strut_hits(frame, *, struts=None) -> list[Hit]:
    """The loss of each strut of a :class:`LoadedFrame` (of ``struts``)."""
    chosen = range(frame.frame.n_struts) if struts is None else np.ravel(struts)
    return [Hit((), (s,), f"strut {int(s)}") for s in chosen]


def zone_hits(nodes, struts, centers, radius: float) -> list[Hit]:
    """The loss of everything within ``radius`` of each of the points ``centers`` (k x 3, or
    x 2 in the plane): the joints there and the struts that pass there, between their joints
    too. For a frame (``frame.nodes, frame.struts``) or a ground structure (``ground.nodes,
    ground.bars``); the points that nothing is near to give no hit."""
    p = np.asarray(nodes, dtype=float)
    c = np.atleast_2d(np.asarray(centers, dtype=float))
    if c.shape[1] != p.shape[1]:
        raise ValueError(f"zone_hits: points of {p.shape[1]} coordinates")
    check_positive(radius, "radius")
    s = np.asarray(struts, dtype=np.int64)
    a, d = p[s[:, 0]], p[s[:, 1]] - p[s[:, 0]]
    square = np.einsum("ij,ij->i", d, d)
    out = []
    for k, x in enumerate(c):
        joints = np.flatnonzero(np.linalg.norm(p - x, axis=1) <= radius)
        t = np.clip(np.einsum("ij,ij->i", x - a, d) / square, 0.0, 1.0)
        near = np.flatnonzero(np.linalg.norm(a + t[:, None] * d - x, axis=1) <= radius)
        if len(joints) or len(near):
            out.append(Hit(joints, near, f"zone {k}"))
    return out


def support_paths(frame, state: DamagedState | None = None) -> np.ndarray:
    """The number of routes along the struts, no strut shared, from each joint of a
    :class:`LoadedFrame` (whole or in a damaged ``state``) to its supports: the struts to
    cut to part it from them (Menger's theorem), by maximum flow; -1 at the supports and
    at the lost joints, 0 for a joint cut off."""
    struts = frame.frame.struts if state is None else frame.frame.struts[state.kept]
    n = frame.n_joints
    root = np.flatnonzero(frame.supported)
    i, j = struts.T
    one = np.ones(len(struts), dtype=np.int32)
    many = np.full(len(root), len(struts), dtype=np.int32)
    graph = sp.csr_matrix(
        (np.r_[one, one, many], (np.r_[i, j, root], np.r_[j, i, np.full(len(root), n)])),
        shape=(n + 1, n + 1),
    )
    out = np.full(n, -1, dtype=np.int64)
    alive = frame.used & ~frame.supported
    if state is not None:
        alive &= ~state.lost
    for joint in np.flatnonzero(alive):
        out[joint] = maximum_flow(graph, int(joint), n).flow_value
    return out


@dataclass
class DamageReport:
    """What the losses do to a frame (:func:`damage_check`): one entry per hit, in the order
    of ``hits``: the largest ``stress`` of the struts left, the case and the strut that
    bear it (``stress_at``), the largest ``displacement`` and its case
    (``displacement_at``), whether the frame is ``stable`` at the required load factor, its
    critical ``factor`` (nan unless asked, ``inf`` when nothing buckles), the
    ``mechanisms`` of the pin-jointed truss left (-1: not counted), the joints and struts
    ``lost``, and whether it is ``loose`` (free to move); ``whole``, the same numbers of the
    whole frame; ``rebuilt``, the states factorized anew."""

    frame: LoadedFrame
    limits: Limits
    hits: list
    stress: np.ndarray
    stress_at: np.ndarray
    displacement: np.ndarray
    displacement_at: np.ndarray
    stable: np.ndarray
    factor: np.ndarray
    mechanisms: np.ndarray
    lost: np.ndarray
    loose: np.ndarray
    whole: dict
    rebuilt: int = 0
    elapsed: float = 0.0
    metadata: dict = field(default_factory=dict)

    @property
    def n_hits(self) -> int:
        return len(self.hits)

    def reasons(self, hit: int) -> list[str]:
        """What a hit makes the frame miss: ``stress``, ``buckling``, ``displacement``,
        ``mechanism`` (what is left is free to move)."""
        if self.loose[hit]:
            return ["mechanism"]
        out = []
        lim = self.limits
        if lim.stress is not None and self.stress[hit] > lim.stress:
            out.append("stress")
        if lim.factor is not None and not self.stable[hit]:
            out.append("buckling")
        if lim.displacement is not None and self.displacement[hit] > lim.displacement:
            out.append("displacement")
        return out

    @cached_property
    def fails(self) -> np.ndarray:
        """Whether the frame misses a limit after each hit (a mask)."""
        return np.array([bool(self.reasons(h)) for h in range(self.n_hits)], dtype=bool)

    def severity(self) -> np.ndarray:
        """How far each hit takes the frame: its largest ratio to a limit (stress,
        displacement, and the required load factor over the critical one where it is
        known), ``inf`` where it is free to move."""
        out = np.zeros(self.n_hits)
        lim = self.limits
        if lim.stress is not None:
            out = np.fmax(out, self.stress / lim.stress)
        if lim.displacement is not None:
            out = np.fmax(out, self.displacement / lim.displacement)
        if lim.factor is not None:
            with np.errstate(divide="ignore"):
                out = np.fmax(out, lim.factor / self.factor)
            out = np.where(self.stable, out, np.maximum(out, 1.0 + 1e-12))
        return np.where(self.loose, math.inf, out)

    def critical(self) -> list[dict]:
        """The hits that the frame does not survive, the worst first: their name, joints,
        reasons and numbers."""
        severity = self.severity()
        order = [h for h in np.argsort(-severity, kind="stable") if self.fails[h]]
        return [self.row(h) | {"severity": float(severity[h])} for h in order]

    def row(self, hit: int) -> dict:
        """The numbers of one hit."""
        h = self.hits[hit]
        return {
            "name": h.name,
            "joints": list(h.joints),
            "struts": list(h.struts),
            "lost_joints": int(self.lost[hit, 0]),
            "lost_struts": int(self.lost[hit, 1]),
            "stress": float(self.stress[hit]),
            "stress_case": int(self.stress_at[hit, 0]),
            "stress_strut": int(self.stress_at[hit, 1]),
            "displacement": float(self.displacement[hit]),
            "displacement_case": int(self.displacement_at[hit]),
            "stable": bool(self.stable[hit]),
            "factor": float(self.factor[hit]),
            "mechanisms": int(self.mechanisms[hit]),
            "reasons": self.reasons(hit),
        }

    def summary(self) -> dict:
        """The numbers of the whole: the hits, those that fail and why, the worst stress and
        displacement, the whole frame."""
        reasons = [self.reasons(h) for h in range(self.n_hits)]
        count = {
            k: sum(k in r for r in reasons)
            for k in ("stress", "buckling", "displacement", "mechanism")
        }
        known = self.mechanisms >= 0
        out = {
            "hits": self.n_hits,
            "fail": int(self.fails.sum()),
            "share": float(self.fails.mean()) if self.n_hits else 0.0,
            "reasons": count,
            "stress": float(np.nanmax(self.stress, initial=0.0)),
            "displacement": float(np.nanmax(self.displacement, initial=0.0)),
            "cases": self.frame.n_cases,
            "governing_cases": len(self.frame.governing),
            "limits": self.limits.to_dict(),
            "whole": dict(self.whole),
            "rebuilt": self.rebuilt,
            "seconds": self.elapsed,
        }
        if known.any():
            out["leave_mechanisms"] = int(np.count_nonzero(self.mechanisms[known] > 0))
        if not np.all(np.isnan(self.factor)):
            out["factor"] = float(np.nanmin(self.factor))
        return out

    def write_csv(self, path) -> Path:
        """The rows of all the hits, in a CSV file."""
        path = Path(path)
        rows = [self.row(h) for h in range(self.n_hits)]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, list(rows[0]) if rows else ["name"])
            writer.writeheader()
            for row in rows:
                lists = ("joints", "struts", "reasons")
                row = {k: " ".join(map(str, v)) if k in lists else v for k, v in row.items()}
                writer.writerow(row)
        return path

    def plot(self, ax=None, *, width: float = 1.0):
        """The struts of the frame (grey) and its hit joints coloured by the severity of
        their loss (red: a limit missed), or its hit struts (Matplotlib, 3D)."""
        from matplotlib.figure import Figure
        from mpl_toolkits.mplot3d.art3d import Line3DCollection

        nodes, struts = self.frame.frame.nodes, self.frame.frame.struts
        if ax is None:
            ax = Figure(figsize=(8, 5), layout="constrained").add_subplot(projection="3d")
        lines = nodes[struts]
        area = self.frame.areas / self.frame.areas.max()
        ax.add_collection3d(
            Line3DCollection(lines, colors="0.6", linewidths=width * (0.3 + 1.7 * area))
        )
        value = np.minimum(self.severity(), 2.0)
        colors = np.where(self.fails, "tab:red", "tab:blue")
        joints = [h.joints[0] for h in self.hits if h.joints]
        if len(joints) == self.n_hits:
            ax.scatter(*nodes[joints].T, c=colors, s=8 + 20 * value, depthshade=False)
        else:
            hit = [h.struts[0] for h in self.hits if h.struts]
            tone = [c for h, c in zip(self.hits, colors, strict=True) if h.struts]
            ax.add_collection3d(Line3DCollection(lines[hit], colors=tone, linewidths=2 * width))
        lo, hi = nodes.min(axis=0), nodes.max(axis=0)
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]))
        ax.set_box_aspect(tuple(np.maximum(hi - lo, 1e-3 * (hi - lo).max())))
        ax.set_axis_off()
        return ax


def _watched(frame: LoadedFrame, limits: Limits) -> np.ndarray:
    """The joints whose displacement is limited (indices)."""
    if limits.where is None:
        return np.flatnonzero(frame.used)
    base = frame.frame.base if frame.frame.base is not None else frame.frame
    nodes = limits.where.select(base)
    if not len(nodes):
        raise ValueError(f"limits: {limits.where.describe()} selects no joint")
    return nodes


def displacements(motion, limits: Limits, joints) -> np.ndarray:
    """The displacements (cases x k) of ``joints`` that ``limits`` bounds: their magnitudes
    or one component, in absolute value."""
    u = motion[:, joints, :3]
    if limits.component is not None:
        return np.abs(u[:, :, "xyz".index(limits.component)])
    return np.linalg.norm(u, axis=2)


def _measure(frame: LoadedFrame, limits, joints, state, *, factors: bool) -> dict:
    """The numbers of one state of the frame (None: the whole)."""
    res = frame.respond(state)
    out = {
        "stress": math.nan, "stress_at": (-1, -1), "displacement": math.nan,
        "displacement_at": -1, "stable": False, "factor": math.nan, "loose": res is None,
        "rebuilt": res is not None and res.rebuilt,
    }  # fmt: skip
    if res is None:
        return out
    c, s = np.unravel_index(int(np.argmax(res.stress)), res.stress.shape)
    out["stress"], out["stress_at"] = float(res.stress[c, s]), (int(frame.governing[c]), int(s))
    left = joints if state is None else joints[~state.lost[joints]]
    if len(left):
        u = displacements(res.motion, limits, left)
        c, _ = np.unravel_index(int(np.argmax(u)), u.shape)
        out["displacement"], out["displacement_at"] = float(u.max()), int(frame.governing[c])
    required = limits.factor
    if factors:
        out["factor"], _ = frame.critical_factor(res, state)
        out["stable"] = required is None or out["factor"] >= required
    elif required is not None:
        out["stable"] = not len(frame.unstable_cases(res.force, required, state, first=True))
    else:
        out["stable"] = True
    return out


@without_blas_threads
def damage_check(
    structure,
    supports=None,
    cases=None,
    material=None,
    *,
    limits: Limits | dict,
    hits="joints",
    radius: float = 0.0,
    least: int = 1,
    transfer: str = "neighbours",
    factors: bool = False,
    mechanisms: bool = True,
    units=None,
    shear="cowper",
    progress=None,
) -> DamageReport:
    """Whether a strut structure keeps its ``limits`` (:class:`Limits`) under all its load
    cases after each loss of ``hits``: ``"joints"`` (each joint but the supports, with
    those within ``radius``), ``"struts"`` (each strut) or a list of :class:`Hit`.
    ``structure``, ``supports``, ``cases``, ``material``, ``units`` and ``shear`` as
    :class:`LoadedFrame` (or ``structure`` such a frame, alone); ``least`` and ``transfer``
    as :meth:`LoadedFrame.damaged`. ``factors``: the critical load factor of each state too,
    not only the verdict (ten times the work); ``mechanisms``: those of the pin-jointed
    truss counted (a singular value decomposition, of cubic cost in the struts);
    ``progress(fraction, message)`` hears of the states."""
    t0 = time.perf_counter()
    if isinstance(structure, LoadedFrame):
        frame = structure
    else:
        if supports is None or cases is None:
            raise ValueError("damage_check: the supports and the load cases of the structure")
        frame = LoadedFrame(structure, supports, cases, material, units=units, shear=shear)
    limits = limits if isinstance(limits, Limits) else Limits(**limits)
    if limits.stress is limits.factor is limits.displacement is None:
        raise ValueError("limits: at least one of stress, factor and displacement")
    if isinstance(hits, str):
        if hits not in ("joints", "struts"):
            raise ValueError("hits: joints, struts, or a list of Hit")
        hits = joint_hits(frame, radius=radius) if hits == "joints" else strut_hits(frame)
    hits = list(hits)
    joints = _watched(frame, limits)
    whole = _measure(frame, limits, joints, None, factors=True)
    whole = {k: whole[k] for k in ("stress", "displacement", "stable", "factor")}
    if mechanisms:
        whole["mechanisms"] = frame.mechanisms()
    rows, counts, lost = [], [], []
    for i, hit in enumerate(hits):
        state = frame.damaged(hit, least=least, transfer=transfer)
        rows.append(_measure(frame, limits, joints, state, factors=factors))
        counts.append(frame.mechanisms(state) if mechanisms else -1)
        lost.append((int(state.lost.sum()), int((~state.kept).sum())))
        if progress is not None:
            progress((i + 1) / len(hits), f"{hit.name} lost")

    def column(name, kind=float):
        return np.array([r[name] for r in rows], dtype=kind)

    return DamageReport(
        frame=frame,
        limits=limits,
        hits=hits,
        stress=column("stress"),
        stress_at=column("stress_at", np.int64).reshape(-1, 2),
        displacement=column("displacement"),
        displacement_at=column("displacement_at", np.int64),
        stable=column("stable", bool),
        factor=column("factor"),
        mechanisms=np.array(counts, dtype=np.int64),
        lost=np.array(lost, dtype=np.int64).reshape(-1, 2),
        loose=column("loose", bool),
        whole=whole,
        rebuilt=sum(r["rebuilt"] for r in rows),
        elapsed=time.perf_counter() - t0,
        metadata={"least": int(least), "transfer": transfer, "radius": float(radius)},
    )
