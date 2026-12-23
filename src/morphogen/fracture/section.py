"""Fracture of sections driven by their edges: a section of pixels broken by the phase-field
cohesive zone model of the sections in bending (:mod:`morphogen.fracture.bending`), whose
sets of nodes follow prescribed displacements along a path, with the reactions of each set.

**The section.** ``nx x ny`` square pixels of side ``h``, each of a phase that is elastic,
breaks or is void, as in a section in bending (:class:`morphogen.fracture.bending.SectionSolid`),
in plane stress or plane strain. Its nodes stand at ``origin + (i h, j h)``: the ``origin`` puts
the image in the frame of the test (the centre of a specimen at ``(0, 0)``, say).

**The drives.** Each driven set of nodes has a name and a selection: ``"top"`` or ``"bottom"``
(the highest or lowest solid node of each column of nodes), ``"left"`` or ``"right"`` (the
outermost solid node of each row of nodes), or a mask of the nodes (``(nx + 1, ny + 1)``). Both
displacements of its nodes are prescribed at each step: the grips of a testing machine, the
edges of a specimen measured by digital image correlation. The sets share no node. The pixels
within ``guard`` of a driven node do not break (four lengths by default; the layers of higher
strength that a benchmark recommends along measured edges): the fields of a measured edge are
not those of the section near it.

**The path.** :meth:`SectionSpecimen.run` drives the sets through ``steps`` steps from the
unloaded section: at step ``k`` the nodes of a set take the displacements of its ``motion``, a
function ``motion(k, x, y)`` of the step and of their coordinates, or an array of their values
at each step. Each step is solved as a step of a section in bending: by alternate minimization
of the displacement at fixed damage (a sparse direct solver) and of the damage at fixed history
(projected Newton), the damage bound below by that of the step before (irreversibility) and
driven by the history of the Rankine measure of the undamaged stress. The softening laws, the
independence of the peak forces from the regularization length and the partial volumes are
those of :mod:`morphogen.fracture.bending`. The whole stress is degraded, in compression as in
tension: a crack does not close, and carries no shear across its faces.

**The reactions.** The reaction of a driven node is the force that the drive exerts on the
section there, the row of the stiffness times the displacement. Those of a set sum to its
force ``(F_x, F_y)`` (per unit thickness) and to its moment about a pivot (counterclockwise,
the centroid of the set by default, or a point given in the frame of the test): the force and
the moment that a grip carries, those that a load cell under it measures.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from morphogen import stopping
from morphogen._sparse import spd_lu
from morphogen.fracture.bending import _PixelSection
from morphogen.fracture.phasefield import staggered_options

#: The selections of a driven set of nodes by name (besides a mask of the nodes)
FACES = ("top", "bottom", "left", "right")


def _outer(solid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The first and last node of the solid along the second axis of the image on each line
    of nodes along the first (-1 where there is none)."""
    n0, n1 = solid.shape
    low = np.full(n0 + 1, -1, dtype=np.int64)
    high = np.full(n0 + 1, -1, dtype=np.int64)
    lines = np.zeros((n0 + 1, n1), dtype=bool)
    lines[:-1] |= solid
    lines[1:] |= solid
    for i in range(n0 + 1):
        cells = np.flatnonzero(lines[i])
        if cells.size:
            low[i], high[i] = cells[0], cells[-1] + 1
    return low, high


@dataclass
class SectionFracture:
    """The response of a section driven by its edges (:meth:`SectionSpecimen.run`), at each step
    from the unloaded section (step 0): the ``forces`` of each driven set (name -> ``(steps + 1,
    2)``, the sums of the reactions of its nodes along ``x`` and ``y``, per unit thickness: the
    force that its drive exerts on the section) and its ``moments`` (name -> ``(steps + 1,)``,
    counterclockwise about its pivot, ``pivots``), the mean ``damage`` of the pixels that may break,
    the energy of the cracks (``crack_energy``, per unit thickness), the ``iterations`` of
    alternate minimization of each step, the nodal damage at the end (``damage_field``, ``(nx + 1,
    ny + 1)``, NaN off the solid) and at the steps asked (``snapshots``, step -> field), the
    ``pixel`` size and the ``origin`` of the image."""

    forces: dict
    moments: dict
    damage: np.ndarray
    crack_energy: np.ndarray
    iterations: np.ndarray
    damage_field: np.ndarray
    snapshots: dict
    pixel: float
    origin: tuple
    pivots: dict
    info: dict = field(default_factory=dict)

    @property
    def steps(self) -> int:
        """The number of steps of the path (the origin left out)."""
        return len(self.damage) - 1

    def _damage(self, step: int | None) -> np.ndarray:
        if step is None:
            return self.damage_field
        if step not in self.snapshots:
            raise KeyError(f"step {step}: not kept (snapshots: {sorted(self.snapshots)})")
        return self.snapshots[step]

    def coordinates(self) -> tuple[np.ndarray, np.ndarray]:
        """The coordinates ``x`` and ``y`` of the nodes of the image (``(nx + 1, ny + 1)``)."""
        nx, ny = (n - 1 for n in self.damage_field.shape)
        x0, y0 = self.origin
        return np.meshgrid(x0 + self.pixel * np.arange(nx + 1), y0 + self.pixel * np.arange(ny + 1),
                           indexing="ij")  # fmt: skip

    def cracked(self, threshold: float = 0.5, step: int | None = None) -> np.ndarray:
        """The nodes whose damage is ``threshold`` or more, at the end or at a ``step`` kept:
        their coordinates ``(n, 2)``."""
        d = np.nan_to_num(self._damage(step), nan=-1.0)
        x, y = self.coordinates()
        hit = d >= threshold
        return np.column_stack([x[hit], y[hit]])

    def crack_profile(self, threshold: float = 0.5, step: int | None = None) -> np.ndarray:
        """The crack as a line ``(x, y)`` across the section: in each column of nodes whose
        largest damage is ``threshold`` or more, the height of that largest damage (at the end
        or at a ``step`` kept), from left to right. A crack that branches gives the branch of
        larger damage."""
        d = np.nan_to_num(self._damage(step), nan=-1.0)
        x, y = self.coordinates()
        rows = []
        for i in range(d.shape[0]):
            j = int(np.argmax(d[i]))
            if d[i, j] >= threshold:
                rows.append((x[i, j], y[i, j]))
        return np.asarray(rows, dtype=float).reshape(-1, 2)

    def summary(self) -> dict:
        out = {"steps": self.steps, "final_damage": float(self.damage[-1]),
               "crack_energy": float(self.crack_energy[-1])}  # fmt: skip
        for name, f in self.forces.items():
            out[f"{name}_peak_force"] = float(np.max(np.hypot(f[:, 0], f[:, 1])))
        return out


class SectionSpecimen(_PixelSection):
    """A section of pixels whose sets of nodes are driven by prescribed displacements (see the
    module): ``phases`` (``(nx, ny)``, ``x`` to the right, ``y`` up), the ``pixel`` size, the
    ``materials`` of the phases (phase -> :class:`morphogen.fracture.bending.SectionSolid`, a
    mapping of its fields, or None for a void), the regularization ``length`` ``l``, the driven
    sets (``drives``: name -> ``"top"``, ``"bottom"``, ``"left"``, ``"right"`` or a mask of the
    nodes), the ``origin`` of the image in the frame of the test (the lower left corner of its
    first pixel), ``plane`` stress or strain, the partial volumes ``fractions`` of the pixels,
    the distance ``guard`` from the driven nodes within which nothing breaks (four lengths by
    default), a mask of the pixels that do not break (``unbreakable``), the ``pivots`` of the
    moments of the sets (name -> a point of the frame; the centroid of the set by default) and
    the projected gradient of the damage that ends its Newton iterations (``damage_tol``)."""

    _name = "section"

    def __init__(
        self,
        phases,
        pixel: float,
        materials: dict,
        *,
        length: float,
        drives: dict,
        origin=(0.0, 0.0),
        plane: str = "stress",
        fractions=None,
        guard: float | None = None,
        unbreakable=None,
        pivots: dict | None = None,
        residual: float = 1e-9,
        damage_tol: float = 1e-9,
        damage_iterations: int = 60,
    ):
        ph = self._grid(phases, pixel, length=length, plane=plane, residual=residual,
                        damage_tol=damage_tol, damage_iterations=damage_iterations)  # fmt: skip
        ny = self.shape[1]
        self.origin = tuple(float(v) for v in origin)
        if len(self.origin) != 2 or not all(math.isfinite(v) for v in self.origin):
            raise ValueError("origin: a point (x, y) of the frame")
        if not drives:
            raise ValueError("drives: at least one set of nodes driven")
        young, poisson, strength, toughness, law = self._materials(ph, materials, fractions)
        # the driven nodes, on the grid of nodes, and the guard about them
        masks = {str(name): self._selection(name, selection) for name, selection in drives.items()}
        count = np.sum([m.astype(int) for m in masks.values()], axis=0)
        if np.any(count > 1):
            raise ValueError("drives: the sets share nodes (give masks of their own nodes)")
        self.guard = 4.0 * self.length if guard is None else float(guard)
        if not (math.isfinite(self.guard) and self.guard >= 0):
            raise ValueError("guard: a distance, positive or zero")
        breakable = toughness > 0
        if unbreakable is not None:
            keep = np.asarray(unbreakable, dtype=bool)
            if keep.shape != self.shape:
                raise ValueError("unbreakable: a mask of the pixels, of their shape")
            breakable &= ~keep[self.elements[:, 0], self.elements[:, 1]]
        driven = np.argwhere(count > 0) * self.h
        if self.guard > 0:
            centres = (self.elements + 0.5) * self.h
            dist, _ = cKDTree(driven).query(centres, distance_upper_bound=self.guard)
            breakable &= ~(dist < self.guard)
        self._elements(young, poisson, strength, toughness, law, breakable)
        # the driven sets: their nodes (renumbered), coordinates and pivots
        self.sets = {}
        x0, y0 = self.origin
        pivots = {} if pivots is None else dict(pivots)
        unknown = set(pivots) - set(masks)
        if unknown:
            raise ValueError(f"pivots: no driven set {sorted(unknown)}")
        for name, mask in masks.items():
            ij = np.argwhere(mask)
            nodes = self.node_index[ij[:, 0] * (ny + 1) + ij[:, 1]]
            xy = np.column_stack([x0 + ij[:, 0] * self.h, y0 + ij[:, 1] * self.h])
            pivot = xy.mean(axis=0) if name not in pivots else np.asarray(pivots[name], float)
            if pivot.shape != (2,) or not np.all(np.isfinite(pivot)):
                raise ValueError(f"pivots: a point (x, y) for {name!r}")
            self.sets[name] = (nodes, xy, pivot)
        prescribed = np.zeros(2 * self.n_nodes, dtype=bool)
        for nodes, _, _ in self.sets.values():
            prescribed[2 * nodes] = prescribed[2 * nodes + 1] = True
        self.free = np.flatnonzero(~prescribed)
        self.prescribed = np.flatnonzero(prescribed)
        self._ff = self._block(self.free, self.free)
        self._fp = self._block(self.free, self.prescribed)
        self._pp = self._block(self.prescribed)

    # -- the driven sets ---------------------------------------------------------------------

    def _selection(self, name, selection) -> np.ndarray:
        """The mask of the solid nodes ``(nx + 1, ny + 1)`` of a driven set."""
        nx, ny = self.shape
        nodes = np.zeros((nx + 1, ny + 1), dtype=bool)  # the nodes of the solid
        for di in (0, 1):
            for dj in (0, 1):
                nodes[di : nx + di, dj : ny + dj] |= self.solid
        if isinstance(selection, str):
            if selection not in FACES:
                raise ValueError(f"drives: {name!r} is one of {FACES} or a mask of the nodes")
            mask = np.zeros_like(nodes)
            if selection in ("top", "bottom"):
                low, high = _outer(self.solid)
                for i in np.flatnonzero(low >= 0):
                    mask[i, high[i] if selection == "top" else low[i]] = True
            else:
                left, right = _outer(self.solid.T)
                for j in np.flatnonzero(left >= 0):
                    mask[right[j] if selection == "right" else left[j], j] = True
            return mask
        mask = np.asarray(selection, dtype=bool)
        if mask.shape != nodes.shape:
            raise ValueError(f"drives: the mask of {name!r} is one of the nodes, {nodes.shape}")
        if not mask.any() or np.any(mask & ~nodes):
            raise ValueError(f"drives: the mask of {name!r} selects no node or nodes off the solid")
        return mask

    def nodes(self, name: str) -> np.ndarray:
        """The coordinates ``(n, 2)`` of the nodes of a driven set, in the frame of the test."""
        return self.sets[name][1].copy()

    def _values(self, motions: dict, step: int) -> np.ndarray:
        """The displacements of the prescribed degrees of freedom at a step."""
        u = np.zeros(2 * self.n_nodes)
        for name, (nodes, xy, _) in self.sets.items():
            motion = motions[name]
            if callable(motion):
                value = motion(step, xy[:, 0], xy[:, 1])
            else:
                value = np.asarray(motion, dtype=float)[step - 1]
            value = np.broadcast_to(np.asarray(value, dtype=float), (len(nodes), 2))
            if not np.all(np.isfinite(value)):
                raise ValueError(f"motions: displacements of {name!r} not finite at step {step}")
            u[2 * nodes] = value[:, 0]
            u[2 * nodes + 1] = value[:, 1]
        return u[self.prescribed]

    # -- the displacement ----------------------------------------------------------------------

    def _solve(self, d: np.ndarray, prescribed: np.ndarray):
        """The displacement at the damage ``d`` (of the damage nodes) under the values of the
        prescribed degrees of freedom, their reactions and the strains of the Gauss points."""
        data = self._stiffness(d)
        u = np.zeros(2 * self.n_nodes)
        u[self.prescribed] = prescribed
        idx, ind, ptr, shape = self._fp
        rhs = -(sp.csr_matrix((data[idx], ind, ptr), shape=shape) @ prescribed)
        if np.any(rhs):
            idx, ind, ptr, shape = self._ff
            kff = sp.csc_matrix((data[idx], ind, ptr), shape=shape)  # symmetric: CSR = CSC
            u[self.free] = spd_lu(kff).solve(rhs)
        idx, ind, ptr, shape = self._pp
        reactions = np.zeros(2 * self.n_nodes)
        reactions[self.prescribed] = sp.csr_matrix((data[idx], ind, ptr), shape=shape) @ u
        eps = np.einsum("qij,ej->eqi", self.B, u[self.edof])
        return u, reactions, eps

    def _resultants(self, reactions: np.ndarray) -> dict:
        """The force and the moment of each driven set."""
        out = {}
        for name, (nodes, xy, pivot) in self.sets.items():
            rx, ry = reactions[2 * nodes], reactions[2 * nodes + 1]
            moment = float(np.sum((xy[:, 0] - pivot[0]) * ry - (xy[:, 1] - pivot[1]) * rx))
            out[name] = (float(rx.sum()), float(ry.sum()), moment)
        return out

    def crack_energy(self, d) -> float:
        """The energy of the cracks of the damage ``d``, ``int G_c / pi ((2 d - d^2) / l + l |grad
        d|^2) dA`` (per unit thickness)."""
        return self._crack_energy(d)

    # -- the path ------------------------------------------------------------------------------

    def run(
        self,
        motions: dict,
        steps: int,
        *,
        staggered_tol: float = 1e-3,
        max_staggered: int = 300,
        snapshots=(),
        acceleration: int = 0,
    ) -> SectionFracture:
        """Drive the sets of nodes through ``steps`` steps from the unloaded section: at step ``k``
        (1 to ``steps``) the nodes of the set ``name`` take the displacements
        ``motions[name](k, x, y)`` (an array ``(n, 2)``, or ``(2,)`` for all, from their
        coordinates in the frame of the test) or ``motions[name][k - 1]`` (an array of the
        displacements at each step). Each step by alternate minimization, until the damage moves
        less than ``staggered_tol`` (at most ``max_staggered`` times; ``acceleration``: the depth
        of Anderson's acceleration of its alternations, 0 for none); the damage field is kept
        at the end and at the steps of ``snapshots``."""
        missing = set(self.sets) - set(motions)
        if missing:
            raise ValueError(f"motions: none for the driven sets {sorted(missing)}")
        if int(steps) < 1:
            raise ValueError("steps: at least 1")
        staggered_tol, max_staggered, acceleration = staggered_options(
            staggered_tol, max_staggered, acceleration
        )
        keep = {int(k) for k in snapshots}
        if keep and not all(1 <= k <= int(steps) for k in keep):
            raise ValueError("snapshots: steps of the path, from 1 to steps")
        start = time.perf_counter()
        d = np.zeros(self.n_d)
        hist = np.zeros((int(self.breakable.sum()), 4))
        forces = {name: [(0.0, 0.0)] for name in self.sets}
        moments = {name: [0.0] for name in self.sets}
        damage, energy, its, fields = [0.0], [0.0], [], {}
        for n in range(1, int(steps) + 1):
            stopping.step((n - 1) / steps, f"step {n} of {int(steps)}")
            values = self._values(motions, n)
            d, hist, (_, reactions, _), it = self._alternate(
                d, hist, lambda dn, values=values: self._solve(dn, values), n, staggered_tol,
                max_staggered, acceleration)  # fmt: skip
            for name, (fx, fy, m) in self._resultants(reactions).items():
                forces[name].append((fx, fy))
                moments[name].append(m)
            dq = d[self.d_conn] @ self.N.T if self.n_d else np.zeros((0, 4))
            damage.append(float(dq.mean()) if dq.size else 0.0)
            energy.append(self.crack_energy(d))
            its.append(it)
            if n in keep:
                fields[n] = self._field(d)
        info = {
            "elements": len(self.elements),
            "breakable": int(self.breakable.sum()),
            "guard": self.guard,
            "seconds": time.perf_counter() - start,
            "driven": {name: len(s[0]) for name, s in self.sets.items()},
        }
        return SectionFracture(
            forces={name: np.array(v) for name, v in forces.items()},
            moments={name: np.array(v) for name, v in moments.items()},
            damage=np.array(damage),
            crack_energy=np.array(energy),
            iterations=np.array(its, dtype=int),
            damage_field=self._field(d),
            snapshots=fields,
            pixel=self.h,
            origin=self.origin,
            pivots={name: tuple(float(v) for v in s[2]) for name, s in self.sets.items()},
            info=info,
        )


def affine_motion(parameters):
    """The motion of a driven set that moves as an affine map along an edge, from its
    parameters at each step (``(steps, 4)``: the displacements ``u_x`` and ``u_y`` at ``x = 0``,
    the stretch ``du_x/dx`` and the rotation ``du_y/dx``): ``u_x = a + b x``, ``u_y = c + t x``
    at the abscissa ``x`` of a node, step ``k`` taking the row ``k - 1``. The motion of an edge
    measured by digital image correlation reduced to its rigid motion and its stretch."""
    table = np.asarray(parameters, dtype=float)
    if table.ndim != 2 or table.shape[1] != 4 or not np.all(np.isfinite(table)):
        raise ValueError("parameters: finite rows (u_x, u_y, du_x/dx, du_y/dx), one per step")

    def motion(step: int, x, y):
        a, c, b, t = table[step - 1]
        x = np.asarray(x, dtype=float)
        return np.column_stack([a + b * x, c + t * x])

    return motion


__all__ = ["FACES", "SectionFracture", "SectionSpecimen", "affine_motion"]
