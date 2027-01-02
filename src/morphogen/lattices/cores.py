"""Cores of thin walls: honeycombs, folded cores and plate lattices whose walls are laminates,
with or without holes, their stiffness, buckling, path beyond it and the failure of their plies
(theory notes, §485).

*The cell.* A :class:`WallCell` is made of flat walls (:class:`~morphogen.lattices.walls.Wall`)
that repeat by two periods between two rigid faces (the core of a sandwich), or by three (a plate
lattice). Its displacements are those of a macroscopic strain and a periodic part,

    ``u(x) = E x + v(x)``,  ``v`` and the rotations the same at ``x`` and ``x + P``,

``v`` zero on the faces, where the walls are clamped (``bonded``) or turn freely (``hinged``).
The walls are the flat shells of :class:`~morphogen.shells.elements.FlatShells`, whose
transverse shear and coupling ``B`` are kept. :func:`honeycomb_core` (ribbons glued in double
walls, any angle, holes), :func:`prismatic_core` (any plane graph), :func:`folded_core` (the
parallelograms of Miura and corrugations) and :func:`plate_cell` make common ones.

*Stiffness.* :attr:`WallCell.stiffness` from the six macroscopic strains: between faces,
``C33``, ``C44`` and ``C55`` are the moduli of the core in compression, its lateral strain held
by the faces, and in transverse shear.

*Buckling.* :meth:`WallCell.buckling`: the lowest factors of a macroscopic strain, over modes of
one cell or whose sign, or phase, changes from one cell to the next (Bloch waves).

*Beyond buckling.* :meth:`WallCell.path` follows the core as the strain grows, with the
membrane strains of Green and Lagrange. Each state is a minimum of the elastic energy, found by
Newton's method with the linear stiffness added where the tangent stiffness is not positive:
at a bifurcation the path leaves the straight walls by itself, and where a buckled state turns
unstable it jumps to another one, as the core would.

*Failure.* :meth:`CorePath.first_failure` gives the strain and the stress at which the plies
first fail, by mode of their criterion: the cracks of the matrix apart from the breaks of the
fibres.

*Limits.* Elastic walls and small strains: no crushing after the plies fail, no opening of the
glue; the walls do not touch. The thickness of the walls where they meet is counted in each."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import scipy.sparse as sp

from morphogen._sparse import SymmetricFactors
from morphogen.laminates.failure import mode_ratios
from morphogen.lattices.buckling import _eigen, factorize
from morphogen.lattices.walls import Wall, WallStrutModel, _cuts, _merged
from morphogen.shells.elements import glued, plate_section

__all__ = [
    "COMPONENTS",
    "CellState",
    "CoreBuckling",
    "CorePath",
    "PlyFailure",
    "WallCell",
    "folded_core",
    "honeycomb_core",
    "plate_cell",
    "prismatic_core",
]

#: The components of the macroscopic strains and stresses, in their order (shears: ``γ``)
COMPONENTS = ("11", "22", "33", "23", "31", "12")
#: The stress-free deflection of a path by default, over the thickness of the thinnest wall
IMPERFECTION = 0.01
#: The work that a correction of a state may still bring, over its energy, once it is found
TOLERANCE = 1e-10


def _vector(strain) -> np.ndarray:
    """Six components from a vector or from a mapping of some (the others 0)."""
    if isinstance(strain, dict):
        unknown = set(strain) - set(COMPONENTS)
        if unknown:
            raise ValueError(f"components: some of {', '.join(COMPONENTS)}, not {sorted(unknown)}")
        return np.array([float(strain.get(c, 0.0)) for c in COMPONENTS])
    out = np.asarray(strain, dtype=float)
    if out.shape != (6,):
        raise ValueError("a strain: six components, or a mapping of some of them")
    return out


# -- the results -------------------------------------------------------------------------------


@dataclass
class PlyFailure:
    """Where and when a ply first fails: the ``factor`` of the strain of the state or of the path
    (``inf``: it does not), the ``strain`` and the ``stress`` of the core then (six components),
    the ``mode``, the ``wall``, the ``ply`` (its index from the bottom) and the ``place`` (the
    centre of the element)."""

    factor: float
    strain: np.ndarray
    stress: np.ndarray
    mode: str = ""
    wall: str = ""
    ply: int = -1
    place: np.ndarray | None = None


@dataclass
class CellState:
    """A linear state of a cell: its ``strain`` and its mean ``stress`` (six components), the
    ``displacements`` of its nodes (n x 6) and the ``resultants`` of its elements (m x 4 x 6, in
    the axes of each wall)."""

    cell: WallCell = field(repr=False)
    strain: np.ndarray
    stress: np.ndarray
    displacements: np.ndarray = field(repr=False)
    resultants: np.ndarray = field(repr=False)

    def first_failure(self, modes=None, *, criterion: str | None = None,
                      away: float = 0.0) -> PlyFailure:  # fmt: skip
        """The first failure of a ply as the strain grows, the walls straight; ``modes``,
        ``criterion`` and ``away``: see :meth:`CorePath.first_failure`."""
        strains = self.cell.shells.strains(self.displacements)
        index, name, ply = self.cell.failure_indices(strains, modes, criterion, away)
        k = int(np.argmax(index))
        if not index[k] > 0:
            return PlyFailure(math.inf, self.strain, self.stress)
        f, at = 1.0 / float(index[k]), self.cell.shells.centres[k]
        return PlyFailure(f, f * self.strain, f * self.stress, str(name[k]),
                          self.cell.wall_of(k), int(ply[k]), at)  # fmt: skip


@dataclass
class CoreBuckling:
    """The buckling of a state of a cell: the critical ``factors`` of its strain, ascending, the
    ``waves`` of the modes (their phase from a cell to the next along each period, in turns: 0
    the same, 0.5 the opposite) and the ``modes`` (k x n x 6, their largest translation 1; those
    of the cell at the origin, complex for other phases)."""

    state: CellState = field(repr=False)
    factors: np.ndarray
    waves: np.ndarray
    modes: np.ndarray = field(repr=False)

    @property
    def stresses(self) -> np.ndarray:
        """The mean stress of the core at each factor (k x 6)."""
        return self.factors[:, None] * self.state.stress


@dataclass
class CorePath:
    """The states of a cell as its strain grows: the ``factors`` of the final strain, the
    ``strains`` and the mean ``stresses`` (k x 6), the elastic ``energy`` per unit volume, the
    largest ``deflection`` of the walls out of their planes, the ``jumps`` (how many times a
    step left an unstable state) and the ``displacements`` (k x n x 6)."""

    cell: WallCell = field(repr=False)
    factors: np.ndarray
    strains: np.ndarray
    stresses: np.ndarray
    energy: np.ndarray
    deflection: np.ndarray
    jumps: np.ndarray
    displacements: np.ndarray = field(repr=False)
    initial: np.ndarray | None = field(default=None, repr=False)

    def resultants(self, step: int) -> np.ndarray:
        """The resultants of the elements at a step (m x 4 x 6)."""
        state = self.cell.shells.large(self.displacements[step], self.initial, tangent=False)
        return state.resultants

    def first_failure(self, modes=None, *, criterion: str | None = None,
                      away: float = 0.0) -> PlyFailure:  # fmt: skip
        """The first failure of a ply along the path, between two steps by interpolation.
        ``modes``: only the modes whose name contains one of these words (``"fibre"``,
        ``("matrix", "shear")``; None: all); ``criterion``: of the plies (None: of each);
        ``away``: the elements whose centre is nearer than this to the edge of a hole or of
        their wall (a joint, a face) are left out. Without it (0) the first break is that of the
        sharpest point, which comes sooner as the mesh is refined, as the walls of shells meet
        on lines without thickness nor fillets; a characteristic distance, about 1 mm in carbon
        plies, gives a strength that no longer depends on the mesh (:mod:`morphogen.laminates.
        holes`). Keep it below the strips beside the joints that carry a buckled wall."""
        before, last = 0.0, 0.0
        for i, factor in enumerate(self.factors):
            state = self.cell.shells.large(self.displacements[i], self.initial, tangent=False)
            index, name, ply = self.cell.failure_indices(state.strains, modes, criterion, away)
            k = int(np.argmax(index))
            value = float(index[k])
            if value >= 1.0:
                share = (1.0 - before) / (value - before)
                at = np.append(0.0, self.factors)
                ends = np.vstack([np.zeros(6), self.stresses])
                f = last + share * (factor - last)
                stress = np.array([np.interp(f, at, ends[:, c]) for c in range(6)])
                strain = np.array(
                    [np.interp(f, at, np.append(0.0, self.strains[:, c])) for c in range(6)]
                )
                return PlyFailure(f, strain, stress, str(name[k]), self.cell.wall_of(k),
                                  int(ply[k]), self.cell.shells.centres[k])  # fmt: skip
            before, last = value, float(factor)
        return PlyFailure(math.inf, self.strains[-1], self.stresses[-1])

    def rows(self, component: str = "33") -> list[dict]:
        """One row per step: the factor, the strain and the stress of a ``component``, the
        secant modulus, the deflection and the jumps."""
        c = COMPONENTS.index(component)
        return [
            {"factor": float(f), "strain": float(e[c]), "stress": float(s[c]),
             "secant": float(s[c] / e[c]) if e[c] else math.nan,
             "deflection": float(w), "jumps": int(j)}
            for f, e, s, w, j in zip(self.factors, self.strains, self.stresses, self.deflection,
                                     self.jumps, strict=True)
        ]  # fmt: skip


# -- the cell ----------------------------------------------------------------------------------


class WallCell:
    """The periodic cell of the ``walls`` (see the module), which repeats by the ``periods``:
    two vectors of the plane (the core between two faces normal to ``z``, at the lowest and the
    highest nodes) or three of space. ``faces``: ``bonded``, the walls clamped in the faces, or
    ``hinged``, their rotations free there."""

    def __init__(self, walls, periods, *, faces: str = "bonded") -> None:
        if faces not in ("bonded", "hinged"):
            raise ValueError("faces: bonded or hinged")
        self.walls = tuple(walls)
        self.faces = faces
        periods = np.asarray(periods, dtype=float)
        if periods.ndim != 2 or periods.shape[0] not in (2, 3):
            raise ValueError("periods: two vectors of the plane or three of space")
        if periods.shape[1] == 2:
            periods = np.column_stack([periods, np.zeros(len(periods))])
        if len(periods) == 2 and np.any(periods[:, 2] != 0):
            raise ValueError("periods: those of a core between faces are normal to z")
        self.periods = periods
        self._model = WallStrutModel(self.walls)
        self.shells = self._model.shells
        self.owner, self.names = self._model.owner, self._model.names
        nodes = self.nodes = self.shells.nodes
        self._tol = self._model._tol
        #: the distance of the faces (None: a cell that repeats along three periods)
        self.height = None
        if len(periods) == 2:
            self.height = float(np.ptp(nodes[:, 2]))
            volume = np.linalg.norm(np.cross(*periods)) * self.height
        else:
            volume = abs(np.linalg.det(periods))
        if not volume > 0:
            raise ValueError("periods: independent, and walls that rise between the faces")
        self.volume = float(volume)
        self._periodic()
        self._macroscopic()

    def __repr__(self) -> str:
        kind = "a core between faces" if self.height is not None else "repeated in space"
        return f"<WallCell {len(self.walls)} walls, {len(self.shells)} elements, {kind}>"

    # -- periodicity -----------------------------------------------------------------------

    def _fractions(self, points) -> np.ndarray:
        """The coordinates of points along the periods (and ``z`` between faces, in lengths)."""
        basis = self.periods if len(self.periods) == 3 else np.vstack([self.periods, [0, 0, 1.0]])
        return np.linalg.solve(basis.T, np.asarray(points, dtype=float).T).T

    def _periodic(self) -> None:
        nodes, d = self.nodes, len(self.periods)
        f = self._fractions(nodes)
        size = np.linalg.norm(self.periods, axis=1)
        wrapped = f.copy()
        wrapped[:, :d] -= np.floor(f[:, :d] + self._tol / size)
        #: the period from the node that each node follows to it (n x d, whole numbers)
        self._shift = np.rint(f[:, :d] - wrapped[:, :d])
        basis = self.periods if d == 3 else np.vstack([self.periods, [0, 0, 1.0]])
        places, self._index = _merged(wrapped @ basis, 4.0 * self._tol)
        self._places = places
        self.n_nodes = len(places)
        self._touching()

    def _touching(self) -> None:
        """Refuses walls that meet an image of another where they do not share its nodes."""
        d = len(self.periods)
        ranges = np.meshgrid(*[np.arange(-1, 2)] * d, indexing="ij")
        for k, wall in enumerate(self.walls):
            own = np.unique(self._index[self._model._wall_nodes[k]])
            others = np.setdiff1d(np.arange(self.n_nodes), own)
            if not len(others):
                continue
            images = np.column_stack([r.ravel() for r in ranges]) @ self.periods
            p = (self._places[others][:, None] + images).reshape(-1, 3)
            s, t, z = wall.coordinates(p)
            e1, e2 = (4.0 * self._tol / np.linalg.norm(v) for v in (wall.side_1, wall.side_2))
            on = (np.abs(z) < 4.0 * self._tol) & (s > -e1) & (s < 1 + e1)
            if np.any(on & (t > -e2) & (t < 1 + e2)):
                raise ValueError(
                    f"wall {self.names[k]!r}: another wall, or its image, touches it where they "
                    "do not share their nodes: the same divisions along their common line"
                )

    def _map(self, wave=None) -> sp.csr_matrix:
        """The degrees of freedom of all the nodes from those of the nodes that they follow, with
        the phase of a ``wave`` (in turns along each period)."""
        n = len(self.nodes)
        values = np.ones(n)
        if wave is not None and np.any(np.asarray(wave) != 0):
            turns = self._shift @ np.asarray(wave, dtype=float)
            values = np.exp(2j * math.pi * turns)
            if np.all(np.abs(values.imag) < 1e-12):
                values = np.rint(values.real)
        rows = np.arange(6 * n)
        cols = (6 * self._index[:, None] + np.arange(6)).ravel()
        return sp.csr_matrix((np.repeat(values, 6), (rows, cols)), shape=(6 * n, 6 * self.n_nodes))

    def _free(self, wave=None) -> np.ndarray:
        """The degrees of freedom of the followed nodes that are free."""
        held = np.zeros((self.n_nodes, 6), dtype=bool)
        if self.height is not None:
            z = self._places[:, 2]
            on = (z < self.nodes[:, 2].min() + 4 * self._tol) | (
                z > self.nodes[:, 2].max() - 4 * self._tol)  # fmt: skip
            held[on, : 6 if self.faces == "bonded" else 3] = True
        elif wave is None or not np.any(np.asarray(wave) != 0):
            held[0, :3] = True
        return np.flatnonzero(~held.ravel())

    def _macroscopic(self) -> None:
        """The displacements of the six macroscopic strains (n x 6 x 6)."""
        x = self.nodes - (0 if self.height is None else [0, 0, self.nodes[:, 2].min()])
        out = np.zeros((len(x), 6, 6))
        for c in range(3):
            out[:, c, c] = x[:, c]
        # the shears: the faces slide without tilting; in space, symmetric
        a = 1.0 if self.height is not None else 0.5
        out[:, 1, 3], out[:, 2, 3] = a * x[:, 2], (1 - a) * x[:, 1]
        out[:, 0, 4], out[:, 2, 4] = a * x[:, 2], (1 - a) * x[:, 0]
        out[:, 0, 5], out[:, 1, 5] = 0.5 * x[:, 1], 0.5 * x[:, 0]
        self._modes = out.reshape(-1, 6)

    # -- what the cell is ------------------------------------------------------------------

    def wall_of(self, element: int) -> str:
        """The name of the wall of an element."""
        return self.names[self.owner[element]]

    @property
    def mass(self) -> float:
        """The mass of the walls of a cell."""
        return float(sum(w.section.mass * w.area for w in self.walls))

    @property
    def density(self) -> float:
        """The mass of the walls per unit volume of the core."""
        return self.mass / self.volume

    @property
    def volume_fraction(self) -> float:
        """The volume of the walls over that of the cell (the thickness where they meet counted in
        each)."""
        return float(sum(w.section.thickness * w.area for w in self.walls)) / self.volume

    def repeated(self, *counts: int) -> WallCell:
        """The cell of ``counts`` cells along each period: for the paths whose buckles differ from
        a cell to the next."""
        counts = tuple(int(c) for c in counts)
        if len(counts) != len(self.periods) or min(counts) < 1:
            raise ValueError("repeated: a count for each period")
        walls = []
        for shift in np.ndindex(*counts):
            tag = "" if not any(shift) else " " + "-".join(str(s + 1) for s in shift)
            move = np.asarray(shift, dtype=float) @ self.periods
            for name, w in zip(self.names, self.walls, strict=True):
                walls.append(Wall(w.corner + move, w.side_1, w.side_2, w.section, w.divisions,
                                  name + tag, w.holes))  # fmt: skip
        return WallCell(walls, np.asarray(counts)[:, None] * self.periods, faces=self.faces)

    # -- stiffness -------------------------------------------------------------------------

    def _assembled(self, blocks) -> sp.csr_matrix:
        dofs = self.shells.dofs
        n = 6 * len(self.nodes)
        rows = np.repeat(dofs, 24, axis=1).ravel()
        cols = np.tile(dofs, (1, 24)).ravel()
        return sp.csr_matrix((blocks.ravel(), (rows, cols)), shape=(n, n))

    @cached_property
    def _linear(self) -> tuple[np.ndarray, np.ndarray]:
        """The stiffness, and the displacements of the six unit strains (6n x 6)."""
        k = self._assembled(self.shells.ke)
        p = self._map()[:, self._free()]
        reduced = (p.T @ k @ p).tocsc()
        try:
            lu = factorize(reduced)
        except ValueError as exc:
            message = "a wall is free to move: not held by the others nor the faces"
            raise ValueError(message) from exc
        v = lu.solve(-(p.T @ (k @ self._modes)))
        if not np.all(np.isfinite(v)):
            raise ValueError("a wall is free to move: not held by the others nor the faces")
        u = self._modes + p @ v
        c = u.T @ (k @ u) / self.volume
        return 0.5 * (c + c.T), u

    @property
    def stiffness(self) -> np.ndarray:
        """The stiffness of the core (6 x 6, :data:`COMPONENTS`), the walls straight."""
        return self._linear[0].copy()

    def moduli(self) -> dict[str, float]:
        """The moduli of the core: ``C33`` with the lateral strains held (a wide core between
        stiff faces), ``G23`` and ``G31`` in transverse shear, and, from the compliance, ``E3``
        with free lateral strains — and ``E1``, ``E2``, ``G12``, ``nu12``, those of a core whose
        faces stretch with it."""
        c = self._linear[0]
        s = np.linalg.pinv(c, rcond=1e-14)
        return {"C33": float(c[2, 2]), "G23": float(1 / s[3, 3]), "G31": float(1 / s[4, 4]),
                "E1": float(1 / s[0, 0]), "E2": float(1 / s[1, 1]), "E3": float(1 / s[2, 2]),
                "G12": float(1 / s[5, 5]), "nu12": float(-s[1, 0] / s[0, 0])}  # fmt: skip

    def _released(self, strain, free) -> np.ndarray:
        """The strain whose components ``free`` are those of zero stress."""
        e = _vector(strain)
        free = [COMPONENTS.index(c) for c in free]
        if free:
            if np.any(e[free] != 0):
                raise ValueError("free: components whose strain is not given")
            c = self._linear[0]
            e[free] = -np.linalg.solve(c[np.ix_(free, free)], c[free] @ e)
        return e

    def state(self, strain, free=()) -> CellState:
        """The linear state of a macroscopic ``strain`` (six components, or a mapping of some,
        the others zero: ``{"33": -0.01}``), the components ``free`` adjusting to zero stress."""
        e = self._released(strain, free)
        c, u = self._linear
        d = (u @ e).reshape(-1, 6)
        return CellState(self, e, c @ e, d, self.shells.resultants(d))

    # -- buckling --------------------------------------------------------------------------

    def buckling(self, strain, modes: int = 4, *, free=(), waves=None) -> CoreBuckling:
        """The ``modes`` lowest critical factors of a macroscopic ``strain`` (see
        :meth:`state`), over the ``waves``: the phase of the modes from a cell to the next along
        each period, in turns (None: all those of phases 0 and 0.5, the modes of two cells along
        each period)."""
        state = self.state(strain, free)
        k = self._assembled(self.shells.ke)
        kg = self._assembled(self.shells.geometric(state.resultants[:, :, :3]))
        d = len(self.periods)
        if waves is None:
            waves = [tuple(0.5 * j for j in i) for i in np.ndindex(*(2,) * d)]
        waves = np.atleast_2d(np.asarray(waves, dtype=float))
        if waves.shape[1] != d:
            raise ValueError("waves: a phase for each period")
        every = []
        for wave in waves:
            p = self._map(wave)[:, self._free(wave)]
            a, b = (p.conj().T @ m @ p for m in (k, kg))
            doubled = np.iscomplexobj(p)
            if doubled:  # a Hermitian matrix as a real one of twice its size, its modes twice
                a, b = (sp.bmat([[m.real, -m.imag], [m.imag, m.real]]) for m in (a, b))
            a, b = (sp.csc_matrix(m) for m in (a, b))
            factors, phi = _eigen(a, b, int(modes) * (2 if doubled else 1))
            if doubled:
                half = phi.shape[0] // 2
                phi = phi[:half] + 1j * phi[half:]
                factors, phi = factors[::2], phi[:, ::2]
            for f, q in zip(factors, phi.T, strict=True):
                u = (p @ q).reshape(-1, 6)
                every.append((float(f), wave, u / np.abs(u[:, :3]).max()))
        every.sort(key=lambda m: m[0])
        every = every[: int(modes)]
        return CoreBuckling(
            state,
            np.array([m[0] for m in every]),
            np.array([m[1] for m in every]).reshape(-1, d),
            np.array([m[2] for m in every]),
        )

    # -- beyond buckling -------------------------------------------------------------------

    def path(self, strain, steps=20, *, free=(), imperfection: float | None = None,
             initial=None, iterations: int = 200) -> CorePath:  # fmt: skip
        """The states of the cell up to a macroscopic ``strain`` (see the module and
        :meth:`state`), in equal ``steps`` or at given fractions of it. The walls start with a
        stress-free deflection, the first mode of the cell of amplitude ``imperfection`` (None:
        :data:`IMPERFECTION` of the thinnest wall; 0: none) or ``initial`` (n x 6)."""
        target = _vector(strain)
        loose = [COMPONENTS.index(c) for c in free]
        factors = np.asarray(steps, dtype=float)
        if factors.ndim == 0:
            factors = np.arange(1, int(steps) + 1) / int(steps)
        if not (len(factors) and factors[0] > 0 and np.all(np.diff(factors) > 0)):
            raise ValueError("steps: a number, or fractions of the strain that grow from above 0")
        if initial is None:
            thin = min(w.section.thickness for w in self.walls)
            size = IMPERFECTION * thin if imperfection is None else float(imperfection)
            if size > 0:
                first = self.buckling(strain, 1, free=free, waves=[(0.0,) * len(self.periods)])
                if len(first.factors):
                    initial = size * first.modes[0]
        elif imperfection is not None:
            raise ValueError("path: an imperfection or initial displacements")
        else:
            initial = np.asarray(initial, dtype=float).reshape(len(self.nodes), 6)
        p = self._map()[:, self._free()]
        w = sp.hstack([p, sp.csr_matrix(self._modes[:, loose])]).tocsr() if loose else p
        search = _Minimum(self, w, initial, iterations)
        y = np.zeros(w.shape[1])
        given = self._modes @ target
        rows = []
        last = 0.0
        for factor in factors:
            if last > 0:
                y = y * (factor / last) if len(rows) < 2 else y + (y - rows[-2][0]) * (
                    (factor - last) / (last - rows[-2][1]))  # fmt: skip
            start = None if not rows else rows[-1][0]
            y, state, jumps = search.found(given * factor, y, start)
            u = (given * factor + w @ y).reshape(-1, 6)
            e = target * factor
            if loose:
                e[loose] = y[-len(loose) :]
            forces = search.gathered(state.forces)
            sigma = self._modes.T @ forces / self.volume
            out = np.einsum("mk,mak->ma", self.shells.axes[:, 2], u[self.shells.quads][:, :, :3])
            # the deflection out of the plane of each wall, from that of its mean motion
            out = out - self._carried(u)
            rows.append((y, factor, e, sigma, state.energy.sum() / self.volume,
                         float(np.abs(out).max()), jumps, u))  # fmt: skip
            last = factor
        return CorePath(self, factors, np.array([r[2] for r in rows]),
                        np.array([r[3] for r in rows]), np.array([r[4] for r in rows]),
                        np.array([r[5] for r in rows]), np.array([r[6] for r in rows]),
                        np.array([r[7] for r in rows]), initial)  # fmt: skip

    def _carried(self, u) -> np.ndarray:
        """For each node of each element, the motion along the normal of the plane that fits
        that of its wall at the corners of the wall."""
        out = np.zeros((len(self.shells), 4))
        for k, wall in enumerate(self.walls):
            mine = self.owner == k
            own = np.unique(self.shells.quads[mine])
            s, t, _ = wall.coordinates(self.nodes[own])
            normal = u[own, :3] @ wall.normal
            ends = ((0, 0), (1, 0), (0, 1), (1, 1))
            corner = [int(np.argmin((s - a) ** 2 + (t - b) ** 2)) for a, b in ends]
            basis = np.column_stack([np.ones(4), s[corner], t[corner]])
            plane = np.linalg.lstsq(basis, normal[corner], rcond=None)[0]
            quads = self.shells.quads[mine]
            s, t, _ = wall.coordinates(self.nodes[quads.ravel()])
            out[mine] = (plane[0] + plane[1] * s + plane[2] * t).reshape(-1, 4)
        return out

    # -- failure ---------------------------------------------------------------------------

    def failure_indices(self, strains, modes=None, criterion: str | None = None,
                        away: float = 0.0):  # fmt: skip
        """For each element, the largest failure index of its plies under the membrane
        ``strains`` and curvatures at its points of integration (m x 4 x 6): the inverse of the
        factor of the stresses at which a ply fails, at its bottom and its top; the mode and the
        ply of each. ``modes``, ``criterion``, ``away``: see :meth:`CorePath.first_failure`."""
        words = None if modes is None else ((modes,) if isinstance(modes, str) else tuple(modes))
        m = len(self.shells)
        best = np.zeros(m)
        name = np.full(m, "", dtype=object)
        number = np.full(m, -1)
        known = False
        for k, wall in enumerate(self.walls):
            laminate = wall.section.laminate
            if laminate is None:
                continue
            known = True
            mine = np.flatnonzero((self.owner == k) & self._clear(away))
            e = np.asarray(strains)[mine].reshape(-1, 6)
            turn = laminate._rotations[0]
            for j, layer in enumerate(laminate.layers):
                for z in laminate.z[j : j + 2]:
                    stress = (e[:, :3] + z * e[:, 3:]) @ laminate._qstack[j].T @ turn[j].T
                    for mode, ratio in mode_ratios(layer.ply, stress, criterion).items():
                        if words is not None and not any(word in mode for word in words):
                            continue
                        index = (1.0 / ratio).reshape(-1, 4).max(axis=1)
                        more = index > best[mine]
                        at = mine[more]
                        best[at], name[at], number[at] = index[more], mode, j
        if not known:
            raise ValueError("failure of the plies: walls of laminates, whose plies have strengths")
        return best, name, number

    def _clear(self, away: float) -> np.ndarray:
        """Whether the centre of each element is at least ``away`` from the edges of its wall
        and of its holes."""
        out = np.ones(len(self.shells), dtype=bool)
        if away <= 0:
            return out
        for k, wall in enumerate(self.walls):
            mine = np.flatnonzero(self.owner == k)
            centres = self.shells.centres[mine]
            s, t, _ = wall.coordinates(centres)
            area = np.linalg.norm(np.cross(wall.side_1, wall.side_2))
            across = area / np.linalg.norm(wall.side_2), area / np.linalg.norm(wall.side_1)
            r = np.minimum(np.minimum(s, 1 - s) * across[0], np.minimum(t, 1 - t) * across[1])
            for u, v, d in wall.holes:
                r = np.minimum(r, np.linalg.norm(centres - wall.points(u, v), axis=1) - 0.5 * d)
            out[mine] = r >= away * (1.0 - 1e-9)
        return out


class _Minimum:
    """The minima of the elastic energy of a cell under given macroscopic strains: Newton's
    method with a search along each correction, a share of the linear stiffness added until the
    matrix is positive; a stationary state that is no minimum is left along its softest
    direction."""

    def __init__(self, cell: WallCell, w, initial, iterations: int) -> None:
        self.cell, self.w, self.initial = cell, w, initial
        self.iterations = int(iterations)
        k = cell._assembled(cell.shells.ke)
        self.linear = (w.T @ k @ w).tocsc()
        self.thin = min(wall.section.thickness for wall in cell.walls)

    def gathered(self, forces) -> np.ndarray:
        """The forces of the nodes from those of the elements."""
        dofs = self.cell.shells.dofs
        return np.bincount(dofs.ravel(), forces.ravel(), minlength=6 * len(self.cell.nodes))

    def _at(self, given, y, tangent: bool = True):
        u = (given + self.w @ y).reshape(-1, 6)
        return self.cell.shells.large(u, self.initial, tangent=tangent)

    def _energy(self, given, y) -> float:
        return float(self._at(given, y, tangent=False).energy.sum())

    def _factors(self, k, share: float):
        """The factors of ``k`` plus the least share of the linear stiffness that makes it
        positive, sought from ``share``."""
        while True:
            try:
                lu = SymmetricFactors(k + share * self.linear if share else k)
                if lu.negative == 0:
                    return lu, share
            except RuntimeError:  # a singular matrix
                pass
            share = max(4.0 * share, 1e-3)
            if share > 1e6:
                raise RuntimeError("path: no positive stiffness found")

    def found(self, given, y, start=None):
        """The minimum next to ``y`` (or to ``start``, if its energy is lower), its state and how
        many unstable states were left."""
        if start is not None and self._energy(given, start) < self._energy(given, y):
            y = start
        jumps, share = 0, 0.0
        state = self._at(given, y)
        energy = float(state.energy.sum())
        for _ in range(self.iterations):
            r = self.w.T @ self.gathered(state.forces)
            k = (self.w.T @ self.cell._assembled(state.tangent) @ self.w).tocsc()
            lu, share = self._factors(k, 0.0 if share < 1e-2 else 0.25 * share)
            step = -lu.solve(r)
            gain = -float(r @ step)
            if gain <= TOLERANCE * max(energy, 1e-300):
                if share == 0.0:
                    return y, state, jumps
                jumps += 1
                y, state, energy = self._left(given, y, energy, lu)
                continue
            length = 1.0
            while True:
                trial = y + length * step
                state = self._at(given, trial)
                value = float(state.energy.sum())
                if value <= energy - 1e-4 * length * gain + 1e-13 * energy:
                    break
                length *= 0.5
                if length < 1e-8:
                    raise RuntimeError("path: the energy no longer decreases")
            y, energy = trial, value
            if length == 1.0:
                share *= 0.25
        raise RuntimeError(f"path: no equilibrium in {self.iterations} iterations")

    def _left(self, given, y, energy: float, lu):
        """A state of lower energy along the softest direction of an unstable one."""
        x = np.random.default_rng(0).standard_normal(len(y))
        for _ in range(8):
            x = lu.solve(self.linear @ x)
            x /= np.abs(x).max()
        moved = np.abs((self.w @ x).reshape(-1, 6)[:, :3]).max()
        x *= 0.02 * self.thin / moved
        best, value = y, energy
        for sign in (1.0, -1.0):
            length = sign
            for _ in range(12):
                now = self._energy(given, y + length * x)
                if now >= value:
                    break
                best, value = y + length * x, now
                length *= 2.0
        if best is y:  # (the curvature too weak to see: a small step along it)
            best = y + 0.1 * x
        state = self._at(given, best)
        return best, state, float(state.energy.sum())


# -- common cores ------------------------------------------------------------------------------


def prismatic_core(segments, periods, height: float, sections, size: float, *, holes=None,
                   names=None, faces: str = "bonded") -> WallCell:  # fmt: skip
    """A core of prisms along ``z``: a wall on each of the ``segments`` of its plane (k x 2 x 2:
    their two ends), which meet only at their ends, here or one period away; ``sections``: that of
    the walls, or one for each (:func:`~morphogen.shells.elements.plate_section`; the angles of
    the plies from ``z``, the plies along ``z ×`` the segment). Elements of about ``size``.
    ``holes``: for each wall, the diameter of a hole in its middle (0: none), or the holes ``(t,
    s, diameter)`` at the fraction ``t`` of its height and ``s`` of its length."""
    segments = np.asarray(segments, dtype=float).reshape(-1, 2, 2)
    k = len(segments)
    if not (height > 0 and size > 0):
        raise ValueError("a core: a positive height and a positive size of elements")
    sections = list(sections) if isinstance(sections, (list, tuple)) else [sections] * k
    holes = [0.0] * k if holes is None else list(holes)
    names = [f"wall {i + 1}" for i in range(k)] if names is None else list(names)
    if not len(sections) == len(holes) == len(names) == k:
        raise ValueError("a core: one section, hole and name for each wall")
    walls = []
    up = np.array([0.0, 0.0, float(height)])
    for (a, b), section, hole, name in zip(segments, sections, holes, names, strict=True):
        if np.ndim(hole) == 0:
            hole = ((0.5, 0.5, float(hole)),) if hole > 0 else ()
        side = np.append(b - a, 0.0)
        cuts = (_cuts(height, size), max(2, _cuts(float(np.linalg.norm(side)), size)))
        walls.append(Wall([*a, 0.0], up, side, plate_section(section), cuts, name, hole))
    return WallCell(walls, periods, faces=faces)


def honeycomb_core(cell_size: float, height: float, section, size: float, *, ribbon="glued",
                   cell_angle: float = 30.0, length_ratio: float = 1.0, hole: float = 0.0,
                   hole_walls: str = "inclined", faces: str = "bonded") -> WallCell:  # fmt: skip
    """A honeycomb between two faces, the cells and axes of the model ``honeycomb``
    (:class:`~morphogen.models.honeycomb.Honeycomb`): hexagons ``cell_size`` wide along ``x``
    (the direction ``W``), ribbons along ``y`` (``L``), inclined walls of ``section`` at
    ``cell_angle`` degrees from ``x``. ``ribbon``: the walls along the ribbons, ``"glued"`` for
    two sheets one on the other (:func:`~morphogen.shells.elements.glued`), or a section;
    ``length_ratio``: their length over that of the inclined ones; ``hole``: the diameter of the
    hole in the middle of the walls, ``hole_walls`` those that have one (``inclined`` or
    ``all``)."""
    if hole_walls not in ("inclined", "all"):
        raise ValueError("hole_walls: inclined or all")
    if not (cell_size > 0 and 0.0 <= cell_angle <= 85.0 and length_ratio > 0):
        raise ValueError("a honeycomb: positive sizes and an angle from 0 to 85 degrees")
    sheet = plate_section(section)
    double = glued(sheet, sheet) if isinstance(ribbon, str) and ribbon == "glued" else ribbon
    angle = math.radians(cell_angle)
    w = float(cell_size)
    length = 0.5 * w / math.cos(angle)
    rise, b = length * math.sin(angle), length_ratio * length
    segments = [[[0, 0], [0, b]], [[0, b], [0.5 * w, b + rise]], [[0, b], [-0.5 * w, b + rise]]]
    return prismatic_core(segments, [[w, 0.0], [0.5 * w, b + rise]], height,
                          [double, sheet, sheet], size,
                          holes=[hole if hole_walls == "all" else 0.0, hole, hole],
                          names=["ribbon", "inclined 1", "inclined 2"], faces=faces)  # fmt: skip


def folded_core(half_width: float, length: float, height: float, section, size: float, *,
                shift: float = 0.0, hole: float = 0.0,
                faces: str = "bonded") -> WallCell:  # fmt: skip
    """A sheet folded between two faces: the parallelograms of Miura's fold, whose ridges run
    along ``y`` in zigzag (``shift`` along ``x`` every ``length`` along ``y``; 0: a corrugated
    core), ``half_width`` from a ridge to a valley along ``x``, ``height`` between them.
    The angles of the plies are counted from the line from a ridge to a valley, the normal of
    the sheet up. ``hole``: the diameter of a hole in the middle of each facet."""
    a, b, h, v = float(half_width), float(length), float(height), float(shift)
    if not (a > 0 and b > 0 and h > 0 and size > 0):
        raise ValueError("a folded core: positive sizes")
    section = plate_section(section)
    holes = ((0.5, 0.5, float(hole)),) if hole > 0 else ()
    walls = []
    n1, n2 = _cuts(math.hypot(a, h), size), _cuts(math.hypot(b, v), size)
    for j in range(2 if v else 1):
        for i in range(2):  # from the valley up, then down
            corner = [i * a + (v if j else 0.0), j * b, h * i]
            side_1, side_2 = [a, 0.0, h * (1 - 2 * i)], [-v if j else v, b, 0.0]
            walls.append(Wall(corner, side_1, side_2, section, (n1, n2),
                              f"facet {2 * j + i + 1}", holes))  # fmt: skip
    return WallCell(walls, [[2 * a, 0.0], [0.0, b * (2 if v else 1)]], faces=faces)


def plate_cell(size_cell: float, section, size: float, *, cell: str = "cubic") -> WallCell:
    """The cell of a plate lattice (the model ``plate_lattice``) that repeats in space, its
    plates of ``section`` in elements of about ``size``: ``cubic``, the plates {100} a distance
    ``size_cell`` apart; ``fcc``, the plates {111} of the cubic cell of edge ``size_cell`` (the
    octet plates)."""
    a = float(size_cell)
    if not (a > 0 and size > 0):
        raise ValueError("a plate lattice: positive sizes")
    if cell == "cubic":
        e = a * np.eye(3)
        n = _cuts(a, size)
        walls = [Wall(np.zeros(3), e[i], e[(i + 1) % 3], section, (n, n), name)
                 for i, name in enumerate(("z", "x", "y"))]  # fmt: skip
        return WallCell(walls, e)
    if cell == "fcc":
        e = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
        n = _cuts(a / math.sqrt(2.0), size)
        walls = [Wall(np.zeros(3), e[i], e[(i + 1) % 3], section, (n, n), f"plate {i + 1}")
                 for i in range(3)]  # fmt: skip
        walls.append(Wall(e[0], e[1] - e[0], e[2] - e[0], section, (n, n), "plate 4"))
        return WallCell(walls, e)
    raise ValueError("cell: cubic or fcc (others: WallCell, from their walls)")
