"""Layouts of trusses: the pin-jointed truss of least volume that carries given loads,
chosen among the bars of a ground structure by linear programming, for parts and for
periodic cells (theory notes §343).

**The ground structure** (:class:`GroundStructure`). Nodes and the candidate bars
between them: :func:`ground_structure` builds the nodes of a grid of a box in two or
three dimensions and the bars of every pair of nodes at most ``level`` steps apart along
each axis; :func:`ground_structure_of` takes any set of nodes. A bar that another node
lies on is left out: the chain of shorter bars along the same line does what it does,
for the same volume. In a periodic box (a cell) a bar joins a node to the image of
another node (or of itself) ``shifts`` periods away.

**Plastic design** (Dorn, Gomory & Greenberg 1964). A bar ``i`` of length ``L_i`` and
area ``a_i`` carries an axial force ``q_i`` (tension positive) within its strengths,
``−σ_C a_i ≤ q_i ≤ σ_T a_i``. The least volume ``V = min Σ L_i a_i`` of the bars in
equilibrium with the loads ``f^c`` of every load case ``c`` at the free degrees of
freedom, ``B q^c = f^c`` (the supports remove their rows), is a linear program, solved by
HiGHS (Huangfu & Hall 2018; :func:`scipy.optimize.linprog`); for one load case it is
written with ``q = q⁺ − q⁻``, ``V = min Σ L_i (q⁺_i/σ_T + q⁻_i/σ_C)``. Its duals are the
virtual displacements ``u^c`` of the nodes (zero at the supports): ``V = Σ_c f^c · u^c``,
and the virtual strains of the bars, ``ε_i^c = (u_j^c − u_i^c) · t_i / L_i``, keep
``Σ_c max(σ_T ε_i^c, −σ_C ε_i^c) ≤ 1`` on every bar of the ground structure (He, Gilbert &
Song 2019, Appendix A); for one load case, ``−1/σ_C ≤ ε ≤ 1/σ_T``, reached on the bars in
compression and in tension: for equal strengths, Michell's condition (1904), ``|ε| ≤ 1/σ_0``
(Lewiński, Zhou & Rozvany 1994, eqs 43 and 44).

**Member adding** (Gilbert & Tyas 2003; He, Gilbert & Song 2019). The program is solved
on the bars between near neighbours first; the virtual strains of the bars left out are
computed from its duals, those beyond their limits (by more than ``tolerance``) are added,
the most violated first, as many as eq. 7 of He et al. allows, and the program is solved
again, until no bar of the ground structure is violated: its least volume is then that
of the whole ground structure (within the factor ``1 + tolerance``). These programs are
solved by the interior point method of HiGHS (IPX; Schork & Gondzio 2020) without its
crossover to a vertex, whose duals are central among the optimal duals: at a vertex of a
degenerate program the duals are others, which violate bars that the optimum does not
need, and the adding drags on (on the cantilever of 40 x 20 divisions of He et al., 8
programs against 26 to 35). The program of the bars added is then solved once more for a
vertex (``method``): the members at their limits, the duals kept central.

**Units.** HiGHS compares its numbers with absolute tolerances (1e-10 here, its smallest). The
programs are given to it in units of their own: the length of the bars between the nearest
neighbours (the step of a grid), the larger of the two strengths and the largest force of the
loads (in a cell, that of the largest stress on the share of a node), the rows of each load
case in the largest force of its own. They are then the same, to the round-off, whatever the
units of the lengths, forces and strengths given, in which their solutions are given back.
HiGHS leaves out the coefficients below 1e-9: under several load cases, a strength that small
beside the other is none, the bars ties alone, or struts. The virtual displacements of a load
case less than a millionth of the largest are approximate, its areas and forces are not.

**Periodic cells** (:func:`cell_layout`). The nodes lie in a periodic box of volume ``Y``
(an area in the plane), every node in equilibrium, and the forces of the bars carry the
macroscopic stresses ``Σ^c = (1/Y) Σ_i q_i^c L_i t_i ⊗ t_i``. The least relative density
``ρ = min (1/Y) Σ_i L_i a_i`` has for duals a virtual macroscopic strain ``E^c`` and
periodic displacements ``w^c``: ``ρ = Σ_c Σ^c : E^c``, and the virtual strain of a bar is
``t_i · E^c t_i + (w_j^c − w_i^c) · t_i / L_i``. For one stress of principal values
``σ_k``, the strain ``E = Σ_k e_k n_k ⊗ n_k``, ``e_k = 1/σ_T`` where ``σ_k > 0`` and
``−1/σ_C`` where ``σ_k < 0``, is admissible for every bar, whatever its direction, so that
``ρ ≥ Σ_k max(σ_k/σ_T, −σ_k/σ_C)`` (:func:`least_density`), reached by bars along the
principal directions.

**Outputs** (:class:`TrussLayout`). The areas and forces of the bars, the volume or
density, the duals and the history of the member adding; the members of a part as a
:class:`~morphogen.lattices.structure.LatticeStructure` (struts of radius ``√(a/π)``, for
the frames of beams of :mod:`morphogen.lattices.analysis`, voxels and 3MF files), those
of a cell as a :class:`~morphogen.design.frames.Framework` (for the periodic frames of
:mod:`morphogen.homogenization.frames` and their effective stiffness), and a figure.
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field
from itertools import product

import numpy as np
import scipy.sparse as sp
from scipy.optimize import OptimizeWarning, linprog
from scipy.spatial import cKDTree

from morphogen._utils import as_integer, check_positive

#: The share ``α = β`` of eq. 7 of He, Gilbert & Song (2019): an iteration adds ``α`` of
#: the violated bars, or ``α β`` of the bars left out, the fewer of the two, or all the
#: violated bars when they are fewer still
ADDING = 0.05
#: The relative excess of the virtual strain of a bar over its limit from which the bar
#: is added to the program
TOLERANCE = 1e-6
#: The largest number of programs solved by the member adding
ITERATIONS = 500
#: The bars whose virtual strains are computed at once
CHUNK = 1 << 19
#: The members of a layout: the bars of area above this fraction of the largest
THRESHOLD = 1e-3
#: The solvers of :func:`scipy.optimize.linprog` for the vertices of the programs (HiGHS:
#: its interior point and its crossover to a vertex, its dual simplex, or its choice)
METHODS = ("highs-ipm", "highs-ds", "highs")
#: The difference of the unit vectors of two bars from a node below which they are
#: collinear (:func:`ground_structure_of`)
COLLINEAR = 1e-9
#: The distance of two nodes below which they coincide, relative to the largest of their
#: coordinates: the round-off of a node computed in two ways, or read in another unit
_COINCIDENT = 1e-12
#: The largest factor on the rows of a load case that brings its loads to the size of those of
#: the largest one: much larger coefficients make HiGHS fail
_CASES = 1e9
#: The tolerances of HiGHS (its smallest) on the programs, whose numbers are of the order of one
_TOLERANCES = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}
#: The Voigt order of the stresses and strains: ``11, 22, 12`` in the plane, morphoGen's
#: ``11, 22, 33, 23, 31, 12`` in space
VOIGT = {2: ((0, 0), (1, 1), (0, 1)), 3: ((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1))}


# -- the ground structure -----------------------------------------------------------------------


@dataclass
class GroundStructure:
    """The candidate bars of a layout (see the module): ``nodes`` (n x d, d = 2 or 3),
    ``bars`` (node pairs, m x 2), their ``shifts`` (m x d integers: the second end of a bar
    is the image of its node ``shifts`` periods away; zeros for a part), the ``periods`` of
    the cell (d lengths; None for a part) and the ``spacing`` of the grid (None for nodes
    given)."""

    nodes: np.ndarray
    bars: np.ndarray
    shifts: np.ndarray | None = None
    periods: np.ndarray | None = None
    spacing: float | None = None
    _vectors: np.ndarray = field(init=False, repr=False)
    _lengths: np.ndarray = field(init=False, repr=False)
    _directions: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.nodes = np.asarray(self.nodes, dtype=float)
        if self.nodes.ndim != 2 or self.nodes.shape[1] not in (2, 3) or not len(self.nodes):
            raise ValueError("ground structure: nodes of two or three coordinates (n x d)")
        if not np.all(np.isfinite(self.nodes)):
            raise ValueError("ground structure: finite coordinates of the nodes")
        d = self.nodes.shape[1]
        self.bars = _integers(self.bars, "bars").reshape(-1, 2)
        m = len(self.bars)
        if m and (self.bars.min() < 0 or self.bars.max() >= len(self.nodes)):
            raise ValueError("ground structure: bars of indices of the nodes")
        if self.periods is not None:
            self.periods = np.asarray(self.periods, dtype=float).reshape(-1)
            if self.periods.shape != (d,) or not np.all(self.periods > 0):
                raise ValueError(f"ground structure: {d} positive periods of the cell")
        if self.shifts is None:
            self.shifts = np.zeros((m, d), dtype=np.int64)
        self.shifts = _integers(self.shifts, "shifts").reshape(m, d)
        if self.periods is None and np.any(self.shifts):
            raise ValueError("ground structure: shifts of bars without the periods of a cell")
        vectors = self.nodes[self.bars[:, 1]] - self.nodes[self.bars[:, 0]]
        if self.periods is not None:
            vectors = vectors + self.shifts * self.periods
        lengths = np.linalg.norm(vectors, axis=1)
        if np.any(_coincide(self.nodes, lengths)):
            raise ValueError("ground structure: bars of zero length")
        self._vectors = vectors
        self._lengths = lengths
        self._directions = vectors / lengths[:, None]

    @property
    def dimension(self) -> int:
        return int(self.nodes.shape[1])

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_bars(self) -> int:
        return len(self.bars)

    @property
    def periodic(self) -> bool:
        return self.periods is not None

    @property
    def volume(self) -> float:
        """The volume of the cell (its area in the plane); that of the box of the nodes of
        a part."""
        if self.periods is not None:
            return float(np.prod(self.periods))
        return float(np.prod(np.ptp(self.nodes, axis=0)))

    def vectors(self) -> np.ndarray:
        """The vector of each bar, from its first node to its second (across the faces of a
        cell)."""
        return self._vectors

    def lengths(self) -> np.ndarray:
        return self._lengths

    def directions(self) -> np.ndarray:
        """The unit vector of each bar."""
        return self._directions

    def _near(self) -> float:
        """The length of the bars between the nearest neighbours: the median, over the nodes,
        of that of the shortest bar of a node (on a grid, its smallest step; 0 without
        bars)."""
        shortest = np.full(self.n_nodes, np.inf)
        np.minimum.at(shortest, self.bars[:, 0], self._lengths)
        np.minimum.at(shortest, self.bars[:, 1], self._lengths)
        finite = shortest[np.isfinite(shortest)]
        return float(np.median(finite)) if len(finite) else 0.0

    def neighbours(self, factor: float = 1.0) -> np.ndarray:
        """The bars between near neighbours (a mask): those no longer than ``factor`` times
        ``√d`` times the median, over the nodes, of the length of the shortest bar of a node
        (on a grid, its sides and the diagonals of its squares or cubes)."""
        reach = float(factor) * math.sqrt(self.dimension) * self._near()
        return self._lengths <= reach * (1.0 + 1e-9)

    def subset(self, keep) -> GroundStructure:
        """The ground structure of some of its bars (the same nodes)."""
        keep = np.asarray(keep)
        return GroundStructure(
            self.nodes, self.bars[keep], self.shifts[keep], self.periods, self.spacing
        )

    def positions(self) -> np.ndarray:
        """The nodes in three coordinates (z = 0 in the plane)."""
        if self.dimension == 3:
            return self.nodes
        return np.column_stack([self.nodes, np.zeros(self.n_nodes)])

    def summary(self) -> dict:
        out = {
            "dimension": self.dimension,
            "nodes": self.n_nodes,
            "bars": self.n_bars,
            "periodic": self.periodic,
        }
        if self.n_bars:
            out["length"] = [float(self._lengths.min()), float(self._lengths.max())]
        if self.periods is not None:
            out["periods"] = self.periods.tolist()
        return out


def _integers(values, name: str) -> np.ndarray:
    """``values`` as integers, refused if one is none (cut, it would be another index)."""
    v = np.asarray(values)
    if v.dtype.kind not in "iu":
        v = v.astype(float)
        if not np.all(np.isfinite(v) & (np.rint(v) == v)):
            raise ValueError(f"ground structure: {name} of integers")
    return v.astype(np.int64, copy=False)


def _coincide(nodes: np.ndarray, distances: np.ndarray) -> np.ndarray:
    """Whether ``distances`` between ``nodes`` are zero, to the round-off of these."""
    return distances <= _COINCIDENT * np.abs(nodes).max()


def _offsets(reach) -> np.ndarray:
    """The integer offsets of at most ``reach`` steps along each axis, not zero, of
    greatest common divisor 1 (no grid point between their ends), one of each pair ``±o``
    (the first non-zero component positive)."""
    ranges = [np.arange(-int(r), int(r) + 1) for r in reach]
    o = np.array(list(product(*ranges)), dtype=np.int64).reshape(-1, len(reach))
    nonzero = np.any(o != 0, axis=1)
    o = o[nonzero]
    first = o[np.arange(len(o)), np.argmax(o != 0, axis=1)]
    o = o[first > 0]
    return o[np.gcd.reduce(np.abs(o), axis=1) == 1]


def ground_structure(
    size,
    divisions,
    *,
    origin=None,
    level: int | None = None,
    periodic: bool = False,
) -> GroundStructure:
    """The ground structure of a grid of a box (see the module): ``divisions`` steps along
    each of its two or three axes, the box ``size`` along them (one length or one per axis)
    from ``origin`` (zero by default), and the bars of every pair of nodes at most ``level``
    steps apart along each axis (None: all the pairs; 1: the sides and diagonals of the
    squares or cubes of the grid), no node of the grid on them. ``periodic``: the box is a
    cell (``divisions`` nodes along each axis, its upper faces those of its lower faces),
    the bars join each node to the images of the nodes ``level`` steps away at most (by
    default the divisions: a period along each axis)."""
    n = [as_integer(v, "divisions") for v in np.ravel(divisions).tolist()]
    n = np.array(n, dtype=np.int64)
    d = len(n)
    if d not in (2, 3) or np.any(n < 1):
        raise ValueError("ground_structure: two or three divisions, each at least 1")
    size = np.broadcast_to(np.asarray(size, dtype=float), (d,)).copy()
    if not np.all(np.isfinite(size)) or np.any(size <= 0):
        raise ValueError(f"ground_structure: a positive size (one or {d} lengths)")
    origin = np.zeros(d) if origin is None else np.asarray(origin, dtype=float).reshape(-1)
    if origin.shape != (d,):
        raise ValueError(f"ground_structure: an origin of {d} coordinates")
    level = None if level is None else as_integer(level, "level")
    if level is not None and level < 1:
        raise ValueError("ground_structure: a level of at least 1 (or None: all the pairs)")
    step = size / n
    counts = n if periodic else n + 1
    grid = np.indices(counts).reshape(d, -1).T  # C order: the last axis fastest
    nodes = origin + grid * step
    index = np.arange(len(grid)).reshape(tuple(counts))
    if periodic:
        reach = n if level is None else np.full(d, level)
    else:
        reach = n if level is None else np.minimum(n, level)
    bars, shifts = [], []
    for o in _offsets(reach):
        if periodic:
            target = grid + o
            shift = np.floor_divide(target, counts)
            wrapped = target - shift * counts
            flat = np.ravel_multi_index(wrapped.T, tuple(counts))
            bars.append(np.column_stack([np.arange(len(grid)), flat]))
            shifts.append(shift)
        else:
            src = tuple(
                slice(max(0, -int(k)), int(c) - max(0, int(k)))
                for k, c in zip(o, counts, strict=True)
            )
            dst = tuple(
                slice(max(0, int(k)), int(c) - max(0, -int(k)))
                for k, c in zip(o, counts, strict=True)
            )
            bars.append(np.column_stack([index[src].ravel(), index[dst].ravel()]))
    if not bars:
        raise ValueError("ground_structure: no bar (a grid of one node)")
    bars = np.vstack(bars)
    if periodic:
        out = GroundStructure(nodes, bars, np.vstack(shifts), size, float(step.min()))
    else:
        out = GroundStructure(nodes, bars, None, None, float(step.min()))
    return out


def _uncrossed(source, vectors, lengths, tolerance: float) -> np.ndarray:
    """For each oriented bar (from ``source``, along ``vectors``), whether it is the
    shortest of the bars from its node along its direction (no node on it)."""
    unit = vectors / lengths[:, None]
    key = np.rint(unit / tolerance).astype(np.int64)
    order = np.lexsort((lengths, *key.T[::-1], source))
    k = key[order]
    s = source[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = (s[1:] != s[:-1]) | np.any(k[1:] != k[:-1], axis=1)
    out = np.zeros(len(order), dtype=bool)
    out[order] = first
    return out


def ground_structure_of(
    nodes,
    *,
    radius: float | None = None,
    periods=None,
    tolerance: float = COLLINEAR,
) -> GroundStructure:
    """The ground structure of any set of ``nodes`` (n x 2 or n x 3): the bars of every
    pair of nodes within ``radius`` (None: all the pairs of a part) that no other node lies
    on (two bars from a node along directions within ``tolerance`` of each other are
    collinear: the longer is left out). With the ``periods`` of a cell, the nodes lie in
    it and the bars join each node to the images of the nodes within ``radius``
    (required)."""
    p = np.asarray(nodes, dtype=float)
    if p.ndim != 2 or p.shape[1] not in (2, 3) or len(p) < 2:
        raise ValueError("ground_structure_of: at least two nodes of two or three coordinates")
    d = p.shape[1]
    if radius is not None:  # (a distance equal to it is within it, whatever its round-off)
        radius = check_positive(radius, "radius") * (1.0 + 1e-9)
    if periods is None:
        if radius is None:
            i, j = np.triu_indices(len(p), k=1)
            pairs = np.column_stack([i, j])
        else:
            pairs = cKDTree(p).query_pairs(radius, output_type="ndarray")
        if not len(pairs):
            raise ValueError("ground_structure_of: no pair of nodes within the radius")
        shift = np.zeros((len(pairs), d), dtype=np.int64)
    else:
        if radius is None:
            raise ValueError("ground_structure_of: a radius for the bars of a cell")
        periods = np.asarray(periods, dtype=float).reshape(-1)
        if periods.shape != (d,) or np.any(periods <= 0):
            raise ValueError(f"ground_structure_of: {d} positive periods")
        if np.any(p < 0) or np.any(p >= periods):
            raise ValueError("ground_structure_of: the nodes of a cell inside it, [0, period)")
        reach = np.ceil(radius / periods).astype(np.int64)
        images = np.array(list(product(*[range(-k, k + 1) for k in reach])), dtype=np.int64)
        points = (p[None, :, :] + images[:, None, :] * periods).reshape(-1, d)
        owner = np.tile(np.arange(len(p)), len(images))
        image_of = np.repeat(np.arange(len(images)), len(p))
        near = cKDTree(points).query_ball_point(p, radius)
        src = np.repeat(np.arange(len(p)), [len(x) for x in near])
        hit = np.concatenate([np.asarray(x, dtype=np.int64) for x in near])
        q, s = owner[hit], images[image_of[hit]]
        keep = ~((q == src) & np.all(s == 0, axis=1))
        src, q, s = src[keep], q[keep], s[keep]
        # each bar once: p < q, or p = q with the first non-zero shift positive
        first = s[np.arange(len(s)), np.argmax(s != 0, axis=1)]
        canonical = (src < q) | ((src == q) & (first > 0))
        pairs = np.column_stack([src[canonical], q[canonical]])
        shift = s[canonical]
        if not len(pairs):
            raise ValueError("ground_structure_of: no pair of nodes within the radius")
    vectors = p[pairs[:, 1]] - p[pairs[:, 0]]
    if periods is not None:
        vectors = vectors + shift * periods
    lengths = np.linalg.norm(vectors, axis=1)
    if np.any(_coincide(p, lengths)):
        raise ValueError("ground_structure_of: nodes that coincide")
    m = len(pairs)
    source = np.concatenate([pairs[:, 0], pairs[:, 1]])
    both = _uncrossed(source, np.vstack([vectors, -vectors]), np.tile(lengths, 2), tolerance)
    keep = both[:m] & both[m:]
    return GroundStructure(p, pairs[keep], shift[keep], periods, None)


# -- supports, loads and stresses ---------------------------------------------------------------


class _Selectable:
    """The nodes and bars of a ground structure as the selections of
    :mod:`morphogen.lattices.conditions` read them."""

    def __init__(self, ground: GroundStructure):
        self.nodes = ground.positions()
        self.struts = ground.bars


def _conditions(specs):
    from morphogen.lattices.conditions import loads_of

    return loads_of(specs)


def _fixed_dofs(ground: GroundStructure, supports) -> np.ndarray:
    """The fixed degrees of freedom (n x d) of conditions ``fixed`` (their translations;
    ``pinned`` holds them all) or of a mask."""
    n, d = ground.n_nodes, ground.dimension
    if supports is None:
        return np.zeros((n, d), dtype=bool)
    if isinstance(supports, np.ndarray) and supports.dtype == bool:
        mask = supports.reshape(n, -1) if supports.size in (n, n * d) else None
        if mask is None:
            raise ValueError(f"supports: a mask of the nodes ({n}) or of their dofs ({n} x {d})")
        return np.repeat(mask, d, axis=1) if mask.shape[1] == 1 else mask.copy()
    fixed = np.zeros((n, d), dtype=bool)
    where = _Selectable(ground)
    for load in _conditions(supports):
        if load.kind != "fixed":
            raise ValueError(
                f"supports: conditions fixed or pinned (their translations), not {load.kind}"
            )
        nodes = load.where.select(where)
        if not len(nodes):
            raise ValueError(f"supports: {load.where.describe()} selects no node")
        components = [c for c in load.components if c < d]
        fixed[np.ix_(nodes, components)] = True
    return fixed


def _case_forces(ground: GroundStructure, specs) -> np.ndarray:
    """The nodal forces (n x d) of the conditions ``force`` of one load case."""
    n, d = ground.n_nodes, ground.dimension
    out = np.zeros((n, d))
    where = _Selectable(ground)
    for load in _conditions(specs):
        if load.kind != "force":
            raise ValueError(f"loads: conditions force, not {load.kind} (supports apart)")
        value = np.asarray(load.value, dtype=float)
        if d == 2 and value[2] != 0:
            raise ValueError("loads: forces in the plane of the ground structure (z = 0)")
        nodes = load.where.select(where)
        if not len(nodes):
            raise ValueError(f"loads: {load.where.describe()} selects no node")
        share = 1.0 if load.per_node else 1.0 / len(nodes)
        np.add.at(out, nodes, share * value[:d])
    return out


def _load_cases(ground: GroundStructure, loads) -> np.ndarray:
    """The nodal forces of each load case (cases x n x d): an array (n x d or cases x n x
    d), the conditions of one case, or a list of the conditions of each."""
    n, d = ground.n_nodes, ground.dimension
    if isinstance(loads, (list, tuple)) and loads and all(isinstance(x, np.ndarray) for x in loads):
        loads = np.array(loads, dtype=float)
    if isinstance(loads, np.ndarray) and loads.dtype.kind in "fi":
        arr = np.asarray(loads, dtype=float)
        if arr.shape == (n, d):
            arr = arr[None]
        if arr.ndim != 3 or arr.shape[1:] != (n, d):
            raise ValueError(f"loads: nodal forces of {n} x {d}, or cases x {n} x {d}")
        cases = arr
    else:
        if loads is None:
            raise ValueError("loads: the forces of at least one load case")
        items = [loads] if not isinstance(loads, (list, tuple)) else list(loads)
        several = bool(items) and all(isinstance(x, (list, tuple)) for x in items)
        cases = np.array([_case_forces(ground, c) for c in (items if several else [items])])
    if not len(cases) or not np.all(np.isfinite(cases)):
        raise ValueError("loads: finite forces of at least one load case")
    if np.any(~np.any(cases.reshape(len(cases), -1) != 0, axis=1)):
        raise ValueError("loads: a load case without any force")
    return cases


def _as_tensor(stress, d: int) -> np.ndarray:
    s = np.asarray(stress, dtype=float)
    if s.shape == (d, d):
        if not np.abs(s - s.T).max() <= 1e-12 * np.abs(s).max():
            raise ValueError("stresses: symmetric tensors")
        return 0.5 * (s + s.T)
    pairs = VOIGT[d]
    if s.shape == (len(pairs),):
        out = np.zeros((d, d))
        for value, (a, b) in zip(s, pairs, strict=True):
            out[a, b] = out[b, a] = value
        return out
    raise ValueError(f"stresses: tensors {d} x {d} or Voigt vectors of {len(pairs)} components")


def _stress_cases(stresses, d: int) -> np.ndarray:
    """The macroscopic stresses of each case (cases x d x d): one tensor or Voigt vector,
    or a list of them."""
    arr = np.asarray(stresses, dtype=float)
    single = arr.shape in ((d, d), (len(VOIGT[d]),))
    out = np.array([_as_tensor(s, d) for s in ([arr] if single else list(arr))])
    if not len(out) or not np.all(np.isfinite(out)):
        raise ValueError("stresses: finite stresses of at least one case")
    if np.any(np.all(out.reshape(len(out), -1) == 0, axis=1)):
        raise ValueError("stresses: a case of zero stress")
    return out


def least_density(stress, tension: float = 1.0, compression: float | None = None) -> float:
    """The least relative density of a truss that carries a uniform ``stress`` (a tensor
    2 x 2 or 3 x 3, or a Voigt vector) with bars of strengths ``tension`` and
    ``compression`` (by default that in tension): ``Σ_k max(σ_k/σ_T, −σ_k/σ_C)`` over the
    principal stresses (see the module), ``(|σ_1| + |σ_2| + |σ_3|)/σ_0`` for equal
    strengths."""
    t, c = _strengths(tension, compression)
    s = np.asarray(stress, dtype=float)
    d = 3 if s.shape in ((3, 3), (6,)) else 2
    values = np.linalg.eigvalsh(_as_tensor(s, d))
    return float(np.sum(np.maximum(values / t, -values / c)))


def _strengths(tension, compression) -> tuple[float, float]:
    t = check_positive(tension, "tension")
    c = t if compression is None else check_positive(compression, "compression")
    return t, c


# -- the linear programs ------------------------------------------------------------------------


@dataclass
class _Program:
    """The linear program of a layout on some of its bars, and what its solution gives, in the
    units of the layout; HiGHS receives it in units of its own (see the module): ``length``,
    ``strength`` and ``force``, the rows of each load case times its ``weights``."""

    ground: GroundStructure
    rows: np.ndarray  # the row of each dof (n * d), -1 when fixed (or dropped)
    n_rows: int
    loads: np.ndarray  # cases x n_rows: the right-hand sides of the equilibrium rows
    stresses: np.ndarray | None  # cases x d x d (a cell)
    tension: float
    compression: float
    method: str

    def __post_init__(self):
        g = self.ground
        given = self.loads if self.stresses is None else self.stresses.reshape(self.n_cases, -1)
        sizes = np.abs(given).max(axis=1, initial=0.0)
        self.top = float(sizes.max()) or 1.0  # (0: every load on a support)
        sizes = np.where(sizes > 0, sizes, self.top)
        self.weights = self.top / np.maximum(sizes, self.top / _CASES)
        self.length = g._near() or 1.0
        self.strength = max(self.tension, self.compression)
        self.force = self.top  # in a cell, that of the largest stress on the share of a node
        if self.stresses is not None:
            self.force *= g.volume / (g.n_nodes * self.length)

    @property
    def n_cases(self) -> int:
        return len(self.loads)

    def _equilibrium(self, bars: np.ndarray) -> sp.csr_matrix:
        g = self.ground
        d = g.dimension
        t = g.directions()[bars]
        p, r = g.bars[bars, 0], g.bars[bars, 1]
        m = len(bars)
        dofs = np.concatenate([p * d + k for k in range(d)] + [r * d + k for k in range(d)])
        values = np.concatenate([-t[:, k] for k in range(d)] + [t[:, k] for k in range(d)])
        cols = np.tile(np.arange(m), 2 * d)
        rows = self.rows[dofs]
        keep = rows >= 0
        out = sp.csr_matrix((values[keep], (rows[keep], cols[keep])), shape=(self.n_rows, m))
        if self.stresses is None:
            return out
        # the macroscopic rows of a cell: (1/Y) Σ q L t_a t_b = Σ_ab, over the largest stress
        lengths = g.lengths()[bars] / (g.n_nodes * self.length)
        macro = np.array([lengths * t[:, a] * t[:, b] for a, b in VOIGT[d]])
        return sp.vstack([out, sp.csr_matrix(macro)]).tocsr()

    def _rhs(self) -> np.ndarray:
        rhs = self.loads
        if self.stresses is not None:
            d = self.ground.dimension
            macro = np.array([[s[a, b] for a, b in VOIGT[d]] for s in self.stresses])
            rhs = np.hstack([rhs, macro])
        return rhs / self.top * self.weights[:, None]

    def _linprog(self, central: bool, **problem):
        """HiGHS on ``problem``: by ``method``, or, ``central``, by its interior point
        without the crossover to a vertex (its duals central in the face of the optimal
        duals; the option passed to HiGHS as it is). The dual simplex solves the program that
        they do not, as it is given (without the presolve): with two strengths far apart, they
        find some infeasible that are not."""
        if central:
            options = {**_TOLERANCES, "run_crossover": "off"}
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "Unrecognized options", OptimizeWarning)
                res = linprog(method="highs-ipm", options=options, **problem)
            if res.status == 0:
                return res
        res = linprog(method=self.method, options=_TOLERANCES, **problem)
        if res.status == 0:
            return res
        return linprog(method="highs-ds", options={**_TOLERANCES, "presolve": False}, **problem)

    def solve(self, bars: np.ndarray, central: bool = False) -> dict:
        """The solution on ``bars`` (indices of the ground structure): forces (cases x bars),
        the areas they need, the objective (the volume, or the density of a cell) and the
        duals of the equilibrium rows (cases x rows): the derivatives of the volume with the
        loads of the nodes, and of the density with the stresses of a cell; a vertex, or
        ``central`` duals (:meth:`_linprog`)."""
        g = self.ground
        b = self._equilibrium(bars)
        rhs = self._rhs()
        lengths = g.lengths()[bars] / self.length
        tension, compression = self.tension / self.strength, self.compression / self.strength
        m, rows, k = len(bars), b.shape[0], self.n_cases
        if k == 1:
            c = np.concatenate([lengths / tension, lengths / compression])
            res = self._linprog(
                central, c=c, A_eq=sp.hstack([b, -b]).tocsc(), b_eq=rhs[0], bounds=(0, None)
            )
            self._check(res)
            forces = (res.x[:m] - res.x[m:])[None]
        else:  # the areas, then the forces of each case: q^c ≤ σ_T a, −q^c ≤ σ_C a
            each = sp.block_diag([w * b for w in self.weights])
            eq = sp.hstack([sp.csr_matrix((k * rows, m)), each]).tocsc()
            eye = sp.identity(m, format="csr")
            blocks = []
            for case in range(k):
                for strength, sign in ((tension, eye), (compression, -eye)):
                    blocks.append(
                        [-strength * eye] + [sign if j == case else None for j in range(k)]
                    )
            res = self._linprog(
                central,
                c=np.concatenate([lengths, np.zeros(k * m)]),
                A_ub=sp.bmat(blocks, format="csc"),
                b_ub=np.zeros(2 * k * m),
                A_eq=eq,
                b_eq=rhs.ravel(),
                bounds=np.column_stack(
                    [np.r_[np.zeros(m), np.full(k * m, -np.inf)], np.full((k + 1) * m, np.inf)]
                ),
            )
            self._check(res)
            forces = res.x[m:].reshape(k, m)
        # back in the units of the layout
        forces = forces * self.force
        areas = np.maximum(forces / self.tension, -forces / self.compression).max(axis=0)
        objective = float(res.fun) * self.length * self.force / self.strength
        duals = np.asarray(res.eqlin.marginals, dtype=float).reshape(k, rows)
        duals = duals * self.weights[:, None] / self.strength
        duals[:, : self.n_rows] *= self.length
        if self.stresses is not None:
            objective /= g.volume
            duals[:, self.n_rows :] /= g.n_nodes
        return {"areas": areas, "forces": forces, "objective": objective, "duals": duals}

    @staticmethod
    def _check(res) -> None:
        # (SciPy gives the status 2 to a program that HiGHS refuses, too: a "Model error")
        if res.status == 2 and "Model error" not in res.message:
            raise ValueError(
                "layout: no forces of the bars are in equilibrium with the loads or the "
                "stresses (supports that leave the structure free to move, loads at nodes "
                "without bars, bars too few, or one of the strengths next to none beside the "
                "other)"
            )
        if res.status != 0:
            raise RuntimeError(f"layout: the linear program failed ({res.message})")

    def displacements(self, duals: np.ndarray) -> np.ndarray:
        """The virtual displacements of the nodes (cases x n x d) from the duals of the
        equilibrium rows (zero at the fixed dofs)."""
        n, d = self.ground.n_nodes, self.ground.dimension
        out = np.zeros((self.n_cases, n * d))
        free = self.rows >= 0
        out[:, free] = duals[:, self.rows[free]]
        return out.reshape(self.n_cases, n, d)

    def strains(self, duals: np.ndarray) -> np.ndarray | None:
        """The virtual macroscopic strains (cases x d x d) of a cell."""
        if self.stresses is None:
            return None
        d = self.ground.dimension
        y = duals[:, self.n_rows :]
        out = np.zeros((self.n_cases, d, d))
        for col, (a, b) in enumerate(VOIGT[d]):
            if a == b:
                out[:, a, a] = y[:, col]
            else:
                out[:, a, b] = out[:, b, a] = 0.5 * y[:, col]
        return out


def virtual_strains(ground: GroundStructure, displacements, strains=None, bars=None):
    """The virtual strains of ``bars`` (indices; all by default) of a ground structure
    (cases x bars) under virtual ``displacements`` of its nodes (cases x n x d) and, in a
    cell, virtual macroscopic ``strains`` (cases x d x d)."""
    u = np.asarray(displacements, dtype=float)
    bars = np.arange(ground.n_bars) if bars is None else np.asarray(bars, dtype=np.int64)
    out = np.empty((len(u), len(bars)))
    for start in range(0, len(bars), CHUNK):
        chunk = bars[start : start + CHUNK]
        t = ground.directions()[chunk]
        p, r = ground.bars[chunk, 0], ground.bars[chunk, 1]
        for c in range(len(u)):
            e = np.einsum("ij,ij->i", u[c, r] - u[c, p], t) / ground.lengths()[chunk]
            if strains is not None:
                e = e + np.einsum("ij,jk,ik->i", t, strains[c], t)
            out[c, start : start + len(chunk)] = e
    return out


def _excess(strains: np.ndarray, tension: float, compression: float) -> np.ndarray:
    """``Σ_c max(σ_T ε^c, −σ_C ε^c)`` of each bar: 1 at most for an admissible virtual
    field."""
    return np.sum(np.maximum(tension * strains, -compression * strains), axis=0)


def _to_add(excess: np.ndarray, left: int, fraction: float) -> int:
    """The number of violated bars to add (He, Gilbert & Song 2019, eq. 7)."""
    violated = len(excess)
    return math.ceil(min(violated, fraction * max(fraction * left, violated)))


# -- the layouts --------------------------------------------------------------------------------


@dataclass
class TrussLayout:
    """The least-volume truss of a ground structure (:func:`truss_layout`,
    :func:`cell_layout`; see the module): its ``ground`` structure, the ``areas`` of its
    bars (zero for those left out), their axial ``forces`` in each case (cases x bars,
    tension positive), its ``volume`` (``Σ L a``; for a cell its relative density ``Σ L a /
    Y``), the strengths ``tension`` and ``compression``, the duals: the virtual
    ``displacements`` of the nodes in each case (cases x n x d; periodic in a cell) and the
    virtual macroscopic ``strains`` of a cell (cases x d x d), its ``loads`` (nodal forces,
    cases x n x d) or ``stresses`` (cases x d x d), its ``fixed`` degrees of freedom (n x
    d), the bars of the last program (``active``, a mask) and the ``history`` of the
    member adding (one entry per program: bars, objective, violated bars, added)."""

    ground: GroundStructure
    areas: np.ndarray
    forces: np.ndarray
    volume: float
    tension: float
    compression: float
    displacements: np.ndarray
    strains: np.ndarray | None
    loads: np.ndarray | None
    stresses: np.ndarray | None
    fixed: np.ndarray | None
    active: np.ndarray
    history: list
    converged: bool
    elapsed: float = 0.0

    @property
    def periodic(self) -> bool:
        return self.stresses is not None

    @property
    def n_cases(self) -> int:
        return len(self.forces)

    @property
    def density(self) -> float:
        """The relative density of a cell (``Σ L a / Y``)."""
        if not self.periodic:
            raise ValueError("density: that of a cell (cell_layout); a part has its volume")
        return self.volume

    def members(self, threshold: float = THRESHOLD) -> np.ndarray:
        """The bars whose area exceeds ``threshold`` times the largest (indices)."""
        top = float(self.areas.max()) if len(self.areas) else 0.0
        return np.flatnonzero(self.areas > float(threshold) * top)

    def radii(self, threshold: float = THRESHOLD) -> np.ndarray:
        """The radii ``√(a/π)`` of the circular sections of the members."""
        return np.sqrt(self.areas[self.members(threshold)] / np.pi)

    def virtual_strains(self, bars=None) -> np.ndarray:
        """The virtual strains of ``bars`` (all by default) of the ground structure in each
        case (cases x bars), from the duals."""
        return virtual_strains(self.ground, self.displacements, self.strains, bars)

    def violation(self) -> float:
        """The largest ``Σ_c max(σ_T ε^c, −σ_C ε^c)`` over all the bars of the ground
        structure: at most 1 (within the tolerance) when the layout is that of the whole
        ground structure."""
        out = 0.0
        for start in range(0, self.ground.n_bars, CHUNK):
            bars = np.arange(start, min(start + CHUNK, self.ground.n_bars))
            e = _excess(self.virtual_strains(bars), self.tension, self.compression)
            out = max(out, float(e.max()))
        return out

    def dual(self) -> float:
        """The work of the loads on the virtual displacements, ``Σ_c f^c · u^c`` (for a cell,
        ``Σ_c Σ^c : E^c``): the volume, by the duality of the program."""
        if self.periodic:
            return float(np.einsum("cij,cij->", self.stresses, self.strains))
        return float(np.einsum("cnd,cnd->", self.loads, self.displacements))

    def bound(self) -> float:
        """A lower bound of the least volume over the whole ground structure: the work of
        the loads on the virtual displacements scaled to be admissible for all its bars,
        ``dual / max(1, violation)``."""
        return self.dual() / max(1.0, self.violation())

    def structure(self, threshold: float = THRESHOLD, *, material: int = 0, materials=()):
        """The members of a part as a :class:`~morphogen.lattices.structure.LatticeStructure`
        of one cell, the box of the nodes (thickened by the spacing in the plane), whose
        family holds the members (a custom cell) and whose struts have the radii ``√(a/π)``
        of the areas (the largest radius that of the family, each strut its fraction):
        :mod:`morphogen.lattices.analysis` analyses it as a frame of beams, and
        ``realization()``, ``write_3mf()`` draw it."""
        from morphogen.lattices.structure import LatticeStructure
        from morphogen.models.lattice import CellSpec

        if self.periodic:
            raise ValueError("structure: a part; the members of a cell are its framework()")
        keep = self.members(threshold)
        if not len(keep):
            raise ValueError("structure: no member")
        g = self.ground
        points = g.positions()
        used = np.unique(g.bars[keep])
        index = np.full(g.n_nodes, -1, dtype=np.int64)
        index[used] = np.arange(len(used))
        nodes = points[used]
        lower, upper = nodes.min(axis=0), nodes.max(axis=0)
        width = np.max(upper - lower)
        thin = (upper - lower) <= 1e-9 * width
        pad = 0.5 * (g.spacing or float(np.median(g.lengths()[keep])))
        lower = np.where(thin, lower - pad, lower)
        upper = np.where(thin, upper + pad, upper)
        struts = index[g.bars[keep]]
        span = upper - lower
        fractional = np.concatenate(
            [(nodes[struts[:, 0]] - lower) / span, (nodes[struts[:, 1]] - lower) / span], axis=1
        )
        radii = np.sqrt(self.areas[keep] / np.pi)
        top = float(radii.max())
        m = len(keep)
        family = CellSpec("custom", struts=tuple(tuple(float(v) for v in s) for s in fractional))
        return LatticeStructure(
            nodes=nodes.copy(),
            reference=nodes.copy(),
            struts=struts,
            family=np.zeros(m, dtype=np.int64),
            sharing=np.zeros((m, 1), dtype=np.int64),
            scatter=radii / top,
            cell_radii=np.full((1, 1), top),
            cell_material=np.full(1, int(material), dtype=np.int64),
            present=np.ones(1, dtype=bool),
            edges=tuple(np.array([lower[a], upper[a]]) for a in range(3)),
            families=(family,),
            materials=tuple(materials),
            metadata={"history": [{"layout": self.summary()}]},
        )

    def framework(self, threshold: float = THRESHOLD):
        """The members of a cell as a periodic :class:`~morphogen.design.frames.Framework`
        (its nodes, the members and their shifts, the box), for
        :meth:`Frame.from_framework <morphogen.homogenization.frames.Frame.from_framework>`
        (in the plane) or :meth:`SpaceFrame.from_framework
        <morphogen.homogenization.frames.SpaceFrame.from_framework>` with the radii
        :meth:`radii`, and the segments of its struts (``segments(radii)``)."""
        from morphogen.design.frames import Framework

        if not self.periodic:
            raise ValueError("framework: a cell; the members of a part are its structure()")
        keep = self.members(threshold)
        g = self.ground
        shifts = g.shifts[keep]
        box = g.periods
        if g.dimension == 2:
            shifts = np.column_stack([shifts, np.zeros(len(keep), dtype=np.int64)])
            box = np.append(box, float(box.max()))
        return Framework(g.positions(), g.bars[keep], shifts, box).without_isolated_nodes()

    def summary(self) -> dict:
        out = {
            "dimension": self.ground.dimension,
            "periodic": self.periodic,
            "cases": self.n_cases,
            "tension": self.tension,
            "compression": self.compression,
            "candidates": self.ground.n_bars,
            "programmed": int(self.active.sum()),
            "members": len(self.members()),
            "programs": len(self.history),
            "converged": bool(self.converged),
            "seconds": float(self.elapsed),
        }
        out["density" if self.periodic else "volume"] = float(self.volume)
        return out

    def plot(
        self, ax=None, *, threshold: float = THRESHOLD, case: int | None = 0, width: float = 4.0
    ):
        """The members drawn (Matplotlib), their widths as their areas, red in tension and
        blue in compression in load case ``case`` (grey when the cases differ in sign and
        ``case`` is None); in the plane or in 3D."""
        from matplotlib.collections import LineCollection
        from matplotlib.figure import Figure

        g = self.ground
        keep = self.members(threshold)
        three = g.dimension == 3
        if ax is None:
            fig = Figure(figsize=(6, 4), layout="constrained")
            ax = fig.add_subplot(projection="3d") if three else fig.add_subplot()
        start = g.nodes[g.bars[keep, 0]]
        lines = np.stack([start, start + g.vectors()[keep]], axis=1)
        q = self.forces[:, keep]
        if case is None:
            colors = np.where(
                np.all(q >= 0, axis=0),
                "tab:red",
                np.where(np.all(q <= 0, axis=0), "tab:blue", "0.5"),
            )
        else:
            colors = np.where(q[case] >= 0, "tab:red", "tab:blue")
        top = float(self.areas[keep].max()) if len(keep) else 1.0
        widths = width * self.areas[keep] / top
        if three:
            from mpl_toolkits.mplot3d.art3d import Line3DCollection

            ax.add_collection3d(Line3DCollection(lines, colors=list(colors), linewidths=widths))
            ends = lines.reshape(-1, 3) if len(keep) else g.nodes
            lo, hi = ends.min(axis=0), ends.max(axis=0)
            pad = 1e-9 * (float(np.max(hi - lo)) or 1.0)
            ax.set_xlim(lo[0] - pad, hi[0] + pad)
            ax.set_ylim(lo[1] - pad, hi[1] + pad)
            ax.set_zlim(lo[2] - pad, hi[2] + pad)
            ax.set_box_aspect(tuple(np.maximum(hi - lo, 2 * pad)))
        else:
            ax.add_collection(LineCollection(lines, colors=list(colors), linewidths=widths))
            ax.autoscale()
            ax.set_aspect("equal")
        ax.set_axis_off()
        return ax


def _solve_layout(program: _Program, *, adding: bool, start, tolerance, fraction, iterations):
    """The member adding (see the module): the programs solved with central duals, the
    bars violated added, until none is; then the program of the bars added solved again
    for a vertex (the members at their limits), its duals left central. Without
    ``adding``, the program of all the bars at once."""
    g = program.ground
    t0 = time.perf_counter()
    if adding:
        if start is None:
            active = g.neighbours()
        else:
            active = g.lengths() <= check_positive(start, "start") * (1.0 + 1e-9)
    else:
        active = np.ones(g.n_bars, dtype=bool)
    history = []
    converged = not adding
    while True:  # the first set of bars enlarged until it carries the loads
        try:
            solution = program.solve(np.flatnonzero(active), central=adding)
            break
        except ValueError:
            if active.all():
                raise
            reach = 2.0 * float(g.lengths()[active].max()) if active.any() else 0.0
            more = g.lengths() <= reach * (1.0 + 1e-9)
            active = more if more.sum() > active.sum() else np.ones(g.n_bars, dtype=bool)
    for _ in range(int(iterations) if adding else 0):
        displacements = program.displacements(solution["duals"])
        strains = program.strains(solution["duals"])
        left = np.flatnonzero(~active)
        added = violated = 0
        if len(left):
            excess = np.empty(len(left))
            for s in range(0, len(left), CHUNK):
                chunk = left[s : s + CHUNK]
                e = virtual_strains(g, displacements, strains, chunk)
                excess[s : s + len(chunk)] = _excess(e, program.tension, program.compression)
            over = np.flatnonzero(excess > 1.0 + tolerance)
            violated = len(over)
            if violated:
                added = _to_add(excess[over], len(left), fraction)
                worst = over[np.argsort(excess[over])[::-1][:added]]
                active[left[worst]] = True
        history.append(
            {"bars": int(active.sum() - added), "objective": solution["objective"],
             "violated": int(violated), "added": int(added)}
        )  # fmt: skip
        if not added:
            converged = True
            break
        solution = program.solve(np.flatnonzero(active), central=True)
    if adding and not converged:
        warnings.warn(
            f"layout: the member adding stopped after {iterations} programs with bars still "
            "violated: the volume is above the least, bound() below it",
            RuntimeWarning,
            stacklevel=3,
        )
    if not adding:
        history.append(
            {"bars": int(active.sum()), "objective": solution["objective"],
             "violated": 0, "added": 0}
        )  # fmt: skip
    duals = solution["duals"]
    if adding:  # a vertex of the program of the bars active now, the duals kept central
        solution = program.solve(np.flatnonzero(active))
    bars = np.flatnonzero(active)
    areas = np.zeros(g.n_bars)
    forces = np.zeros((program.n_cases, g.n_bars))
    areas[bars] = solution["areas"]
    forces[:, bars] = solution["forces"]
    return duals, areas, forces, active, history, converged, time.perf_counter() - t0


def _check_options(method: str, tolerance, fraction, iterations) -> None:
    if method not in METHODS:
        raise ValueError(f"method: one of {', '.join(METHODS)}")
    check_positive(tolerance, "tolerance", allow_zero=True)
    if not 0 < float(fraction) <= 1:
        raise ValueError("fraction: in (0, 1]")
    if as_integer(iterations, "iterations") < 1:
        raise ValueError("iterations: at least 1")


def truss_layout(
    ground: GroundStructure,
    supports,
    loads,
    *,
    tension: float = 1.0,
    compression: float | None = None,
    adding: bool = True,
    start: float | None = None,
    tolerance: float = TOLERANCE,
    fraction: float = ADDING,
    iterations: int = ITERATIONS,
    method: str = "highs-ipm",
) -> TrussLayout:
    """The least-volume truss of a part (see the module): the bars of the ``ground``
    structure (not a cell), the ``supports`` (conditions ``fixed`` or ``pinned`` of
    :mod:`morphogen.lattices.conditions`, their translations held; or a mask of the nodes
    or of their dofs) and the ``loads`` (conditions ``force`` of one load case, a list of
    those of several, or nodal forces: n x d or cases x n x d), the strengths ``tension``
    and ``compression`` (by default that in tension). ``adding``: members added from the
    bars no longer than ``start`` (by default those between near neighbours:
    :meth:`GroundStructure.neighbours`) until none is violated by more than ``tolerance``,
    ``fraction`` of them at most per program (He, Gilbert & Song 2019, eq. 7), within
    ``iterations`` programs; else the program on all the bars at once."""
    if ground.periodic:
        raise ValueError("truss_layout: a ground structure of a part (cell_layout for a cell)")
    _check_options(method, tolerance, fraction, iterations)
    t, c = _strengths(tension, compression)
    fixed = _fixed_dofs(ground, supports)
    cases = _load_cases(ground, loads)
    free = ~fixed.ravel()
    rows = np.full(free.size, -1, dtype=np.int64)
    rows[free] = np.arange(int(free.sum()))
    program = _Program(
        ground, rows, int(free.sum()), cases.reshape(len(cases), -1)[:, free], None, t, c, method
    )
    duals, areas, forces, active, history, converged, elapsed = _solve_layout(
        program, adding=adding, start=start, tolerance=float(tolerance),
        fraction=float(fraction), iterations=iterations,
    )  # fmt: skip
    return TrussLayout(
        ground=ground,
        areas=areas,
        forces=forces,
        volume=float(np.sum(ground.lengths() * areas)),
        tension=t,
        compression=c,
        displacements=program.displacements(duals),
        strains=None,
        loads=cases,
        stresses=None,
        fixed=fixed,
        active=active,
        history=history,
        converged=converged,
        elapsed=elapsed,
    )


def cell_layout(
    ground: GroundStructure,
    stresses,
    *,
    tension: float = 1.0,
    compression: float | None = None,
    adding: bool = True,
    start: float | None = None,
    tolerance: float = TOLERANCE,
    fraction: float = ADDING,
    iterations: int = ITERATIONS,
    method: str = "highs-ipm",
) -> TrussLayout:
    """The truss of least relative density of a periodic cell (see the module) that
    carries the macroscopic ``stresses`` (one tensor d x d or Voigt vector: ``11, 22, 12``
    in the plane, ``11, 22, 33, 23, 31, 12`` in space; or a list of them, each a case), its
    nodes in equilibrium, with the bars of the ``ground`` structure of a cell; the other
    options as :func:`truss_layout`."""
    if not ground.periodic:
        raise ValueError("cell_layout: a ground structure of a cell (periodic=True)")
    _check_options(method, tolerance, fraction, iterations)
    t, c = _strengths(tension, compression)
    d = ground.dimension
    sigma = _stress_cases(stresses, d)
    n = ground.n_nodes
    rows = np.full(n * d, -1, dtype=np.int64)
    rows[: (n - 1) * d] = np.arange((n - 1) * d)  # the last node's rows: their sum, dropped
    program = _Program(
        ground, rows, (n - 1) * d, np.zeros((len(sigma), (n - 1) * d)), sigma, t, c, method
    )
    duals, areas, forces, active, history, converged, elapsed = _solve_layout(
        program, adding=adding, start=start, tolerance=float(tolerance),
        fraction=float(fraction), iterations=iterations,
    )  # fmt: skip
    return TrussLayout(
        ground=ground,
        areas=areas,
        forces=forces,
        volume=float(np.sum(ground.lengths() * areas) / ground.volume),
        tension=t,
        compression=c,
        displacements=program.displacements(duals),
        strains=program.strains(duals),
        loads=None,
        stresses=sigma,
        fixed=None,
        active=active,
        history=history,
        converged=converged,
        elapsed=elapsed,
    )
