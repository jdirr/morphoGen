"""Implicit functions of the phases of the microstructures: helpers.

Every realization describes each of its phases by an implicit function
(:meth:`~morphogen.models.base.Microstructure.phase_level_set`): negative inside the
phase, positive outside and zero on its boundary, so that its interfaces are those of the
model itself, at any resolution, and not those of a voxel image: conforming meshes
(:func:`morphogen.mesh.conforming.conforming_mesh`), surfaces and sections are cut from
them. The functions are exact where it matters, on the interfaces and around them: signed
distances to unions of spheres and segments, distances to the faces of cells, minima and
maxima of the functions of the components of a combination (the union, intersection and
difference of sets); away from the interfaces they are clipped to a band or only keep
their sign.

One interface gives these functions on grids and at any point:

* :meth:`~morphogen.models.base.Microstructure.implicit_phases`: the phases;
* :meth:`~morphogen.models.base.Microstructure.phase_level_set`: the function of a phase
  at the centres of the voxels of a grid, clipped to a band of four voxels;
* :meth:`~morphogen.models.base.Microstructure.phase_level_sets_at`: the functions of all
  the phases at any points, ``{k: phi_k}``, exact within a ``reach`` of the interfaces
  (the same values at the centres of the voxels): those that the exact meshes cut and
  that the curved elements follow; NotImplementedError for the structures whose
  functions are those of grids only (:func:`point_functions`);
* :meth:`~morphogen.models.base.Microstructure.phases_at`: the phase of any point, by the
  point queries of the structure, the least of these functions, or else an image of its
  voxels (:func:`phases_of`: of an object of one's own or a function of points too);
* ``level_set`` and ``level_set_at``: the function of phase 1, on a grid and at points
  (:func:`phase_function`: that of a phase at points for any structure, in an image of it
  where it has none of its own);
  ``implicit_at(phase, points, band)``: one phase of ``phase_level_sets_at``, clipped
  (None without point-wise functions);
* ``lipschitz``: a bound of the slopes of the point-wise functions;
* :meth:`~morphogen.models.base.Microstructure.implicit_pieces`: the smooth pieces of the
  phases of the structures whose functions have folds (:mod:`morphogen.models.pieces`).

The helpers of this module evaluate on the points of a regular grid (the centres of the
voxels of a :class:`~morphogen.domain.Grid`, which may extend beyond the box of a periodic
microstructure: the nodes of a background mesh) the functions of objects that cover one
another in an order: the leaves of a dead-leaves model, the osteons of a cross-section.
"""

from __future__ import annotations

import dataclasses
import inspect
import itertools
import math
from contextlib import contextmanager
from contextvars import ContextVar
from typing import NamedTuple

import numpy as np
from scipy import ndimage

from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.kernels.distance import distances_within
from morphogen.kernels.periodic import images_in_box


def implicit_phases_of(micro) -> list[int]:
    """The phases of a structure (:meth:`~morphogen.models.base.Microstructure.
    implicit_phases`; 0 and 1 for an object that has a level set only)."""
    phases = getattr(micro, "implicit_phases", None)
    return list(phases()) if callable(phases) else [0, 1]


def solid_phases_of(part, solid=None) -> tuple[int, ...]:
    """The phases of the solid of a part, a structure or a voxel image: ``solid``, one or
    several, by default those that the structure names (:attr:`~morphogen.models.base.
    Microstructure.solid_phases`), the phase 1 of an image."""
    if solid is None:
        solid = getattr(part, "solid_phases", 1)
    phases = tuple(sorted({int(k) for k in np.atleast_1d(solid)}))
    if not phases:
        raise ValueError("solid: a phase of the part, or several (none given)")
    return phases


def function_of_union(functions: dict[int, np.ndarray], phases) -> np.ndarray:
    """The function of the union of ``phases``, one or several, from the functions of the
    phases of a structure (``{k: phi_k}``): that of a phase alone; of several, the opposite
    of the least function of the others, which vanishes on the boundary of the union only
    (the least function of its own phases would vanish between two of them that touch,
    too). NotImplementedError for all the phases, whose union has no boundary."""
    if len(phases) == 1:
        return np.asarray(functions[phases[0]])
    others = [np.asarray(phi) for k, phi in functions.items() if k not in phases]
    if not others:
        raise NotImplementedError("all the phases together have no boundary")
    return -np.min(others, axis=0)


def functions_at(micro, points, reach: float) -> dict[int, np.ndarray]:
    """The functions of all the phases of a structure at points
    (:meth:`~morphogen.models.base.Microstructure.phase_level_sets_at`; ``{1: phi, 0:
    -phi}`` for an object with a ``level_set_at`` only, such as a level set written as a
    function of the points)."""
    sets_at = getattr(micro, "phase_level_sets_at", None)
    if callable(sets_at):
        return sets_at(points, reach)
    phi = np.asarray(micro.level_set_at(points, reach), dtype=float)
    return {0: -phi, 1: phi}


def phase_of_least(functions: dict[int, np.ndarray]) -> np.ndarray:
    """The phase of each point (uint8) from the functions of the phases there (``{k:
    phi_k}``): that of the least function, the only negative one."""
    first, *others = sorted(functions)
    least = np.asarray(functions[first], dtype=float)
    out = np.full(least.shape, first, dtype=np.uint8)
    for k in others:
        values = np.asarray(functions[k], dtype=float)
        out[values < least] = k
        least = np.minimum(least, values)
    return out


def phases_of(micro, points, spacing: float | None = None) -> np.ndarray:
    """The phase of each point (rows; int64) of anything that has phases: a structure
    (:meth:`~morphogen.models.base.Microstructure.phases_at`), an object of one's own with
    a ``domain`` and either ``contains`` or the functions of its phases
    (:func:`functions_at`), or a function of the points. ``spacing``: the voxels of the image
    in which a structure without point queries is read (0: none, NotImplementedError)."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    if callable(micro) and not hasattr(micro, "domain"):
        return np.asarray(micro(points), dtype=np.int64)
    lookup = getattr(micro, "phases_at", None)
    if callable(lookup):
        takes = spacing is not None and "spacing" in inspect.signature(lookup).parameters
        phases = lookup(points, spacing=spacing) if takes else lookup(points)
        return np.asarray(phases, dtype=np.int64)
    if micro.domain.periodic:
        points = micro.domain.wrap(points)
    if callable(getattr(micro, "contains", None)):
        return np.asarray(micro.contains(points), dtype=bool).astype(np.int64)
    return phase_of_least(functions_at(micro, points, np.inf)).astype(np.int64)


def in_phase_1(micro, points, spacing: float | None = None) -> np.ndarray:
    """Whether each point (rows) lies in the phase 1 of a structure, for those who ask no more:
    by its ``contains``, exact even where its other phases are known in an image alone (the
    coating of a gyroid), or else as :func:`phases_of` has it."""
    if callable(getattr(micro, "contains", None)):
        in_box = getattr(micro, "_in_box", micro.domain.wrap if micro.domain.periodic else np.array)
        try:
            return np.asarray(micro.contains(in_box(points)), dtype=bool).reshape(-1)
        except NotImplementedError:
            pass
    return phases_of(micro, points, spacing) == 1


def point_functions(micro) -> bool:
    """Whether a structure gives the functions of its phases at any point
    (:func:`functions_at`), not only at the points of grids."""
    if not callable(getattr(micro, "phase_level_sets_at", None)) and not callable(
        getattr(micro, "level_set_at", None)
    ):
        return False
    corner = np.reshape(np.asarray(micro.domain.lower, dtype=float), (1, 3))
    try:
        functions_at(micro, corner, 1e-3 * float(min(micro.domain.lengths)))
    except NotImplementedError:
        return False
    return True


def phase_function(micro, phase: int, reach: float, spacing: float | None = None):
    """The function of a phase of a structure, to be called with points (rows): its own there,
    exact within ``reach`` (``level_set_at`` for phase 1, which some know without the others),
    or for the structures whose functions are those of grids that of an image of it, made at the
    first call in voxels of ``spacing`` at most and interpolated between their centres, on the side
    where the phases of the points are, if they are known there (without a ``spacing``:
    NotImplementedError)."""
    image = None if spacing is None else _ImageOfFunction(micro, phase, spacing)

    def function(points) -> np.ndarray:
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if image is None or image.data is None:
            try:
                if phase == 1:
                    return np.asarray(micro.level_set_at(points, reach), dtype=float)
                return micro.phase_level_sets_at(points, reach)[phase]
            except NotImplementedError:
                if image is None:
                    raise
        return image(points)

    return function


class _ImageOfFunction:
    """The function of a phase of a structure in an image of its box, read at points. The part of
    the image around the first points is made alone where the structure can make it so (its
    ``_neighbourhood``) and it is less than half of the whole: a section needs no more."""

    def __init__(self, micro, phase: int, spacing: float):
        box = micro.domain
        self.micro, self.phase, self.data = micro, phase, None
        self.grid = Grid.for_domain(box, voxel_size=np.minimum(spacing, box.lengths))

    def __call__(self, points: np.ndarray) -> np.ndarray:
        if not len(points):  # (a plane that holds none of the phase that a level fills)
            return np.zeros(0)
        index = (points - self.grid.origin) / self.grid.spacing - 0.5
        low, high = np.floor(index.min(axis=0)).astype(int), np.ceil(index.max(axis=0)).astype(int)
        if not self.micro.domain.periodic:
            low, high = (np.clip(i, 0, np.subtract(self.grid.shape, 1)) for i in (low, high))
        if self.data is None or ((low < self.low) | (high > self.high)).any():
            self._make(low, high)
        mode = "grid-wrap" if self.micro.domain.periodic else "nearest"
        values = ndimage.map_coordinates(self.data, (index - self.first).T, order=1, mode=mode)
        try:  # (a plate thinner than two voxels is lost between their centres)
            inside = phases_at_points(self.micro, points) == self.phase
        except NotImplementedError:
            return values
        size = np.maximum(np.abs(values), 1e-6 * np.min(self.grid.spacing))
        return np.where(inside, -size, size)

    def _make(self, low: np.ndarray, high: np.ndarray) -> None:
        """The image between the voxels ``low`` and ``high``, or the whole of it."""
        grid = self.grid
        reach = self.micro._neighbourhood(grid) if self.data is None else None
        self.first, self.low, self.high = np.zeros(3, dtype=int), -np.inf, np.inf
        if reach is not None:  # (the functions are clipped to a band: they look no farther)
            part = grid.part(low, high + 1)
            if 2 * np.prod(np.asarray(part.shape) + 2 * (reach + int(BAND))) < grid.n_voxels:
                self.first, self.low, self.high, grid = low, low, high, part
        self.data = in_the_box(
            lambda g: self.micro.phase_level_set(self.phase, grid=g).data, grid, self.micro.domain
        )


# -- phases given cell by cell on a lattice (an image, a lattice field) ------------------------


def smoothed(cells: np.ndarray, sigma: float, periodic: bool) -> np.ndarray:
    """The values of the cells of a lattice smoothed by a Gaussian of ``sigma`` cells along
    its axes of more than one cell (the faces of a periodic lattice wrapped)."""
    if not sigma > 0.0:
        return cells
    sigmas = [sigma if n > 1 else 0.0 for n in cells.shape]
    return ndimage.gaussian_filter(cells, sigmas, mode="wrap" if periodic else "nearest")


def steepest(cells: np.ndarray, spacing) -> float:
    """A bound of the slope of the trilinear interpolation of the values of the cells of a
    lattice: their largest differences between neighbours along each axis, over the
    spacing, combined."""
    slopes = [
        float(np.abs(np.diff(cells, axis=a)).max()) / float(spacing[a])
        for a in range(3)
        if cells.shape[a] > 1
    ]
    return math.sqrt(sum(s * s for s in slopes))


def functions_of_shares(shares, phases, slope: float, reach: float = np.inf) -> dict:
    """The functions of ``phases`` from their shares at points (``shares``, a row per phase:
    the indicators of the phases, smoothed or not, interpolated between the cells):
    ``(max_{l != k} χ_l - χ_k) / slope``, negative where the phase ``k`` has the largest
    share, clipped to ``reach``. ``slope``: that of the difference of two shares across an
    interface, which makes the functions about distances near it."""
    n = len(shares)
    before, after = [-np.inf] * n, [-np.inf] * n  # the largest of the shares of the others
    for i in range(1, n):
        before[i] = np.maximum(before[i - 1], shares[i - 1])
        after[-1 - i] = np.maximum(after[-i], shares[-i])
    return {
        int(k): np.clip((np.maximum(before[i], after[i]) - shares[i]) / slope, -reach, reach)
        for i, k in enumerate(phases)
    }


#: Voxels of the band around the interfaces to which the functions are clipped
BAND = 4.0


def sampled_spacing(grid: Grid) -> np.ndarray:
    """The spacings of a grid along the axes that it samples with more than one voxel: the
    thickness of a slab of one voxel, the plane of a section, is no resolution (those of the
    three axes for a single voxel). Those of the whole grid for a block of it."""
    spacing, sampled = np.asarray(grid.spacing, dtype=float), np.array(grid.whole.shape) > 1
    return spacing[sampled] if sampled.any() else spacing


def band_of(grid: Grid) -> float:
    """The band of a grid: :data:`BAND` times its largest spacing, of those that it samples (a
    section has the band of the volume it is cut from), and no longer than its longest side."""
    longest = float(np.max(grid.whole.domain.lengths))
    return min(BAND * float(sampled_spacing(grid).max()), longest)


def fractions_on(phases_on, grid: Grid, times: int) -> np.ndarray:
    """The fraction of phase 1 in each voxel of a grid (float32), from the phases
    ``phases_on(grid)`` of its ``times**3`` parts. A plane thinner than a quarter of its pixels is
    not cut along its thickness, which is no resolution (:func:`sampled_spacing`)."""
    flat, h = np.equal(grid.whole.shape, 1), np.asarray(grid.spacing)
    cuts = np.where(flat & (h <= 0.25 * sampled_spacing(grid).min()), 1, int(times))
    inside = np.asarray(phases_on(grid.finer(cuts))) == 1
    parts = inside.reshape(np.stack([grid.shape, cuts], axis=1).ravel())
    return parts.mean(axis=(1, 3, 5), dtype=np.float32)


def distance_outside(mask: np.ndarray, spacing, periodic: bool, band: float) -> np.ndarray:
    """The distance of the centres of the voxels of ``mask`` to the interface with what is outside
    it, half a voxel before the centres there (:mod:`morphogen.kernels.distance`), exact up to
    ``band`` and at least ``band`` beyond (periodic: across the faces of the image too; inf where
    the mask is the whole of it)."""
    if not mask.any():
        return np.zeros(mask.shape)
    if mask.all():
        return np.full(mask.shape, np.inf)
    return distances_within(mask, spacing, band, periodic)


#: The phases of the voxels of the structures whose functions are asked together (None: alone)
_KEPT: ContextVar[dict | None] = ContextVar("phases_kept", default=None)


@contextmanager
def phases_kept():
    """While the functions of several phases of a structure are asked, one after the other on the
    same grid: the phases of its voxels, whose distances make those of the structures that have
    none of their own (:func:`distance_of_voxels`), and those of the points of the levels read in
    an image (:func:`phases_at_points`) are computed once. Nothing is kept beyond, so that a
    structure can be changed."""
    if _KEPT.get() is not None:
        yield
        return
    token = _KEPT.set({})
    try:
        yield
    finally:
        _KEPT.reset(token)


def phases_at_points(micro, points: np.ndarray, spacing: float = 0.0) -> np.ndarray:
    """:func:`phases_of` (uint8) in the box of a structure, once for the functions of its phases
    that are asked together at the same points (:func:`phases_kept`)."""
    kept = _KEPT.get()
    if kept is None:
        return phases_of(micro, points, spacing).astype(np.uint8)
    key = (id(micro), len(points), hash(points.tobytes()))
    if key not in kept:
        try:
            kept[key] = phases_of(micro, points, 0.0).astype(np.uint8), micro
        except NotImplementedError:  # (read in an image: one for each spacing)
            return phases_of(micro, points, spacing).astype(np.uint8)
    return kept[key][0]


def distance_of_voxels(micro, phase: int, grid: Grid, band: float, flat=False) -> np.ndarray:
    """The signed distance of the centres of the voxels of a grid to the boundary of a phase of a
    structure (negative in the phase), half a voxel before those of the other side
    (:func:`distance_outside`), exact within ``band``. The voxels around a part of the box count
    too, and those across the faces of a periodic box (:func:`phases_around`); with ``flat``, those
    of the plane alone for a grid one voxel thick."""
    key, kept = (*grid_key(grid), flat), _KEPT.get()
    found = None if kept is None else kept.get((id(micro), band))  # (of the grid last asked)
    if found is None or found[0] != key:
        reach = band + 0.5 * float(sampled_spacing(grid).max())
        along = np.where(flat & np.equal(grid.whole.shape, 1), 0.0, reach)
        found = (key, *phases_around(micro, grid, along), micro)
        if kept is not None:
            kept[id(micro), band] = found
    _, phases, around, _ = found
    inside, h = phases == phase, around.grid.spacing
    within = distance_outside(inside, h, around.wrap, band)[around.part]
    return distance_outside(~inside, h, around.wrap, band)[around.part] - within


def function_of_voxels(micro, phase: int, grid: Grid) -> np.ndarray:
    """The function of a phase of a structure that has none of its own: the distance between its
    voxels (:func:`distance_of_voxels`), those of the plane for a grid one voxel thick, clipped to
    the band of the grid (float32)."""
    band = band_of(grid)
    data = distance_of_voxels(micro, phase, grid, band, flat=True)
    return np.clip(data, -band, band).astype(np.float32)


def grid_key(grid: Grid) -> tuple:
    """A key of the points of a grid and of its band, which are those of the whole that a block is
    cut from (for the caches of the functions of all the phases, computed together)."""
    whole = grid.whole
    box = (*whole.origin.tolist(), *whole.spacing.tolist())
    return (grid.shape, grid.first, whole.shape, *box)


def union_level_set(micro, phases, grid: Grid) -> VoxelImage:
    """The implicit function of the union of ``phases`` of a structure, one or several, on a
    grid (:func:`function_of_union`)."""
    if len(phases) == 1:
        k = int(phases[0])
        return micro.level_set(grid=grid) if k == 1 else micro.phase_level_set(k, grid=grid)
    others = [k for k in micro.implicit_phases() if k not in phases]
    with phases_kept():
        fields = {k: micro.phase_level_set(k, grid=grid) for k in others}
    values = function_of_union({k: field.data for k, field in fields.items()}, phases)
    return fields[others[0]].with_data(values)


def implicit_functions(
    micro, shape=None, *, voxel_size=None, grid=None
) -> list[tuple[str, object]]:
    """The implicit functions that describe a microstructure, on the voxel centres of a
    grid (as :meth:`~morphogen.models.base.Microstructure.level_set`), with the suffix of
    their files: its level set alone (suffix ``""``) for two phases; for several, the
    function of each phase (``"_phase<k>"``), in the order of the phases."""
    where = {"shape": shape, "voxel_size": voxel_size, "grid": grid}
    phases = micro.implicit_phases()
    if phases == [0, 1]:
        return [("", micro.level_set(**where))]
    with phases_kept():
        return [(f"_phase{k}", micro.phase_level_set(k, **where)) for k in phases]


def lattice_boxes(centre, reach: float, grid: Grid, lengths=None, axes=(0, 1, 2), once=False):
    """The points of a grid within ``reach`` of ``centre`` along each of ``axes`` (a box
    around it), for the centre and, with the ``lengths`` of a periodic box, for each of
    its periodic images that comes that close to the grid: yields the slices of the points
    along the axes and their coordinates from the image of the centre (one array per axis,
    to broadcast). With ``once``, each point is that of its nearest image alone (they overlap
    where the box is not twice as long as ``reach``)."""
    ranges = []
    for a, c in zip(axes, centre, strict=True):
        h = float(grid.spacing[a])
        x0 = float(grid.origin[a]) + 0.5 * h
        n = int(grid.shape[a])
        images = [0.0]
        if lengths is not None:
            period = float(lengths[a])
            first = math.floor((x0 - reach - c) / period)
            last = math.ceil((x0 + (n - 1) * h + reach - c) / period)
            images = [m * period for m in range(first, last + 1)]
        along, half = [], math.inf if lengths is None or not once else 0.5 * period
        for shift in images:
            lo = max(0, math.ceil((c + shift - min(reach, half) - x0) / h - 1e-9))
            hi = min(n - 1, math.floor((c + shift + reach - x0) / h + 1e-9))
            if reach >= half:  # (up to the first point of the next image)
                hi = min(hi, math.ceil((c + shift + half - x0) / h - 1e-9) - 1)
            if hi >= lo:
                along.append((slice(lo, hi + 1), x0 + np.arange(lo, hi + 1) * h - (c + shift)))
        if not along:
            return
        ranges.append(along)
    if len(ranges) == 2:
        for sa, da in ranges[0]:
            for sb, db in ranges[1]:
                yield (sa, sb), (da[:, None], db[None, :])
        return
    for sa, da in ranges[0]:
        for sb, db in ranges[1]:
            for sc, dc in ranges[2]:
                yield (sa, sb, sc), (da[:, None, None], db[None, :, None], dc[None, None, :])


# -- images of a part of the box of a structure ----------------------------------------------------


def covers(grid: Grid, domain: Domain) -> bool:
    """Whether a grid is as long as the box of a structure along the three axes: that of its whole
    image, whose faces meet if it is periodic, and not of a part of it (a plane, a block)."""
    return bool(np.allclose(grid.domain.lengths, domain.lengths, rtol=1e-9, atol=0.0))


class Around(NamedTuple):
    """The voxels of a part of the box of a structure and those around it, as a ``grid``, the
    place of the ``part`` in it, and whether its faces meet (``wrap``: the whole of a periodic
    box)."""

    grid: Grid
    part: tuple[slice, ...]
    wrap: bool


def voxels_around(grid: Grid, domain: Domain, reach) -> Around:
    """The voxels of a part of the box of a structure (a plane, a block) and those within ``reach``
    of them (one length, or one along each axis): what the distances between voxels look at, which
    the part alone does not hold; none beyond the faces of a window. A plane without the thickness
    of a voxel (that of a mesh of the plane, an image of one voxel through the box) is given the
    size of its voxels, or that of the box where it is thinner; a plane of the voxels of a volume
    keeps theirs, whatever their shape. The grid itself, on the whole box."""
    whole, first, shape = grid.whole, np.asarray(grid.first), np.asarray(grid.shape)
    lengths = np.asarray(domain.lengths, dtype=float)
    h, flat = np.array(grid.spacing, dtype=float), np.equal(whole.shape, 1)
    wide = float(sampled_spacing(grid).min())
    through = np.isclose(h, lengths, rtol=1e-9, atol=0.0)
    given = flat & (through | (h <= 0.25 * wide) | (h >= 4.0 * wide)) & (np.asarray(reach) > 0.0)
    if given.any() and not flat.all():
        h[given] = np.where(1.5 * wide < lengths, wide, lengths)[given]  # (all of a thinner box)
        size = np.where(given, h, whole.domain.lengths)
        lower = whole.domain.lower + 0.5 * (whole.domain.lengths - size)
        whole = Grid(Domain(tuple(size), origin=tuple(lower), periodic=False), whole.shape)
        grid = whole.part(first, first + shape)
    if covers(grid, domain):
        return Around(grid, tuple(slice(0, int(n)) for n in shape), domain.periodic)
    before = after = np.minimum(np.ceil(reach / h), np.ceil(lengths / h)).astype(int)
    if not domain.periodic:
        lower, upper = grid.domain.lower, grid.domain.upper
        before = np.clip(np.floor((lower - domain.lower) / h + 1e-6).astype(int), 0, before)
        after = np.clip(np.floor((domain.upper - upper) / h + 1e-6).astype(int), 0, after)
    part = tuple(slice(int(b), int(b + n)) for b, n in zip(before, shape, strict=True))
    return Around(grid.part(-before, shape + after), part, False)


class _Block(NamedTuple):
    """Voxels of an axis of a grid that lie in the box, or in one of its periodic images: from the
    index ``start`` to ``end`` in the grid moved by ``shift``, the ``voxels`` of the grid that they
    are, and which of them each is (``at``)."""

    start: int
    end: int
    shift: float
    voxels: np.ndarray
    at: np.ndarray


def _blocks_of(grid: Grid, domain: Domain, axis: int) -> list[_Block]:
    """The voxels of an axis of a grid at their places in a periodic box, by blocks: those that
    are voxels of the box too, each once, or those of each image of the box where the voxels are
    no whole fraction of it."""
    period, h = float(domain.lengths[axis]), float(grid.spacing[axis])
    index, n = np.arange(grid.shape[axis]), round(period / h)
    turns = np.floor((grid.centers(axis) - domain.lower[axis]) / period + 1e-9).astype(int)
    blocks = []
    if abs(n * h - period) > 1e-9 * period:
        for turn in np.unique(turns):
            voxels = index[turns == turn]
            start, end = int(voxels[0]), int(voxels[-1]) + 1
            blocks.append(_Block(start, end, turn * period, voxels, voxels - start))
        return blocks
    places = index - turns * n
    needed = np.unique(places)
    for run in np.split(needed, np.flatnonzero(np.diff(needed) > 1) + 1):
        start, end = int(run[0]), int(run[-1]) + 1
        voxels = index[(places >= start) & (places < end)]
        blocks.append(_Block(start, end, 0.0, voxels, places[voxels] - start))
    return blocks


def in_the_box(values_of, grid: Grid, domain: Domain) -> np.ndarray:
    """``values_of(grid)`` for a structure of ``domain`` and a grid that may go beyond the faces
    of its box: where it is periodic, the voxels beyond are read at their places in the box, by
    blocks (a structure does not always have its images beyond its box)."""
    if not domain.periodic:
        return values_of(grid)
    along = [_blocks_of(grid, domain, axis) for axis in range(3)]
    if all(len(b) == 1 and (b[0].start, b[0].end, b[0].shift) == (0, n, 0.0)
           for b, n in zip(along, grid.shape, strict=True)):  # fmt: skip
        return values_of(grid)
    out, first = None, np.asarray(grid.first)
    for blocks in itertools.product(*along):
        moved, shift = grid.whole, np.array([b.shift for b in blocks])
        if shift.any():
            box = dataclasses.replace(moved.domain, origin=tuple(moved.origin - shift))
            moved = Grid(box, moved.shape)
        block = moved.part(first + [b.start for b in blocks], first + [b.end for b in blocks])
        values = np.asarray(values_of(block))
        if out is None:
            out = np.empty(grid.shape, dtype=values.dtype)
        out[np.ix_(*(b.voxels for b in blocks))] = values[np.ix_(*(b.at for b in blocks))]
    return out


def phases_around(micro, grid: Grid, reach) -> tuple[np.ndarray, Around]:
    """The phases of a structure on the voxels of a grid and on those around it
    (:func:`voxels_around`): what the distances between voxels are computed from."""
    around = voxels_around(grid, micro.domain, reach)
    phases = in_the_box(lambda g: micro.voxelize(grid=g).data, around.grid, micro.domain)
    return phases, around


def images_on(centers, reach, grid: Grid, domain: Domain, once=False):
    """The objects of a domain that come to the box of a grid, each periodic image of those of a
    periodic one, for the kernels that put them on the voxels: which object each is (in their
    order, the images of one after the other) and its centre, ``reach`` being how far each object
    extends from its centre. With ``once``, the images nearest to some point of this box alone, for
    spheres: no other covers a point that the nearest does not (a thin box has very many)."""
    centers = np.ascontiguousarray(centers, dtype=float).reshape(-1, 3)
    reach = np.ascontiguousarray(np.broadcast_to(np.asarray(reach, dtype=float), len(centers)))
    box = (np.asarray(v, dtype=float) for v in (grid.domain.lower, grid.domain.upper))
    lengths = np.asarray(domain.lengths, dtype=float)
    return images_in_box(centers, reach, *box, lengths, bool(domain.periodic), bool(once))


def images_in_turn(centers, reach, grid: Grid, domain: Domain, once: bool, at_once=1 << 18):
    """:func:`images_on` for objects that lie on one another, the first on top: some at a time, for
    a kernel that stops where those below are hidden (at least once, without objects too)."""
    for start in range(0, max(len(centers), 1), at_once):
        some = slice(start, start + at_once)
        which, places = images_on(centers[some], reach[some], grid, domain, once)
        yield start + which, places


def ordered_cover(shape, band: float, objects, n_parts: int):
    """The implicit functions of the visible parts of objects that cover one another, the
    first on top. ``objects`` yields, in that order and for each object and each box of
    points near it (:func:`lattice_boxes`), ``(slices, cover, parts)``: the implicit
    function ``cover`` of the object at these points (negative inside it) and, for each
    of the parts of the objects (its phases, or the rings of an osteon), its function
    there, or None where the object has no such part. The visible part of an object is
    what lies in it and in none of those on top: the maximum of its function and of
    minus the smallest function of those on top. Returns the functions of the ``n_parts``
    parts (the minimum over the objects) and the smallest function of all the objects
    (positive where nothing covers), clipped to ``band``."""
    parts = np.full((n_parts, *shape), band, dtype=np.float32)
    top = np.full(shape, band, dtype=np.float32)  # the smallest function of those on top
    for slices, cover, functions in objects:
        above = -top[slices]
        for k, f in enumerate(functions):
            if f is None:
                continue
            view = parts[(k, *slices)]
            np.minimum(view, np.maximum(f, above), out=view)
        view = top[slices]
        np.minimum(view, cover, out=view)
    np.clip(parts, -band, band, out=parts)
    np.clip(top, -band, band, out=top)
    return parts, top
