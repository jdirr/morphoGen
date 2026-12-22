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
* ``level_set`` and ``level_set_at``: the function of phase 1, on a grid and at points;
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

import inspect
import math

import numpy as np
from scipy import ndimage

from morphogen.domain import Grid
from morphogen.image import VoxelImage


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
    in which a structure without point queries is read."""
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
    try:
        functions_at(micro, np.reshape(np.asarray(micro.domain.lower, dtype=float), (1, 3)), 1.0)
    except NotImplementedError:
        return False
    return True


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
    three axes for a single voxel)."""
    spacing, sampled = np.asarray(grid.spacing, dtype=float), np.array(grid.shape) > 1
    return spacing[sampled] if sampled.any() else spacing


def band_of(grid: Grid) -> float:
    """The band of a grid: :data:`BAND` times its largest spacing, of those that it samples (a
    section has the band of the volume it is cut from)."""
    return BAND * float(sampled_spacing(grid).max())


def distance_outside(mask: np.ndarray, spacing, periodic: bool, band: float = math.inf):
    """The distance of the centres of the voxels of ``mask`` to the nearest centre outside it,
    exact up to ``band`` and at least ``band`` beyond (periodic: on a copy wrapped over the
    band; inf where the mask is the whole image)."""
    if not mask.any():
        return np.zeros(mask.shape)
    if mask.all():
        return np.full(mask.shape, np.inf)
    if periodic:
        h = np.broadcast_to(np.asarray(spacing, dtype=float), (mask.ndim,))
        pad = [min(n, math.ceil(band / s) + 1) for n, s in zip(mask.shape, h, strict=True)]
        tiled = np.pad(mask, [(p, p) for p in pad], mode="wrap")
        d = ndimage.distance_transform_edt(tiled, sampling=spacing)
        return d[tuple(slice(p, p + n) for p, n in zip(pad, mask.shape, strict=True))]
    return ndimage.distance_transform_edt(mask, sampling=spacing)


def distance_of_voxels(inside: np.ndarray, grid: Grid, periodic: bool) -> np.ndarray:
    """The function of a set of voxels of a grid, for the structures whose phases have none of
    their own: the signed distance of the centres to those of the other side (negative in the
    set), less half a voxel (the interfaces are half-way), across the faces of a periodic
    box, clipped to the band of the grid (float32)."""
    band, half = band_of(grid), 0.5 * float(np.min(grid.spacing))
    within = distance_outside(inside, grid.spacing, periodic, band + half)
    beyond = distance_outside(~inside, grid.spacing, periodic, band + half)
    data = np.where(inside, -(within - half), beyond - half)
    return np.clip(data, -band, band).astype(np.float32)


def grid_key(grid: Grid) -> tuple:
    """A key of the points of a grid (for the caches of the functions of all the phases,
    computed together)."""
    return (
        tuple(int(n) for n in grid.shape),
        tuple(float(v) for v in grid.origin),
        tuple(float(v) for v in grid.spacing),
    )


def union_level_set(micro, phases, grid: Grid) -> VoxelImage:
    """The implicit function of the union of ``phases`` of a structure, one or several, on a
    grid (:func:`function_of_union`)."""
    if len(phases) == 1:
        k = int(phases[0])
        return micro.level_set(grid=grid) if k == 1 else micro.phase_level_set(k, grid=grid)
    others = [k for k in micro.implicit_phases() if k not in phases]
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
    return [(f"_phase{k}", micro.phase_level_set(k, **where)) for k in phases]


def lattice_boxes(centre, reach: float, grid: Grid, lengths=None, axes=(0, 1, 2)):
    """The points of a grid within ``reach`` of ``centre`` along each of ``axes`` (a box
    around it), for the centre and, with the ``lengths`` of a periodic box, for each of
    its periodic images that comes that close to the grid: yields the slices of the points
    along the axes and their coordinates from the image of the centre (one array per axis,
    to broadcast)."""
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
        along = []
        for shift in images:
            lo = max(0, math.ceil((c + shift - reach - x0) / h - 1e-9))
            hi = min(n - 1, math.floor((c + shift + reach - x0) / h + 1e-9))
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
