"""Parts and channels as built by powder bed fusion: the surfaces that the process leaves on
a part of any shape, by the slope of each, and the section of a channel as built.

The struts of the lattices have theirs in :mod:`morphogen.lattices.asbuilt`; the same
:class:`~morphogen.lattices.asbuilt.AsBuilt` describes the process here, on any surface.

**The displacement.** A point of the drawn surface, its normal ``n`` out of the solid, faces
down by ``u = -n · b`` (``b`` the build direction: 1 on a horizontal roof, 0 on a wall, less
than 0 on the surfaces that face up). As built, it moves along ``n`` by::

    T(u) = offset · √(1 - u²) + sink · max(u, 0) + dross · max(u, 0)^p

* ``offset``: the displacement of the contours in the plane of the layers, all of it on the
  walls, none on the horizontal surfaces, whose height the layers set (with ``in_plane``;
  without it, as on the struts, ``offset`` on every surface);
* ``sink``: the depth to which the melt reaches below its layer. A pool that melts the
  depth ``sink`` under each layer shifts a downward surface down by it, by ``sink · u``
  along its normal;
* ``dross``: what sags or fuses under the flattest surfaces, where the pool lies on powder
  alone; ``p`` (``dross_exponent``) its fall with the slope. Its part ``beads`` is beads of
  powder, as on the struts.

On the four parts of NIST's Overhang Part X4 (nickel alloy 625, layers of 20 µm), this law
fits the wall of a channel 4 mm in diameter, from its floor to its roof, to 8 to 10 µm, and
then gives a face at 45° to 13 to 20 µm (:mod:`morphogen.validation.overhangs`).

**Parts.** :func:`as_built_part` moves the surface of a part so on its voxels: a structure of
morphoGen, a voxel image or a triangle surface (:func:`morphogen.mesh.distance.read_surface`
reads those of STL files). With ``d`` the signed distance to the drawn surface and ``n`` its
gradient, the solid as built is ``d < T(-n · b)``: each point of space belongs to the
nearest point of the surface. Where the dross of a roof comes down past the middle of a gap,
or along a wall, the nearest point is no longer on the roof: the segments of length ``T``
under each point of the surface are drawn there too. The part is sliced in layers before
(``layer``: each holds the section of the part at its mid-height), nothing is added below the
plate on which it stands (``plate``), and the particles and the beads of the powder are drawn
over its surface, as many on average as on a strut. :func:`part_offset_for_density` finds the
``offset`` with which the part has the density at which it was weighed.

**Channels.** :func:`as_built_channel` gives in closed form the section of a straight
circular channel, its axis at an angle from the plate: its contour, area, hydraulic diameter,
width and height. :func:`compensated_channel` gives the section to draw for a channel that
is built round: its roof steeper than that of a circle, and ending in a peak.

The displacement of a surface depends here on its slope alone, not on the width of the
overhang nor on what lies under it: a law measured on roofs of a few millimetres does not
hold for a wide flat one, which curls up or collapses, nor for surfaces held by supports.

::

    from morphogen.lattices import AsBuilt
    from morphogen.printing import as_built_channel, compensated_channel

    process = AsBuilt(layer=0.02, offset=0.068, in_plane=True, sink=0.237, dross=0.375,
                      dross_exponent=11.1, beads=0.0, coverage=(0.0, 0.0, 0.0))    # mm
    channel = as_built_channel(1.0, process)                     # drawn 2 mm in diameter
    print(channel.height, channel.area, channel.hydraulic_diameter)
    contour = compensated_channel(1.0, process).drawn_contour    # to draw instead
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage, _part_unit
from morphogen.lattices.asbuilt import BEAD_COVER, AsBuilt, _false_position
from morphogen.lattices.roughness import FIELDS, _Canvas

__all__ = [
    "Channel",
    "as_built_channel",
    "as_built_part",
    "compensated_channel",
    "displacement",
    "part_offset_for_density",
]

#: The smoothing of a phase image before its distances, and of these before their slopes, in
#: voxels
_SMOOTHING = (1.0, 2.0)
#: The norm of the gradient of a distance under which two points of the surface are as near,
#: for the distances of a level set and for the smoothed ones of a phase image
_RIDGE = (0.995, 0.9)
#: The cosine between two normals under which they are those of two surfaces
_OTHER = 0.95


def displacement(surface: AsBuilt, u) -> np.ndarray:
    """The displacement ``T(u)`` of a surface that faces down by ``u`` (-1 up, 0 vertical, 1
    down), along its normal out of the solid, its dross to its full depth (see the module)."""
    return surface.offset + surface.fused_at(u) + float(surface.beads) * surface.dross_at(u)


# -- the channels ------------------------------------------------------------------


@dataclass(frozen=True)
class Channel:
    """The section of a straight channel normal to its axis: the angles ``theta`` around the
    axis (radians, from one side; ``pi / 2`` its top), the radius ``drawn`` at each and that
    as ``built``; ``angle``, that of the axis from the plate (degrees)."""

    theta: np.ndarray
    drawn: np.ndarray
    built: np.ndarray
    angle: float = 0.0

    @property
    def closed(self) -> bool:
        """Whether the metal reaches the axis: the channel is then taken as closed, its area
        zero (what is left of it on each side is not that of these sections)."""
        return bool(np.any(self.built <= 0.0))

    def _contour(self, r) -> np.ndarray:
        return np.stack([r * np.cos(self.theta), r * np.sin(self.theta)], axis=1)

    @property
    def contour(self) -> np.ndarray:
        """The contour as built: its points, across the channel and upward from its axis."""
        return self._contour(self.built)

    @property
    def drawn_contour(self) -> np.ndarray:
        """The contour drawn, as :attr:`contour`."""
        return self._contour(self.drawn)

    @property
    def area(self) -> float:
        """The open area of the section as built."""
        if self.closed:
            return 0.0
        x, y = self.contour.T
        return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))

    @property
    def perimeter(self) -> float:
        """The length of the contour as built (0: a closed channel)."""
        if self.closed:
            return 0.0
        c = self.contour
        return float(np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1).sum())

    @property
    def hydraulic_diameter(self) -> float:
        """Four times the area over the perimeter, as built (0: a closed channel)."""
        return 0.0 if self.closed else 4.0 * self.area / self.perimeter

    @property
    def width(self) -> float:
        """The extent of the section as built across the channel (0: closed)."""
        return 0.0 if self.closed else float(np.ptp(self.contour[:, 0]))

    @property
    def height(self) -> float:
        """The opening on the axis of the channel, from its floor to its roof as built, where
        the dross hangs the lowest (0: closed)."""
        if self.closed:
            return 0.0
        top, floor = np.interp([0.5 * np.pi, 1.5 * np.pi], self.theta, self.built)
        return float(top + floor)


def _around(points: int) -> np.ndarray:
    points = int(points)
    if points < 16:
        raise ValueError("channel: at least 16 points around it")
    return 2.0 * np.pi * np.arange(points) / points


def _inclination(angle: float) -> float:
    angle = float(angle)
    if not 0.0 <= angle <= 90.0:
        raise ValueError("channel: angle from 0 (along the plate) to 90 degrees (upright)")
    return math.cos(math.radians(angle))


def as_built_channel(
    radius: float, surface: AsBuilt, *, angle: float = 0.0, points: int = 720
) -> Channel:
    """The section as built of a channel drawn circular, of ``radius``, its axis at ``angle``
    degrees from the build plate: at ``θ`` from its side, its wall faces down by ``u = cos(angle)
    sin θ`` and moves inward by :func:`displacement`. ``points`` around it."""
    if not radius > 0:
        raise ValueError("channel: a positive radius")
    theta = _around(points)
    u = _inclination(angle) * np.sin(theta)
    built = np.maximum(float(radius) - displacement(surface, u), 0.0)
    return Channel(theta, np.full(len(theta), float(radius)), built, float(angle))


def _half_contour(x, y, normal: float, theta) -> np.ndarray:
    """The radii at the angles ``theta`` of a contour symmetrical across the axis ``x = 0``,
    from its right half, from its floor to its top (``x``, ``y``): the two halves cut where
    they cross; where they do not meet, the floor closed flat, the top by their tangents
    there (the ``normal`` of the last point, radians), a peak."""
    inside = np.nonzero(x > 0.0)[0]
    first, last = int(inside[0]), int(inside[-1])

    def crossing(k: int, m: int) -> float:
        return float(y[k] + (y[m] - y[k]) * x[k] / (x[k] - x[m]))

    floor = crossing(first, first - 1) if first > 0 else float(y[0])
    if last < len(x) - 1:
        peak = crossing(last, last + 1)
    else:
        peak = float(y[-1] + x[-1] * math.cos(normal) / max(math.sin(normal), 1e-12))
    x, y = x[first : last + 1], y[first : last + 1]
    way = np.linspace(0.0, 1.0, max(len(theta) // 4, 16))
    x = np.r_[x[0] * way[:-1], x, x[-1] * (1.0 - way[1:])]
    y = np.r_[floor + way[:-1] * (y[0] - floor), y, y[-1] + way[1:] * (peak - y[-1])]
    return np.interp(np.arcsin(np.clip(np.sin(theta), -1.0, 1.0)), np.arctan2(y, x), np.hypot(x, y))


def compensated_channel(
    radius: float, surface: AsBuilt, *, angle: float = 0.0, points: int = 720
) -> Channel:
    """The section to draw for a channel built circular, of ``radius``, its axis at ``angle``
    degrees from the build plate (``drawn``; ``built``: that circle): the contour whose
    points, moved along its normals by :func:`displacement`, come on the circle.

    The point of the circle at ``φ`` comes from one drawn where the normal is at ``ψ``, its
    own displacement ``T`` changing with ``ψ``: ``dT = R sin(φ - ψ) dφ``, integrated upward
    from the side (``φ = ψ = 0``). The normal lags behind that of the circle, so the drawn
    roof is steeper and ends in a peak, where its two sides, extended straight, meet: a
    channel drawn with a round top cannot be built round but for radii beyond ``4 T'(1)``."""
    from scipy.integrate import solve_ivp

    if not radius > 0:
        raise ValueError("channel: a positive radius")
    theta = _around(points)
    slope, radius = _inclination(angle), float(radius)
    if not radius + surface.offset > 0:
        raise ValueError("channel: the offset leaves no channel to draw")

    def lag(phi, psi):
        u = slope * np.sin(psi)
        rate = surface.sink + surface.dross * surface.dross_exponent * np.where(
            u > 0, u, 0.0
        ) ** max(surface.dross_exponent - 1.0, 0.0)
        rate = np.maximum(rate * slope * np.cos(psi), 1e-6 * radius)
        return radius * np.sin(phi - psi) / rate

    top = 0.5 * np.pi
    phi = np.linspace(0.0, top, max(int(points), 180))
    psi = solve_ivp(lag, (0.0, top), [0.0], method="Radau", t_eval=phi, rtol=1e-8, atol=1e-10)
    psi = np.minimum(psi.y[0], phi)
    phi, psi = np.r_[-phi[:0:-1], phi], np.r_[-phi[:0:-1], psi]  # no lag below the sides
    u = slope * np.sin(psi)
    depth = surface.sink * np.maximum(u, 0.0) + surface.dross_at(u)
    # the offset: a disc in the plane of the layers is an ellipse across the channel
    rise = 1.0 - slope**2 if surface.in_plane else 1.0
    span = np.maximum(np.hypot(np.cos(psi), math.sqrt(rise) * np.sin(psi)), 1e-12)
    x = radius * np.cos(phi) + (depth + surface.offset / span) * np.cos(psi)
    y = radius * np.sin(phi) + (depth + rise * surface.offset / span) * np.sin(psi)
    drawn = _half_contour(x, y, psi[-1], theta)
    return Channel(theta, drawn, np.full(len(theta), radius), float(angle))


# -- the parts ---------------------------------------------------------------------


def _drawn(part, phase: int, surface: AsBuilt, shape, voxel_size):
    """The grid of a part, a field negative in it with the drawn surface on its zeros, and
    whether that field is a phase image (smoothed)."""
    from morphogen.mesh.surface import SurfaceMesh
    from morphogen.models.base import Microstructure

    if isinstance(part, VoxelImage):
        data = np.asarray(part.data)
        if data.dtype.kind in "iub":
            mode = "wrap" if part.periodic else "nearest"
            solid = (data == phase).astype(float)
            return part.grid(), 0.5 - ndimage.gaussian_filter(solid, _SMOOTHING[0], mode=mode), True
        if part.name not in ("level_set", "signed_distance"):
            raise ValueError("as built: a voxel image of phases or a level set")
        return part.grid(), data.astype(float), False
    if isinstance(part, SurfaceMesh):
        from morphogen.lattices.roughness import _grid
        from morphogen.mesh.distance import signed_distance_grid

        lower, upper = part.vertices.min(axis=0), part.vertices.max(axis=0)
        grow = max(float(surface.offset), 0.0) + float(surface.deepest_at(1.0))
        grow += 2.0 * surface.largest_particle()
        if voxel_size is None:
            h = float((upper - lower + 2.0 * grow).max()) / int(96 if shape is None else shape)
        else:
            h = float(voxel_size)
        grow += 2.0 * h
        origin, spacing, dims = _grid(lower - grow, upper + grow, h, None)
        domain = Domain(size=tuple(spacing * dims), origin=tuple(origin), periodic=False)
        grid = Grid(domain, tuple(int(v) for v in dims))
        return grid, signed_distance_grid(part, grid), False
    if isinstance(part, Microstructure):
        if shape is None and voxel_size is None:
            shape = 96
        grid = part.grid(shape, voxel_size=voxel_size)
        try:
            return grid, np.asarray(part.phase_level_set(phase, grid=grid).data, float), False
        except NotImplementedError:
            image = part.voxelize(shape, voxel_size=voxel_size)
            return _drawn(image, phase, surface, None, None)
    raise TypeError("as built: a structure, a voxel image or a triangle surface")


def _slopes(distance, spacing, periodic: bool, smooth: float):
    """The unit normals of a field of distances, its gradient over its norm, and the
    divergence of these, and its ridges. Where two points of the surface are as near (the
    gradient falls short of one), the differences toward the surface: the normal of one of
    them, not the mean of both."""
    from morphogen.models.tissue import _gradient

    if smooth > 0:
        mode = "wrap" if periodic else "nearest"
        distance = ndimage.gaussian_filter(distance, smooth, mode=mode)
    grads = _gradient(distance, spacing, periodic)
    norm = np.sqrt(sum(g * g for g in grads))
    ridge = norm < _RIDGE[1 if smooth > 0 else 0]
    if ridge.any():
        away = np.abs(distance)
        for a, g in enumerate(grads):
            if distance.shape[a] < 2:
                continue
            step = np.diff(away, axis=a) / spacing[a]
            ends = [(0, 0)] * 3
            ends[a] = (1, 1)
            step = np.pad(step, ends)
            if periodic:
                wrap = (np.take(away, 0, axis=a) - np.take(away, -1, axis=a)) / spacing[a]
                step[(slice(None),) * a + (0,)] = step[(slice(None),) * a + (-1,)] = wrap
            before = np.take(step, np.arange(distance.shape[a]), axis=a)
            after = np.take(step, np.arange(1, distance.shape[a] + 1), axis=a)
            toward = np.where(before >= -after, np.maximum(before, 0.0), np.minimum(after, 0.0))
            g[ridge] = (np.sign(distance) * toward)[ridge]
        norm = np.sqrt(sum(g * g for g in grads))
    norm = np.where(norm > 1e-12, norm, 1.0)
    normals = [g / norm for g in grads]
    bend = sum(_gradient(n, spacing, periodic)[a] for a, n in enumerate(normals))
    return normals, bend, ridge


def as_built_part(
    part,
    surface: AsBuilt,
    *,
    phase: int = 1,
    shape: int | None = None,
    voxel_size: float | None = None,
    plate: bool | None = None,
    seed: int = 0,
    field: str = "phase",
) -> VoxelImage:
    """The voxel image of ``part`` as built with ``surface`` (see the module): ``part``, the
    ``phase`` of a structure of morphoGen (on ``shape`` voxels along its longest edge, 96 by
    default, or voxels of ``voxel_size``) or of a voxel image (on its voxels), or a closed
    triangle surface (in its box, grown by what the process adds; ``shape`` and
    ``voxel_size`` as for a structure). ``plate``: whether the part stands on the plate, its
    lowest points on it and nothing below (by default, unless it is periodic); the layers
    are counted from there. A periodic part is built along one of its axes, its layers a whole
    number across its period. The particles and the beads of the powder are drawn from
    ``seed``; voxels too coarse for them are refused. ``field``: the ``phase`` (uint8, 1 the
    solid) or the ``level_set`` (negative inside). The image keeps the unit of ``part``."""
    from morphogen.models.tissue import signed_distance

    if not isinstance(surface, AsBuilt):
        raise TypeError("as built: the surfaces of the process, an AsBuilt")
    if field not in FIELDS:
        raise ValueError(f"field: one of {', '.join(FIELDS)}")
    if surface.roughness is not None:
        raise ValueError(
            "as built: the residual roughness is that of struts (morphogen.lattices), not of "
            "parts of any shape: roughness=None"
        )
    grid, values, smoothed = _drawn(part, int(phase), surface, shape, voxel_size)
    spacing = np.asarray(grid.spacing, dtype=float)
    origin = np.asarray(grid.origin, dtype=float)
    periodic = bool(grid.domain.periodic)
    plate = (not periodic) if plate is None else bool(plate)
    if plate and periodic:
        raise ValueError("as built: a periodic part stands on no plate")
    h = float(spacing.max())
    powder = max(surface.coverage) > 0 or (surface.beads > 0 and surface.dross > 0)
    if powder and h > 0.5 * surface.powder[1]:
        raise ValueError(
            f"as built: voxels of {h:g} do not resolve the powder (d50 {surface.powder[1]:g}): "
            "smaller voxels, or a surface without particles nor beads (coverage=(0, 0, 0), "
            "beads=0)"
        )
    if not (values < 0).any():
        raise ValueError("as built: no solid at this resolution")
    b = surface.direction
    deepest = abs(float(surface.offset)) + float(surface.sink + surface.dross)
    band = 4.0 * h
    reach = deepest + float(surface.layer) + 2.0 * band
    distance = -signed_distance(-values, spacing, periodic, reach=reach)
    normals, bend, ridge = _slopes(distance, spacing, periodic, _SMOOTHING[1] if smoothed else 0.0)
    down = np.clip(-sum(n * c for n, c in zip(normals, b, strict=True)), -1.0, 1.0)

    # the heights of the voxels along the build direction, from the plate
    up = np.zeros(grid.shape)
    for a, n in enumerate(grid.shape):
        along = (origin[a] + (np.arange(n) + 0.5) * spacing[a]) * b[a]
        up = up + along.reshape([-1 if k == a else 1 for k in range(3)])
    if plate:
        up = up - _lowest(up, distance, normals, b, spacing)
    drawn = distance
    if surface.layer > 0:
        drawn = _layered(distance, up, b, spacing, float(surface.layer), periodic, grid)
    level = drawn - surface.offset - surface.fused_at(down)
    _beyond(level, distance, normals, down, ridge, surface, spacing, periodic)
    if plate:
        level = np.where(up < 0, np.maximum(level, -up), level)
    canvas = _Canvas(origin, spacing, grid.shape, periodic, band)
    canvas.data[...] = np.clip(level, -band, band)
    counts = {"particles": 0, "beads": 0}
    if powder:
        counts = _powder(canvas, distance, normals, bend, down, surface, spacing, int(seed))
        if plate:
            canvas.data[...] = np.where(up < 0, np.maximum(canvas.data, -up), canvas.data)
    domain = replace(grid.domain, unit=_part_unit(part, None, ""))  # the grid of an image has none
    metadata = {
        "model": "part_as_built",
        "domain": domain.to_dict(),
        "seed": int(seed),
        **counts,
        "surface": surface.to_dict(),
    }
    if field == "level_set":
        return VoxelImage.from_grid(canvas.data, grid, name="level_set", metadata=metadata)
    return VoxelImage.from_grid((canvas.data < 0).astype(np.uint8), grid, metadata=metadata)


def part_offset_for_density(
    part,
    surface: AsBuilt,
    density: float,
    *,
    phase: int = 1,
    shape: int | None = None,
    voxel_size: float | None = None,
    plate: bool | None = None,
    seed: int = 0,
    tol: float = 1e-3,
    steps: int = 30,
) -> float:
    """The offset of the surfaces (:attr:`~morphogen.lattices.asbuilt.AsBuilt.offset`) that gives
    ``part``, as built with ``surface``, the relative ``density`` it was weighed at: the mass of
    the specimen over that of a full block of the size of its box. Every other setting of
    ``surface`` is kept, and the solid fraction of the image of :func:`as_built_part` (``phase``,
    ``shape``, ``voxel_size``, ``plate`` and ``seed`` as there) is matched within ``tol``; for a
    closed triangle surface, the volume of its solid over that of its box as drawn.

    One weighing gives one number: how the metal added is shared between all the surfaces
    (``offset``) and those that look down (``dross``) is not known from it, and the offset found
    takes up everything else — pores, powder left in the lattice, an error of the drawn
    density. For a lattice, take its periodic cell: a small block also gains metal on its
    sides, outside of its box."""
    from morphogen.mesh.surface import SurfaceMesh

    target = float(density)
    if not 0.0 < target < 1.0:
        raise ValueError("offset for density: a relative density in (0, 1)")
    box = None
    if isinstance(part, SurfaceMesh):
        box = float(np.prod(part.vertices.max(axis=0) - part.vertices.min(axis=0)))

    def excess(offset: float) -> float:
        built = surface.replace(offset=float(offset))
        image = as_built_part(part, built, phase=phase, shape=shape, voxel_size=voxel_size,
                              plate=plate, seed=seed)  # fmt: skip
        size = float(np.prod(image.domain().size))
        reached.append(size ** (1.0 / 3.0) / max(image.data.shape))
        return float(image.data.mean()) * (1.0 if box is None else size / box) - target

    reached: list[float] = []
    start = float(surface.offset)
    one = other = (start, excess(start))
    step = reached[0]  # a voxel, then two, four...
    for _ in range(steps):
        if min(one[1], other[1]) <= 0.0 <= max(one[1], other[1]):
            break
        one = other
        x = one[0] + (step if one[1] < 0 else -step)
        other = (x, excess(x))
        step *= 2.0
    else:
        raise ValueError("offset for density: the density is not reached")
    low, high = sorted((one, other))
    return _false_position(excess, low, high, tol, steps)


def _lowest(up, distance, normals, b, spacing) -> float:
    """The height of the lowest point of a part: that of its surface, or the side of the
    grid where the part goes through it."""
    half = 0.5 * float(np.sum(np.abs(b) * spacing))
    inside = distance < 0
    lowest = float((up[inside] - np.minimum(half, -distance[inside])).min())
    toward = sum(n * c for n, c in zip(normals, b, strict=True))
    under = (np.abs(distance) < float(spacing.max())) & (toward < -0.5)
    if under.any():
        lowest = min(lowest, float((up - distance * toward)[under].min()))
    return lowest


def _layered(distance, up, b, spacing, layer: float, periodic: bool, grid) -> np.ndarray:
    """The distances read at the mid-height of the layer of each voxel."""
    if periodic:
        axis = int(np.argmax(np.abs(b)))
        if not np.isclose(abs(b[axis]), 1.0):
            raise ValueError("as built: a periodic part is built along one of its axes")
        period = float(grid.shape[axis] * spacing[axis])
        layer = period / max(1, round(period / layer))
    shift = (np.floor(up / layer) + 0.5) * layer - up
    places = np.indices(grid.shape, dtype=float)
    for a in range(3):
        places[a] += shift * b[a] / spacing[a]
    mode = "grid-wrap" if periodic else "nearest"
    return ndimage.map_coordinates(distance, places, order=1, mode=mode)


def _feet(distance, normals, spacing, width: float):
    """The voxels within ``width`` of the surface: their indices, the points of the surface
    nearest to them (in voxels from the first centre) and their normals."""
    cells = np.nonzero(np.abs(distance) < width)
    n = np.stack([c[cells] for c in normals], axis=1)
    feet = np.stack(cells, axis=1) - distance[cells][:, None] * n / spacing
    return cells, feet, n


def _beyond(level, distance, normals, down, ridge, surface, spacing, periodic: bool) -> None:
    """Draws on ``level`` the displacement of the surfaces beyond the points nearest to them:
    the segments of length ``T`` along their normals, where another surface is nearer (none
    from the corners, the ``ridge`` of the distances, where the surface has no normal)."""
    h = float(spacing.max())
    cells, feet, n = _feet(distance, normals, spacing, 0.6 * h)
    depth = surface.offset + surface.fused_at(down[cells])
    keep = (depth > 2.0 * h) & ~ridge[cells]
    feet, n, depth = feet[keep], n[keep], depth[keep]
    if not len(depth):
        return
    step = 0.5 * float(spacing.min())
    dims = np.array(level.shape)
    for s in np.arange(2.0 * h, float(depth.max()) + step, step):
        on = depth > s - step
        index = np.rint(feet[on] + s * n[on] / spacing).astype(np.int64)
        # the voxel from the plane of the surface at the foot of the segment
        value = np.sum((index - feet[on]) * spacing * n[on], axis=1) - depth[on]
        m = n[on]
        if periodic:
            index %= dims
        else:
            inside = np.all((index >= 0) & (index < dims), axis=1)
            index, value, m = index[inside], value[inside], m[inside]
        index = tuple(index.T)
        other = sum(c[index] * m[:, a] for a, c in enumerate(normals)) < _OTHER
        np.minimum.at(level, tuple(i[other] for i in index), value[other])


def _powder(canvas, distance, normals, bend, down, surface, spacing, seed: int) -> dict:
    """Draws the particles and the beads of the powder over the surface, as many on average
    as on a strut (:mod:`morphogen.lattices.asbuilt`): in each voxel near the surface, a
    Poisson number for its share of the area (a smoothed delta function of the distance, its
    growth with the displacement from the curvature)."""
    rng = np.random.default_rng([seed, 3])
    h = float(spacing.max())
    width = 1.5 * h
    cells, feet, n = _feet(distance, normals, spacing, width)
    area = (1.0 + np.cos(np.pi * distance[cells] / width)) / (2.0 * width) * float(np.prod(spacing))
    u = down[cells]
    base = surface.offset + surface.fused_at(u)
    area = area * np.clip(1.0 + base * bend[cells], 0.0, None)
    sink = float(surface.embedding)
    _, spread = surface.powder_law()
    d10, d50, d90 = surface.powder
    counts = {}

    def draw(expected, radii):
        which = np.repeat(np.arange(len(expected)), rng.poisson(expected))
        r = radii(which)
        side = rng.uniform(-0.5, 0.5, (len(which), 3)) * spacing
        m = n[which]
        side -= np.sum(side * m, axis=1)[:, None] * m
        out = base[which] + r * (1.0 - 2.0 * sink)
        canvas.spheres(canvas.origin + (feet[which] + 0.5) * spacing + side + out[:, None] * m, r)
        return len(which)

    cover = surface.coverage_at(u) if max(surface.coverage) > 0 else np.zeros(len(u))
    counts["particles"] = draw(
        cover * area / surface.particle_area(),
        lambda which: 0.5 * surface.particle_diameters(len(which), rng),
    )
    diameter = float(surface.beads) * surface.dross_at(u) / (1.0 - sink)
    big = diameter >= d10
    disc = 0.25 * np.pi * np.where(big, diameter, 1.0) ** 2 * math.exp(2.0 * spread**2)
    counts["beads"] = draw(
        np.where(big, BEAD_COVER * area / disc, 0.0),
        lambda which: 0.5 * diameter[which] * np.clip(
            np.exp(spread * rng.standard_normal(len(which))), d10 / d50, d90 / d50
        ),
    )  # fmt: skip
    return counts
