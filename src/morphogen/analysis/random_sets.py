"""Random sets and random functions probed by structuring elements (Matheron 1975; Serra
1982; Jeulin 2021).

A structuring element ``K`` placed at every point ``x`` probes a set ``A``: the dilation
``A (+) K' = {x : K_x hits A}`` and the erosion ``A (-) K' = {x : K_x inside A}`` (``K'``
the transposed element). A random closed set is characterized by its Choquet capacity
``T(K) = P(K hits A) = 1 - Q(K)``, ``Q(K) = P(K inside A^c)``, which for an ergodic set is
the volume fraction of ``A (+) K'`` in one realization. Pairs of points give the
covariance (``T({0, h}) = 2 p - C(h)``), segments the lineal path of the complement,
balls the spherical contact distribution. The Minkowski functionals of the erosions and
dilations of ``A`` by balls, its parallel sets, are curves of their radius. A grey-level
image ``Z`` (a random function) is probed by its erosion by pairs of points: the
morphological covariance ``E[min(Z(x), Z(x + h))]``; the Minkowski functionals of its
excursion sets ``{Z > u}`` are curves of the level ``u``. Either family of curves is
counted in one pass over the image, whatever the number of radii or levels.

Periodic images are probed on the torus; other images by minus sampling: only the
positions where the element lies inside the box are counted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from morphogen.analysis.basic import as_array, indicator
from morphogen.analysis.covariance import AxisFunction
from morphogen.image import VoxelImage
from morphogen.kernels.distances import distance_map

ELEMENTS = ("ball", "segment", "pair", "cube")


@dataclass
class Capacity:
    """Choquet capacity ``T(K)`` of a phase for structuring elements of growing size: the
    radius of balls, the length of segments, the distance of pairs of points, the edge of
    cubes (``sizes``, in length units)."""

    element: str
    sizes: np.ndarray
    values: np.ndarray
    volume_fraction: float

    @property
    def complement(self) -> np.ndarray:
        """``Q(K) = P(K inside A^c) = 1 - T(K)``."""
        return 1.0 - self.values

    def contact_distribution(self) -> np.ndarray:
        """``H(r) = 1 - Q(K_r) / q``: the distribution function of the distance from a
        point of the complement to the phase, measured with the element (the spherical
        contact distribution for balls, the linear one for segments)."""
        q = 1.0 - self.volume_fraction
        if q <= 0.0:
            return np.full_like(self.values, np.nan)
        return 1.0 - self.complement / q


class MorphologicalCovariance(AxisFunction):
    """Mean of the erosion (or dilation) of a grey-level image by pairs of points along
    the x, y and z axes; ``volume_fraction`` holds the mean of the image."""


def _periodic(image, periodic) -> bool:
    if periodic is None:
        return bool(image.periodic) if isinstance(image, VoxelImage) else False
    return bool(periodic)


def _spacing(image) -> np.ndarray:
    spacing = image.spacing if isinstance(image, VoxelImage) else (1.0, 1.0, 1.0)
    return np.asarray(spacing, dtype=float)


def _direction(direction) -> np.ndarray:
    d = np.asarray(direction)
    if d.shape != (3,) or not np.all(d == np.round(d)) or not np.any(d):
        raise ValueError("direction: three integers, not all zero (a direction of the grid)")
    return d.astype(np.int64)


def _shifted(x: np.ndarray, offset, periodic: bool) -> np.ndarray:
    """``y[i] = x[i + offset]``; outside the box ``False`` (or zero) if not periodic."""
    offset = [int(o) for o in offset]
    if periodic:
        return np.roll(x, [-o for o in offset], axis=(0, 1, 2))
    out = np.zeros_like(x)
    src, dst = [], []
    for o, n in zip(offset, x.shape, strict=True):
        if abs(o) >= n:
            return out
        src.append(slice(o, n) if o >= 0 else slice(0, n + o))
        dst.append(slice(0, n - o) if o >= 0 else slice(-o, n))
    out[tuple(dst)] = x[tuple(src)]
    return out


def _fits(shape, offset) -> int:
    """Number of positions ``x`` of the box with ``x + offset`` in the box."""
    return int(np.prod([max(n - abs(int(o)), 0) for n, o in zip(shape, offset, strict=True)]))


def _ball(mask, spacing, periodic, radii) -> np.ndarray:
    comp = ~mask
    if not mask.any():
        return np.zeros(len(radii))
    if not comp.any():
        return np.ones(len(radii))
    dist = distance_map(mask, spacing, periodic)
    if periodic:
        d = np.sort(dist[comp])
        p = float(mask.mean())
        hits = np.searchsorted(d, np.asarray(radii) * (1.0 + 1e-12), side="right")
        return p + hits / mask.size
    # minus sampling: the balls that lie in the box (their centre at r from the faces)
    margins = [  # a section (one voxel thick): no frame across its plane
        np.minimum(np.arange(n), np.arange(n)[::-1]) * h if n > 1 else np.full(1, np.inf)
        for n, h in zip(mask.shape, spacing, strict=True)
    ]
    margin = np.minimum(
        np.minimum(margins[0][:, None, None], margins[1][None, :, None]), margins[2][None, None, :]
    )
    out = np.empty(len(radii))
    for k, r in enumerate(radii):
        inside = margin >= r * (1.0 - 1e-12)
        out[k] = float(np.mean(dist[inside] <= r * (1.0 + 1e-12))) if inside.any() else np.nan
    return out


def _segment(mask, d, periodic, counts) -> np.ndarray:
    """T of digital segments of ``counts`` points along the grid direction ``d``."""
    comp = ~mask
    run = comp.copy()
    wanted = {int(n): k for k, n in enumerate(counts)}
    out = np.empty(len(counts))
    for n in range(1, int(max(counts)) + 1):
        if n > 1:
            run &= _shifted(comp, (n - 1) * d, periodic)
        if n in wanted:
            total = mask.size if periodic else _fits(mask.shape, (n - 1) * d)
            out[wanted[n]] = 1.0 - run.sum() / total if total else np.nan
    return out


def _pair(mask, d, periodic, steps) -> np.ndarray:
    comp = ~mask
    out = np.empty(len(steps))
    for k, s in enumerate(steps):
        both = comp & _shifted(comp, int(s) * d, periodic)
        total = mask.size if periodic else _fits(mask.shape, int(s) * d)
        out[k] = 1.0 - both.sum() / total if total else np.nan
    return out


def _cube(mask, periodic, counts) -> np.ndarray:
    comp = (~mask).view(np.uint8)
    out = np.empty(len(counts))
    for k, n in enumerate(counts):
        n = int(n)
        if periodic:
            eroded = ndimage.minimum_filter(comp, size=n, mode="wrap")
            out[k] = 1.0 - eroded.mean()
        else:
            eroded = ndimage.minimum_filter(comp, size=n, mode="constant", cval=0)
            total = _fits(mask.shape, (n - 1,) * 3)
            out[k] = 1.0 - eroded.sum() / total if total else np.nan
    return out


def choquet_capacity(
    image, element: str = "ball", sizes=None, *, phase: int = 1, direction=(1, 0, 0), periodic=None
) -> Capacity:
    """Choquet capacity ``T(K) = P(K hits A)`` of ``phase`` (the set ``A``) for structuring
    elements ``K`` of the given ``sizes`` (length units), estimated as the volume
    fraction of the dilation of ``A`` by ``K``.

    ``element``: ``"ball"`` (radius; digital balls of the voxel centres closer than the
    radius, through the Euclidean distance map), ``"segment"`` (length, along the grid
    ``direction``, e.g. ``(1, 1, 0)``), ``"pair"`` (two points distant of the size along
    ``direction``: ``T = 2 p - C(h)``) or ``"cube"`` (edge). Segments, pairs and cubes have
    points on the grid: their sizes are rounded to whole steps and the measured sizes are
    returned. ``sizes`` defaults to one voxel steps up to a quarter of the box (half of
    it for segments and pairs).
    """
    if element not in ELEMENTS:
        raise ValueError(f"element: one of {', '.join(ELEMENTS)}")
    mask = indicator(image, phase)
    spacing = _spacing(image)
    per = _periodic(image, periodic)
    extent = float(np.min(np.asarray(mask.shape) * spacing))
    p = float(mask.mean())
    if element == "ball":
        radii = (
            np.arange(0.0, 0.25 * extent + 1e-9, spacing.min())
            if sizes is None
            else np.atleast_1d(np.asarray(sizes, dtype=float))
        )
        if np.any(radii < 0):
            raise ValueError("sizes: non-negative radii")
        return Capacity(element, radii, _ball(mask, spacing, per, radii), p)
    if element == "cube":
        step = float(spacing.min())
        limit = 0.25 * extent
    else:
        d = _direction(direction)
        step = float(np.linalg.norm(d * spacing))
        limit = 0.5 * extent
    if sizes is None:
        steps = np.arange(0, int(limit / step) + 1)
    else:
        steps = np.unique(np.rint(np.atleast_1d(np.asarray(sizes, dtype=float)) / step)).astype(int)
        if np.any(steps < 0):
            raise ValueError("sizes: non-negative sizes")
    if element == "segment":
        values = _segment(mask, d, per, steps + 1)
    elif element == "pair":
        values = _pair(mask, d, per, steps)
    else:
        values = _cube(mask, per, steps + 1)
    return Capacity(element, steps * step, values, p)


def dilation(
    image, element: str, size: float, *, phase: int = 1, direction=(1, 0, 0), periodic=None
):
    """Indicator of ``A (+) K'``: the voxels ``x`` where ``K_x`` hits the phase (``K`` as in
    :func:`choquet_capacity`, the element anchored at its first point or its centre)."""
    return _transform(image, element, size, phase, direction, periodic, dilate=True)


def erosion(
    image, element: str, size: float, *, phase: int = 1, direction=(1, 0, 0), periodic=None
):
    """Indicator of ``A (-) K'``: the voxels ``x`` where ``K_x`` lies inside the phase
    (outside a non-periodic box counts as outside the phase)."""
    return _transform(image, element, size, phase, direction, periodic, dilate=False)


def opening(
    image, element: str, size: float, *, phase: int = 1, direction=(1, 0, 0), periodic=None
):
    """``(A (-) K') (+) K``: the union of the translates of ``K`` inside the phase."""
    per = _periodic(image, periodic)
    spacing = _spacing(image)  # the erosion is an array: the second step takes its voxels
    eroded = erosion(image, element, size, phase=phase, direction=direction, periodic=per)
    return _transform(eroded, element, size, 1, direction, per, dilate=True, transpose=True,
                      spacing=spacing)  # fmt: skip


def closing(
    image, element: str, size: float, *, phase: int = 1, direction=(1, 0, 0), periodic=None
):
    """``(A (+) K') (-) K``: the complement of the opening of the complement."""
    per = _periodic(image, periodic)
    spacing = _spacing(image)
    dilated = dilation(image, element, size, phase=phase, direction=direction, periodic=per)
    return ~_transform(~dilated, element, size, 1, direction, per, dilate=True, transpose=True,
                       spacing=spacing)  # fmt: skip


def _footprint(element: str, size: float, spacing, direction) -> np.ndarray:
    """Offsets (k x 3 integers) of the points of the element."""
    if element == "ball":
        reach = np.floor(size / spacing + 1e-9).astype(int)
        grid = np.stack(
            np.meshgrid(*[np.arange(-m, m + 1) for m in reach], indexing="ij"), axis=-1
        ).reshape(-1, 3)
        return grid[np.linalg.norm(grid * spacing, axis=1) <= size * (1.0 + 1e-12)]
    if element == "cube":
        n = int(np.rint(size / spacing.min())) + 1
        return np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    d = _direction(direction)
    k = int(np.rint(size / np.linalg.norm(d * spacing)))
    if element == "pair":
        return np.array([[0, 0, 0], k * d])
    return np.arange(k + 1)[:, None] * d[None, :]


def _transform(
    image, element, size, phase, direction, periodic, *, dilate, transpose=False, spacing=None
):
    if element not in ELEMENTS:
        raise ValueError(f"element: one of {', '.join(ELEMENTS)}")
    x = (
        indicator(image, phase)
        if not isinstance(image, np.ndarray) or image.dtype != bool
        else image
    )
    per = _periodic(image, periodic)
    spacing = _spacing(image) if spacing is None else np.asarray(spacing, dtype=float)
    offsets = _footprint(element, float(size), spacing, direction)
    if transpose:
        offsets = -offsets
    out = np.zeros_like(x) if dilate else np.ones_like(x)
    for o in offsets:
        s = _shifted(x, o, per)
        if dilate:
            out |= s
        else:
            if not per:  # outside the box: outside the phase
                s = s & _shifted(np.ones_like(x), o, per)
            out &= s
    return out


def morphological_covariance(
    image, *, max_lag: int | None = None, periodic=None, operation: str = "erosion"
) -> MorphologicalCovariance:
    """``E[min(Z(x), Z(x + h))]`` (erosion by pairs of points; ``operation="dilation"``:
    the maximum) of a grey-level image along the three axes, lags 0..max_lag voxels
    (default half the box). For a binary image the erosion gives the covariance."""
    if operation not in ("erosion", "dilation"):
        raise ValueError('operation: "erosion" or "dilation"')
    z = np.asarray(as_array(image), dtype=np.float64)
    op = np.minimum if operation == "erosion" else np.maximum
    per = _periodic(image, periodic)
    spacing = _spacing(image)
    lags, values = {}, {}
    for axis, name in enumerate("xyz"):
        n = z.shape[axis]
        m = n // 2 if max_lag is None else min(int(max_lag), n - 1)
        v = np.empty(m + 1)
        for k in range(m + 1):
            if per:
                v[k] = op(z, np.roll(z, -k, axis=axis)).mean()
            else:
                a = np.take(z, np.arange(0, n - k), axis=axis)
                b = np.take(z, np.arange(k, n), axis=axis)
                v[k] = op(a, b).mean()
        values[name] = v
        lags[name] = np.arange(m + 1) * spacing[axis]
    return MorphologicalCovariance(lags, values, float(z.mean()))


# -- the Minkowski functionals of a family of sets --------------------------------------


def _beyond(level: np.ndarray, count: int, d) -> np.ndarray:
    """The voxels ``x`` of the sets ``{level <= l}`` in a box whose neighbour ``x + d`` lies
    outside of it, one number for each ``l``: those of the faces of the box on the side of
    ``d``, each face without the voxels of the ones before."""
    found = np.zeros(count + 1, dtype=np.int64)
    rest = [slice(None)] * 3
    for axis, c in enumerate(d):
        if c:
            face = list(rest)
            face[axis] = -1 if c > 0 else 0
            found += np.bincount(level[tuple(face)].ravel(), minlength=count + 1)
            rest[axis] = slice(0, -1) if c > 0 else slice(1, None)
    return np.cumsum(found[:count])


def _functionals(level: np.ndarray, count: int, spacing, periodic: bool, *,
                 section: bool = False) -> dict[str, np.ndarray]:  # fmt: skip
    """The densities of the four Minkowski functionals of the sets of voxels ``{level <= l}``,
    ``l`` from 0 to ``count - 1``, their cells counted in one pass
    (:mod:`morphogen.kernels.filtrations`): at each level, those of
    :func:`~morphogen.analysis.morphology.minkowski`. ``section``: of an image one voxel thick
    along z, those of its plane (see :func:`parallel_sets`)."""
    from morphogen.analysis.surface import DIRECTIONS_13, _test_lines
    from morphogen.analysis.topology import _sections
    from morphogen.kernels.filtrations import CUBES, PAIRS, SQUARES, VOXELS, count_cells

    shape, h = level.shape, np.asarray(spacing, dtype=float)
    cells = count_cells(level, count, bool(periodic))
    voxels, cubes = cells[VOXELS], cells[CUBES]
    pairs, squares = cells[PAIRS:SQUARES], cells[SQUARES:CUBES]

    def crossings(k):  # per unit length of the lines along the direction k (None: no line)
        d = DIRECTIONS_13[k]
        total, ends = level.size, 2 * voxels
        if not periodic:
            total = math.prod(max(n - abs(c), 0) for n, c in zip(shape, d, strict=True))
            if not total:
                return None
            ends = ends - _beyond(level, count, d) - _beyond(level, count, [-c for c in d])
        step = float(np.linalg.norm(np.asarray(d) * h))
        return (ends - 2 * pairs[k]) / (total * step)

    def flat(a):  # the Euler characteristic per unit area of the sections normal to a
        b, c = (axis for axis in range(3) if axis != a)
        area = shape[a] * shape[b] * h[b] * shape[c] * h[c]
        return (voxels - pairs[b] - pairs[c] + squares[a]) / area

    if section:
        lines = [v for v in map(crossings, (0, 1, 3, 4)) if v is not None]
        lines = lines or [np.zeros(count)]  # a single voxel: no line crosses its boundary
        surface = 4.0 / math.pi * (0.5 * math.pi * np.mean(lines, axis=0))
        euler = flat(2)
        curvature = 2.0 * math.pi * euler
    else:
        lines, weights, ratio = _test_lines(shape, h, periodic)
        surface = np.zeros(count)
        for d, w in zip(lines, weights, strict=True):
            surface += w * crossings(DIRECTIONS_13.index(d))
        surface *= ratio
        euler = voxels - pairs[:3].sum(axis=0) + squares.sum(axis=0) - cubes
        euler = euler / float(np.prod(np.asarray(shape) * h))
        axes, ratio = _sections(shape, periodic)
        curvature = ratio * np.mean([flat(a) for a in axes], axis=0)
    return {
        "volume_fraction": voxels / level.size,
        "specific_surface": surface,
        "mean_curvature": curvature,
        "euler_density": euler,
    }


def minkowski_curves(image, thresholds, *, periodic=None) -> dict[str, np.ndarray]:
    """Densities of the four Minkowski functionals of the excursion sets ``{Z > u}`` of a
    grey-level image for the levels ``thresholds``: the volume fraction, the specific
    surface, the integral of mean curvature and the Euler characteristic per unit
    volume, those of :func:`~morphogen.analysis.morphology.minkowski` at each level. The
    image is read once, whatever the number of levels."""
    z = np.asarray(as_array(image))
    if z.ndim != 3:
        raise ValueError("a grey-level image of three dimensions")
    levels = np.atleast_1d(np.asarray(thresholds, dtype=float))
    order = np.argsort(-levels, kind="stable")  # from the smallest set to the largest
    entry = np.empty(z.shape, dtype=np.int32)
    for k in range(len(z)):  # the first level below the value of each voxel
        entry[k] = np.searchsorted(-levels[order], -z[k].astype(float), side="right")
    curves = _functionals(entry, len(levels), _spacing(image), _periodic(image, periodic))
    back = np.empty_like(order)
    back[order] = np.arange(len(order))
    return {"thresholds": levels, **{k: v[back] for k, v in curves.items()}}


def parallel_sets(image, phase: int = 1, radii=None, *, periodic=None) -> dict[str, np.ndarray]:
    """Densities of the four Minkowski functionals of the parallel sets of ``phase``, as
    functions of the radius ``r`` (Arns, Knackstedt & Mecke 2004): the phase dilated by a ball
    of radius ``r`` above zero, eroded by a ball of radius ``-r`` below, the phase itself at
    zero (:func:`dilation` and :func:`erosion` by digital balls, through
    :func:`~morphogen.analysis.persistence.signed_distance`: the faces of a box that is not
    periodic do not erode the phase).

    ``radii`` (length units, in any order) defaults to steps of one voxel from the first
    erosion that leaves nothing to the first dilation that fills the box. The result has the
    keys of :func:`minkowski_curves`, ``radii`` in place of ``thresholds``, and the values of
    :func:`~morphogen.analysis.morphology.minkowski` on each set; the image is read once,
    whatever the number of radii. Of a section (an image one voxel thick along z), they are
    those of its plane: the area fraction, ``S_V = 4 L_A / pi`` and ``M_V = 2 pi chi_A``
    (isotropic media), and the Euler characteristic ``chi_A`` per unit area.
    """
    from morphogen.analysis.persistence import signed_distance

    mask = np.asarray(indicator(image, phase))
    if mask.ndim != 3:
        raise ValueError("an image of three dimensions (a section: one voxel thick along z)")
    if mask.dtype.kind == "f":  # partial volumes, cut as by signed_distance
        mask = mask >= 0.5
    section = mask.shape[2] == 1
    per, spacing = _periodic(image, periodic), _spacing(image)
    if mask.any() and not mask.all():
        d = signed_distance(mask, periodic=per, spacing=spacing)
    else:  # no boundary: nothing, or the whole box, at every radius
        d = np.full(mask.shape, -np.inf if mask.any() else np.inf)
    if radii is None:
        step = float(spacing[: 2 if section else 3].min())
        ends = [v / step * (1.0 - 1e-12) if np.isfinite(v) else 0.0 for v in (d.min(), d.max())]
        radii = step * np.arange(math.floor(ends[0]), math.ceil(ends[1]) + 1)
    radii = np.atleast_1d(np.asarray(radii, dtype=float))
    # a voxel at the distance d is in the set of radius r when d <= r (dilation), d < r
    # (erosion: farther than -r from the other phases), equal to one part in 10^12
    bounds = radii * (1.0 + 1e-12)
    bounds = np.where(radii < 0.0, np.nextafter(bounds, -np.inf), bounds)
    order = np.argsort(bounds, kind="stable")
    entry = np.searchsorted(bounds[order], d.ravel()).astype(np.int32).reshape(d.shape)
    curves = _functionals(entry, len(radii), spacing, per, section=section)
    back = np.empty_like(order)
    back[order] = np.arange(len(order))
    return {"radii": radii, **{k: v[back] for k, v in curves.items()}}
