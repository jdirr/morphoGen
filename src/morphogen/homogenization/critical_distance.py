"""Critical distances: the stresses of fatigue read near a stress raiser, not at its peak.

At the root of a notch, or at a node of a lattice, the elastic stress peaks over a region
that may be small beside the grains and the defects from which fatigue cracks grow: the
peak overrates the damage, and a sharp notch lowers the fatigue strength by much less than
its stress concentration factor. The theory of critical distances (Taylor 1999, 2007)
reads the stress over a length of the material instead, ``L``, that at which a crack
stops behaving as a short one (El Haddad, Topper & Smith 1979)::

    L = (1 / π) (ΔK_th / Δσ_0)²,

``ΔK_th`` the threshold range of the stress intensity factor of long cracks and ``Δσ_0``
the range of the plain fatigue limit, at the same load ratio (:func:`critical_length`:
with ``ΔK`` in MPa √m and ``Δσ`` in MPa, ``L`` in metres).

*Methods* (:class:`CriticalDistance`; Taylor 2007; Bellett et al. 2005): the stress at the
distance ``L/2`` from the hot spot (``"point"``) or its mean over ``2L`` (``"line"``),
both along the direction into the material in which it decays (the bisector of a notch);
or its mean over the ball of radius ``1.54 L`` about the hot spot that the solid holds
(``"volume"``: a half ball at a flat surface). The radius is that of Bellett et al.: in
the singular field of a crack at its threshold, the mean of the largest principal stress
over the half ball of radius ``1.54 L`` ahead of its front is the plain limit, as the
point and the line read it (and over the half disc of radius ``1.32 L`` in the plane). The
stress tensors are read or averaged, component by component and instant by instant, and the
criteria of :mod:`morphogen.homogenization.fatigue` judge the history of the tensor so
obtained, as Susmel & Taylor (2003) did with the critical plane of the modified Wöhler
curve.

*Inverse search* (:func:`inverse_length`): ``L`` found from the plain fatigue strength
``σ_0`` and the nominal fatigue strength ``σ_n`` of a notch, the length at which a method
reads ``σ_0`` from the field of the notch under ``σ_n`` (Susmel & Taylor 2008; Santus et
al. 2018). From two notches of different sharpness and no plain specimen
(:func:`two_notches`), the length and the strength ``σ_0`` at which both read one stress:
where the plain specimens fail from defects that the small volumes of the notches do not
hold, as in cast irons (Pedranz et al. 2023), the strength so found is the intrinsic one.
In finite life the length depends on the life (Susmel & Taylor 2007): the lengths found at
two lives or more give a power law ``L(N) = A N^B`` (:func:`length_of_life`).

*Fields of a cell* (:func:`ball_mean`; the option ``distance`` of
:func:`~morphogen.homogenization.fatigue.fatigue` and
:func:`~morphogen.homogenization.fatigue.path_fatigue`): the history of each point is
replaced by its mean over the ball of radius ``1.54 L`` about it, over the points of the
solid in its own phase, before the criterion judges it. On a voxel image the mean is a
convolution (by FFT, periodic or with the image padded), each voxel weighted by the share
of its volume in the ball (sub-sampled on 5³ points); on a mesh, the elements whose
centroids lie in the ball, weighted by their volumes (the boundary of the ball is then
resolved to the size of the elements).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import scipy
from scipy import optimize, sparse, spatial

#: The reach of each method in units of ``L``: the depth of the point, the length of the
#: line, the radius of the ball
REACH = {"point": 0.5, "line": 2.0, "volume": 1.54}
#: The methods by their names
METHODS = tuple(REACH)
#: Sub-samples per edge of a voxel that measure the share of its volume in a ball
_SUBSAMPLES = 5


def _positive(name: str, value) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"critical distance: {name} must be a positive number") from None
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"critical distance: {name} must be a positive number, got {value!r}")
    return value


def critical_length(threshold: float, endurance: float) -> float:
    """El Haddad's length ``(1 / π) (ΔK_th / Δσ_0)²`` of a material: ``threshold`` the range
    of the threshold stress intensity factor of long cracks, ``endurance`` the range of the
    plain fatigue limit at the same load ratio (MPa √m and MPa give metres; MPa √mm and MPa,
    millimetres)."""
    threshold = _positive("the threshold", threshold)
    endurance = _positive("the endurance range", endurance)
    return (threshold / endurance) ** 2 / math.pi


@dataclass(frozen=True)
class CriticalDistance:
    """A critical distance ``length`` (``L``) and the ``method`` that reads the stress with
    it: ``"point"`` (at ``L/2`` along a direction), ``"line"`` (the mean over ``2L`` along
    it) or ``"volume"`` (the mean over the ball of radius ``1.54 L`` that the solid
    holds)."""

    length: float
    method: str = "point"

    def __post_init__(self) -> None:
        object.__setattr__(self, "length", _positive("the length", self.length))
        if self.method not in REACH:
            raise ValueError(
                f"critical distance: a method among {list(METHODS)}, got {self.method!r}"
            )

    @property
    def reach(self) -> float:
        """The depth of the point, the length of the line or the radius of the ball."""
        return REACH[self.method] * self.length

    def along(self, field: Callable, start, direction, *, samples: int = 32) -> np.ndarray:
        """What the point or the line method reads of ``field`` (a function of points,
        ``n x 3``, giving their values, ``n x ...``) along the ray from the hot spot
        ``start`` in ``direction``: the value at ``L/2``, or its mean over ``[0, 2L]`` by
        Gauss and Legendre's rule of ``samples`` points."""
        if self.method == "volume":
            raise ValueError("critical distance: the volume method reads a ball (ball_mean)")
        start = np.asarray(start, dtype=float).reshape(-1)
        direction = np.asarray(direction, dtype=float).reshape(-1)
        norm = float(np.linalg.norm(direction))
        if direction.shape != start.shape or not norm > 0.0:
            raise ValueError("critical distance: a direction of the dimension of the point")
        unit = direction / norm
        if self.method == "point":
            return np.asarray(field(start[None] + self.reach * unit[None]))[0]
        nodes, weights = np.polynomial.legendre.leggauss(int(samples))
        depths = 0.5 * self.reach * (nodes + 1.0)
        values = np.asarray(field(start[None] + depths[:, None] * unit[None]))
        return np.tensordot(0.5 * weights, values, axes=(0, 0))

    def scaled(self, factor: float) -> CriticalDistance:
        """The same method at ``factor`` times the length."""
        return CriticalDistance(self.length * _positive("the factor", factor), self.method)


def distance_from_config(spec) -> CriticalDistance:
    """A critical distance from a mapping (``length``, ``method``: ``"volume"`` by default,
    the only one that reads the fields of a cell) or a number (the length)."""
    if isinstance(spec, CriticalDistance):
        return spec
    if isinstance(spec, dict):
        unknown = set(spec) - {"length", "method"}
        if unknown or "length" not in spec:
            raise ValueError("critical distance: a mapping of its length (and method)")
        return CriticalDistance(spec["length"], str(spec.get("method", "volume")))
    return CriticalDistance(spec, "volume")


# -- inverse searches ------------------------------------------------------------------------


def _bracket(function: Callable[[float], float], lower: float, upper: float):
    """A bracket of the root of ``function`` (of ``log L``) within ``[lower, upper]``,
    widened by factors of 4 up to 12 times where the ends have one sign."""
    low, high = math.log(lower), math.log(upper)
    f_low, f_high = function(low), function(high)
    for _ in range(12):
        if f_low * f_high <= 0.0:
            return low, high
        if abs(f_low) < abs(f_high):
            low -= math.log(4.0)
            f_low = function(low)
        else:
            high += math.log(4.0)
            f_high = function(high)
    raise ValueError("critical distance: no length found where the two stresses meet")


def inverse_length(effective: Callable[[float], float], target: float, *,
                   lower: float = 1e-4, upper: float = 1.0) -> float:  # fmt: skip
    """The length ``L`` at which ``effective(L)`` (the stress a method reads at ``L`` in
    the field of a notch under its nominal strength) equals ``target`` (the plain
    strength): Brent's method on ``log L``, the bracket ``[lower, upper]`` widened where it
    does not hold the root."""
    target = _positive("the target stress", target)

    def gap(log_length: float) -> float:
        return math.log(_positive("the stress read", effective(math.exp(log_length)))) - math.log(
            target
        )

    low, high = _bracket(gap, lower, upper)
    return math.exp(optimize.brentq(gap, low, high, xtol=1e-12, rtol=1e-10))


def two_notches(sharp: Callable[[float], float], blunt: Callable[[float], float], *,
                lower: float = 1e-4, upper: float = 1.0) -> tuple[float, float]:  # fmt: skip
    """The length ``L`` and the strength ``σ_0`` at which two notches read one stress:
    ``sharp(L)`` and ``blunt(L)`` the stresses a method reads at ``L`` in the fields of the
    two notches, each under its nominal strength."""

    def gap(log_length: float) -> float:
        length = math.exp(log_length)
        return math.log(_positive("the stress read", sharp(length))) - math.log(
            _positive("the stress read", blunt(length))
        )

    low, high = _bracket(gap, lower, upper)
    length = math.exp(optimize.brentq(gap, low, high, xtol=1e-12, rtol=1e-10))
    return length, float(sharp(length))


@dataclass(frozen=True)
class LengthOfLife:
    """A critical distance that depends on the life, ``L(N) = factor N^exponent``
    (Susmel & Taylor 2007)."""

    factor: float
    exponent: float

    def __call__(self, cycles) -> np.ndarray | float:
        values = self.factor * np.asarray(cycles, dtype=float) ** self.exponent
        return float(values) if np.ndim(values) == 0 else values


def length_of_life(lives, lengths) -> LengthOfLife:
    """The power law of the lengths found at two lives or more (least squares on their
    logarithms)."""
    lives = np.asarray(lives, dtype=float).reshape(-1)
    lengths = np.asarray(lengths, dtype=float).reshape(-1)
    if lives.size != lengths.size or lives.size < 2:
        raise ValueError("critical distance: the lengths of two lives at least")
    if not (np.all(lives > 0) and np.all(lengths > 0)):
        raise ValueError("critical distance: positive lives and lengths")
    if np.ptp(np.log(lives)) == 0.0:
        raise ValueError("critical distance: lengths at two different lives")
    exponent, intercept = np.polyfit(np.log(lives), np.log(lengths), 1)
    return LengthOfLife(float(math.exp(intercept)), float(exponent))


# -- the mean over a ball -------------------------------------------------------------------


def _ball_kernel(radius: float, spacing) -> np.ndarray:
    """The share of the volume of each voxel about the centre that lies in the ball of
    ``radius`` (the voxels of ``spacing``; sub-sampled)."""
    spacing = np.asarray(spacing, dtype=float)
    half = np.ceil(radius / spacing - 0.5).astype(int)
    offsets = (np.arange(_SUBSAMPLES) + 0.5) / _SUBSAMPLES - 0.5
    axes = []
    for axis in range(3):
        cells = np.arange(-half[axis], half[axis] + 1)
        axes.append(((cells[:, None] + offsets[None, :]) * spacing[axis]) ** 2)
    squared = (
        axes[0][:, None, None, :, None, None]
        + axes[1][None, :, None, None, :, None]
        + axes[2][None, None, :, None, None, :]
    )
    return (squared <= radius**2).mean(axis=(3, 4, 5))


def _wrapped(kernel: np.ndarray, shape) -> np.ndarray:
    """The kernel folded onto a periodic grid of ``shape``, its centre at the origin."""
    out = np.zeros(shape)
    half = [(n - 1) // 2 for n in kernel.shape]
    index = np.indices(kernel.shape).reshape(3, -1)
    target = tuple((index[a] - half[a]) % shape[a] for a in range(3))
    np.add.at(out, target, kernel.reshape(-1))
    return out


def _grid_mean(values: np.ndarray, groups: np.ndarray, radius: float, spacing,
               periodic: bool) -> np.ndarray:  # fmt: skip
    """:func:`ball_mean` on a voxel grid (``values``: nx x ny x nz x m)."""
    shape = values.shape[:3]
    kernel = _ball_kernel(radius, spacing)
    out = np.full(values.shape, np.nan)
    if kernel.size == 1:
        out[groups >= 0] = values[groups >= 0]
        return out
    if periodic:
        spectrum = np.fft.rfftn(_wrapped(kernel, shape))

        def convolve(field: np.ndarray) -> np.ndarray:
            return np.fft.irfftn(np.fft.rfftn(field) * spectrum, s=shape, axes=(0, 1, 2))
    else:
        flipped = kernel[::-1, ::-1, ::-1]

        def convolve(field: np.ndarray) -> np.ndarray:
            return scipy.signal.fftconvolve(field, flipped, mode="same")

    for group in np.unique(groups[groups >= 0]):
        mask = groups == group
        weight = convolve(mask.astype(float))
        for column in range(values.shape[3]):
            field = np.where(mask, values[..., column], 0.0)
            out[..., column][mask] = convolve(field)[mask] / weight[mask]
    return out


def _cloud_mean(values: np.ndarray, groups: np.ndarray, radius: float, points: np.ndarray,
                volumes: np.ndarray, box) -> np.ndarray:  # fmt: skip
    """:func:`ball_mean` over points (``values``: n x m) with their volumes, periodic in
    ``box`` (lower, upper) when given."""
    out = np.full(values.shape, np.nan)
    for group in np.unique(groups[groups >= 0]):
        members = np.flatnonzero(groups == group)
        where = points[members]
        if box is not None:
            lower, upper = (np.asarray(b, dtype=float) for b in box)
            size = upper - lower
            tree = spatial.cKDTree(np.mod(where - lower, size), boxsize=size)
            neighbours = tree.query_ball_point(np.mod(where - lower, size), radius)
        else:
            tree = spatial.cKDTree(where)
            neighbours = tree.query_ball_point(where, radius)
        rows = np.repeat(np.arange(members.size), [len(n) for n in neighbours])
        columns = np.concatenate([np.asarray(n, dtype=int) for n in neighbours])
        matrix = sparse.csr_matrix(
            (volumes[members][columns], (rows, columns)), shape=(members.size, members.size)
        )
        total = np.asarray(matrix.sum(axis=1)).reshape(-1)
        out[members] = (matrix @ values[members]) / total[:, None]
    return out


def ball_mean(values, radius: float, *, spacing=None, periodic: bool = False, points=None,
              volumes=None, box=None, phases=None) -> np.ndarray:  # fmt: skip
    """The mean of ``values`` over the ball of ``radius`` about each point, over the points
    of the solid (finite values) in its own phase (``phases``, one label per point; one
    phase when left out). On a voxel grid, ``values`` of shape ``nx x ny x nz x ...`` and
    the ``spacing`` of the voxels (``periodic`` or padded); on points, ``values`` of shape
    ``n x ...``, the ``points`` (``n x 3``) and their ``volumes``, periodic in ``box``
    (``(lower, upper)``) when given. The points without values stay NaN."""
    radius = _positive("the radius", radius)
    values = np.asarray(values, dtype=float)
    grid = spacing is not None
    if grid == (points is not None):
        raise ValueError("critical distance: the spacing of a grid or the points of a cloud")
    if grid:
        if values.ndim < 3:
            raise ValueError("critical distance: values on a grid, nx x ny x nz x ...")
        spacing = np.broadcast_to(np.asarray(spacing, dtype=float), (3,))
        if not np.all(spacing > 0):
            raise ValueError("critical distance: a positive spacing")
        spatial_shape = values.shape[:3]
    else:
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or values.shape[0] != points.shape[0]:
            raise ValueError("critical distance: points n x 3 and values n x ...")
        volumes = np.ones(len(points)) if volumes is None else np.abs(np.asarray(volumes, float))
        if volumes.shape != (len(points),):
            raise ValueError("critical distance: one volume per point")
        spatial_shape = values.shape[:1]
    rest = values.shape[len(spatial_shape) :]
    flat = values.reshape(*spatial_shape, -1)
    solid = np.isfinite(flat).all(axis=-1)
    groups = np.zeros(spatial_shape, dtype=np.int64)
    if phases is not None:
        labels = np.asarray(phases)
        if labels.shape != spatial_shape:
            raise ValueError(f"critical distance: one phase per point {spatial_shape}")
        _, groups = np.unique(labels, return_inverse=True)
        groups = groups.reshape(spatial_shape)
    groups = np.where(solid, groups, -1)
    if grid:
        out = _grid_mean(flat, groups, radius, spacing, bool(periodic))
    else:
        out = _cloud_mean(flat, groups, radius, points, volumes, box)
    return out.reshape(*spatial_shape, *rest)


def mean_of_support(history, distance: CriticalDistance, support, phases=None) -> np.ndarray:
    """The histories (``steps x ... x m``) of the points of ``support`` (a voxel image, or a
    mesh whose elements carry the points) averaged by the volume method of ``distance``."""
    if distance.method != "volume":
        raise ValueError(
            "critical distance: the fields of a cell are read by the volume method; the point "
            "and the line read a hot spot along a direction (CriticalDistance.along)"
        )
    history = np.asarray(history, dtype=float)
    moved = np.moveaxis(history, 0, -2)  # ... x steps x m
    if hasattr(support, "spacing"):  # a voxel image
        periodic = bool(getattr(support, "periodic", False))
        out = ball_mean(moved, distance.reach, spacing=support.spacing, periodic=periodic,
                        phases=phases)  # fmt: skip
    elif hasattr(support, "elements") and hasattr(support, "volumes"):  # a mesh
        corners = np.asarray(support.elements)[:, :4]
        centroids = np.asarray(support.nodes, dtype=float)[corners].mean(axis=1)
        box = None
        if getattr(support, "periodic", False):
            box = (np.asarray(support.lower, float), np.asarray(support.upper, float))
        out = ball_mean(moved, distance.reach, points=centroids, volumes=support.volumes(),
                        box=box, phases=phases)  # fmt: skip
    else:
        raise ValueError(
            "critical distance: the volume method needs the geometry of the points (a voxel "
            "image or a mesh as the support)"
        )
    return np.moveaxis(out, -2, 0)


__all__ = [
    "METHODS",
    "REACH",
    "CriticalDistance",
    "LengthOfLife",
    "ball_mean",
    "critical_length",
    "distance_from_config",
    "inverse_length",
    "length_of_life",
    "mean_of_support",
    "two_notches",
]
