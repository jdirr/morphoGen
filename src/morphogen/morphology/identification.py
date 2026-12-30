"""A morphological model for an image or a volume: candidate models fitted to its measures,
then ranked by how well their realizations reproduce the measures of the image.

The measures of a phase of an image (a volume of voxels, a stack of sections, or one
section) are those of mathematical morphology: its fraction ``p``; its specific surface
``S_V`` (in a section, the length of the boundary per unit area ``L_A``, and ``S_V = 4 L_A /
π`` for an isotropic medium, Saltykov); its covariance ``C(h)``; the Choquet capacities of
balls (discs in a section) and of segments, ``T(K) = P(K ∩ A ≠ ∅)``; the density of its
Euler characteristic (pieces - tunnels + cavities) as the phase is eroded and dilated by
balls, its Euler curve (:func:`~morphogen.analysis.random_sets.parallel_sets`). Each
candidate is fitted by the closed forms of its model to the fraction and the specific
surface (a method of moments, Serra 1982 ch. XIII; Jeulin 2021):

* Boolean spheres of radius ``R``: ``p = 1 - q``, ``S_V = θ q 4 π R^2``, ``-log q = θ 4 π R^3 /
  3``, so ``R = 3 q (-log q) / S_V``;
* Boolean spheres whose radii follow a lognormal law, of one parameter more: the mean and the
  coefficient of variation of the radii are fitted by least squares to the second differences
  of the covariance, ``C(h) = 1 - 2 q + q^2 exp(θ K(h))``, ``K(h) = E|B_R ∩ (B_R + h)|``. The
  second derivative ``K''(h) = (π / 2) h P(2 R > h)`` tells how many diameters exceed ``h``,
  and the errors of neighbouring lags, nearly equal, cancel in the differences. The candidate
  is left out when the coefficient found is 0.2 or less, too near one radius, or when the
  mean diameter found is under two voxels or longer than the lags, a quarter of the image;
* hard spheres (no overlap): ``S_V = 3 p / R``;
* the excursion of a Gaussian field of covariance ``exp(-h^2 / 2 l^2)`` above ``u =
  Φ^{-1}(1 - p)``: ``S_V = (2 / π) e^{-u^2 / 2} / l``;
* Poisson fibres of radius ``R`` on isotropic lines: ``S_V = 2 q (-log q) / R``;
* a mosaic of Poisson–Voronoi cells, each of the phase with the probability ``p``: its faces
  between cells of the two phases, ``S_V = 2 p q c θ^{1/3}`` (``c`` of Meijering 1953);
* a Poisson mosaic, the cells of isotropic Poisson planes of area ``S_V^h`` per unit
  volume, each of the phase with the probability ``p`` (Matheron 1975): the facets between
  cells of the two phases, ``S_V = 2 p q S_V^h``.

The fitted models are then simulated in the box of the image and measured as the image
is, on voxels of its size (a section of a realization for a section): the bias of the
discretization is that of the image itself. (A model without periodic realizations, or of
spheres as wide as the box, is simulated in a box with faces, and a periodic image is then
measured as such a box.)
Their length parameter is first calibrated so that the specific surface of their images is
that of the image; the score of a model sums the differences of the covariances (over
``p q``), of the capacities, of the specific surface and of the Euler curves. The model of
the smallest score reproduces best the measures it was not fitted to — the shape of the
covariance (but for the lognormal law), the capacities, the Euler curve — and is proposed
with its parameters, ready to generate realizations of any size.

The measures of a model are means over a few realizations, whose luck can put a wrong model
first, or give the right one a wrong length. By default every model is ranked on two; the first,
and those whose scores exceed its own by no more than the noise of such a mean, are then
calibrated and ranked again on eight. (The noise: the score of the first of the two realizations
against their mean, averaged over the models.)

A ranking does not say whether the best model is good enough. :func:`envelope_test` tests a
model against the image: each function of the image (its covariance, its capacities of
balls and segments, its Euler curve) and those of ``s`` realizations of the model are
ranked point by point, two-sided, equal values sharing their mean rank, and ordered by
their extreme rank length (Myllymäki et al. 2017: the smallest pointwise ranks, compared
lexicographically), which gives each of the ``s + 1`` images a p-value for that function.
The functions are combined in a second step (Myllymäki & Mrkvička 2024 and their GET
package, after Mrkvička et al. 2017): the images are ranked by these p-values, the smallest
the most extreme, and ordered again by their extreme rank length; the p-value of the test is
the share of the images at least as extreme as the image measured. The global envelope of
level ``1 - alpha`` is that of the images left once the ``alpha (s + 1)`` most extreme are
set aside, the image measured among them when the model holds.

The Euler curve tests the connectivity of the phase, which the two-point functions do not
fix (Arns et al. 2001): a model that reproduces the covariance and the capacities of a pack
of grains can still connect its pores otherwise. At the radius zero it is the Euler
characteristic of the phase itself; the erosions and the dilations tell at which sizes its
pieces, tunnels and cavities open and close (Arns et al. 2004).

The number of simulations bounds what one function can decide. Each of the ``F`` functions
has a most extreme image, so that up to ``F`` images share the smallest p-value, ``1 / (s +
1)``. A model that departs from the image by one function alone is always rejected only if
``F / (s + 1)`` is at most ``alpha``: 79 simulations for the four functions at 5 %. With 39
it is rejected about one time in two; one function chosen beforehand needs no more than 39
(``functions=("euler",)``).

A micrograph is a section: :func:`spheres_from_sections` recovers the number distribution of
the radii of spherical particles from the sizes of their sections (Saltykov's unfolding,
:mod:`morphogen.analysis.stereology`), and their volume fraction from the area fraction of
the sections (Delesse), the model of spheres that :func:`envelope_test` checks on the
sections of its realizations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, stats

from morphogen import theory
from morphogen.analysis.basic import indicator
from morphogen.analysis.covariance import covariance as axis_covariance
from morphogen.analysis.random_sets import choquet_capacity, parallel_sets
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage

#: The candidate models, in the order of the tables
CANDIDATES = (
    "boolean_spheres",
    "boolean_spheres_lognormal",
    "hardcore_spheres",
    "gaussian_excursion",
    "poisson_fibers",
    "voronoi",
    "poisson_mosaic",
)
#: The coefficient of variation of the radii up to which a lognormal law is not told from one
#: radius. Spheres of one radius give more by chance on 5 % of the sections and on no volume, in
#: images at least ten radii wide (theory §442)
_SPREAD = 0.2
#: The numbers of realizations of :func:`identify` unless told otherwise: of every candidate, then
#: of the first and of those whose scores exceed its own by no more than their noise (theory §442)
_REALIZATIONS = (2, 8)
#: The weights of the parts of the score
WEIGHTS = {"covariance": 1.0, "ball": 1.0, "segment": 1.0, "surface": 1.0, "euler": 1.0}


# ----------------------------------------------------------------------------------
# Measures of an image


@dataclass
class Descriptors:
    """The measures of a phase of an image: its fraction, its specific surface ``S_V`` (from
    ``L_A`` in a section), the density of its Euler characteristic (``χ_V``, or ``χ_A`` in a
    section), its covariance (the mean over the axes of the image, see ``lags``), the
    capacities of balls (discs in a section) of ``radii`` and of segments of ``lengths``
    (the mean over the axes), and that density for the phase dilated by balls of the radii
    ``parallel_radii``, eroded where they are below zero (``euler_curve``).

    ``lags`` are those of the axis of the smallest spacing. The covariance is averaged over
    the axes at the same number ``k`` of voxels, where the pairs of voxels sample it without
    bias: on voxels that are not cubic, its value ``k`` is the mean of ``C(k h_a)`` over the
    spacings ``h_a``, and ``lags[k] = k min(h_a)``. The capacities of segments are averaged
    at the same ``lengths`` on every axis, whatever the voxels."""

    planar: bool
    periodic: bool
    shape: tuple[int, int, int]
    spacing: tuple[float, float, float]
    volume_fraction: float
    specific_surface: float
    euler_density: float
    lags: np.ndarray
    covariance: np.ndarray
    radii: np.ndarray
    ball: np.ndarray
    lengths: np.ndarray
    segment: np.ndarray
    parallel_radii: np.ndarray = field(default_factory=lambda: np.empty(0))
    euler_curve: np.ndarray = field(default_factory=lambda: np.empty(0))

    @property
    def mean_chord(self) -> float:
        """``4 p / S_V``: the mean chord of the phase."""
        return 4.0 * self.volume_fraction / self.specific_surface

    def as_dict(self) -> dict:
        return {
            "planar": self.planar,
            "volume_fraction": self.volume_fraction,
            "specific_surface": self.specific_surface,
            "euler_density": self.euler_density,
            "lags": self.lags.tolist(),
            "covariance": self.covariance.tolist(),
            "radii": self.radii.tolist(),
            "ball": self.ball.tolist(),
            "lengths": self.lengths.tolist(),
            "segment": self.segment.tolist(),
            "parallel_radii": self.parallel_radii.tolist(),
            "euler_curve": self.euler_curve.tolist(),
        }


def _transitions_2d(mask: np.ndarray, d, periodic: bool) -> int:
    """The changes of phase between the pixels ``x`` and ``x + d`` of a section."""
    if periodic:
        return int(np.count_nonzero(mask != np.roll(mask, (-d[0], -d[1]), axis=(0, 1))))
    nx, ny = mask.shape
    a = mask[max(0, -d[0]) : nx - max(0, d[0]), max(0, -d[1]) : ny - max(0, d[1])]
    b = mask[max(0, d[0]) : nx - max(0, -d[0]), max(0, d[1]) : ny - max(0, -d[1])]
    return int(np.count_nonzero(a != b))


def boundary_length_density(image, phase: int = 1, *, periodic=None) -> float:
    """``L_A`` of a section (an image one voxel thick along z): ``(π / 2) P_L`` (Crofton in
    the plane), the crossings per unit length averaged over the axes and the diagonals of
    the pixels."""
    mask = indicator(image, phase)[:, :, 0]
    h = np.asarray(getattr(image, "spacing", (1.0, 1.0, 1.0)), dtype=float)[:2]
    per = bool(getattr(image, "periodic", False)) if periodic is None else bool(periodic)
    nx, ny = mask.shape
    densities = []
    for d in ((1, 0), (0, 1), (1, 1), (1, -1)):
        step = math.hypot(d[0] * h[0], d[1] * h[1])
        if per:
            pairs = nx * ny
        else:
            pairs = max(nx - abs(d[0]), 0) * max(ny - abs(d[1]), 0)
        if pairs == 0:
            continue
        densities.append(_transitions_2d(mask, d, per) / (pairs * step))
    return 0.5 * math.pi * float(np.mean(densities))


def _surface(image, phase: int = 1) -> float:
    """``S_V`` of a phase of an image, from ``L_A`` in a section."""
    from morphogen.analysis.surface import specific_surface

    if image.data.shape[2] == 1:
        return float(4.0 / math.pi * boundary_length_density(image, phase))
    return float(specific_surface(image, phase))


def euler_density_2d(image, phase: int = 1, *, periodic=None) -> float:
    """``χ_A`` of a section: pixels - pairs of 4-neighbours + 2 x 2 blocks, per unit area."""
    x = indicator(image, phase)[:, :, 0]
    h = np.asarray(getattr(image, "spacing", (1.0, 1.0, 1.0)), dtype=float)
    per = bool(getattr(image, "periodic", False)) if periodic is None else bool(periodic)
    area = x.shape[0] * h[0] * x.shape[1] * h[1]
    if not per:
        x = np.pad(x, 1)
    xb = np.roll(x, -1, axis=0)
    xc = np.roll(x, -1, axis=1)
    eb, ec = x & xb, x & xc
    squares = eb & np.roll(eb, -1, axis=1)
    chi = int(x.sum()) - int(eb.sum()) - int(ec.sum()) + int(squares.sum())
    return chi / area


def _segment_capacity(image, phase: int, axis: int, lengths: np.ndarray) -> np.ndarray:
    """The capacity ``T(l)`` of segments of the ``lengths`` along an axis of the image. Between
    two whole numbers of voxels, ``Q = 1 - T`` is interpolated geometrically, as it varies for
    a Boolean model of convex grains (linearly where it falls to zero)."""
    h = float(image.spacing[axis])
    at = lengths / h
    whole = np.rint(at)
    at = np.where(np.abs(at - whole) < 1e-6, whole, at)
    low, high = np.floor(at).astype(int), np.ceil(at).astype(int)
    steps = np.union1d(low, high)
    direction = [int(a == axis) for a in range(3)]
    t = choquet_capacity(image, "segment", steps * h, phase=phase, direction=direction).values
    t0, t1 = t[np.searchsorted(steps, low)], t[np.searchsorted(steps, high)]
    q0, q1, w = 1.0 - t0, 1.0 - t1, at - low
    between = np.where(q1 > 0.0, q0 ** (1.0 - w) * q1**w, (1.0 - w) * q0)
    return np.where(low == high, t0, 1.0 - between)


def describe(image, phase: int = 1, *, lags: int | None = None, sizes: int = 12) -> Descriptors:
    """The measures of ``phase`` in an image of phases (a volume, or a section one voxel thick
    along z), of voxels cubic or not: see :class:`Descriptors`. ``lags`` voxels of covariance
    (default a quarter of the smallest number of voxels of a side) and ``sizes`` radii and
    lengths of the capacities (up to a quarter and a half of the shortest side); the radii of
    the Euler curve, by steps of the smallest spacing, up to a quarter of the shortest side on
    both sides of zero. Along an axis of longer voxels, the capacities of segments are
    interpolated between whole numbers of voxels."""
    from morphogen.analysis.morphology import euler_characteristic

    if not isinstance(image, VoxelImage):
        image = VoxelImage(np.asarray(image) if np.ndim(image) == 3 else
                           np.asarray(image)[:, :, None])  # fmt: skip
    data = indicator(image, phase)
    planar = data.shape[2] == 1
    h = np.asarray(image.spacing, dtype=float)
    axes = (0, 1) if planar else (0, 1, 2)
    n_min = min(data.shape[a] for a in axes)
    step = float(min(h[a] for a in axes))
    # the shortest side in steps of the smallest spacing (n_min for cubic voxels), rounded: the
    # spacing of a realization can differ from that of the image in its last digit
    side = round(min(data.shape[a] * (float(h[a]) / step) for a in axes), 9)
    m = min(max(2, n_min // 4) if lags is None else int(lags), n_min - 1)
    cov = axis_covariance(image, phase, max_lag=m)
    values = [cov.values[k][: m + 1] for k, a in zip("xyz", range(3), strict=True) if a in axes]
    covariance = np.mean(values, axis=0)
    lag_values = np.arange(m + 1) * step
    p = float(data.mean())
    if planar:
        euler = euler_density_2d(image, phase)
    else:
        volume = float(np.prod(np.asarray(data.shape) * h))
        euler = euler_characteristic(image, phase) / volume
    extent = side * step
    radii = np.linspace(0.0, 0.25 * extent, int(sizes))
    ball = choquet_capacity(image, "ball", radii, phase=phase).values
    lengths = np.unique(np.rint(np.linspace(0, 0.5 * side, int(sizes)))).astype(int) * step
    longest = min((data.shape[a] - 1) * float(h[a]) for a in axes)
    lengths = lengths[lengths <= longest * (1.0 + 1e-9)]  # (sides of two voxels)
    seg = [_segment_capacity(image, phase, a, lengths) for a in axes]
    reach = max(1, int(side // 4))
    balls = step * np.arange(-reach, reach + 1)
    return Descriptors(
        planar=planar,
        periodic=bool(image.periodic),
        shape=tuple(int(n) for n in data.shape),
        spacing=tuple(float(v) for v in h),
        volume_fraction=p,
        specific_surface=_surface(image, phase),
        euler_density=float(euler),
        lags=lag_values,
        covariance=covariance,
        radii=radii,
        ball=np.asarray(ball, dtype=float),
        lengths=lengths,
        segment=np.mean(seg, axis=0),
        parallel_radii=balls,
        euler_curve=parallel_sets(image, phase, balls)["euler_density"],
    )


# ----------------------------------------------------------------------------------
# Candidates fitted by their closed forms


def _box(desc: Descriptors) -> tuple[np.ndarray, float]:
    """The lengths of the box of the simulations (a slab as thick as the section is wide for
    a section) and its volume."""
    lengths = np.asarray(desc.shape, dtype=float) * np.asarray(desc.spacing)
    if desc.planar:
        lengths[2] = float(min(lengths[0], lengths[1]))
    return lengths, float(np.prod(lengths))


def fit(name: str, desc: Descriptors):
    """The model ``name`` (one of :data:`CANDIDATES`) fitted to the fraction and the specific
    surface of the descriptors, the lognormal law of radii to their covariance (see the
    module); None when it cannot be: a fraction out of its range, or no law of radii found (a
    coefficient of variation of 0.2 or less or above 1, a mean diameter under two voxels or
    longer than the lags of the covariance, or fewer than five lags)."""
    from morphogen.distributions import LogNormal
    from morphogen.models.boolean import BooleanSpheres
    from morphogen.models.fibers import PoissonFibers
    from morphogen.models.gaussian import GaussianExcursion
    from morphogen.models.hardcore import HardcoreSpheres
    from morphogen.models.tessellation import Voronoi

    p = desc.volume_fraction
    s = desc.specific_surface
    if not 0.0 < p < 1.0 or s <= 0.0:
        return None
    q = 1.0 - p
    if name == "boolean_spheres":
        return BooleanSpheres(radius=3.0 * q * -math.log(q) / s, volume_fraction=p)
    if name == "boolean_spheres_lognormal":
        # least squares on the second differences of the covariance, along each axis at the
        # lags of its own spacing: the errors of neighbouring lags, nearly equal, cancel. From
        # the first lag on: voxels of the wrong phase make the covariance jump at zero
        lags = np.arange(1, len(desc.covariance))
        measured = np.diff(desc.covariance[1:], 2)
        size = float(np.linalg.norm(measured))
        if len(lags) < 5 or size == 0.0:
            return None  # (at least three second differences for the two moments)
        steps, axes = np.unique(desc.spacing[:2] if desc.planar else desc.spacing,
                                return_counts=True)  # fmt: skip

        def spheres(x):
            mean = math.exp(x[0])
            return BooleanSpheres(radius=LogNormal(mean, x[1] * mean), volume_fraction=p)

        def misfit(x):
            model = spheres(x)
            c = np.average([model.covariance(lags * h) for h in steps], axis=0, weights=axes)
            return (np.diff(c, 2) - measured) / size

        # two minima can be left when the spheres are few: started from the best single
        # radius, near that of boolean_spheres, and from a wide law. Central differences give
        # the same law to eight digits on every machine: a change in the sixth can change the
        # number of spheres drawn, and with it a whole realization
        one = math.log(3.0 * q * -math.log(q) / s)
        single = min(one + np.linspace(-0.4, 0.4, 41), key=lambda m: np.sum(misfit((m, 1e-3)) ** 2))
        bounds = (one - 5.0, 1e-3), (one + 2.0, 2.0)
        found = min((optimize.least_squares(misfit, start, jac="3-point", bounds=bounds,
                                            x_scale=0.1, max_nfev=50)
                     for start in ((single, 0.05), (one - 0.2, 0.3))),
                    key=lambda r: r.cost)  # fmt: skip
        if not _SPREAD < found.x[1] <= 1.0:
            return None
        # (nothing tells the law of diameters under two voxels or longer than the lags)
        if not steps[0] <= math.exp(found.x[0]) <= 0.5 * lags[-1] * steps[-1]:
            return None
        return spheres(found.x)
    if name == "hardcore_spheres":
        method = "rsa" if p < 0.35 else "lubachevsky_stillinger"
        if p >= theory.MRJ_FRACTION:
            return None
        return HardcoreSpheres(radius=3.0 * p / s, volume_fraction=p, method=method)
    if name == "gaussian_excursion":
        u = float(stats.norm.isf(p))
        return GaussianExcursion(
            correlation_length=2.0 / math.pi * math.exp(-0.5 * u * u) / s, volume_fraction=p
        )
    if name == "poisson_fibers":
        return PoissonFibers(radius=2.0 * q * -math.log(q) / s, volume_fraction=p)
    if name == "voronoi":
        theta = (s / (2.0 * p * q * theory.VORONOI_SURFACE_COEFF)) ** 3
        _, volume = _box(desc)
        n = round(theta * volume)
        if n < 2:
            return None
        return Voronoi(n_cells=n, phase_fractions=(q, p))
    if name == "poisson_mosaic":
        from morphogen.models.poisson_mosaic import PoissonMosaic

        return PoissonMosaic(surface_density=s / (2.0 * p * q), phase_fractions=(q, p))
    raise ValueError(f"candidate: one of {', '.join(CANDIDATES)}")


def _fraction_of(model) -> float:
    if model.name in ("voronoi", "poisson_mosaic"):
        return float(model.phase_fractions[1])
    return float(model.volume_fraction)


def _with_fraction(model, fraction: float):
    """The model with the fraction of its phase 1 set (within its range)."""
    import dataclasses

    p = float(np.clip(fraction, 1e-3, 1.0 - 1e-3))
    if model.name in ("voronoi", "poisson_mosaic"):
        return dataclasses.replace(model, phase_fractions=(1.0 - p, p))
    if model.name == "hardcore_spheres":
        p = min(p, theory.MRJ_FRACTION - 1e-3)
    return dataclasses.replace(model, volume_fraction=p)


def _rescaled(model, factor: float):
    """The model with its lengths multiplied by ``factor`` (its fraction kept)."""
    import dataclasses

    from morphogen.distributions import Distribution

    name = model.name
    if name == "voronoi":
        return dataclasses.replace(model, n_cells=max(2, round(model.n_cells / factor**3)))
    if name == "poisson_mosaic":
        return dataclasses.replace(model, surface_density=model.surface_density / factor)
    key = {"gaussian_excursion": "correlation_length"}.get(name, "radius")
    value = getattr(model, key)
    if isinstance(value, Distribution):
        new = value._scaled(factor)
    else:
        new = float(value) * factor
    return dataclasses.replace(model, **{key: new})


# ----------------------------------------------------------------------------------
# Simulation, scores and the ranking


def _simulated(model, desc: Descriptors, seed: int, phase_of_model: int = 1):
    """The image of a realization of a model in the box of the descriptors, on voxels of
    their size (a section of it at mid-thickness for a section)."""
    lengths, _ = _box(desc)
    periodic = desc.periodic and model.supports_periodic
    if model.name == "poisson_mosaic" and getattr(model, "axes", None) is None:
        periodic = False  # (isotropic planes do not wrap around a periodic box)
    if model.name == "boolean_spheres" and 2.0 * model.radius.upper() >= min(lengths):
        periodic = False  # (nor do spheres as wide as the box, the widest of a wide law)
    domain = Domain(size=tuple(lengths), periodic=periodic)
    micro = model.generate(domain, seed=seed)
    shape = desc.shape if not desc.planar else (desc.shape[0], desc.shape[1], 1)
    img = micro.voxelize(grid=Grid(domain, shape))
    if desc.planar:
        img = VoxelImage(img.data, spacing=desc.spacing, periodic=periodic)
    elif not periodic:
        img = VoxelImage(img.data, spacing=img.spacing, periodic=False)
    return img


def _imaged(image, imaging):
    """The image of phases of a realization through the ``imaging`` of :func:`identify`."""
    if imaging is None:
        return image
    out = imaging(image)
    return out if isinstance(out, VoxelImage) else VoxelImage(np.asarray(out),
                                                              spacing=image.spacing,
                                                              periodic=image.periodic)  # fmt: skip


def _mean_descriptors(images, desc: Descriptors) -> Descriptors:
    """The descriptors of the images of realizations, averaged."""
    return _mean(_each(images, desc))


def _each(images, desc: Descriptors) -> list[Descriptors]:
    """The descriptors of each image, at as many lags and sizes as ``desc``."""
    lags = len(desc.lags) - 1
    sizes = len(desc.radii)
    return [describe(img, 1, lags=lags, sizes=sizes) for img in images]


def _mean(parts: list[Descriptors]) -> Descriptors:
    """The average of descriptors."""
    first = parts[0]

    def mean(attr):
        return np.mean([getattr(d, attr) for d in parts], axis=0)

    return Descriptors(
        planar=first.planar,
        periodic=first.periodic,
        shape=first.shape,
        spacing=first.spacing,
        volume_fraction=float(mean("volume_fraction")),
        specific_surface=float(mean("specific_surface")),
        euler_density=float(mean("euler_density")),
        lags=first.lags,
        covariance=mean("covariance"),
        radii=first.radii,
        ball=mean("ball"),
        lengths=first.lengths,
        segment=mean("segment"),
        parallel_radii=first.parallel_radii,
        euler_curve=mean("euler_curve"),
    )


def _measured_like(simulated: Descriptors, desc: Descriptors, image, phase: int) -> Descriptors:
    """The measures ``desc`` of the image, or those of the image as a box with faces when the
    simulated images are such boxes and the image is periodic: Poisson fibres, isotropic
    planes and spheres as wide as the box have no periodic realization, and the faces of a
    box change the Euler characteristic."""
    if simulated.periodic or not desc.periodic:
        return desc
    return describe(VoxelImage(image.data, spacing=image.spacing, periodic=False), phase)


def _correlation(d: Descriptors) -> np.ndarray:
    """``ρ(h) = (C(h) - p^2) / (p q)``: the shape of the covariance, of the fraction of the
    image itself."""
    p = d.volume_fraction
    return (d.covariance - p * p) / max(p * (1.0 - p), 1e-12)


def _contact(t: np.ndarray, p: float) -> np.ndarray:
    """``H = 1 - (1 - T) / q``: a contact distribution from a capacity, of the fraction of the
    image itself."""
    return 1.0 - (1.0 - t) / max(1.0 - p, 1e-12)


def score(measured: Descriptors, predicted: Descriptors) -> dict[str, float]:
    """The parts of the score of a prediction (see the module) and their weighted sum
    ``total``: the root mean squares of the differences of the correlation functions ``(C(h)
    - p^2) / p q`` and of the contact distributions of balls and segments ``1 - (1 - T) /
    q`` (each of the fraction of its own image, so that the fluctuation of the fraction of
    a realization does not count), the relative difference of the specific surfaces and
    that of the Euler curves: the area between the two over the area under that of the
    image, at most 1."""
    n = min(len(measured.covariance), len(predicted.covariance))
    pm, pp = measured.volume_fraction, predicted.volume_fraction

    def rms(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    parts = {
        "covariance": rms(_correlation(measured)[:n], _correlation(predicted)[:n]),
        "ball": rms(_contact(measured.ball, pm), _contact(predicted.ball, pp)),
        "segment": rms(_contact(measured.segment, pm), _contact(predicted.segment, pp)),
        "surface": abs(predicted.specific_surface / measured.specific_surface - 1.0),
    }
    under = float(np.abs(measured.euler_curve).sum())  # (at equal steps of the radius)
    between = float(np.abs(predicted.euler_curve - measured.euler_curve).sum())
    parts["euler"] = min(between / under, 1.0) if under else float(between > 0.0)
    parts["total"] = float(sum(WEIGHTS[k] * v for k, v in parts.items()))
    return parts


@dataclass
class Candidate:
    """A model fitted to an image: the ``model`` (calibrated), the descriptors of its
    simulated images (``predicted``), the parts of its ``score``, and the number of its
    ``realizations`` that these rest on."""

    name: str
    model: object
    predicted: Descriptors | None
    score: dict[str, float]
    note: str = ""
    realizations: int = 0

    @property
    def total(self) -> float:
        return self.score.get("total", math.inf)


@dataclass
class Identification:
    """The candidates fitted to an image, ranked by their scores (the best first)."""

    descriptors: Descriptors
    candidates: list[Candidate] = field(default_factory=list)

    @property
    def best(self) -> Candidate:
        return self.candidates[0]

    def table(self) -> str:
        """The ranking as a plain text table (``n``: the realizations of each model)."""
        head = (f"{'model':28s} {'score':>8s} {'cov':>7s} {'ball':>7s} {'seg':>7s} {'S_V':>7s} "
                f"{'chi(r)':>7s} {'n':>3s}")  # fmt: skip
        lines = [head]
        for c in self.candidates:
            s = c.score
            if not s:
                lines.append(f"{c.name:28s} {'-':>8s}  {c.note}")
                continue
            lines.append(
                f"{c.name:28s} {s['total']:8.4f} {s['covariance']:7.4f} {s['ball']:7.4f} "
                f"{s['segment']:7.4f} {s['surface']:7.4f} {s.get('euler', math.nan):7.4f} "
                f"{c.realizations:3d}"
            )
        return "\n".join(lines)

    def as_dict(self) -> dict:
        return {
            "descriptors": self.descriptors.as_dict(),
            "candidates": [
                {"name": c.name, "model": c.model.to_config() if c.model is not None else None,
                 "score": c.score, "note": c.note, "realizations": c.realizations}
                for c in self.candidates
            ],
        }  # fmt: skip


def identify(
    image,
    phase: int = 1,
    *,
    candidates=CANDIDATES,
    realizations: int | None = None,
    calibration: int = 2,
    seed: int = 0,
    imaging=None,
) -> Identification:
    """The candidate models of a phase of an image of phases (a volume, a stack, or a section
    one voxel thick along z), fitted, calibrated and ranked (see the module): each is fitted
    by its closed forms (:func:`fit`), its length scaled ``calibration`` times so that
    the specific surface of its simulated images is that of the image, and scored on the
    means of the measures of the images of its realizations, the same seeds for every model
    from ``seed`` on. ``realizations``: their number; by default two for every model, then
    eight for the first and for those too near it to tell. ``imaging``: a function of the image
    of phases of a realization (its phase 1 that of the image) giving the image of phases that
    the imaging and the segmentation of the image would give of it (blur, noise, thresholds),
    so that the models are measured as the image was made; by default their exact voxels. The
    imaging biases the fraction, which is then calibrated with the length, in two rounds more;
    a model ranked again on eight realizations goes on from its first calibration."""
    few, many = _REALIZATIONS if realizations is None else (int(realizations),) * 2
    if few < 1:
        raise ValueError("realizations: one at least")
    desc = describe(image, phase)
    measured = {}  # the measures of the image, by the periodicity of the realizations
    noise = []  # of the first realizations: the score of one of them against their mean

    def simulated(model, number):
        """The images of so many realizations, one at a time in memory."""
        for k in range(number):
            yield _imaged(_simulated(model, desc, seed + k), imaging)

    def ranked(name, model, number) -> Candidate:
        """The candidate calibrated and scored on so many realizations."""
        try:
            for _ in range(int(calibration) + (2 if imaging is not None else 0)):
                values = [(_surface(img), float(indicator(img, 1).mean()))
                          for img in simulated(model, number)]  # fmt: skip
                surface, fraction = (float(np.mean(v)) for v in zip(*values, strict=True))
                if surface <= 0.0:
                    break
                if imaging is not None:  # the bias of the imaging on the fraction too
                    shift = desc.volume_fraction - fraction
                    model = _with_fraction(model, _fraction_of(model) + shift)
                model = _rescaled(model, surface / desc.specific_surface)
            parts = _each(simulated(model, number), desc)
        except (ValueError, RuntimeError) as exc:
            return Candidate(name, model, None, {}, f"not simulated: {exc}")
        sim = _mean(parts)
        if number < many and sim.specific_surface > 0.0:
            noise.append(score(sim, parts[0])["total"])
        if sim.periodic not in measured:
            measured[sim.periodic] = _measured_like(sim, desc, image, phase)
        return Candidate(name, model, sim, score(measured[sim.periodic], sim), "", number)

    fitted = {name: fit(name, desc) for name in candidates}
    found = []
    for name, model in fitted.items():
        if model is not None:
            found.append(ranked(name, model, few))
            continue
        law = name == "boolean_spheres_lognormal"
        note = "no law of radii found" if law else "cannot be fitted"
        found.append(Candidate(name, None, None, {}, note))
    found.sort(key=lambda c: c.total)
    spread = float(np.mean(noise)) if noise else 0.0
    again = set()  # the candidates ranked again on more realizations
    while few < many:
        near = {c.name for c in found if c.score and c.total <= found[0].total + spread}
        if near <= again:
            break
        for k, c in enumerate(found):
            if c.name in near - again:
                # (through an imaging, the fraction and the length converge slowly: go on)
                more = ranked(c.name, fitted[c.name] if imaging is None else c.model, many)
                found[k] = more if more.score else c  # (one packing in eight may jam)
        again |= near
        found.sort(key=lambda c: c.total)
    return Identification(desc, found)


# ----------------------------------------------------------------------------------
# The test of a model against an image, and spheres from their sections

#: The functions of an image that the envelope test compares (``euler_density``, the Euler
#: characteristic of the phase itself, one number, can stand for the curve ``euler``)
FUNCTIONS = ("covariance", "ball", "segment", "euler")


@dataclass
class EnvelopeTest:
    """The global envelope test of a model against an image (see the module): its
    ``p_value``, which decides, and the interval of the p-values of the extreme rank alone
    (``p_interval``, its ties); the p-value of each function by itself (``p_values``); the
    functions of the image (``observed``, the parts in ``parts``: name -> slice), the band
    of the functions, the image's among them, left once the ``alpha (s + 1)`` most extreme
    are set aside (``lower``, ``upper``; the image inside it when the model is not
    rejected) and the share of the points of each part of the image outside that band
    (``outside``): where the image departs from the model."""

    p_value: float
    p_interval: tuple[float, float]
    observed: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    parts: dict
    simulations: int
    alpha: float
    outside: dict = field(default_factory=dict)
    p_values: dict = field(default_factory=dict)

    @property
    def rejected(self) -> bool:
        """Whether the model is rejected at the level ``alpha``."""
        return self.p_value <= self.alpha

    def as_dict(self) -> dict:
        return {"p_value": self.p_value, "p_interval": list(self.p_interval),
                "p_values": self.p_values, "simulations": self.simulations,
                "alpha": self.alpha, "rejected": self.rejected,
                "outside": self.outside}  # fmt: skip


def _vector(desc: Descriptors, functions) -> tuple[np.ndarray, dict]:
    """The functions of the descriptors concatenated (the covariance and the capacities
    without their values at 0, all equal to the fraction; the Euler density one value), and
    the slice of each."""
    parts, chunks, start = {}, [], 0
    values = {"covariance": desc.covariance[1:], "ball": desc.ball[1:],
              "segment": desc.segment[1:], "euler": desc.euler_curve,
              "euler_density": [desc.euler_density]}  # fmt: skip
    for name in functions:
        if name not in values:
            raise ValueError(f"functions: among {', '.join(values)}, got {name!r}")
        v = np.asarray(values[name], dtype=float)
        chunks.append(v)
        parts[name] = slice(start, start + len(v))
        start += len(v)
    return np.concatenate(chunks), parts


def _pointwise_ranks(t: np.ndarray) -> np.ndarray:
    """The two-sided pointwise ranks of the rows of ``t`` at each column: ``min(r, n + 1 -
    r)`` of their ranks ``r`` in increasing order, averaged over equal values."""
    r = stats.rankdata(t, axis=0)
    return np.minimum(r, len(t) + 1 - r)


def _extremeness(ranks: np.ndarray) -> np.ndarray:
    """The position of each row in the order of the extreme rank length (0: the most
    extreme), ties sharing the position of the first of them."""
    keys = np.sort(ranks, axis=1)
    order = np.lexsort(keys.T[::-1])
    out = np.empty(len(keys), dtype=int)
    for pos, i in enumerate(order):
        if pos and np.array_equal(keys[i], keys[order[pos - 1]]):
            out[i] = out[order[pos - 1]]
        else:
            out[i] = pos
    return out


def envelope_test(image, model, phase: int = 1, *, simulations: int = 39, alpha: float = 0.05,
                  seed: int = 0, functions=FUNCTIONS, phase_of_model: int = 1,
                  imaging=None) -> EnvelopeTest:  # fmt: skip
    """The global envelope test of ``model`` against a phase of an image (see the module):
    ``simulations`` realizations of the model in the box of the image, on voxels of its
    size (a section of each for a section), measured as the image is; the functions
    compared (``functions``: ``covariance``, ``ball``, ``segment``, ``euler``, the Euler
    characteristic of the phase eroded and dilated, or ``euler_density``, that of the phase
    itself), each by its extreme rank length, then combined; the p-value of the image among
    them, and the envelope of level ``1 - alpha``. With the four functions, 79 simulations
    or more let one of them reject the model at 5 % (see the module). ``imaging``: as for
    :func:`identify`, the realizations imaged and segmented as the image was."""
    s = int(simulations)
    if s < 9:
        raise ValueError("simulations: at least 9")
    desc = describe(image, phase)
    _, parts = _vector(desc, functions)
    simulated = []
    for k in range(s):
        img = _imaged(_simulated(model, desc, seed + k, phase_of_model), imaging)
        simulated.append(_mean_descriptors([img], desc))
    measured = _measured_like(simulated[0], desc, image, phase)
    t = np.vstack([_vector(d, functions)[0] for d in (measured, *simulated)])
    observed = t[0]
    position, ranks, p_each = _combined(t, parts)
    n = s + 1
    p_value = float(np.count_nonzero(position <= position[0]) / n)
    low_rank = ranks.min(axis=1)
    p_interval = (float(np.count_nonzero(low_rank < low_rank[0]) / n),
                  float(np.count_nonzero(low_rank <= low_rank[0]) / n))  # fmt: skip
    drop = math.floor(alpha * n)
    order = np.lexsort((np.arange(n) == 0, position))  # the image last among its ties
    kept = order[drop:]  # the image among them exactly when it holds
    lower, upper = t[kept].min(axis=0), t[kept].max(axis=0)
    outside = {name: float(np.mean((observed[sl] < lower[sl]) | (observed[sl] > upper[sl])))
               for name, sl in parts.items()}  # fmt: skip
    return EnvelopeTest(p_value, p_interval, observed, lower, upper, parts, s, float(alpha),
                        outside, {name: float(p[0]) for name, p in p_each.items()})  # fmt: skip


def _combined(t: np.ndarray, parts: dict):
    """The combined test of several functions in two steps (Myllymäki & Mrkvička 2024): each
    function ranks the rows by its extreme rank length, which gives each row a p-value
    for it; the rows are then ranked by these p-values, the smallest the most extreme,
    and ordered by the extreme rank length of those ranks. The position of each row in
    that order (0: the most extreme), the ranks of the second step and the p-values of
    the first by function. One function: the test of its extreme rank length."""
    n = len(t)
    p_each = {}
    for name, sl in parts.items():
        pos = _extremeness(_pointwise_ranks(t[:, sl]))
        p_each[name] = np.count_nonzero(pos[None, :] <= pos[:, None], axis=1) / n
    p = np.column_stack(list(p_each.values()))
    ranks = 1 + (p[None, :, :] < p[:, None, :]).sum(axis=1)  # one-sided: small p extreme
    return _extremeness(ranks), ranks, p_each


def spheres_from_sections(image, phase: int = 1, *, bins: int = 20, classes: int | None = None,
                          hardcore: bool = True, separate: bool = True,
                          min_radius: float = 0.0):  # fmt: skip
    """A model of spheres from the sections of their phase (see the module): the sections
    normal to z of a section (an image one voxel thick along z), or normal to the three
    axes of a volume (:func:`~morphogen.analysis.stereology.section_sizes`, touching
    sections split when ``separate``), unfolded into the number distribution of the radii
    of the spheres in ``bins`` classes (``classes``: the largest kept; all of them for a
    single direction by default), and the fraction of the phase. The model and the
    unfolding: :class:`~morphogen.models.HardcoreSpheres` (``hardcore``, below the fraction
    of the random close packing) or :class:`~morphogen.models.BooleanSpheres`."""
    from morphogen.analysis.stereology import section_sizes, unfold_sections
    from morphogen.models.boolean import BooleanSpheres
    from morphogen.models.hardcore import HardcoreSpheres

    img = image if isinstance(image, VoxelImage) else VoxelImage(np.asarray(image))
    planar = img.shape[2] == 1
    axes = (2,) if planar else (0, 1, 2)
    sections = [section_sizes(img, phase, axis=a, separate=separate, min_radius=min_radius)
                for a in axes]  # fmt: skip
    if classes is None and len(axes) == 1:
        classes = int(bins)
    unfolding = unfold_sections(sections, bins=int(bins), classes=classes)
    law = unfolding.distribution()
    p = float(indicator(img, phase).mean())
    if hardcore and p < theory.MRJ_FRACTION:
        method = "rsa" if p < 0.35 else "lubachevsky_stillinger"
        return HardcoreSpheres(radius=law, volume_fraction=p, method=method), unfolding
    return BooleanSpheres(radius=law, volume_fraction=p), unfolding
