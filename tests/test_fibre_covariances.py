"""Closed-form covariances of fibre systems (Peyrega, Jeulin et al.): the quadratures of the
orientation laws, the covariograms of cylinders and spherocylinders, the covariances of
Poisson fibres and Boolean fibres of any law against realizations along the axes and the
mean fibre axis."""

import itertools
import math

import numpy as np
import pytest
from scipy import integrate, stats

import morphogen as mg
from morphogen import analysis, theory
from morphogen.distributions import Discrete, Gamma, LogNormal, Uniform
from morphogen.models import BooleanCylinders, BooleanSpheres, PoissonFibers
from morphogen.orientations import (
    Aligned,
    Beta,
    Girdle,
    Isotropic,
    Mixture,
    OrientationDistribution,
    Planar,
    VonMisesFisher,
    angle_weights,
    orientation_from_config,
)

LAWS = [
    Isotropic(),
    Beta(0.2),
    Beta(4.0, (1.0, 1.0, 0.0)),
    Girdle(0.4),
    Girdle(0.1, (1.0, 0.0, 0.0)),
    VonMisesFisher(5.0, (0.0, 1.0, 1.0)),
    Planar((1.0, 2.0, 3.0)),
    Mixture((Beta(0.114), Beta(10.1, (1.0, 0.0, 0.0))), (0.393, 0.607)),
]


@pytest.mark.parametrize("law", LAWS, ids=lambda law: type(law).__name__)
def test_quadratures_of_the_orientation_laws(law):
    u, w = law.quadrature()
    assert np.allclose(np.linalg.norm(u, axis=1), 1.0) and w.sum() == pytest.approx(1.0)
    s = law.sample(np.random.default_rng(3), 400_000)
    for f in (lambda v: v[:, 0] ** 2, lambda v: v[:, 2] ** 2, lambda v: np.abs(v[:, 0] * v[:, 1])):
        assert w @ f(u) == pytest.approx(np.mean(f(s)), abs=2.5e-3)  # 4 standard errors
    assert orientation_from_config(law.to_config()) == law


def test_von_mises_fisher_and_mixture_laws():
    law = VonMisesFisher(3.0, (0.0, 0.0, 2.0))
    w = law.sample(np.random.default_rng(1), 20_000)[:, 2]

    def cdf(x):
        return (np.exp(3.0 * x) - math.exp(-3.0)) / (2.0 * math.sinh(3.0))

    assert stats.kstest(w, cdf).pvalue > 0.01
    flat = VonMisesFisher(0.0).sample(np.random.default_rng(2), 20_000)[:, 2]
    assert stats.kstest(flat, "uniform", args=(-1.0, 2.0)).pvalue > 0.01
    laws = [{"type": "aligned"}, {"type": "aligned", "direction": [1, 0, 0]}]
    mix = orientation_from_config({"type": "mixture", "weights": [1, 3], "laws": laws})
    u = mix.sample(np.random.default_rng(4), 40_000)
    assert mix.weights == (0.25, 0.75) and np.mean(u[:, 2] == 1.0) == pytest.approx(0.25, abs=0.01)
    with pytest.raises(ValueError, match="weights"):
        Mixture((Isotropic(),), (1.0, 2.0))
    with pytest.raises(ValueError, match="laws\\[1\\]"):
        orientation_from_config({"type": "mixture", "laws": ["isotropic", {"type": "bad"}]})
    with pytest.raises(ValueError, match="kappa"):
        VonMisesFisher(-1.0)


def test_angle_weights():
    b, w = angle_weights(Aligned((0.0, 0.0, 1.0)), (1.0, 0.0, 1.0))
    assert b == pytest.approx([math.pi / 4]) and w == pytest.approx([1.0])
    for grid in (False, True):  # without a direction: cos b uniform
        b, w = angle_weights(Beta(0.5), grid=grid)
        assert w @ np.cos(b) == pytest.approx(0.5, abs=2e-6)


@pytest.mark.parametrize(
    "law",
    [*LAWS[1:7], Beta(0.01), Beta(50.0), Girdle(0.01), VonMisesFisher(0.0), VonMisesFisher(1e4)],
    ids=lambda law: f"{type(law).__name__}",
)
def test_angles_between_a_direction_and_the_axes_of_a_law(law):
    """The mean square cosine of the angle ``b`` between a direction and the axes of a law
    symmetric about its axis: ``cos² g m + sin² g (1 - m) / 2``, ``g`` the angle of the direction to
    this axis and ``m`` the mean square cosine to it, whatever the width of the law."""
    axis, density, _ = law.about()
    m = 0.0 if isinstance(law, Planar) else None
    if m is None:  # by the angle to the axis, or to the plane normal to it
        s = np.geomspace(1e-7, 0.25 * math.pi, 4001)
        t = np.concatenate([[0.0], s, 0.5 * math.pi - s[-2::-1], [0.5 * math.pi]])
        q = np.cos(t)
        f = np.sin(t) * np.exp(density(q) - np.max(density(q)))
        m = np.trapezoid(f * q**2, t) / np.trapezoid(f, t)
    across = np.cross(axis, (0.3, -0.5, 0.2))
    across /= np.linalg.norm(across)
    for g in (0.0, 1e-3, 0.02, 0.5, 0.25 * math.pi, 1.2, 1.56, 0.5 * math.pi):
        direction = math.cos(g) * np.asarray(axis) + math.sin(g) * across
        for grid in (False, True):
            b, w = angle_weights(law, direction, grid=grid)
            assert w.sum() == pytest.approx(1.0)
            exact = math.cos(g) ** 2 * m + 0.5 * math.sin(g) ** 2 * (1.0 - m)
            assert w @ np.cos(b) ** 2 == pytest.approx(exact, abs=1e-4)


def test_covariograms_of_cylinders_and_spherocylinders():
    r, ell = 1.0, 6.0
    volume = math.pi * r * r * ell + 4.0 / 3.0 * math.pi * r**3
    k = theory.spherocylinder_covariogram
    assert k(0.0, 0.0, r, ell) == pytest.approx(volume, rel=1e-12)
    d = np.array([0.3, 1.0, 1.7, 2.5])  # across the axis: the cylinder and a sphere
    exact = ell * theory.disk_intersection_area(d, r) + theory.sphere_covariogram(d, r)
    np.testing.assert_allclose(k(0.0, d, r, ell), exact, rtol=1e-12)
    a = np.array([0.5, 3.0, 6.0, 6.5, 7.9])  # along it: a shorter capsule, then two balls
    exact = np.where(a <= ell, math.pi * r * r * (ell - a) + 4.0 / 3.0 * math.pi * r**3,
                     theory.sphere_covariogram(a - ell, r))  # fmt: skip
    np.testing.assert_allclose(k(a, 0.0, r, ell), exact, rtol=1e-10)
    # the integral of the covariogram over the space is the squared volume
    c, wc = np.polynomial.legendre.leggauss(96)
    c, wc = 0.5 * (c + 1.0), 0.5 * wc
    x, wx = np.polynomial.legendre.leggauss(300)
    h, wx = 0.5 * (ell + 2 * r) * (x + 1.0), 0.5 * (ell + 2 * r) * wx
    weight = 4.0 * math.pi * (wx * h * h)[:, None] * wc[None]
    along, across = h[:, None] * c[None], h[:, None] * np.sqrt(1.0 - c * c)[None]
    assert np.sum(weight * k(along, across, r, ell)) == pytest.approx(volume**2, rel=2e-5)
    flat = theory.cylinder_covariogram(along, across, r, ell)
    assert np.sum(weight * flat) == pytest.approx((math.pi * r * r * ell) ** 2, rel=2e-5)
    # an oblique shift against points drawn in the capsule
    rng = np.random.default_rng(1)
    lo, hi = np.array([-r, -r, -r]), np.array([r, r, ell + r])
    p = lo + rng.random((2_000_000, 3)) * (hi - lo)

    def inside(q):
        z = np.clip(q[:, 2], 0.0, ell)
        return q[:, 0] ** 2 + q[:, 1] ** 2 + (q[:, 2] - z) ** 2 <= r * r

    shift = np.array([0.8, 0.0, 2.0])
    estimate = np.prod(hi - lo) * np.mean(inside(p) & inside(p - shift))
    assert estimate == pytest.approx(k(2.0, 0.8, r, ell), rel=0.01)


@pytest.mark.parametrize("length", (0.0, 0.3, 1.0, 5.0))
def test_covariogram_of_spherocylinders_against_their_sections(length):
    """The volume shared by a round-capped fibre and its translate is the integral along the axis
    of the lens of their sections: the caps of an end meet, or those that face each other, or
    both, for a fibre shorter than its caps."""
    radius = 0.7

    def section(z):
        beyond = max(-z, z - length, 0.0)
        return math.sqrt(max(radius**2 - beyond**2, 0.0))

    shifts = [(0.2, 0.1), (0.5, 0.6), (0.65, 1.1), (1.1, 0.3), (length + 0.3, 0.5),
              (length + 1.2, 0.2)]  # fmt: skip
    for along, across in shifts:
        ends = sorted({0.0, length, along, along + length})
        shared = integrate.quad(
            lambda z, a=along, d=across: theory.lens_area(d, section(z), section(z - a)),
            along - radius, length + radius, points=ends, limit=400,
        )[0]  # fmt: skip
        value = theory.spherocylinder_covariogram(along, across, radius, length)
        assert value == pytest.approx(shared, abs=2e-5 * radius**3)

    assert np.all(theory.spherocylinder_covariogram(0.1, [0.0, 0.2], 0.0, length) == 0.0)


def _listed(sizes) -> Discrete:
    return Discrete(tuple(sizes), (1.0,) * len(sizes))


@pytest.mark.parametrize("typical", (0.2, 2.0))
def test_round_fibres_of_measured_sizes(typical):
    """Lists of lengths and radii, too long for all their pairs: the mean covariogram within 2e-5
    of the mean volume, that keeps its value, for lengths shorter than the caps or not."""
    rng = np.random.default_rng(3)
    radii, lengths = rng.lognormal(0.0, 0.4, 200), typical * rng.lognormal(0.0, 0.4, 200)
    model = BooleanCylinders(radius=_listed(radii), length=_listed(lengths), caps="round",
                             volume_fraction=0.2, orientation=Aligned())  # fmt: skip
    volume = np.mean(math.pi * radii**2) * np.mean(lengths) + np.mean(4 / 3 * math.pi * radii**3)
    assert model.mean_covariogram(0.0, (1.0, 0.0, 0.0)) == pytest.approx(volume, rel=1e-10)
    for angle in (0.0, 35.0, 80.0):
        h, b = np.array([0.3, 1.0, 2.0, 4.0]), math.radians(angle)
        along, across = (h * f(b) for f in (math.cos, math.sin))
        pairs = theory.spherocylinder_covariogram(along[:, None, None], across[:, None, None],
                                                  radii[:, None], lengths)  # fmt: skip
        mean = model.mean_covariogram(h, (math.sin(b), 0.0, math.cos(b)))
        np.testing.assert_allclose(mean, pairs.mean(axis=(1, 2)), atol=2e-5 * volume)


def test_fibres_of_random_lengths_along_their_axis():
    """Two points of the axis at the distance ``h`` are in a cylinder by what its length has beyond
    ``h``: ``C = 1 - 2 q + q² exp(ln(1/q) E(L - h)+ / E[L])``, in closed form for uniform and
    exponential lengths, from every length of a list."""
    h, q = np.linspace(0.0, 1.5, 16), 0.7
    measured = np.random.default_rng(4).lognormal(-0.5, 0.6, 300)
    beyond = {
        Uniform(0.0, 1.0): (1.0 - np.minimum(h, 1.0)) ** 2,
        Gamma(1.0, 1.0): np.exp(-h),
        _listed(measured[:40]): np.maximum(measured[:40] - h[:, None], 0).sum(axis=1)
        / measured[:40].sum(),
        _listed(measured): np.maximum(measured - h[:, None], 0).sum(axis=1) / measured.sum(),
    }
    for law, ratio in beyond.items():
        model = BooleanCylinders(radius=0.1, length=law, volume_fraction=1.0 - q,
                                 orientation=Aligned())  # fmt: skip
        exact = 1.0 - 2.0 * q + q * q * np.exp(-math.log(q) * ratio)
        np.testing.assert_allclose(model.covariance(h, (0.0, 0.0, 1.0)), exact, atol=1e-5)


@pytest.mark.parametrize("length", (5.0, 50.0))
def test_integral_range_of_long_fibres(length):
    """Fibres of 5 and 50 radii at a fraction of 0.5. Aligned, the integral of ``exp(κ (l - |z|))
    - 1`` along the axis is ``2 [(exp(κ l) - 1) / κ - l]``, ``κ`` the rate times the lens of the
    sections; isotropic, the mean covariogram at ``h`` is an integral over the distance ``ρ < 2 r``
    to the axis, whose angles are those within ``2 r / h`` of it."""
    q = 0.5
    rate = math.log(2.0) / (math.pi * length)

    def lens(rho):
        return float(theory.disk_intersection_area(rho, 1.0))

    def across(rho):
        k = rate * lens(rho)
        return 2.0 * math.pi * rho * 2.0 * (math.expm1(k * length) / k - length)

    def shared(h):
        def about(b):
            return max(length - h * math.cos(b), 0.0) * lens(h * math.sin(b)) * math.sin(b)

        ends = sorted({0.0, math.asin(min(2.0 / h, 1.0)), math.acos(min(length / h, 1.0))})
        ends.append(0.5 * math.pi if h < 2.0 else ends[-1])
        return sum(integrate.quad(about, *pair)[0] for pair in itertools.pairwise(ends))

    def around(h):
        return 4.0 * math.pi * h * h * math.expm1(rate * shared(h))

    aligned = integrate.quad(across, 0.0, 2.0 - 1e-9)[0]
    ends = [0.0, 2.0, length, math.hypot(length, 2.0)]
    isotropic = sum(
        integrate.quad(around, *pair, epsrel=1e-5, limit=30)[0] for pair in itertools.pairwise(ends)
    )
    for law, integral in ((Aligned(), aligned), (Isotropic(), isotropic)):
        model = BooleanCylinders(radius=1.0, length=length, volume_fraction=0.5, orientation=law)
        assert model.integral_range() == pytest.approx(q / (1.0 - q) * integral, rel=5e-4)


def _two_plies(length, rate, both):
    """The integral of ``e^(a + b) - 1 = (e^a - 1) + (e^b - 1) + (e^a - 1)(e^b - 1)`` for two sets
    of aligned fibres, each of half of the ``rate``: the first two as above, the last ``both``."""

    def alone(rho):
        k = 0.5 * rate * float(theory.disk_intersection_area(rho, 1.0))
        return 2.0 * math.pi * rho * 2.0 * (math.expm1(k * length) / k - length)

    return 2.0 * integrate.quad(alone, 0.0, 2.0 - 1e-9)[0] + both


@pytest.mark.parametrize("copies", (1, 10))
def test_integral_range_of_a_cross_ply(copies):
    """Half of the fibres along x, half along y, which share within two radii of both axes: as two
    laws, and as twenty."""
    q, length = 0.4, 60.0
    rate = -math.log(q) / (math.pi * length)

    def lens(d):
        return theory.disk_intersection_area(d, 1.0)

    t, w = np.polynomial.legendre.leggauss(60)
    x, w = t + 1.0, w
    x, y, z = x[:, None, None], x[None, :, None], x[None, None, :]
    a = 0.5 * rate * (length - x) * lens(np.hypot(y, z))
    b = 0.5 * rate * (length - y) * lens(np.hypot(x, z))
    both = 8.0 * np.einsum("i,j,k,ijk", w, w, w, np.expm1(a) * np.expm1(b))
    law = Mixture((Aligned((1.0, 0.0, 0.0)), Aligned((0.0, 1.0, 0.0))) * copies)
    model = BooleanCylinders(radius=1.0, length=length, volume_fraction=1.0 - q, orientation=law)
    integral = _two_plies(length, rate, both)
    assert model.integral_range() == pytest.approx(q / (1.0 - q) * integral, rel=5e-4)


@pytest.mark.parametrize("angle", (0.02, 0.1, 0.4))
def test_integral_range_of_two_close_axes(angle):
    """Two sets of aligned fibres whose axes are 1, 6 and 23 degrees apart: what they share, by the
    midpoints of a grid in the plane of the axes."""
    q, length = 0.4, 20.0
    rate = -math.log(q) / (math.pi * length)
    sine, cosine = math.sin(0.5 * angle), math.cos(0.5 * angle)
    ends = np.array([length * cosine + 2.0 * sine, 2.0 * cosine + length * sine, 2.0])
    n = np.array([400, 240, 80])
    z, x, y = np.meshgrid(*((np.arange(k) + 0.5) * e / k for k, e in zip(n, ends, strict=True)),
                          indexing="ij", sparse=True)  # fmt: skip
    share = []
    for side in (sine, -sine):
        along, across = np.abs(z * cosine + x * side), np.hypot(x * cosine - z * side, y)
        lens = theory.disk_intersection_area(across, 1.0)
        share.append(np.expm1(0.5 * rate * np.maximum(length - along, 0.0) * lens))
    both = 8.0 * np.prod(ends / n) * np.sum(share[0] * share[1])
    laws = [Aligned((side, 0.0, cosine)) for side in (sine, -sine)]
    model = BooleanCylinders(radius=1.0, length=length, volume_fraction=1.0 - q,
                             orientation=Mixture(tuple(laws)))  # fmt: skip
    integral = _two_plies(length, rate, both)
    assert model.integral_range() == pytest.approx(q / (1.0 - q) * integral, rel=2e-3)


@pytest.mark.parametrize("narrow, limit", [
    (Beta(1e7), Planar()), (Girdle(1e-7), Planar()), (Beta(1e-9), Aligned()),
    (VonMisesFisher(1e14), Aligned()),
], ids=("beta", "girdle", "beta on its axis", "von Mises-Fisher"))  # fmt: skip
@pytest.mark.parametrize("length", (0.05, 20.0))
def test_laws_squeezed_on_a_plane_or_on_an_axis(narrow, limit, length):
    """The laws whose axes all but lie in a plane, or along an axis, are the planar and the aligned
    ones, along any direction, averaged over them and in the integral range."""
    h, models = np.array([0.02, 0.5, 1.5, 6.0]), []
    for law in (narrow, limit):
        models.append(BooleanCylinders(radius=1.0, length=length, volume_fraction=0.4,
                                       orientation=law))  # fmt: skip
    for direction in (None, (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.4, 0.0, 1.0)):
        a, b = (model.covariance(h, direction) for model in models)
        np.testing.assert_allclose(a, b, atol=1e-4)
    a, b = (model.integral_range() for model in models)
    assert a == pytest.approx(b, rel=1e-3)


@pytest.mark.parametrize(
    "law", [Beta(0.3, (1.0, 2.0, 2.0)), Beta(3.0), VonMisesFisher(10.0), Girdle(0.4)],
    ids=lambda law: type(law).__name__,
)  # fmt: skip
def test_covariance_of_oriented_fibres_far_away(law):
    """Two points ``h`` apart, far more than the radius, share the fibres within ``2 r / h`` of
    their direction: ``4 pi f(u) ∫ K(h, b) sin b db``, ``f`` the density of the axes on the sphere
    in this direction: averaged over the directions, and in the densest one."""
    axis, log_density, flat = law.about()
    densest = np.cross(axis, (0.0, 1.0, 0.0)) if flat else axis
    c, w = np.polynomial.legendre.leggauss(400)
    c, w = 0.5 * (c + 1.0), 0.5 * w
    density = np.exp(log_density(c) - np.max(log_density(c)))
    density /= 4.0 * math.pi * (w @ density)
    model = BooleanCylinders(radius=1.0, length=100.0, volume_fraction=0.3, orientation=law)
    for h in (40.0, 80.0):
        near = integrate.quad(
            lambda b, h=h: (100.0 - h * math.cos(b)) * math.sin(b)
            * float(theory.disk_intersection_area(h * math.sin(b), 1.0)), 0.0, math.asin(2.0 / h)
        )[0]  # fmt: skip
        excess = 0.7**2 * np.expm1(model.theta * 4.0 * math.pi * density * near)
        assert model.covariance(h) - 0.09 == pytest.approx(w @ excess, rel=0.01)
        excess = 0.7**2 * math.expm1(model.theta * 4.0 * math.pi * np.max(density) * near)
        assert model.covariance(h, densest) - 0.09 == pytest.approx(excess, rel=0.03)


@pytest.mark.parametrize(
    "laws",
    [
        (Planar(), Planar((1.0, 0.0, 0.0))),
        (Aligned((1.0, 0.0, 0.0)), Planar()),
        (Beta(0.114), Beta(10.1, (1.0, 0.0, 0.0)), Isotropic()),
    ],
    ids=("planes", "a line and a plane", "wide laws"),
)
def test_covariance_of_mixed_fibres_averaged_over_the_directions(laws):
    """Against the mean over a grid of 500,000 directions, what the fibres of each law share read
    in the angle of the direction to its axis."""
    model = BooleanCylinders(radius=1.0, length=50.0, volume_fraction=0.3,
                             orientation=Mixture(laws))  # fmt: skip
    c, w = np.polynomial.legendre.leggauss(1000)
    c, w = np.append(c[c > 0.0], 0.0), np.append(w[c > 0.0], 0.0)
    phi = (np.arange(1000) + 0.5) * 2.0 * math.pi / 1000
    s = np.sqrt(1.0 - c * c)[:, None]
    z, x = np.abs(np.broadcast_to(c[:, None], (len(c), 1000))), np.abs(s * np.cos(phi))
    angles = np.concatenate(
        [np.geomspace(1e-3, 0.8, 90), 0.5 * math.pi - np.geomspace(0.77, 1e-3, 90)]
    )
    for h in (5.0, 10.0, 20.0):
        shared = np.zeros(z.shape)
        for law in laws:
            alone = BooleanCylinders(radius=1.0, length=50.0, volume_fraction=0.3, orientation=law)
            if isinstance(law, Isotropic):
                shared += alone.mean_covariogram(h)
                continue
            axis = np.asarray(law.about()[0])
            other = np.array([0.0, 1.0, 0.0])
            read = [
                float(alone.mean_covariogram(h, math.cos(a) * axis + math.sin(a) * other))
                for a in angles
            ]
            shared += np.interp(np.arccos(np.minimum(z if axis[2] else x, 1.0)), angles, read)
        exact = 0.49 * (w @ np.expm1(model.theta * shared / len(laws)).mean(axis=1))
        assert model.covariance(h) - 0.09 == pytest.approx(exact, rel=0.01)


@pytest.mark.parametrize("law", [Beta(0.1), Beta(3.0), VonMisesFisher(10.0), Girdle(0.3)],
                         ids=lambda law: type(law).__name__)  # fmt: skip
def test_covariance_of_thin_platelets(law):
    """Two points ``h`` apart are in one platelet, of a thickness ``l`` far below ``h``, when its
    axis is nearly normal to ``h``: ``K = l² / h lens(h)`` times the integral of the density of the
    axes over the circle normal to ``h``."""
    _, log_density, _ = law.about()
    c, w = np.polynomial.legendre.leggauss(400)
    c, w = 0.5 * (c + 1.0), 0.5 * w
    top = np.max(log_density(np.append(c, 1.0)))
    total = 4.0 * math.pi * (w @ np.exp(log_density(c) - top))
    phi = (np.arange(4000) + 0.5) * 2.0 * math.pi / 4000
    thick, h = 0.01, np.array([0.5, 1.0, 1.8])
    model = BooleanCylinders(radius=1.0, length=thick, volume_fraction=0.3, orientation=law)
    for angle in (0.0, 0.6, 0.5 * math.pi):
        circle = 2.0 * math.pi * np.mean(np.exp(log_density(math.sin(angle) * np.cos(phi)) - top))
        shared = thick**2 / h * theory.disk_intersection_area(h, 1.0) * circle / total
        value = model.covariance(h, (math.sin(angle), 0.0, math.cos(angle))) - 0.09
        np.testing.assert_allclose(value, 0.49 * np.expm1(model.theta * shared), rtol=0.01)


def test_covariance_of_isotropic_platelets():
    """As above for isotropic axes, whose density on the circle is that of the sphere: platelets of
    0.002 to 0.02 radii."""
    h = np.array([0.5, 1.0, 1.5, 1.8])
    for thick in (0.002, 0.005, 0.02):
        model = BooleanCylinders(radius=1.0, length=thick, volume_fraction=0.3)
        shared = 0.5 * thick**2 / h * theory.disk_intersection_area(h, 1.0)
        exact = 0.49 * np.expm1(model.theta * shared)
        np.testing.assert_allclose(model.covariance(h) - 0.09, exact, rtol=0.01)


@pytest.mark.parametrize("law, spread", [
    (VonMisesFisher(1.14e4), 1.14e4**-0.5), (Beta(1e-3), None),
], ids=("von Mises-Fisher", "beta"))  # fmt: skip
def test_covariance_of_nearly_aligned_platelets_along_oblique_directions(law, spread):
    """Against the sum over the axes themselves, at 1500 angles to the axis of the law and 720
    azimuths about it: what two points share ends sharply where ``h cos b`` is the thickness."""
    u = (np.arange(1500) + 0.5) / 1500
    if spread is None:  # beta: the tangents of the quantiles of its angle
        t = np.arctan(1e-3 * np.sqrt(1.0 / (1.0 - u) ** 2 - 1.0))
    else:
        t = spread * np.sqrt(-2.0 * np.log1p(-u))
    phi = (np.arange(720) + 0.5) * 2.0 * math.pi / 720
    thick, h = 0.235, np.array([0.1, 0.3, 0.42, 0.45, 0.48, 0.55])
    model = BooleanCylinders(radius=1.0, length=thick, volume_fraction=0.3, orientation=law)
    for g in (0.3, 1.053):
        c = math.cos(g) * np.cos(t)[:, None] + math.sin(g) * np.sin(t)[:, None] * np.cos(phi)
        c = np.abs(c)
        shared = [np.mean(np.maximum(thick - x * c, 0.0)
                          * theory.disk_intersection_area(x * np.sqrt(1.0 - c * c), 1.0))
                  for x in h]  # fmt: skip
        exact = 0.49 * np.expm1(model.theta * np.array(shared))
        value = model.covariance(h, (math.sin(g), 0.0, math.cos(g))) - 0.09
        np.testing.assert_allclose(value, exact, atol=2e-4)


class _Orthotropic(Isotropic):
    """Axes ``(a x, b y, c z) / |...|`` of isotropic ones: a law of the user, without an axis of
    symmetry nor a rule of its own."""

    kind = "orthotropic of the test"

    def sample(self, rng, n):
        u = super().sample(rng, n) * (1.0, 0.5, 0.1)
        return u / np.linalg.norm(u, axis=1, keepdims=True)

    def about(self):
        return None

    quadrature = OrientationDistribution.quadrature


def test_integral_range_of_a_law_without_an_axis_of_symmetry():
    """The axes of a law of the user, alone and mixed with aligned ones: against the mean over 600
    directions of what 3000 of its axes share."""
    rng = np.random.default_rng(5)
    v = Isotropic().sample(rng, 600)
    h, wh = np.polynomial.legendre.leggauss(24)
    h, wh = 0.5 * (h + 1.0), 0.5 * wh
    axes = _Orthotropic().sample(rng, 3000)
    cos = np.abs(v @ axes.T)
    length, p = 3.0, 0.4
    reach = math.hypot(length, 2.0)
    for share in (1.0, 0.5):
        law = _Orthotropic() if share == 1.0 else Mixture((_Orthotropic(), Aligned()))
        model = BooleanCylinders(radius=1.0, length=length, volume_fraction=p, orientation=law)
        total = 0.0
        for x, w in zip(reach * h, reach * wh, strict=True):

            def shared(c, x=x):
                lens = theory.disk_intersection_area(x * np.sqrt(np.maximum(1.0 - c * c, 0.0)), 1.0)
                return np.maximum(length - x * c, 0.0) * lens

            mean = share * shared(cos).mean(axis=1) + (1.0 - share) * shared(np.abs(v[:, 2]))
            total += w * 4.0 * math.pi * x * x * np.mean(np.expm1(model.theta * mean))
        assert model.integral_range() == pytest.approx((1.0 - p) / p * total, rel=0.02)


def test_integral_range_of_a_model_that_fills_the_space():
    """Grains that overlap much: ``C`` falls from ``p`` like ``e^(-m h S / 4 V)``, ``m`` the mean
    number of grains over a point, up to a million: ``8 pi (4 V / (m S))³``."""
    for m in (1e3, 1e6):
        spheres = BooleanSpheres(radius=1.0, intensity=m / (4.0 / 3.0 * math.pi))
        value = spheres.theory()["integral_range"]
        assert value == pytest.approx(8.0 * math.pi * (4.0 / (3.0 * m)) ** 3, rel=5e-3)
        for law in (Isotropic(), Aligned(), Beta(0.5)):
            fibres = BooleanCylinders(radius=1.0, length=9.0, intensity=m, orientation=law)
            assert 0.0 < fibres.theory()["integral_range"] < 1e-6
            assert fibres.covariance([0.0, 1.0, 20.0], (0.0, 1.0, 0.0)) == pytest.approx([1.0] * 3)


def test_poisson_fibres_at_long_distances():
    """Isotropic lines share a long distance ``h`` when they are within ``2 r / h`` of it: the mean
    lens over the axes is ``∫ lens(ρ) ρ dρ / (h √(h² - ρ²))`` up to ``2 r``."""
    model = PoissonFibers(radius=1.0, volume_fraction=0.16)
    for h in (3.0, 30.0, 300.0):
        shared = integrate.quad(
            lambda x, h=h: float(theory.disk_intersection_area(x, 1.0)) * x
            / (h * math.sqrt(h * h - x * x)), 0.0, 2.0
        )[0]  # fmt: skip
        excess = 0.84**2 * math.expm1(model.lv * shared)
        assert model.covariance(h) - 0.16**2 == pytest.approx(excess, rel=2e-3)


def test_lens_area():
    assert theory.lens_area(0.5, 2.0, 1.0) == pytest.approx(math.pi)  # the small one inside
    assert theory.lens_area(3.0, 2.0, 1.0) == 0.0
    d = np.linspace(0.0, 2.0, 9)
    np.testing.assert_allclose(theory.lens_area(d, 1.0, 1.0), theory.disk_intersection_area(d, 1.0))


@pytest.mark.parametrize("caps", ["flat", "round"])
def test_dilute_integral_range_and_origin(caps):
    for law in (Isotropic(), Beta(0.3)):
        model = BooleanCylinders(radius=1.0, length=8.0, caps=caps, volume_fraction=1e-5,
                                 orientation=law)  # fmt: skip
        v = model.mean_grain_volume
        assert model.mean_covariogram(0.0, (0.0, 1.0, 0.0)) == pytest.approx(v, rel=1e-10)
        # A3 -> E[V^2] / E[V], the volume of a fibre (directions on a grid: 1e-3)
        assert model.integral_range() == pytest.approx(v, rel=1e-3)
        cov = model.covariance([0.0, 30.0], (1.0, 0.0, 0.0))
        assert cov[0] == pytest.approx(1e-5, rel=1e-6) and abs(cov[1] - 1e-10) < 1e-14
    bounded = Uniform(0.5, 1.0), Uniform(4.0, 8.0)
    for radius, length in (bounded, (LogNormal(1.0, 0.375), LogNormal(5.0, 1.875))):
        random = BooleanCylinders(radius=radius, length=length, caps=caps, volume_fraction=1e-5)
        square = radius.moment(4) * length.moment(2)  # E[V^2] / pi^2
        if caps == "round":
            square += 8.0 / 3.0 * radius.moment(5) * length.moment(1)
            square += 16.0 / 9.0 * radius.moment(6)
        expected = math.pi**2 * square / random.mean_grain_volume
        assert random.integral_range() == pytest.approx(expected, rel=4e-3)


def _along(data, step, lags: int, periodic: bool) -> np.ndarray:
    """The covariance of a binary image along a lattice direction (unit steps ``step``)."""
    out = []
    for k in range(lags + 1):
        s = np.asarray(step) * k
        if periodic:
            out.append(np.mean(data & np.roll(data, tuple(s), axis=(0, 1, 2))))
        else:
            n = data.shape
            a = data[tuple(slice(0, n[i] - s[i]) for i in range(3))]
            b = data[tuple(slice(s[i], n[i]) for i in range(3))]
            out.append(np.mean(a & b))
    return np.array(out)


def _residuals(model, realizations, step, periodic, fitted):
    """Mean differences between the measured covariances (along x, y, z and the lattice
    direction ``step``) and those of the model of the measured fraction of each
    realization (which removes the fluctuation of the number of fibres)."""
    h = realizations[0].spacing[0]
    out = {k: [] for k in ("x", "y", "z", "mean axis")}
    direction = np.asarray(step, dtype=float)
    for img in realizations:
        data = img.data == 1
        fit = fitted(float(data.mean()))
        cov = analysis.covariance(img, max_lag=40, periodic=periodic)
        lags = np.arange(41) * h
        for k, e in zip("xyz", np.eye(3), strict=True):
            out[k].append(cov.values[k] - fit.covariance(lags, e))
        mine = _along(data, step, 23, periodic)
        dist = np.arange(24) * h * np.linalg.norm(direction)
        out["mean axis"].append(mine - fit.covariance(dist, direction))
    return {k: np.mean(v, axis=0) for k, v in out.items()}


@pytest.mark.parametrize("caps", ["round", "flat"])
def test_boolean_fibres_covariance_along_directions(caps):
    """Fibres of a beta law about (1, 1, 1): the covariances measured along the three axes
    and along the mean fibre axis follow the closed forms (Boolean round fibres: within
    0.0026 over four realizations of 120^3 voxels; 0.0028 flat)."""
    axis = (1.0, 1.0, 1.0)

    def fitted(p):
        return BooleanCylinders(radius=1.0, length=8.0, caps=caps, volume_fraction=p,
                                orientation=Beta(0.3, axis))  # fmt: skip

    model = fitted(0.2)
    images = [model.generate(mg.Domain.cube(24.0), seed=s).voxelize(voxel_size=0.2)
              for s in range(4)]  # fmt: skip
    res = _residuals(model, images, (1, 1, 1), True, fitted)
    for k, r in res.items():
        assert np.abs(r).max() < 0.005, k
    # the mean axis differs from the axes: C(3.46) along it and along x
    dist = 10 * 0.2 * math.sqrt(3.0)
    assert model.covariance(dist, axis) - model.covariance(dist, (1, 0, 0)) > 0.007


def test_poisson_fibres_covariance_along_directions():
    """Poisson lines of a girdle about z and of a von Mises-Fisher law about (1, 1, 1):
    the measured covariances along the axes and the mean axis within 0.004 of the closed
    forms over twelve windows (0.0016 and 0.0021 measured)."""
    for law, step in ((Girdle(0.4), (0, 0, 1)), (VonMisesFisher(4.0, (1.0, 1.0, 1.0)), (1, 1, 1))):

        def fitted(p, law=law):
            return PoissonFibers(radius=1.0, volume_fraction=p, orientation=law)

        model = fitted(0.16)
        domain = mg.Domain.cube(30.0, periodic=False)
        images = [model.generate(domain, seed=100 + s).voxelize(voxel_size=0.25)
                  for s in range(12)]  # fmt: skip
        res = _residuals(model, images, step, False, fitted)
        for k, r in res.items():
            assert np.abs(r).max() < 0.004, (type(law).__name__, k)
    girdle = PoissonFibers(radius=1.0, volume_fraction=0.16, orientation=Girdle(0.4))
    assert girdle.covariance(1.25, (1, 0, 0)) - girdle.covariance(1.25, (0, 0, 1)) > 0.015


def test_poisson_fibres_of_any_law():
    iso = PoissonFibers(radius=1.0, volume_fraction=0.16)
    h = np.linspace(0.0, 10.0, 21)
    x, w = np.polynomial.legendre.leggauss(128)
    sin_b = np.sqrt(1.0 - (0.5 * (x + 1.0)) ** 2)
    mean_lens = 0.5 * np.sum(w * theory.disk_intersection_area(h[:, None] * sin_b, 1.0), axis=1)
    q = 0.84
    exact = 1 - 2 * q + q * q * np.exp(iso.lv * mean_lens)
    np.testing.assert_allclose(iso.covariance(h), exact, atol=1e-6)
    assert iso.covariance(h, (1.0, 2.0, 3.0)) == pytest.approx(iso.covariance(h))
    # lines along z: the fibres are a Boolean model of disks in the planes normal to them
    lines = PoissonFibers(radius=1.0, volume_fraction=0.16, orientation=Aligned())
    domain = mg.Domain(size=(10.0, 20.0, 30.0), periodic=False)
    assert lines.expected_fibers(domain) == pytest.approx(lines.lv * 200.0)
    assert lines.covariance(7.0, (0.0, 0.0, 1.0)) == pytest.approx(0.16)
    assert lines.choquet_capacity("segment", 5.0, (0.0, 0.0, 1.0)) == pytest.approx(0.16)
    assert lines.choquet_capacity("segment", 5.0, (1.0, 0.0, 0.0)) == pytest.approx(
        1.0 - math.exp(-lines.lv * (math.pi + 10.0))
    )
    beta = PoissonFibers(radius=1.0, volume_fraction=0.16, orientation=Beta(0.5))
    m = beta.generate(mg.Domain.cube(20.0, periodic=False), seed=3)
    d = (m.segments.end - m.segments.start) / m.segments.lengths[:, None]
    assert np.mean(d[:, 2] ** 2) > 0.42  # towards z (isotropic: 1/3)
    assert beta.theory()["volume_fraction"] == pytest.approx(0.16)


def test_curves_tool_draws_the_theory_along_each_axis():
    from morphogen.analysis.covariance import AxisCovariance
    from morphogen.gui.tools.statistics import _axis_covariances, _capacities

    lags = np.arange(5) * 0.5
    curve = AxisCovariance({a: lags for a in "xyz"}, {a: lags for a in "xyz"}, 0.2)
    model = BooleanCylinders(radius=1.0, length=8.0, volume_fraction=0.2, orientation=Girdle(0.4))
    out = _axis_covariances(model, curve)
    assert set(out) == {"x", "y", "z"} and out["x"][1][2] != pytest.approx(out["z"][1][2])
    single = _axis_covariances(BooleanCylinders(radius=1.0, length=8.0, volume_fraction=0.2), curve)
    assert isinstance(single, tuple) and single[1][0] == pytest.approx(0.2)
    # the capacity of the segments measured, along x, not its mean over the directions
    lines = PoissonFibers(radius=1.0, volume_fraction=0.1, orientation=Aligned((0.0, 0.0, 1.0)))
    sizes = np.array([0.0, 4.0, 12.0])
    _, along = _capacities(lines, "segment", sizes)
    assert along == pytest.approx(lines.choquet_capacity("segment", sizes, (1.0, 0.0, 0.0)))
    assert along[-1] > lines.choquet_capacity("segment", sizes)[-1] + 0.05
