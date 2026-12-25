"""Boolean models on Poisson varieties (Jeulin 2021, §6.13, §5.6): the strata, fibres and
strips against their closed forms and the Poisson fibres, the iterated varieties against
the generating functions of the book (5.41), (5.43), (5.45), (5.47), and the realizations
against both."""

import math

import numpy as np
import pytest
from scipy import integrate, special

import morphogen as mg
from morphogen.distributions import (
    Constant,
    Discrete,
    Gamma,
    LogNormal,
    TruncatedNormal,
    Uniform,
)
from morphogen.models import BooleanVarieties, PoissonFibers, SlabUnion, varieties


def test_strata_fibres_and_strips_in_closed_form():
    """Planes: ``T(B_r) = 1 - exp(-2 S_V E(R + r))`` (6.50), the covariance ``q² exp(S_V
    (2R - h/2))`` up to ``2R`` and ``q² exp(2 S_V R²/h)`` beyond (6.48), the specific
    surface ``2 S_V q``; lines of space as the Poisson fibres; strips of the plane ``1 -
    exp(-2 L_A E(R + r))`` (6.49), their covariance ``2R - 2h/π`` within ``2R``."""
    m = BooleanVarieties(variety="planes", radius=0.5, volume_fraction=0.3)
    sv = m.flat_density()
    assert sv == pytest.approx(-math.log(0.7))
    r = np.array([0.0, 0.4, 1.3])
    assert m.choquet_capacity("ball", r) == pytest.approx(1.0 - np.exp(-2.0 * sv * (0.5 + r)))
    q = 0.7
    h = np.array([0.3, 0.9, 2.5, 6.0])
    shared = np.where(h <= 1.0, 1.0 - h / 2.0, 0.5 / h)
    assert m.covariance(h) == pytest.approx(1.0 - 2.0 * q + q * q * np.exp(sv * shared), rel=1e-6)
    assert m.theory()["specific_surface"] == pytest.approx(2.0 * sv * q)
    assert m.theory()["theta_jeulin"] == pytest.approx(sv / (2.0 * math.pi))
    assert m.theory()["variance_exponent"] == pytest.approx(1.0 / 3.0)

    law = Uniform(0.3, 0.7)
    lines = BooleanVarieties(variety="lines", radius=law, density=0.4)
    fibres = PoissonFibers(radius=law, length_density=0.4)
    for key in ("volume_fraction", "specific_surface", "variance_exponent"):
        assert lines.theory()[key] == pytest.approx(fibres.theory()[key])
    assert lines.choquet_capacity("ball", r) == pytest.approx(fibres.choquet_capacity("ball", r))
    assert lines.covariance(h) == pytest.approx(fibres.covariance(h), rel=1e-4)

    strips = BooleanVarieties(variety="lines", dimension=2, radius=0.5, density=0.3)
    assert strips.choquet_capacity("ball", r) == pytest.approx(1.0 - np.exp(-0.6 * (0.5 + r)))
    q = math.exp(-0.3)
    assert strips.covariance(0.5) == pytest.approx(
        1.0 - 2.0 * q + q * q * math.exp(0.3 * (1.0 - 1.0 / math.pi)), rel=1e-5
    )
    assert strips.theory()["variance_exponent"] == pytest.approx(0.5)


@pytest.mark.parametrize("law", [LogNormal(1.0, 1.0), Gamma(1.0, 1.0), TruncatedNormal(1.0, 0.4)])
def test_the_covariance_of_radii_with_a_long_tail(law):
    """At one point, the fraction; the strata at any distance, a sum over 40,000 classes of their
    radii up to the largest that is drawn."""
    for variety, dimension in (("planes", 3), ("lines", 3), ("lines", 2)):
        m = BooleanVarieties(variety=variety, radius=law, volume_fraction=0.6, dimension=dimension)
        assert float(m.covariance(0.0)) == pytest.approx(0.6, abs=1e-12)
    m = BooleanVarieties(variety="planes", radius=law, volume_fraction=0.6)
    edges = np.append(0.0, np.geomspace(1e-4, law.upper(), 40_000))
    radii, weights = 0.5 * (edges[1:] + edges[:-1]), np.diff(law.cdf(edges))
    for h in (0.5, 3.0, 20.0):
        shared = np.where(2 * radii > h, 2 * radii - h / 2, 2 * radii**2 / h) @ weights
        exact = 1 - 2 * 0.4 + 0.4**2 * math.exp(m.flat_density() * shared)
        assert float(m.covariance(h)) - 0.36 == pytest.approx(exact - 0.36, rel=2e-3)


def test_the_covariance_of_many_distances_is_that_of_each():
    """However many are asked at once, a part of them at a time."""
    model = BooleanVarieties(variety="lines", radius=LogNormal(1.0, 0.5), volume_fraction=0.4)
    h = np.linspace(0.0, 12.0, 101)
    together = np.asarray(model.covariance(h))
    alone = np.array([float(model.covariance(x)) for x in h[::20]])
    np.testing.assert_allclose(together[::20], alone, rtol=1e-12)
    assert together.shape == h.shape and np.all(np.diff(together) <= 1e-12)


def _chords_disc(lam, r):
    """``φ_L(λ, r)``: the Laplace transform of the chords of a disc of radius ``r`` cut by
    random lines (their offsets uniform)."""
    return integrate.quad(lambda s: math.exp(-2.0 * lam * math.sqrt(r * r - s * s)), 0, r)[0] / r


@pytest.mark.parametrize("dimension", (2, 3))
def test_the_surface_of_balls_of_a_law_of_radii(dimension):
    """``S_V = ψ'(0) exp(-ψ(0))`` of balls on lines, by integrals over the density ``f`` of the
    law of their radii: at the offset ``t`` of a line the mean chord ``2 ∫ v² f(R) / R dv`` and
    its derivative by a dilation ``2 ∫ f(R) dv``, ``R² = t² + v²``."""
    density, points, step = 0.05, 3.0, 0.01
    law = mg.distributions.LogNormal(1.0, 0.3)
    t = v = step * np.arange(0.5, 700.0)
    reach = np.hypot(t[:, None], v[None, :])
    f = law._frozen.pdf(reach)
    chord, slope = 2.0 * step * (v**2 * f / reach).sum(axis=1), 2.0 * step * f.sum(axis=1)
    around = 2.0 * np.pi * t if dimension == 3 else 2.0
    psi = density * step * np.sum(around * -np.expm1(-points * chord))
    slope = density * step * np.sum(around * points * slope * np.exp(-points * chord))
    model = BooleanVarieties(variety="points_on_lines", dimension=dimension, radius=law,
                             density=density, point_density=points)  # fmt: skip
    theory = model.theory()
    assert theory["volume_fraction"] == pytest.approx(-np.expm1(-psi), rel=2e-3)
    assert theory["specific_surface"] == pytest.approx(slope * np.exp(-psi), rel=2e-3)


@pytest.mark.parametrize("points", (3.0, 100.0))
@pytest.mark.parametrize("dimension", (2, 3))
def test_the_surface_of_balls_of_measured_radii(dimension, points):
    """A list of 2,000 radii, each with its own end of the chords: the same integrals, as sums
    over the radii in 4,000 intervals of the offsets, ``∫ R / √(R² - t²) dt`` as arcs."""
    density = 0.05
    radii = np.random.default_rng(5).lognormal(0.0, 0.3, 2000)
    edges, step = np.linspace(0.0, radii.max(), 4001, retstep=True)
    t = 0.5 * (edges[1:] + edges[:-1])
    chord = 2.0 * np.sqrt(np.maximum(radii**2 - t[:, None] ** 2, 0.0)).mean(axis=1)
    arcs = radii * np.arcsin(np.minimum(edges[:, None] / radii, 1.0))
    growth = 2.0 * np.diff(arcs, axis=0).mean(axis=1)
    around = 2.0 * np.pi * t if dimension == 3 else 2.0
    psi = density * step * np.sum(around * -np.expm1(-points * chord))
    slope = density * np.sum(around * points * growth * np.exp(-points * chord))
    law = Discrete(tuple(radii), (1.0,) * len(radii))
    model = BooleanVarieties(variety="points_on_lines", dimension=dimension, radius=law,
                             density=density, point_density=points)  # fmt: skip
    theory = model.theory()
    assert theory["volume_fraction"] == pytest.approx(-np.expm1(-psi), rel=1e-3)
    assert theory["specific_surface"] == pytest.approx(slope * np.exp(-psi), rel=1e-3)


@pytest.mark.parametrize("points", (1.0, 30.0, 1000.0))
def test_dense_germs_in_closed_form(points):
    """Up to a thousand germs per radius, where only the last thousandth of the chords is met by
    chance: on the lines of space ``ψ = 2π L [R²/2 - (1 - (1 + c) exp(-c)) / (4 θ²)]``, of slope
    ``2π L R (1 - exp(-c))``, ``c = 2 θ R``; on planes ``ψ = 2 S (R - F(x) R / x)``, of slope
    ``4 S x F(x)``, ``x = R √(π θ)``, ``F`` the function of Dawson."""
    density, radius = 0.1, 1.5
    c, x = 2.0 * points * radius, radius * math.sqrt(math.pi * points)
    within = 0.5 * radius**2 - (1.0 - (1.0 + c) * math.exp(-c)) / (4.0 * points**2)
    lines = 2.0 * math.pi * within, 2.0 * math.pi * radius * -math.expm1(-c)
    dawson = float(special.dawsn(x))
    planes = 2.0 * radius * (1.0 - dawson / x), 4.0 * x * dawson
    for variety, (psi, slope) in {"points_on_lines": lines, "points_on_planes": planes}.items():
        theory = BooleanVarieties(variety=variety, radius=radius, density=density,
                                  point_density=points).theory()  # fmt: skip
        assert theory["volume_fraction"] == pytest.approx(-math.expm1(-density * psi), rel=1e-6)
        surface = density * slope * math.exp(-density * psi)
        assert theory["specific_surface"] == pytest.approx(surface, rel=1e-4)


@pytest.mark.parametrize("points", (10.0, 100.0))
def test_one_large_radius_among_many(points):
    """999 radii near 1 and one of 30 on planes of dense germs: the large balls alone decide beyond
    the offset 1.3, below which every point is covered: the closed form above, of their germs."""
    density, radii = 0.01, np.append(np.random.default_rng(7).lognormal(0.0, 0.1, 999), 30.0)
    x = 30.0 * math.sqrt(math.pi * points / 1000.0)
    dawson = float(special.dawsn(x))
    theory = BooleanVarieties(variety="points_on_planes", point_density=points, density=density,
                              radius=Discrete(tuple(radii), (1.0,) * 1000)).theory()  # fmt: skip
    psi = -math.log1p(-theory["volume_fraction"])
    assert psi == pytest.approx(density * 60.0 * (1.0 - dawson / x), rel=1e-5)
    slope = theory["specific_surface"] * math.exp(psi)
    assert slope == pytest.approx(density * 4.0 * x * dawson, rel=1e-4)


@pytest.mark.parametrize("size", (0.0, 0.7))
def test_measured_radii_on_the_lines_of_planes(size):
    """2,000 radii on points of lines in planes: the sum over a square net of the offsets of the
    planes and of the lines in them, the chords read in a table. A ball without end is hit."""
    density, lines, points = 0.05, 0.8, 1.5
    radii = np.random.default_rng(9).lognormal(0.0, 0.4, 2000)
    reach = radii + size
    top, n = reach.max(), 1500
    table = np.linspace(0.0, top, 3001)
    chords = 2.0 * np.sqrt(np.maximum(reach**2 - table[:, None] ** 2, 0.0)).mean(axis=1)
    offsets = (np.arange(n) + 0.5) * top / n
    apart = np.hypot(offsets[:, None], offsets)
    met = -np.expm1(-points * np.interp(apart, table, chords, right=0.0))
    planes = -np.expm1(-lines * 2.0 * top / n * met.sum(axis=1))
    psi = density * 2.0 * top / n * planes.sum()
    model = BooleanVarieties(variety="points_on_lines_in_planes", density=density,
                             radius=Discrete(tuple(radii), (1.0,) * 2000), line_density=lines,
                             point_density=points)  # fmt: skip
    capacity = model.choquet_capacity("ball", [size, np.inf])
    assert capacity[0] == pytest.approx(-math.expm1(-psi), rel=2e-4) and capacity[1] == 1.0


@pytest.mark.parametrize("variety", varieties.VARIETIES)
def test_the_sizes_of_the_balls_are_computed_together(variety, monkeypatch):
    """The capacities at many sizes, whatever their shape, are those at each of them."""
    germs = {"point_density": 2.0} if variety.startswith("points") else {}
    germs |= {"line_density": 1.0} if "lines_in_planes" in variety else {}
    model = BooleanVarieties(variety=variety, radius=Uniform(0.5, 1.5), density=0.1, **germs)
    sizes = np.array([[0.0, 0.3], [2.0, 0.01]])
    together = model.choquet_capacity("ball", sizes)
    alone = [float(model.choquet_capacity("ball", r)) for r in sizes.ravel()]
    assert together.shape == sizes.shape and together.ravel() == pytest.approx(alone, rel=1e-12)
    monkeypatch.setattr(varieties, "_CHORDS", 1)  # one row at a time
    assert model.choquet_capacity("ball", sizes) == pytest.approx(together, rel=1e-12)


def test_iterated_varieties_against_the_generating_functions_of_the_book():
    """Grains of a vanishing radius on Poisson points of Poisson lines of space (5.45),
    of Poisson planes (5.43, Dawson's function), of Poisson lines of the plane (5.41), and
    of Poisson lines in Poisson planes (5.47, the sections of the ball)."""
    tiny = Constant(1e-7)
    r = 0.9
    lines = BooleanVarieties(variety="points_on_lines", radius=tiny, density=0.6,
                             point_density=0.8)  # fmt: skip
    theta1, lam = 0.6 / math.pi, 0.8
    phi = 2.0 / (2.0 * r * lam) ** 2 * (1.0 - (1.0 + 2.0 * r * lam) * math.exp(-2.0 * r * lam))
    book = 1.0 - math.exp(-(math.pi**2) * theta1 * r * r * (1.0 - phi))
    assert float(lines.choquet_capacity("ball", r)) == pytest.approx(book, rel=1e-5)

    planes = BooleanVarieties(variety="points_on_planes", radius=tiny, density=0.5,
                              point_density=0.7)  # fmt: skip
    theta2 = 0.5 / (2.0 * math.pi)
    x = r * math.sqrt(0.7 * math.pi)
    psi = special.dawsn(x) / x
    book = 1.0 - math.exp(-4.0 * math.pi * r * theta2 * (1.0 - psi))
    assert float(planes.choquet_capacity("ball", r)) == pytest.approx(book, rel=1e-5)

    plane = BooleanVarieties(variety="points_on_lines", dimension=2, radius=tiny,
                             density=0.7, point_density=0.9)  # fmt: skip
    theta1 = 0.7 / math.pi
    book = 1.0 - math.exp(-2.0 * math.pi * r * theta1 * (1.0 - _chords_disc(0.9, r)))
    assert float(plane.choquet_capacity("ball", r)) == pytest.approx(book, rel=1e-5)

    three = BooleanVarieties(variety="points_on_lines_in_planes", radius=tiny, density=0.5,
                             line_density=0.6, point_density=0.9)  # fmt: skip
    theta2, theta1 = 0.5 / (2.0 * math.pi), 0.6 / math.pi

    def section(u):  # the density of the radius u of the sections of the ball by planes
        inner = math.exp(2.0 * math.pi * theta1 * u * (_chords_disc(0.9, u) - 1.0))
        return inner * u / (r * math.sqrt(r * r - u * u))

    mean = integrate.quad(section, 1e-9, r, limit=200)[0]
    book = 1.0 - math.exp(-4.0 * math.pi * theta2 * r * (1.0 - mean))
    assert float(three.choquet_capacity("ball", r)) == pytest.approx(book, rel=1e-4)


def test_volume_fraction_sets_the_density_and_the_errors():
    for variety, extra in (("points_on_planes", {"point_density": 0.4}),
                           ("lines_in_planes", {"line_density": 0.3}),
                           ("points_on_lines_in_planes", {"line_density": 0.3,
                                                          "point_density": 0.6})):  # fmt: skip
        m = BooleanVarieties(variety=variety, radius=0.5, volume_fraction=0.25, **extra)
        same = BooleanVarieties(variety=variety, radius=0.5, density=m.flat_density(), **extra)
        assert same.theory()["volume_fraction"] == pytest.approx(0.25, rel=1e-8)
        s = m.theory()["specific_surface"]
        t = m.choquet_capacity("ball", np.array([0.0, 1e-3]))
        assert s == pytest.approx((t[1] - t[0]) / 1e-3, rel=1e-2)  # Steiner: S_V = T'(0)
    with pytest.raises(ValueError, match="variety"):
        BooleanVarieties(variety="dots", density=1.0)
    with pytest.raises(ValueError, match="dimension 2"):
        BooleanVarieties(variety="planes", dimension=2, density=1.0)
    with pytest.raises(ValueError, match="point_density"):
        BooleanVarieties(variety="points_on_lines", density=1.0)
    with pytest.raises(ValueError, match="line_density"):
        BooleanVarieties(variety="planes", density=1.0, line_density=0.2)
    with pytest.raises(ValueError, match="covariance"):
        BooleanVarieties(variety="points_on_lines", density=1.0, point_density=1.0).covariance(1)
    with pytest.raises(ValueError, match="periodic"):
        BooleanVarieties(density=0.5).generate(mg.Domain.cube(6.0, periodic=True))


def test_realizations_of_every_variety():
    """The structures (slabs, or unions of balls and cylinders), the strips and the discs of
    the plane invariant along z, and the mean number of balls in a box, ``θ`` times the
    density of the flats (``L_A θ`` per unit area in the plane)."""
    box = mg.Domain.cube(8.0, periodic=False)
    m = BooleanVarieties(variety="planes", radius=0.4, density=0.5)
    micro = m.generate(box, seed=2)
    assert isinstance(micro, SlabUnion) and len(micro) > 0
    img = micro.voxelize(shape=24).data
    pts = micro.grid(24).center_points()
    assert np.array_equal(micro.contains(pts).reshape(img.shape), img == 1)
    for variety in ("lines", "points_on_lines"):
        extra = {"point_density": 0.8} if variety.startswith("points") else {}
        plane = BooleanVarieties(variety=variety, dimension=2, radius=0.4, density=0.5, **extra)
        img = plane.generate(box, seed=3).voxelize(shape=(24, 24, 6)).data
        assert img.any() and all(np.array_equal(img[..., 0], img[..., k]) for k in range(6))
    counts = []
    m = BooleanVarieties(variety="points_on_planes", radius=0.3, density=0.4, point_density=0.5)
    for seed in range(30):
        micro = m.generate(mg.Domain.cube(10.0, periodic=False), seed=seed)
        inside = micro.spheres.subset(
            box_mask := np.all(
                (micro.spheres.centers >= 0.0) & (micro.spheres.centers <= 10.0), axis=1
            )
        )
        assert len(inside) == int(box_mask.sum())
        counts.append(len(inside))
    assert np.mean(counts) == pytest.approx(
        m.expected_count(mg.Domain.cube(10.0, periodic=False)), rel=0.25
    )


@pytest.mark.slow
def test_capacities_of_realizations_at_random_points():
    """``P(d(x, A) <= r)``, the exact distances to the union at random points of many
    realizations, against ``T(B_r)``: a strong clustering, hence many realizations."""
    rng = np.random.default_rng(0)
    rs = np.array([0.0, 0.5, 1.0])
    cases = [
        ("planes", {}, Uniform(0.3, 0.7)),
        ("points_on_lines", {"point_density": 0.5}, Uniform(0.3, 0.7)),
        ("lines_in_planes", {"line_density": 0.4}, 0.5),
        ("points_on_lines_in_planes", {"line_density": 0.4, "point_density": 0.6}, 0.5),
    ]
    for variety, extra, law in cases:
        m = BooleanVarieties(variety=variety, radius=law, volume_fraction=0.2, **extra)
        values = []
        for seed in range(60):
            micro = m.generate(mg.Domain.cube(12.0, periodic=False), seed=seed)
            pts = 2.0 + rng.random((3000, 3)) * 8.0
            d = micro.signed_distance(pts, 3.0)
            values.append([(d <= x).mean() for x in rs])
        values = np.array(values)
        err = values.std(axis=0) / math.sqrt(len(values))
        theory = m.choquet_capacity("ball", rs)
        assert np.all(np.abs(values.mean(axis=0) - theory) <= 4.0 * err + 0.01), variety
