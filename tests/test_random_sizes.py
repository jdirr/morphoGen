"""The closed forms of the models of random sizes: the few widest grains of an unbounded law, which
the quantiles of equal probability miss, against integrals apart from the rules of the package."""

import math
import tracemalloc

import numpy as np
import pytest
from scipy.special import ndtr

import morphogen as mg
from morphogen import distributions
from morphogen.distributions import (
    LSW,
    Constant,
    Discrete,
    Gamma,
    LogNormal,
    PowerLaw,
    RadiusOfVolume,
    TruncatedNormal,
    Uniform,
    Weibull,
    _has_tail,
    _size_quadrature,
    _step_quadrature,
)
from morphogen.models import (
    BooleanAggregates,
    BooleanCylinders,
    BooleanSpheres,
    MultiBoolean,
    PoissonFibers,
    ThreePhaseBoolean,
)
from morphogen.models.base import model_from_config
from morphogen.models.composite_leaves import CompositeDeadLeaves
from morphogen.models.cox_functions import HierarchicalFunction
from morphogen.models.deadleaves import DeadLeavesModel
from morphogen.models.hierarchical_boolean import HierarchicalBoolean
from morphogen.models.hierarchical_mosaic import HierarchicalMosaic
from morphogen.models.multivariate_functions import MultivariateFunction
from morphogen.models.poisson_mosaic import PoissonMosaic
from morphogen.models.random_functions import BooleanFunction, DeadLeavesFunction, DilutionFunction
from morphogen.models.sequential import ConditionalDeadLeaves, SequentialCoxBoolean
from morphogen.models.thick_slice import ThickSlice
from morphogen.models.varieties import BooleanVarieties

P = 0.3
#: 0.1 % of p (1 - p): what a covariance or a fraction may miss
TOLERANCE = 1e-3 * P * (1.0 - P)


def wide(mean: float = 1.0) -> LogNormal:
    """A lognormal law of a coefficient of variation of 0.6."""
    return LogNormal(mean, 0.6 * mean)


def scores(law: LogNormal, n: int = 2001) -> tuple[np.ndarray, np.ndarray]:
    """Values and probabilities of a lognormal law at even scores of the normal law."""
    z = np.linspace(-7.0, 7.0, n)
    w = np.exp(-0.5 * z * z)
    return np.exp(law.mu + law.sigma * z), w / w.sum()


def above(law: LogNormal, k: int, z: float) -> float:
    """``E[X^k; X > z]`` of a lognormal law, in closed form."""
    u = (math.log(z) - law.mu) / law.sigma
    return math.exp(k * law.mu + 0.5 * (k * law.sigma) ** 2) * float(ndtr(k * law.sigma - u))


def lens(a, b, d):
    """The volume common to two balls of radii ``a`` and ``b`` at the distance ``d``."""
    h = np.maximum(np.clip(d, np.abs(a - b), a + b), 1e-12)
    return math.pi * (a + b - h) ** 2 * (h * h + 2 * h * (a + b) - 3 * (a - b) ** 2) / (12 * h)


# -- the rules -----------------------------------------------------------------------------


def test_bounded_laws_keep_their_rules():
    """The nodes of the constant and bounded laws are those of their own rules, to the last
    digit; a normal law cut at a largest size is one of them."""
    for law in (Constant(1.0), Uniform(0.5, 1.5), Discrete((0.6, 1.0, 1.7), (0.3, 0.5, 0.2)),
                LSW(1.0), PowerLaw(3.0, 0.4, 2.0), TruncatedNormal(1.0, 0.3, 0.2, 1.9),
                RadiusOfVolume(Uniform(1.0, 5.0))):  # fmt: skip
        assert not _has_tail(law)
        for n in (15, 48):
            for a, b in zip(_size_quadrature(law, n, 96), law.quadrature(n), strict=True):
                np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("law", [wide(), Gamma(1.0, 0.6), Weibull(1.7, 1.0),
                                 TruncatedNormal(1.0, 0.6), RadiusOfVolume(wide(4.0))])  # fmt: skip
def test_rules_of_unbounded_laws_reach_the_tail(law):
    """The moments of the volumes and the squared volumes with few nodes; the cells of the
    functions that jump with the size give the probability to exceed each size too."""
    assert _has_tail(law)
    for n, tolerance in ((18, 8e-4), (48, 1e-4), (96, 2e-5)):
        x, w = _size_quadrature(law, n)
        assert 0.9 * law.upper() < x.max() <= law.upper()
        for k in (1, 2, 3):
            assert np.sum(w * x**k) == pytest.approx(law.moment(k), rel=tolerance)
        assert np.sum(w * x**6) == pytest.approx(law.moment(6), rel=5e-3)  # up to the largest
    x, w = _step_quadrature(law, 512, 64)
    assert np.all(np.diff(x) > 0.0) and np.sum(w * x**3) == pytest.approx(law.moment(3), rel=2e-3)
    for z in law.quadrature(20)[0]:
        assert np.sum(w[x > z]) == pytest.approx(1.0 - float(law.cdf(z)), abs=1.0 / 512)


def test_means_by_blocks(monkeypatch):
    """The means over many sizes are the same by blocks of nodes or of distances."""
    law = Discrete(tuple(np.linspace(0.5, 1.5, 40)), (1.0,) * 40)
    h = np.linspace(0.0, 2.5, 9)

    def values():
        two = MultiBoolean(radii=(law, law.scaled(0.6)), volume_fraction=P)
        flats = MultiBoolean(radii=(law, law.scaled(0.6)), volume_fraction=P, variety="planes")
        coated = ThreePhaseBoolean(core_radius=law, shell_thickness=law.scaled(0.3))
        cones = BooleanFunction(radius=law, height=law, coverage=1.0, thresholds=(0.4,))
        sums = DilutionFunction(radius=law, coverage=1.0, thresholds=(0.4,), germs="lines")
        return np.concatenate([np.ravel(np.asarray(v, dtype=float)) for v in (
            two.cross_covariance(0, 1, h), flats.cross_covariance(0, 1, h), coated.fractions(),
            coated.bivariate(0.7), cones.bivariate(h, 0.4, 0.2), sums.covariance(h),
            SequentialCoxBoolean(radius_2=law, coverage_2=0.4, coverage_1=0.3).covariance(h),
        )])  # fmt: skip

    whole = values()
    monkeypatch.setattr(distributions, "_BLOCK", 100)
    np.testing.assert_allclose(values(), whole, rtol=1e-12)


# -- the covariance at the distance 0 ----------------------------------------------------------


def cylinders(**kwargs):
    model = BooleanCylinders(**{"radius": 1.0, "length": 5.0, "volume_fraction": P, **kwargs})
    return float(model.covariance(0.0)), P


def aggregates(**kwargs):
    return float(BooleanAggregates(volume_fraction=P, **kwargs).covariance(0.0)), P


def component(variety):
    model = MultiBoolean(radii=(wide(), wide(0.6)), volume_fraction=P, variety=variety)
    volume = {"points": 4.0 / 3.0 * math.pi * wide().moment(3), "planes": 2.0 * wide().mean(),
              "lines": math.pi * wide().moment(2)}[variety]  # fmt: skip
    return float(model.cross_covariance(0, 0, 0.0)), -math.expm1(-model.theta * volume)


def spheres_in_cells():
    model = HierarchicalBoolean(tessellation=PoissonMosaic(intensity=0.5), radius=wide(0.5),
                                intensity=0.2)  # fmt: skip
    return float(model.covariance(0.0)), model.theory()["volume_fraction"]


def cox():
    model = SequentialCoxBoolean(radius_2=wide(), coverage_2=0.4, coverage_1=0.3)
    return float(model.covariance(0.0)), model.theory()["volume_fraction"]


def leaves():
    model = ConditionalDeadLeaves(coverage=((0.25, 0.15), (0.2, 0.3), (0.3, 0.1)), radius=wide())
    return float(model.covariance(0.0)[0]), float(model.fractions()[1])


@pytest.mark.parametrize("found", [
    lambda: cylinders(radius=wide()),
    lambda: cylinders(length=wide(5.0)),
    lambda: cylinders(radius=wide(), length=wide(5.0)),
    lambda: cylinders(radius=wide(), caps="round"),
    lambda: cylinders(radius=wide(), length=wide(5.0), caps="round"),
    lambda: (float(PoissonFibers(radius=wide(), volume_fraction=P).covariance(0.0)), P),
    lambda: aggregates(radius=wide(2.0)),
    lambda: aggregates(grain_radius=wide(0.5)),
    lambda: aggregates(construction="cut", radius=wide(2.0),
                       inner=BooleanSpheres(radius=1.0, volume_fraction=0.5)),
    lambda: component("points"), lambda: component("planes"), lambda: component("lines"),
    spheres_in_cells, cox, leaves,
], ids=["cylinders, radius", "cylinders, length", "cylinders, both", "round caps, radius",
        "round caps, both", "Poisson fibres", "aggregates, radius", "aggregates, grains",
        "aggregates cut", "components", "components on planes", "components on lines",
        "hierarchical", "Cox", "conditional leaves"])  # fmt: skip
def test_covariance_at_zero_is_the_fraction(found):
    c, p = found()
    assert c == pytest.approx(p, abs=1e-3 * p * (1.0 - p))


def test_coated_spheres_of_random_sizes():
    """The fractions of the cores, the coatings and the pores by the moments of the law, and
    their covariances at 0."""
    core, shell, grain = wide(), wide(0.4), wide(0.8)
    model = ThreePhaseBoolean(core_radius=core, shell_thickness=shell, grain_radius=grain,
                              core_intensity=0.02, coated_intensity=0.04,
                              grain_intensity=0.03)  # fmt: skip
    outer = sum(c * core.moment(3 - k) * shell.moment(k) for k, c in enumerate((1, 3, 3)))
    ball, outer = 4.0 / 3.0 * math.pi, outer + shell.moment(3)
    uncovered = math.exp(-0.06 * ball * core.moment(3))
    pores = math.exp(-ball * (0.02 * core.moment(3) + 0.04 * outer + 0.03 * grain.moment(3)))
    exact = np.array([pores, 1.0 - uncovered, uncovered - pores])
    np.testing.assert_allclose(model.fractions(), exact, rtol=0.0, atol=TOLERANCE)
    np.testing.assert_allclose(np.diag(model.bivariate(0.0)), exact, rtol=0.0, atol=TOLERANCE)


def test_variance_of_images_of_thick_slices():
    """``∫ t²`` over the shadow of a grain: ``2π E[R⁴]`` for spheres, ``E[t²] E[l] E[w]`` for
    aligned boxes."""
    spheres = ThickSlice(grain="sphere", radius=wide())
    exact = 2.0 * math.pi * wide().moment(4)
    assert float(spheres.transitive_covariogram(0.0)) == pytest.approx(exact, rel=1e-3)
    boxes = ThickSlice(orientation="aligned", length=wide(3.0), width=wide(1.5),
                       thickness=wide(0.6))  # fmt: skip
    exact = wide(0.6).moment(2) * 3.0 * 1.5
    assert float(boxes.transitive_covariogram(0.0)) == pytest.approx(exact, rel=1e-3)


# -- the integral range ----------------------------------------------------------------------


@pytest.mark.parametrize("caps", ["flat", "round"])
def test_integral_range_of_few_cylinders(caps):
    """When ``p`` tends to 0, the integral range tends to ``E[V²] / E[V]``, ``V = π R² (L + 4 R
    / 3)`` with round caps."""
    for radius, length in ((wide(), Constant(5.0)), (Constant(1.0), wide(5.0)),
                           (wide(), wide(5.0))):  # fmt: skip
        r, l = radius.moment, length.moment
        mean, square = r(2) * l(1), r(4) * l(2)
        if caps == "round":
            mean += 4.0 / 3.0 * r(3)
            square += 8.0 / 3.0 * r(5) * l(1) + 16.0 / 9.0 * r(6)
        few = BooleanCylinders(radius=radius, length=length, caps=caps, volume_fraction=1e-6)
        assert few.integral_range() == pytest.approx(math.pi * square / mean, rel=5e-3)


def test_dead_leaves_of_random_radii():
    """``C(h) = p² + p q K / (2 K(0) - K)``, ``K(h)`` the mean covariogram of the spheres, and
    its integral range: at 0 the covariance is ``p`` whatever the rule."""
    law, model = wide(), DeadLeavesModel(radius=wide(), phase_fractions=(1.0 - P, P))
    r, w = scores(law)

    def ratio(h):
        inside = np.where(2.0 * r > h[:, None], 4.0 * r**3 - 3.0 * r * r * h[:, None]
                          + h[:, None] ** 3 / 4.0, 0.0) @ w  # fmt: skip
        return inside / (2.0 * np.sum(w * 4.0 * r**3) - inside)

    h = np.linspace(0.0, 6.0, 13)
    exact = P**2 + P * (1.0 - P) * ratio(h)
    np.testing.assert_allclose(model.covariance(h), exact, rtol=0.0, atol=TOLERANCE)
    h = np.linspace(0.0, 2.0 * law.upper(), 4001)
    exact = np.trapezoid(4.0 * math.pi * h * h * ratio(h), h)
    assert model.integral_range() == pytest.approx(exact, rel=5e-3)


# -- the fraction that a model makes for the one asked ---------------------------------------------


@pytest.mark.parametrize(("radius", "grain"), [(wide(2.0), Constant(0.5)),
                                               (Constant(2.0), wide(0.5)),
                                               (wide(2.0), wide(0.5))])  # fmt: skip
def test_mean_volume_of_aggregates(radius, grain):
    """The mean volume of an aggregate, by which a volume fraction gives the intensity: the
    points at ``d`` from its centre that a grain of its own covers."""
    model = BooleanAggregates(radius=radius, grain_radius=grain, volume_fraction=0.1)
    big, wb = scores(radius, 301) if _has_tail(radius) else (np.array([2.0]), np.ones(1))
    small, ws = scores(grain, 301) if _has_tail(grain) else (np.array([0.5]), np.ones(1))
    volume = 0.0
    for a, w in zip(big, wb, strict=True):
        d = np.linspace(0.0, a + small[-1], 1201)[1:]
        covered = -np.expm1(-model.grain_intensity * lens(a, small, d[:, None]) @ ws)
        volume += w * np.trapezoid(4.0 * math.pi * d * d * covered, d)
    assert model.dilated_measure() == pytest.approx(volume, rel=2e-3)


def test_mean_volume_of_aggregates_cut_out():
    """Balls cut out of a structure of a fraction of 0.5: half of ``E[4/3 π R³]``."""
    model = BooleanAggregates(construction="cut", radius=wide(2.0), volume_fraction=0.1,
                              inner=BooleanSpheres(radius=1.0, volume_fraction=0.5))  # fmt: skip
    exact = 0.5 * 4.0 / 3.0 * math.pi * wide(2.0).moment(3)
    assert model.dilated_measure() == pytest.approx(exact, rel=1e-3)


def test_volume_fraction_of_realizations_of_aggregates():
    """Aggregates of grains of random radii asked at 0.10, which 64 quantiles made at 0.117."""
    model = BooleanAggregates(radius=2.0, grain_radius=wide(0.5), volume_fraction=0.1)
    domain, rng = mg.Domain.cube(40.0, periodic=True), np.random.default_rng(0)
    found = [model.generate(domain, seed=s).contains(40.0 * rng.random((20000, 3))).mean()
             for s in range(24)]  # fmt: skip
    error = np.std(found, ddof=1) / math.sqrt(len(found))
    assert error < 0.003 and abs(np.mean(found) - 0.1) < 4.0 * error


def section(primary, radius, height, z):
    """The mean volume where a cone or a flat function exceeds ``z``, from ``E[X^k; X > z]``; the
    height is the radius itself without a law of its own."""
    cone = ((0, 1.0), (1, -3.0 * z), (2, 3.0 * z * z), (3, -(z**3)))  # (1 - z / H)³
    terms = cone if primary == "power" else cone[:1]
    if height is None:
        mean = sum(c * above(radius, 3 - k, z) for k, c in terms)
    else:
        mean = radius.moment(3) * sum(c * above(height, -k, z) for k, c in terms)
    return 4.0 / 3.0 * math.pi * mean


@pytest.mark.parametrize("primary", ["power", "cylinder"])
@pytest.mark.parametrize(("radius", "height"), [(wide(), None), (Constant(1.0), wide()),
                                                (wide(), wide())])  # fmt: skip
def test_fractions_of_random_functions(primary, radius, height):
    """The coverage asked of a Boolean random function, and the fraction above its threshold,
    that of dead leaves and that of cells of Boolean functions: the realizations have them."""
    shape = {"primary": primary, "radius": radius, "height": height, "volume_fraction": P}
    volume = 4.0 / 3.0 * math.pi * radius.moment(3)
    boolean = BooleanFunction(coverage=1.0, **shape)
    assert boolean.theta * volume == pytest.approx(1.0, rel=1e-3)
    z = float(boolean.field_thresholds()[0])
    made = -math.expm1(-boolean.theta * section(primary, radius, height, z))
    assert made == pytest.approx(P, abs=TOLERANCE)
    assert float(boolean.excursion_covariance(0.0)) == pytest.approx(P, abs=TOLERANCE)
    dead = DeadLeavesFunction(**shape)
    made = section(primary, radius, height, float(dead.field_thresholds()[0])) / volume
    assert made == pytest.approx(P, abs=TOLERANCE)
    cells = HierarchicalFunction(cell_intensity=0.01, intensity=Constant(1.0 / volume), **shape)
    z = float(cells.field_thresholds()[0])
    made = -math.expm1(-section(primary, radius, height, z) / volume)
    assert made == pytest.approx(P, abs=TOLERANCE)


def test_moments_of_a_dilution_function():
    """``E Z = θ E[R⁴] π / 3`` and ``Var Z = θ E[R⁵] 2π / 15`` of cones as high as wide."""
    model = DilutionFunction(radius=wide(), coverage=1.0, thresholds=(0.5,))
    theory, law = model.theory(), wide()
    theta = 1.0 / (4.0 / 3.0 * math.pi * law.moment(3))
    mean, variance = theta * law.moment(4) * math.pi / 3, theta * law.moment(5) * 2 * math.pi / 15
    assert theory["field_mean"] == pytest.approx(mean, rel=1e-3)
    assert theory["field_variance"] == pytest.approx(variance, rel=1e-3)


def test_phases_of_functions_of_several_components():
    """The phases of two components: products of the distribution functions of the heights for
    flat functions; nested ones on a common support, where the radius cancels out; and with
    supports of their own, the joint law at a point that of the pair at the distance 0."""
    heights, fractions = (wide(), wide(0.8)), {"volume_fractions": (P, P)}
    flat = MultivariateFunction(radius=1.0, primary="cylinder", heights=heights,
                                combination="first", **fractions)  # fmt: skip
    a, b = (float(law.cdf(z)) for law, z in zip(heights, flat.field_thresholds(), strict=True))
    exact = (a * b, (1.0 - a) * b, a * (1.0 - b), (1.0 - a) * (1.0 - b))
    np.testing.assert_allclose(flat.phase_fractions(), exact, rtol=0.0, atol=1e-6)
    for combination in ("sup", "first", "alternate"):
        shape = {"radius": wide(), "heights": (1.0, 0.8), "combination": combination, **fractions}
        if combination == "sup":
            shape["coverage"] = 1.0
        nested = MultivariateFunction(**shape).phase_fractions()
        np.testing.assert_allclose(nested, (1.0 - P, 0.0, 0.0, P), rtol=0.0, atol=TOLERANCE)
        for own in ({}, {"radius": 1.0, "heights": heights}):
            model = MultivariateFunction(supports="own", **{**shape, **own})
            pair = float(np.ravel(model.bivariate(0, 1, 0.0, *model.field_thresholds()))[0])
            phase = model.phase_fractions()[0 if combination == "sup" else 3]
            assert pair == pytest.approx(phase, abs=TOLERANCE)


def test_flats_of_random_radii():
    """The fraction that the density of the flats makes: ``S_V E[2 R]`` for planes, ``L_V π
    E[R²]`` for lines, and an integral over the distance to the line for points on lines."""
    asked, law = -math.log1p(-P), wide()
    planes = BooleanVarieties(variety="planes", radius=law, volume_fraction=P)
    assert -math.expm1(-planes.flat_density() * 2.0) == pytest.approx(P, abs=TOLERANCE)
    lines = BooleanVarieties(variety="lines", radius=law, volume_fraction=P)
    assert lines.flat_density() * math.pi * law.moment(2) == pytest.approx(asked, rel=1e-3)
    points = BooleanVarieties(variety="points_on_lines", radius=law, volume_fraction=P,
                              point_density=0.3)  # fmt: skip
    r, w = scores(law)
    d = np.linspace(0.0, r[-1], 6001)
    chord = 2.0 * np.sqrt(np.maximum(r * r - d[:, None] ** 2, 0.0)) @ w
    each = np.trapezoid(2.0 * math.pi * d * -np.expm1(-0.3 * chord), d)
    assert -math.expm1(-points.flat_density() * each) == pytest.approx(P, abs=TOLERANCE)


def test_cells_of_random_sizes():
    """The cells of the dilated boundaries of dead leaves, ``E[(R - δ)³₊] / E[(R + δ)³]``; the
    fraction of a mosaic of random intensities, and the quantiles kept for a volume fraction
    whose law goes beyond 1."""
    r, w = scores(wide())
    cells = CompositeDeadLeaves(radius=wide(), boundary=0.2)
    exact = float(w @ np.maximum(r - 0.2, 0.0) ** 3 / (w @ (r + 0.2) ** 3))
    assert cells.theory()["cell_fraction"] == pytest.approx(exact, abs=1e-3 * exact * (1 - exact))
    x, w = scores(wide(0.08))
    mosaic = HierarchicalMosaic(inner=BooleanSpheres(intensity=0.08), parameter="intensity",
                                law=wide(0.08))  # fmt: skip
    exact = float(-np.expm1(-4.0 / 3.0 * math.pi * x) @ w)
    assert mosaic.theory()["volume_fraction"] == pytest.approx(exact, abs=TOLERANCE)
    over = LogNormal(0.3, 0.1)
    assert over.upper() > 1.0
    assert HierarchicalMosaic(law=over).theory()["volume_fraction"] == pytest.approx(0.3, rel=5e-3)


# -- thousands of measured sizes ------------------------------------------------------------------


def test_memory_of_measured_sizes():
    """Two components of 1500 measured sizes each: the pairs of sizes by blocks."""
    rng = np.random.default_rng(0)
    sizes = [np.sort(wide(m).sample(rng, 1500)) for m in (1.0, 0.6)]
    laws = [Discrete(tuple(x), (1.0,) * 1500) for x in sizes]
    spheres = MultiBoolean(radii=tuple(laws), volume_fraction=P)
    cones = model_from_config({
        "type": "multivariate_function", "radius": {"type": "lognormal", "mean": 1.0, "std": 0.6},
        "heights": [law.to_config() for law in laws], "coverage": 1.0, "thresholds": [0.5, 0.3],
    })  # fmt: skip
    tracemalloc.start()
    try:
        c = spheres.cross_covariance(0, 1, np.linspace(0.0, 3.0, 7))
        phases = cones.phase_fractions()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 4e8
    first, second, union = (math.exp(-spheres.theta * 4.0 / 3.0 * math.pi * np.mean(x**3))
                            for x in (*sizes, np.maximum(*np.meshgrid(*sizes))))  # fmt: skip
    assert c[0] == pytest.approx(1.0 - first - second + union, abs=1e-9)
    assert np.all(phases > 0.0) and phases.sum() == pytest.approx(1.0)
