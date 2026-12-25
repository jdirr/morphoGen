"""Random functions of Jeulin (2021) beyond the scalar models: the intact primary functions of
the dead leaves (§11.5.6), the cumulants of the dilution functions and their convergence
towards a Gaussian (§15.10), Cox and hierarchical random functions (§9.12, ex. 9.15.2,
ex. 15.12.2)."""

import math
import tracemalloc
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats

import morphogen as mg
from morphogen._utils import warn_once
from morphogen.distributions import distribution_from_config
from morphogen.mesh.surface import surface_mesh
from morphogen.models import model_from_config, random_functions

U = {"type": "uniform", "low": 0.6, "high": 1.4}


def test_intact_primary_functions_of_the_dead_leaves():
    """(11.109)–(11.110): the functions that no later one covers, per unit volume, and their
    mean radius (biased to the small), complete coverage and a finite one; for one radius,
    1/8 of the visible summits."""
    one = model_from_config({"type": "dead_leaves_function", "radius": 1.0, "volume_fraction": 0.3})
    assert one.intact_density() == pytest.approx(one.summit_density() / 8.0)
    for extra, n in (({"radius": U}, 6), ({"radius": 1.0, "coverage": 1.5}, 6)):
        model = model_from_config({"type": "dead_leaves_function", "volume_fraction": 0.3, **extra})
        counts, radii = [], []
        for seed in range(n):
            s = model.generate(mg.Domain.cube(12.0, periodic=True), seed=seed)
            idx = s.intact()
            counts.append(len(idx))
            radii.extend(s.radii[idx])
        assert np.mean(counts) / 12.0**3 == pytest.approx(model.intact_density(), rel=0.06)
        assert np.mean(radii) == pytest.approx(model.intact_mean_radius(), rel=0.03)


def test_cumulants_of_the_dilution_function():
    """(15.25): the skewness and the excess kurtosis of ``Z(x)`` against realizations; they
    fall as ``θ^(-1/2)`` and ``1/θ`` (§15.10)."""
    skews = []
    for coverage in (1.0, 4.0):
        model = model_from_config({"type": "dilution_function", "radius": 1.0,
                                   "primary": "gaussian", "coverage": coverage,
                                   "volume_fraction": 0.3})  # fmt: skip
        values = np.concatenate([
            model.generate(mg.Domain.cube(12.0, periodic=True), seed=seed)
            .field(shape=(40, 40, 40)).data.ravel() for seed in range(3)
        ])  # fmt: skip
        assert model.cumulant(1) == pytest.approx(model.mean())
        assert model.cumulant(2) == pytest.approx(float(model.covariance(0.0)), rel=1e-3)
        assert stats.skew(values) == pytest.approx(model.skewness(), rel=0.08)
        assert stats.kurtosis(values) == pytest.approx(model.excess_kurtosis(), rel=0.2)
        skews.append(model.skewness())
    assert skews[0] / skews[1] == pytest.approx(2.0)


def test_cox_random_functions():
    """A Boolean and a dilution function whose germs gather in Boolean aggregates of spheres
    much larger than their functions (§9.12, ex. 15.12.2): the fraction of the mixture law,
    the exact mean and the variance of the dilution function."""
    aggregates = {"type": "boolean_spheres", "radius": 2.0, "volume_fraction": 0.3}
    sup = model_from_config({"type": "cox_function", "aggregates": aggregates, "outside_ratio": 0.1,
                             "function": {"type": "boolean_function", "radius": 0.3,
                                          "intensity": 8.0, "volume_fraction": 0.15}})  # fmt: skip
    fr = [np.mean(sup.generate(mg.Domain.cube(12.0, periodic=True), seed=s)
                  .voxelize(shape=(48, 48, 48)).data == 1) for s in range(4)]  # fmt: skip
    assert np.mean(fr) == pytest.approx(0.15, abs=0.02)
    assert sup.theory()["volume_fraction"] == pytest.approx(0.15, abs=1e-6)
    drf = model_from_config({"type": "cox_function", "aggregates": aggregates, "outside_ratio": 0.2,
                             "function": {"type": "dilution_function", "radius": 0.3,
                                          "primary": "gaussian", "intensity": 30.0,
                                          "volume_fraction": 0.3}})  # fmt: skip
    v = np.concatenate([drf.generate(mg.Domain.cube(12.0, periodic=True), seed=s)
                        .field(shape=(48, 48, 48)).data.ravel() for s in range(4)])  # fmt: skip
    th = drf.theory()
    assert v.mean() == pytest.approx(th["field_mean"], rel=0.05)
    assert v.var() == pytest.approx(th["field_variance"], rel=0.1)
    assert np.mean(v > drf.field_thresholds()[0]) == pytest.approx(0.3, abs=0.02)


@pytest.mark.parametrize("ratio", [0.0, 0.5, 3.0])
def test_the_germs_of_a_cox_function_outside_its_aggregates(ratio):
    """As many per volume as asked, inside and outside: ``outside_ratio`` times as many outside,
    above one too (they were as many as inside)."""
    model = model_from_config({
        "type": "cox_function", "outside_ratio": ratio,
        "aggregates": {"type": "boolean_spheres", "radius": 2.0, "volume_fraction": 0.3},
        "function": {"type": "boolean_function", "radius": 0.2, "intensity": 6.0,
                     "thresholds": [0.5]},
    })  # fmt: skip
    box, germs, volumes = mg.Domain.cube(12.0, periodic=True), np.zeros(2), np.zeros(2)
    for seed in range(4):
        # the aggregates of this seed: the first number that it draws
        first = int(np.random.default_rng(seed).integers(2**31))
        aggregates = model.aggregates.generate(box, first)
        inside = aggregates.contains(model.generate(box, seed=seed).centers)
        share = np.mean(aggregates.voxelize(shape=64).data == 1)
        germs += [np.count_nonzero(inside), np.count_nonzero(~inside)]
        volumes += [share * 12.0**3, (1.0 - share) * 12.0**3]
    assert germs / volumes == pytest.approx([6.0, 6.0 * ratio], rel=0.05)


def test_hierarchical_boolean_random_function():
    """Exercise 9.15.2: ``F(z) = Φ(E m(r(z)))`` and the bivariate law, Boolean functions of
    random intensities uniform on [0, 0.3] in the classes of a Poisson-Voronoi tessellation."""
    model = model_from_config({"type": "hierarchical_function", "radius": U,
                               "cell_intensity": 0.02,
                               "intensity": {"type": "uniform", "low": 0.0, "high": 0.3},
                               "volume_fraction": 0.4})  # fmt: skip
    t = model.field_thresholds()[0]
    zs = [model.generate(mg.Domain.cube(12.0, periodic=True), seed=s).field(shape=(40, 40, 40))
          .data for s in range(6)]  # fmt: skip
    assert np.mean([np.mean(z > t) for z in zs]) == pytest.approx(0.4, abs=0.04)
    k = 5
    sim = np.mean([np.mean((z <= t) & (np.roll(z, -k, axis=0) <= t)) for z in zs])
    assert sim == pytest.approx(float(model.bivariate(k * 0.3, t, t)[0]), abs=0.04)
    # one class: no tessellation, Φ of the Boolean law; independent classes far apart
    far = float(model.bivariate(500.0, t, t)[0])
    assert far == pytest.approx(float(model.distribution(t)) ** 2, rel=1e-3)


def test_markov_jump_function():
    """§11.10: Gaussian fields falling one after another, each point keeping the first value
    above z_0 that it receives: its law (11.166), the bivariate law and the probability of one
    event over two points, against realizations."""
    from morphogen.domain import Grid

    model = model_from_config({"type": "markov_jump_function", "correlation_length": 1.0,
                               "support_fraction": 0.3, "volume_fraction": 0.4})  # fmt: skip
    t = model.field_thresholds()[0]
    assert float(model.exceedance(t)) == pytest.approx(0.4)
    assert float(model.exceedance(model.level - 0.1)) == 1.0
    zs, labels = [], []
    for seed in range(4):
        s = model.generate(mg.Domain.cube(12.0, periodic=True), seed=seed)
        z, lab = s._evaluate(Grid(s.domain, (48, 48, 48)))
        assert np.all(lab >= 0) and np.all(z > model.level)
        zs.append(z)
        labels.append(lab)
    assert np.mean([np.mean(z > t) for z in zs]) == pytest.approx(0.4, abs=0.02)
    for k in (2, 4, 8):
        h = k * 0.25
        biv = np.mean([np.mean((z > t) & (np.roll(z, -k, axis=0) > t)) for z in zs])
        same = np.mean([np.mean(lab == np.roll(lab, -k, axis=0)) for lab in labels])
        assert biv == pytest.approx(model.bivariate(h, t, t), abs=0.01)
        assert same == pytest.approx(model.same_event_probability(h), abs=0.02)
    assert model.bivariate(50.0, t, t) == pytest.approx(0.16, abs=1e-6)  # independent far apart


def test_trivariate_law_of_the_number_of_grains():
    """(15.21)–(15.22): the numbers of grains over three points, collinear or not, a
    trivariate Poisson law of the seven parts of the three supports."""
    model = model_from_config({"type": "dilution_function", "radius": 1.0, "primary": "cylinder",
                               "height": 1.0, "coverage": 1.2, "thresholds": [0.5]})  # fmt: skip
    counts = [np.rint(model.generate(mg.Domain.cube(12.0, periodic=True), seed=s)
                      .field(shape=(48, 48, 48)).data).astype(int) for s in range(6)]  # fmt: skip
    for a, b in (((4, 0, 0), (8, 0, 0)), ((4, 0, 0), (0, 5, 0))):
        h1, h2 = np.array(a) * 0.25, np.array(b) * 0.25
        for target in ((1, 1, 1), (0, 0, 0), (2, 1, 0)):
            sim = np.mean([np.mean((n == target[0])
                                   & (np.roll(n, [-x for x in a], axis=(0, 1, 2)) == target[1])
                                   & (np.roll(n, [-x for x in b], axis=(0, 1, 2)) == target[2]))
                           for n in counts])  # fmt: skip
            assert sim == pytest.approx(model.count_trivariate(h1, h2, *target), abs=0.006)
    # far apart: independent Poisson numbers
    far = model.count_trivariate((30.0, 0, 0), (0, 30.0, 0), 1, 1, 1)
    assert far == pytest.approx((1.2 * np.exp(-1.2)) ** 3, rel=1e-6)


def test_restricted_random_functions():
    """§14.2.7: random-phase fields restricted to Poisson balls, their supremum over a floor
    (Boolean) or the first over each point (dead leaves): the law, the floor and the bivariate
    law against realizations; the grid and the points agree."""
    from morphogen.domain import Grid

    for combo, extra, n in (("sup", {"coverage": 1.5}, 10), ("first", {}, 6)):
        model = model_from_config({"type": "restricted_function", "radius": 1.0,
                                   "combination": combo, "correlation_length": 0.5,
                                   "volume_fraction": 0.3, **extra})  # fmt: skip
        t = model.field_thresholds()[0]
        zs, floors = [], []
        for seed in range(n):
            s = model.generate(mg.Domain.cube(8.0, periodic=True), seed=seed)
            z, lab = s._evaluate(Grid(s.domain, (64, 64, 64)))
            zs.append(z)
            floors.append(np.mean(lab < 0))
            if seed == 0:
                idx = np.random.default_rng(0).integers(0, 64, (300, 3))
                pts = np.asarray(s.domain.lower) + (idx + 0.5) * 0.125
                assert np.allclose(s.values_at(pts), z[tuple(idx.T)])
        assert np.mean([np.mean(z > t) for z in zs]) == pytest.approx(0.3, abs=0.02)
        floor = model.theory().get("floor_fraction", 0.0)
        assert np.mean(floors) == pytest.approx(floor, abs=0.03)
        for k in (2, 4, 8):
            biv = np.mean([np.mean((z > t) & (np.roll(z, -k, axis=a) > t))
                           for z in zs for a in range(3)])  # fmt: skip
            assert biv == pytest.approx(model.bivariate(k * 0.125, t, t), abs=0.012)
        assert model.bivariate(50.0, t, t) == pytest.approx(0.09, abs=1e-3)
    with pytest.raises(ValueError):  # above the fraction of the balls, 1 - exp(-1.5)
        model_from_config({"type": "restricted_function", "radius": 1.0, "coverage": 1.5,
                           "volume_fraction": 0.9})  # fmt: skip


@pytest.mark.parametrize("spread", [0.2, 0.375, 0.6, 1.0])
def test_fractions_of_functions_whose_radii_have_a_long_tail(spread):
    """Cones as high as they are wide: their sections at the level ``t`` are balls of radii ``R -
    t``, whose mean volume has a closed form for lognormal radii."""
    law = {"type": "lognormal", "mean": 0.1, "std": 0.1 * spread}
    s2 = math.log1p(spread**2)
    mu = math.log(0.1) - 0.5 * s2

    def above(k, t):  # E[R^k; R > t]
        return math.exp(k * mu + 0.5 * k * k * s2) * stats.norm.cdf(
            (mu + k * s2 - math.log(t)) / math.sqrt(s2)
        )

    for asked in (0.01, 0.1, 0.4):
        for name in ("boolean_function", "dead_leaves_function"):
            cover = {"coverage": 1.0} if name == "boolean_function" else {}
            model = model_from_config({"type": name, "radius": law, "volume_fraction": asked,
                                       **cover})  # fmt: skip
            t = float(model.field_thresholds()[0])
            cubes = above(3, t) - 3 * t * above(2, t) + 3 * t**2 * above(1, t) - t**3 * above(0, t)
            covered = cubes / math.exp(3.0 * mu + 4.5 * s2)  # (one support over a point)
            exact = covered if name == "dead_leaves_function" else -math.expm1(-covered)
            assert exact == pytest.approx(asked, rel=0.01, abs=5e-4)


THREE = {"type": "discrete", "weights": [0.2, 0.3, 0.5]}
DISCS = {"primary": "cylinder", "radius": 0.12}
#: Functions that keep one value over a part of the space (cylinders of one height and the space
#: between them, heights of three values), with the thresholds asked beside it
KEPT = {
    "all the cylinders": (
        {"type": "boolean_function", **DISCS, "height": 1.0 / 3.0,
         "coverage": 0.7, "volume_fraction": 0.5034}, [np.exp(-0.7), 1.0 - np.exp(-0.7)]),
    "high cylinders": (
        {"type": "boolean_function", **DISCS, "height": 1000.0 + 1.0 / 3.0,
         "coverage": 0.7, "volume_fraction": 0.5034}, [np.exp(-0.7), 1.0 - np.exp(-0.7)]),
    "three heights": (
        {"type": "dead_leaves_function", **DISCS, "phase_fractions": [0.2, 0.3, 0.5],
         "height": {**THREE, "values": [0.1, 0.3, 0.7]}}, [0.2, 0.3, 0.5]),
    "a little more of the lowest": (
        {"type": "dead_leaves_function", **DISCS, "phase_fractions": [0.25, 0.25, 0.5],
         "height": {**THREE, "values": [0.1, 0.3, 0.7]}}, [0.2, 0.3, 0.5]),
    "a little less of the highest": (
        {"type": "dead_leaves_function", **DISCS, "phase_fractions": [0.2, 0.35, 0.45],
         "height": {**THREE, "values": [0.1, 0.3, 0.7]}}, [0.2, 0.3, 0.5]),
    # sums of values over eighteen decades, of a polymer, of a filled one and of carbon (S/m)
    "conductivities": (
        {"type": "dilution_function", **DISCS, "coverage": 1.0,
         "phase_fractions": [np.exp(-1.0), np.exp(-0.5) - np.exp(-1.0), 1.0 - np.exp(-0.5)],
         "height": {**THREE, "values": [1e-14, 1e-9, 1e4]}},
        [np.exp(-1.0), np.exp(-0.5) - np.exp(-1.0), 1.0 - np.exp(-0.5)]),
    "temperatures": (
        {"type": "mosaic_function", "surface_densities": [16.0], "phase_fractions": [0.2, 0.3, 0.5],
         "values": [{**THREE, "values": [293.15, 293.65, 294.15]}]}, [0.2, 0.3, 0.5]),
    # sums of 0.1 and 0.3: 0.1 + 0.1 + 0.1 is not 0.3 to the last digit
    "sums of decimals": (
        {"type": "dilution_function", **DISCS, "coverage": 2.0, "volume_fraction": 0.52,
         "height": {"type": "discrete", "values": [0.1, 0.3], "weights": [0.5, 0.5]}},
        [11.0 / 3.0 * np.exp(-2.0), 1.0 - 11.0 / 3.0 * np.exp(-2.0)]),
}  # fmt: skip


@pytest.mark.parametrize("name", KEPT)
def test_thresholds_beside_a_value_of_a_part_of_the_space(name, caplog):
    """The fractions that such values allow are obtained, and the image, the points, the level
    sets and the field of an image, in single precision, tell the same phases."""
    warn_once.cache_clear()
    settings, fractions = KEPT[name]
    model = model_from_config(settings)
    shares = [model.phase_fraction(k) for k in range(len(fractions))]
    assert shares == pytest.approx(fractions, abs=2e-3)
    structure = model.generate(mg.Domain(1.0, periodic=name != "temperatures"), seed=1)
    image = structure.voxelize(shape=24).data
    assert len(np.unique(image)) == len(fractions)
    assert ("obtained" in caplog.text) == ("a little" in name)  # (told where it is not as asked)
    centres = (np.indices(image.shape).reshape(3, -1).T + 0.5) / 24
    assert np.array_equal(structure.phases_at(centres).reshape(image.shape), image)
    field = structure.field(shape=24).data
    assert np.array_equal(np.searchsorted(model.field_thresholds(), field), image)
    for k in range(len(fractions)):
        assert np.array_equal(structure.phase_level_set(k, shape=24).data < 0.0, image == k)


def test_levels_of_random_laws_of_a_few_values():
    """Against the list of the shares that a level can leave below it: the nearest one, but for a
    level with nothing on one side, where the next one has some on both."""
    rng = np.random.default_rng(3)
    for _ in range(300):
        n = rng.integers(1, 6)
        values = np.sort(rng.normal(size=n)) * 10.0 ** rng.integers(-6, 7)
        weights = rng.dirichlet(np.ones(n))
        shares = np.append(0.0, np.cumsum(weights))
        q = rng.random()
        k = int(np.clip(np.searchsorted(shares, q), 1, n))
        pair = shares[k - 1 : k + 1]
        if n > 1 and k in (1, n):  # (nothing is below the lowest value, nor above the highest)
            expected = pair[1] if k == 1 else pair[0]
        else:
            expected = pair[np.argmin(np.abs(pair - q))]
        law = lambda z, v=values, w=weights: np.sum(w[v <= z])  # noqa: E731
        level = random_functions._level_of(law, q, values[0], values[-1])
        assert law(level) == pytest.approx(expected, abs=1e-12)
        draws = np.repeat(values, np.diff(np.round(shares * 100_000)).astype(int))
        level = random_functions._level_of_draws(draws, q)
        assert np.mean(draws <= level) == pytest.approx(expected, abs=2e-5)


TOKENS = {"radius": 1.0, "height": 1.0, "primary": "cylinder"}
AGGREGATES = {"type": "boolean_spheres", "radius": 5.0, "volume_fraction": 0.5}
#: Functions of cylinders of one height, for a mean number ``c`` of them over a point
COVERING = {
    "boolean": lambda c, f: {"type": "boolean_function", **TOKENS, "coverage": c, **f},
    "dead leaves": lambda c, f: {"type": "dead_leaves_function", **TOKENS, "coverage": c, **f},
    "dilution": lambda c, f: {"type": "dilution_function", **TOKENS, "coverage": c, **f},
    "hierarchical": lambda c, f: {"type": "hierarchical_function", **TOKENS, **f,
                                  "intensity": 0.24 * c, "cell_intensity": 0.01},
    "cox boolean": lambda c, f: {"type": "cox_function", "aggregates": AGGREGATES,
                                 "function": COVERING["boolean"](c, f), "outside_ratio": 0.2},
    "cox dilution": lambda c, f: {"type": "cox_function", "aggregates": AGGREGATES,
                                  "function": COVERING["dilution"](c, f), "outside_ratio": 0.2},
    "coupled": lambda c, f: {"type": "coupled_alternate", **TOKENS, "coverage": 2.0 * c, **f},
    "sequential": lambda c, f: {
        "type": "sequential_cox_function", "heights": [1.0, 1.0], "primary": "cylinder", **f,
        "grains": {"type": "sequential_cox_boolean", "radius_1": 0.6, "radius_2": 1.0,
                   "coverage_1": 0.6 * c, "coverage_2": 0.3 * c}},
}  # fmt: skip


@pytest.mark.parametrize("name", COVERING)
def test_the_space_that_the_functions_cover_is_the_fraction_asked(name, caplog):
    """Written with four digits, above or below the share, which draws of the law know to 5e-4."""

    def above(settings):
        model = model_from_config(settings)
        t = float(model.field_thresholds()[0])
        return 1.0 - float(model.distribution(t)) if name != "coupled" else model.exceedance(t)

    for coverage in (0.4, 0.8, 0.9, 1.3, 2.0, 2.4):
        covered = float(above(COVERING[name](coverage, {"thresholds": [0.5]})))
        exact = covered if "dilution" not in name else {
            "dilution": lambda c: -np.expm1(-c),
            "cox dilution": lambda c: -0.5 * np.expm1(-c) - 0.5 * np.expm1(-0.2 * c),
        }[name](coverage)  # fmt: skip
        asked = round(float(exact), 4)
        got = above(COVERING[name](coverage, {"volume_fraction": asked}))
        assert got == pytest.approx(covered, abs=1e-9) and got == pytest.approx(exact, abs=2e-3)
    assert not caplog.text


@pytest.mark.parametrize("height", [
    {"type": "uniform", "low": 0.5, "high": 1.5}, {"type": "gamma", "mean": 1.0, "std": 0.5},
], ids=["uniform", "gamma"])  # fmt: skip
def test_cylinders_whose_heights_are_all_different(height, caplog):
    """They keep no value over a part of the space, and their fractions are those of the law of the
    heights."""
    law = distribution_from_config(height)
    for asked in (0.01, 0.1, 0.25, 0.4):
        for name in ("boolean", "dead leaves", "coupled", "sequential"):
            coverage = 3.0 if name == "sequential" else 1.5  # (they cover half of the space)
            settings = COVERING[name](coverage, {"volume_fraction": asked})
            key = "heights" if name == "sequential" else "height"
            settings[key] = [height, height] if name == "sequential" else height
            model = model_from_config(settings)
            t = float(model.field_thresholds()[0])
            higher = 1.0 - float(law.cdf(t))
            if name == "coupled":
                up, down = 1.5 * higher, 1.5 * (1.0 - float(law.cdf(model.top_level - t)))
                exact = up / (up + down) * -np.expm1(-up - down)
            elif name == "sequential":
                per = np.array([model.grains.coverage_1, model.grains.coverage_2])
                exact = -np.expm1(-higher * per @ model.grains.exposures(model.order))
            elif name == "boolean":
                exact = -np.expm1(-1.5 * higher)
            else:
                exact = -np.expm1(-1.5) * higher
            stairs = 1e-9 if name in ("coupled", "sequential") else 2e-3  # (sums over 512 heights)
            assert exact == pytest.approx(asked, abs=stairs)
    assert not caplog.text


@pytest.mark.parametrize("radius", [
    {"type": "uniform", "low": 0.05, "high": 0.15},
    {"type": "lognormal", "mean": 0.1, "std": 0.05},
    {"type": "discrete", "values": [0.08, 0.1, 0.13], "weights": [5, 3, 2]},
], ids=["uniform", "lognormal", "discrete"])  # fmt: skip
def test_cylinders_as_high_as_wide(radius):
    """Without a law of heights, a cylinder is as high as its radius ``R``: those above ``z``
    cover ``E[R^3; R > z] / E[R^3]`` of what all cover; at two points in the same place, the law of
    one."""
    law = distribution_from_config(radius)
    if radius["type"] == "discrete":
        values, weights = np.array(law.values), np.array(law.weights)
        above = [weights @ (values**3 * (values > z)) for z in (0.0, 0.07, 0.1, 0.12)]
    else:  # E[R^3; R > z] = z^3 P(R > z) + the integral of 3 r^2 P(R > r) from z
        above = []
        for z in (0.0, 0.07, 0.1, 0.12):
            r = np.linspace(z, max(law.upper(), 0.2), 200_001)
            tail = np.trapezoid(3.0 * r**2 * (1.0 - law.cdf(r)), r)
            above.append(z**3 * (1.0 - float(law.cdf(z))) + tail)
    for name in ("boolean_function", "dead_leaves_function"):
        model = model_from_config({"type": name, "radius": radius, "primary": "cylinder",
                                   "coverage": 1.5, "thresholds": [0.1]})  # fmt: skip
        for z, part in zip((0.07, 0.1, 0.12), above[1:], strict=True):
            share = part / above[0]
            exact = -np.expm1(-1.5) * share
            if name == "boolean_function":
                exact = -np.expm1(-1.5 * share)
                both = float(model.bivariate(0.0, z, z))
                assert both == pytest.approx(float(model.distribution(z)), abs=1e-5)
            assert 1.0 - float(model.distribution(z)) == pytest.approx(exact, abs=5e-5)


def test_levels_below_zero_are_met_everywhere():
    """No germ, a value of zero: nothing is at or below a level under it."""
    common = {"radius": U, "thresholds": [0.5]}
    boolean = model_from_config({"type": "boolean_function", "coverage": 1.0, **common})
    cells = model_from_config({
        "type": "hierarchical_function", "cell_intensity": 0.02,
        "intensity": {"type": "uniform", "low": 0.0, "high": 0.3}, **common,
    })  # fmt: skip
    for model in (boolean, cells):
        assert float(model.distribution(-0.1)) == 0.0
        for levels in ((-0.1, 0.5), (0.5, -0.1), (-0.1, -0.2)):
            assert np.all(model.bivariate(np.array([0.0, 0.7, 50.0]), *levels) == 0.0)
    assert boolean.supremum_on_ball(0.3, -0.1) == 0.0 < boolean.supremum_on_ball(0.3, 0.0)


@pytest.mark.parametrize("primary, asked, obtained, value", [
    ("cylinder", 0.3, 0.5034, "the value 1 over 0.503"),
    ("power", 0.8, 0.5034, "the value 0 over 0.49"),
])  # fmt: skip
def test_a_fraction_that_no_threshold_gives_is_told(primary, asked, obtained, value, caplog):
    warn_once.cache_clear()
    model = model_from_config({"type": "boolean_function", "radius": 0.12, "height": 1.0,
                               "primary": primary, "coverage": 0.7,
                               "volume_fraction": asked})  # fmt: skip
    for _ in range(2):  # (told once)
        assert model.phase_fraction(1) == pytest.approx(obtained, abs=1e-4)
    assert caplog.text.count("random function: a fraction") == 1 and value in caplog.text


def test_a_level_beside_the_value_outside_the_functions_is_told(caplog):
    """Its function is close to zero at the voxels around the supports, where a surface ends, half
    a voxel too far: said once, where the function keeps that value over a part of the space."""
    warn_once.cache_clear()
    box = mg.Domain.cube(1.0, periodic=True)
    for name, options, level, told in (
        ("boolean_function", {"coverage": 0.3}, 1e-4, True),
        ("boolean_function", {"coverage": 0.3}, 0.02, False),
        ("dilution_function", {"coverage": 0.3}, 2e-4, True),
        ("dead_leaves_function", {}, 1e-5, False),  # (every point is covered)
    ):
        caplog.clear()
        micro = model_from_config({"type": name, "radius": 0.1, "thresholds": [level],
                                   **options}).generate(box, seed=1)  # fmt: skip
        phase = micro.voxelize(48).data == 1
        assert not caplog.text
        for _ in range(2):
            function = micro.phase_level_set(1, 48)
        assert caplog.text.count("hold up to half a voxel too much") == told
        np.testing.assert_array_equal(function.data < 0, phase)
        if name == "boolean_function":
            excess = surface_mesh(function, closed=True).volume() / np.mean(phase) - 1.0
            assert (excess > 0.1) == told


#: Alternate functions whose last points wait for long, with a seed that was refused by chance
SLOW = {
    "cones": ({}, 7),
    "sharp cones": ({"exponent": 0.5}, 0),
    "few pits": ({"deposit_fraction": 0.9}, 0),
    "shallow pits": ({"top": 1.5}, 0),
    "small pits": ({"abrasion_radius": 0.05, "abrasion_height": 0.7}, 0),
}


@pytest.mark.parametrize("name", SLOW)
def test_the_last_points_of_an_alternate_function_are_waited_for(name):
    """However long they wait for a pit below a deposit, whose law is known: never refused, and
    the fraction of the images that of the law."""
    settings, seed = SLOW[name]
    model = model_from_config({"type": "alternate_function", "radius": 0.12, "height": 1.0,
                               "volume_fraction": 0.4, **settings})  # fmt: skip
    images = [model.generate(mg.Domain(1.0), seed=s).voxelize(shape=20).data
              for s in range(seed, seed + 6)]  # fmt: skip
    fractions = [np.mean(image == 1) for image in images]
    assert np.mean(fractions) == pytest.approx(0.4, abs=0.02 + 2.0 * np.std(fractions))


@pytest.mark.parametrize("settings", [
    {"height": {"type": "weibull", "shape": 1.0, "scale": 1.0}, "top": 9.4},
    {"height": {"type": "lognormal", "mean": 1.0, "std": 0.5}, "top": 7.2, "radius": 0.8,
     "abrasion_height": {"type": "weibull", "shape": 2.0, "scale": 2.0}},
    {"height": {"type": "lognormal", "mean": 1.0, "std": 0.5}, "top": 6.5, "radius": 0.8,
     "primary": "cylinder"},
], ids=["one law", "two laws", "tokens"])  # fmt: skip
def test_deposits_and_pits_that_meet_in_the_tails_of_their_laws(settings):
    """A high deposit or a deep pit, one in a hundred or less, settles a point: a few thousand
    functions for a domain about as large as their supports."""
    model = model_from_config({"type": "alternate_function", "primary": "sphere", "radius": 0.5,
                               "volume_fraction": 0.4, **settings})  # fmt: skip
    made = [model.generate(mg.Domain(1.0), seed=s) for s in range(60)]
    assert np.median([s.n_functions for s in made]) < 2e4
    fractions = [np.mean(s.voxelize(shape=6).data == 1) for s in made]
    assert np.mean(fractions) == pytest.approx(0.4, abs=3.0 * np.std(fractions) / 60**0.5)


@pytest.mark.parametrize("low, high", [("0.1", "20"), ("0.01", "5"), ("0.5", "50")])
def test_deposits_and_pits_that_stop_at_the_same_decimals(low, high):
    """20.1 - 20 is not 0.1, by some thirty times the last digit of 0.1: the threshold is beside
    both, and the solid is what the last high deposits leave to the last pits."""
    top = float(Fraction(low) + Fraction(high))
    heights = {"type": "discrete", "values": [float(low), float(high)], "weights": [0.5, 0.5]}
    for deposits in (0.4, 0.6):
        for asked in (0.45, 0.55, 0.7):
            model = model_from_config({"type": "alternate_function", "primary": "cylinder",
                                       "radius": 0.2, "height": heights, "top": top,
                                       "deposit_fraction": deposits,
                                       "volume_fraction": asked})  # fmt: skip
            assert model.phase_fraction(1) == pytest.approx(deposits, abs=1e-6)
            structure = model.generate(mg.Domain(1.0), seed=3)
            above = structure.field(shape=12).data > 0.5 * float(high)
            assert np.array_equal(structure.voxelize(shape=12).data == 1, above)


@pytest.mark.parametrize("asked", [0.45, -math.expm1(-0.7)], ids=["about", "exact"])
def test_the_surface_of_tokens_is_theirs(asked):
    """Between two voxels, one on a token and one beside it: their threshold is midway, also
    where the fraction asked is that of the tokens, which any level between them gives."""
    pytest.importorskip("skimage")
    model = model_from_config({"type": "boolean_function", **DISCS, "height": 0.2,
                               "coverage": 0.7, "volume_fraction": asked})  # fmt: skip
    assert model.field_thresholds()[0] == pytest.approx(0.1, rel=1e-3)
    structure = model.generate(mg.Domain(1.0), seed=1)
    exact = np.mean(structure.voxelize(shape=96).data == 1)
    volume = surface_mesh(structure.phase_level_set(1, shape=32)).volume()
    assert volume == pytest.approx(exact, rel=0.01)


@pytest.mark.parametrize("weight", [0.05, 0.2, 0.8])
def test_a_level_between_two_heights_is_midway(weight):
    """Asked the very weight of the highest one, which any level between them gives."""
    heights = {"type": "discrete", "values": [1.0, 2.0], "weights": [1.0 - weight, weight]}
    for settings in ({"type": "dead_leaves_function", **DISCS, "height": heights},
                     {"type": "mosaic_function", "surface_densities": [4.0],
                      "values": [heights]}):  # fmt: skip
        model = model_from_config({**settings, "volume_fraction": weight})
        assert model.field_thresholds()[0] == pytest.approx(1.5, rel=1e-3)


def test_a_field_in_single_precision_among_values_of_every_size():
    """Tokens of one height among tokens of all the others: the level beside the height is where
    single precision tells them apart."""
    tokens = {"type": "sequential_cox_boolean", "radius_1": 0.12, "radius_2": 0.1,
              "coverage_1": 1.0, "coverage_2": 1.0}  # fmt: skip
    heights = [1.1, {"type": "uniform", "low": 0.5, "high": 1.5}]
    model = model_from_config({"type": "sequential_cox_function", "primary": "cylinder",
                               "grains": tokens, "heights": heights,
                               "volume_fraction": 0.3})  # fmt: skip
    level = float(model.field_thresholds()[0])
    assert abs(level / 1.1 - 1.0) == pytest.approx(1e-6, rel=0.1)
    structure = model.generate(mg.Domain(1.0), seed=1)
    field = structure.field(shape=24).data
    assert field.dtype == np.float32
    assert np.array_equal(field > level, structure.voxelize(shape=24).data == 1)


@pytest.mark.parametrize("primary", ["power", "cylinder"])
def test_thousands_of_measured_heights(primary):
    """The rate at which their functions settle a domain, in blocks: some megabytes."""
    values = np.round(np.random.default_rng(0).lognormal(0.0, 0.3, 6000), 6)
    law = {"type": "discrete", "values": values.tolist(), "weights": [1.0] * len(values)}
    model = model_from_config({"type": "alternate_function", "primary": primary, "radius": 0.15,
                               "height": law, "volume_fraction": 0.4})  # fmt: skip
    few = model_from_config({"type": "alternate_function", "primary": primary, "radius": 0.15,
                             "height": {"type": "lognormal", "mean": float(values.mean()),
                                        "std": float(values.std())},
                             "volume_fraction": 0.4})  # fmt: skip
    tracemalloc.start()
    try:
        rate = random_functions._slowest_rate(model)
        assert tracemalloc.get_traced_memory()[1] < 1e8
    finally:
        tracemalloc.stop()
    assert rate == pytest.approx(random_functions._slowest_rate(few), rel=0.05)


def test_functions_that_would_not_settle_are_refused_at_once():
    never = {"type": "alternate_function", "radius": 0.12, "height": 1.0, "volume_fraction": 0.4}
    pits = {"type": "discrete", "values": [0.2, 80.0], "weights": [0.99999, 0.00001]}
    for settings, message in (
        ({"top": 2.5}, r"no function settles .*pits down to 1.5, deposits"),
        ({"top": 1.95}, r"some 9e\+07 functions would settle the domain"),
        # the first deposit on every point, where the pits are deep
        ({"radius": 0.05, "abrasion_height": 3.0, "deposit_fraction": 0.001}, r"some 2e\+07 func"),
        # one pit in 100,000 comes down to the low deposits, far below them
        ({"height": 0.001, "top": 0.3, "abrasion_height": pits}, r"some 3e\+08 functions would"),
        # pits that stop above the deposits by the rounding of 0.8 - 0.5 = 0.30000000000000004
        ({"primary": "cylinder", "height": 0.3, "abrasion_height": 0.5, "top": 0.8}, "no function"),
        # (but for one in 100,000)
        (
            {
                "primary": "cylinder",
                "abrasion_height": 0.5,
                "top": 0.8,
                "height": {"type": "discrete", "values": [0.3, 1.0], "weights": [0.99999, 0.00001]},
            },
            r"3e\+08",
        ),
    ):
        with pytest.raises(RuntimeError, match=message):
            model_from_config({**never, **settings}).generate(mg.Domain(1.0), seed=0)
    met = {"primary": "cylinder", "height": 0.7, "abrasion_height": 0.3, "top": 1.0}
    made = model_from_config({**never, **met}).generate(mg.Domain(1.0), seed=0)
    np.testing.assert_allclose(made.field(shape=12).data, 0.7, rtol=1e-6)  # every deposit and pit
    several = {"type": "multivariate_function", "combination": "alternate", "radius": 0.12,
               "heights": [1.0, 0.3], "top": 1.4, "volume_fractions": [0.4, 0.3]}  # fmt: skip
    with pytest.raises(RuntimeError, match=r"no function settles .*pits down to 1.1"):
        model_from_config(several).generate(mg.Domain(1.0), seed=0)
    jumps = {"type": "markov_jump_function", "correlation_length": 0.1, "volume_fraction": 0.4}
    with pytest.raises(RuntimeError, match=r"some 2e\+04 events cover the domain"):
        model_from_config({**jumps, "support_fraction": 0.0005}).generate(mg.Domain(1.0), seed=0)


def test_fractions_out_of_the_reach_of_the_functions(caplog):
    """The space that no function covers bounds them, and one height holds all that they cover."""
    warn_once.cache_clear()
    covered = 1.0 - float(model_from_config(
        COVERING["sequential"](1.0, {"thresholds": [0.5]})).distribution(0.5))  # fmt: skip
    model = model_from_config(COVERING["sequential"](1.0, {"volume_fraction": 0.05}))
    assert model.theory()["volume_fraction"] == pytest.approx(covered, abs=1e-9)
    assert "a fraction 0.95 of the space asked" in caplog.text
    model = model_from_config(COVERING["sequential"](1.0, {"volume_fraction": 0.9}))
    with pytest.raises(ValueError, match=f"0.9, larger than the share of space.*{covered:.4g}"):
        model.field_thresholds()
    coupled = {"type": "coupled_alternate", "radius": 1.0, "height": 1.0, "coverage": 0.7}
    with pytest.raises(ValueError, match=r"volume_fraction: between .* give a larger coverage"):
        model_from_config({**coupled, "volume_fraction": 0.95}).field_thresholds()
