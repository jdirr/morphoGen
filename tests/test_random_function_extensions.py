"""Random functions of Jeulin (2021) beyond the scalar models: the intact primary functions of
the dead leaves (§11.5.6), the cumulants of the dilution functions and their convergence
towards a Gaussian (§15.10), Cox and hierarchical random functions (§9.12, ex. 9.15.2,
ex. 15.12.2)."""

import numpy as np
import pytest
from scipy import stats

import morphogen as mg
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


#: Functions that keep one value over a part of the space (cylinders of one height and the space
#: between them, heights of three values), with the thresholds asked beside it
KEPT = {
    "all the cylinders": (
        {"type": "boolean_function", "primary": "cylinder", "height": 1.0 / 3.0,
         "coverage": 0.7, "volume_fraction": 0.5034}, [np.exp(-0.7), 1.0 - np.exp(-0.7)]),
    "high cylinders": (
        {"type": "boolean_function", "primary": "cylinder", "height": 1000.0 + 1.0 / 3.0,
         "coverage": 0.7, "volume_fraction": 0.5034}, [np.exp(-0.7), 1.0 - np.exp(-0.7)]),
    "three heights": (
        {"type": "dead_leaves_function", "primary": "cylinder", "phase_fractions": [0.2, 0.3, 0.5],
         "height": {"type": "discrete", "values": [0.1, 0.3, 0.7], "weights": [0.2, 0.3, 0.5]}},
        [0.2, 0.3, 0.5]),
}  # fmt: skip


@pytest.mark.parametrize("name", KEPT)
def test_thresholds_beside_a_value_of_a_part_of_the_space(name, caplog):
    """The fractions that such values allow are obtained, and the image, the points, the level
    sets and the field of an image, in single precision, tell the same phases."""
    settings, fractions = KEPT[name]
    model = model_from_config({"radius": 0.12, **settings})
    assert [model.phase_fraction(k) for k in range(len(fractions))] == pytest.approx(fractions)
    structure = model.generate(mg.Domain(1.0), seed=1)
    image = structure.voxelize(shape=24).data
    assert len(np.unique(image)) == len(fractions) and not caplog.text
    centres = (np.indices(image.shape).reshape(3, -1).T + 0.5) / 24
    assert np.array_equal(structure.phases_at(centres).reshape(image.shape), image)
    field = structure.field(shape=24).data
    assert np.array_equal(np.searchsorted(model.field_thresholds(), field), image)
    for k in range(len(fractions)):
        assert np.array_equal(structure.phase_level_set(k, shape=24).data < 0.0, image == k)


@pytest.mark.parametrize("primary, asked, obtained, value", [
    ("cylinder", 0.3, 0.0, "the value 1 over 0.503"),
    ("power", 0.8, 0.5034, "the value 0 over 0.49"),
])  # fmt: skip
def test_a_fraction_that_no_threshold_gives_is_told(primary, asked, obtained, value, caplog):
    random_functions._say_once.cache_clear()
    model = model_from_config({"type": "boolean_function", "radius": 0.12, "height": 1.0,
                               "primary": primary, "coverage": 0.7,
                               "volume_fraction": asked})  # fmt: skip
    for _ in range(2):  # (told once)
        assert model.phase_fraction(1) == pytest.approx(obtained, abs=1e-4)
    assert caplog.text.count("random function: a fraction") == 1 and value in caplog.text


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


def test_functions_that_would_not_settle_are_refused_at_once():
    never = {"type": "alternate_function", "radius": 0.12, "height": 1.0, "volume_fraction": 0.4}
    for settings, message in (
        ({"top": 2.5}, r"no function settles .*pits down to 1.5, deposits"),
        ({"top": 1.95}, r"some 9e\+07 functions would settle the domain"),
    ):
        with pytest.raises(RuntimeError, match=message):
            model_from_config({**never, **settings}).generate(mg.Domain(1.0), seed=0)
    several = {"type": "multivariate_function", "combination": "alternate", "radius": 0.12,
               "heights": [1.0, 0.3], "top": 1.4, "volume_fractions": [0.4, 0.3]}  # fmt: skip
    with pytest.raises(RuntimeError, match=r"no function settles .*pits down to 1.1"):
        model_from_config(several).generate(mg.Domain(1.0), seed=0)
    jumps = {"type": "markov_jump_function", "correlation_length": 0.1, "volume_fraction": 0.4}
    with pytest.raises(RuntimeError, match=r"some 2e\+04 events cover the domain"):
        model_from_config({**jumps, "support_fraction": 0.0005}).generate(mg.Domain(1.0), seed=0)


def test_fractions_out_of_the_reach_of_the_functions():
    """The space that no function covers bounds them: an error that says where they end."""
    grains = {"type": "sequential_cox_boolean", "radius_1": 0.6, "radius_2": 1.0,
              "coverage_1": 0.6, "coverage_2": 0.3}  # fmt: skip
    sequential = {"type": "sequential_cox_function", "grains": grains, "heights": [1.0, 1.0],
                  "primary": "cylinder"}  # fmt: skip
    covered = 1.0 - float(model_from_config({**sequential, "thresholds": [0.5]}).distribution(0.5))
    for asked, message in (
        (0.9, "larger than the share of space under the grains"),
        (0.05, f"smaller than the share of the highest level, {covered:.3g}"),
    ):
        with pytest.raises(ValueError, match=message):
            model_from_config({**sequential, "volume_fraction": asked}).field_thresholds()
    coupled = {"type": "coupled_alternate", "radius": 1.0, "height": 1.0, "coverage": 0.7}
    with pytest.raises(ValueError, match=r"volume_fraction: between .* give a larger coverage"):
        model_from_config({**coupled, "volume_fraction": 0.95}).field_thresholds()
