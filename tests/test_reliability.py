"""The laws of properties with a scatter and the designs for a probability of failure:
against known laws, closed forms, draws and the published intervals."""

import math
import tracemalloc

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import approx_fprime
from scipy.special import ndtr, ndtri

from morphogen.rve import reliability as rel
from morphogen.rve.reliability import (
    ModelProperties,
    Requirement,
    check,
    design,
    design_by_rounds,
    failure_interval,
    fit_laws,
    realize,
    sample_points,
    union_probability,
)

BOX = {"a": (0.0, 2.0), "b": (10.0, 30.0)}
CORRELATION = np.array([[1.0, 0.6], [0.6, 1.0]])


def _truth(x):
    """The means and standard deviations of two properties at points."""
    t = (x - np.array([0.0, 10.0])) / np.array([2.0, 20.0])
    mean = np.c_[1.0 + 2.0 * t[:, 0] + 0.5 * np.sin(3.0 * t[:, 1]), 2.0 + t[:, 1] ** 2]
    log = np.c_[-2.0 + t[:, 0] - 1.5 * t[:, 1], -2.5 + 0.5 * t[:, 1]]
    return mean, np.exp(log)


def _realizations(x, rng, volume=1.0, gamma=1.0):
    mean, sd = _truth(x)
    e = rng.standard_normal((len(x), 2)) @ np.linalg.cholesky(CORRELATION).T
    y = mean + sd * e * (np.broadcast_to(volume, (len(x),)) ** (-0.5 * gamma))[:, None]
    return {"p": y[:, 0], "q": y[:, 1]}


@pytest.fixture(scope="module")
def laws():
    x = sample_points(BOX, 200, seed=3)
    return fit_laws(BOX, x, _realizations(x, np.random.default_rng(0)))


# -- the fit ---------------------------------------------------------------------------------


@pytest.mark.parametrize("kernel", rel.KERNELS)
@pytest.mark.parametrize("gamma", [1.0, None])
def test_the_derivatives_of_the_likelihood(kernel, gamma):
    rng = np.random.default_rng(1)
    t, y = rng.random((30, 2)), rng.standard_normal(30)
    f = rel._Likelihood(t, y, np.log(rng.uniform(0.5, 2.0, 30)), kernel, 2, gamma)
    theta = f.centre + rng.normal(0.0, 0.3, len(f.centre))
    numerical = approx_fprime(theta, lambda a: f(a)[0], 1e-6)
    np.testing.assert_allclose(f(theta)[1], numerical, atol=2e-5 * np.abs(numerical).max())


def test_the_likelihood_is_the_normal_density_of_the_values():
    rng = np.random.default_rng(2)
    t, y = rng.random((12, 1)), rng.standard_normal(12)
    f = rel._Likelihood(t, y, np.zeros(12), "gaussian", 1, 1.0)
    theta = np.array([math.log(0.4), math.log(1.3), -1.2, 0.7])
    k = 1.3**2 * np.exp(-0.5 * (t - t.T) ** 2 / 0.4**2) + 100.0
    k += np.diag(np.exp(2.0 * (-1.2 + 0.7 * t[:, 0])) + 1e-10)
    prior = 0.5 * np.sum(((theta - f.centre) / f.spread) ** 2)
    density = stats.multivariate_normal.logpdf(y, np.zeros(12), k)
    assert f(theta)[0] == pytest.approx(prior - density, rel=1e-9)


def test_the_laws_of_known_properties_are_recovered(laws):
    """From one realization per point: the means within a fifth of the scatter, the scatter
    within its own standard errors, the correlation within three of its."""
    x = sample_points(BOX, 500, seed=9)
    mean, sd = _truth(x)
    for j, name in enumerate("pq"):
        assert np.abs(laws.mean(x)[name] - mean[:, j]).mean() < 0.2 * sd[:, j].mean()
        t = laws._scaled(x)
        value, error = laws.laws[name].scatter(t)
        z = (value - np.log(sd[:, j])) / error
        assert np.abs(z).max() < 3.0
        assert error.max() < 0.25
    assert abs(laws.correlation[0, 1] - 0.6) < 3.0 * (1.0 - 0.36) / math.sqrt(200)
    found = laws.assess(x, _realizations(x, np.random.default_rng(5)))
    for m in found.values():
        assert abs(m["coverage"] - 0.95) < 0.04
        assert m["miscalibration"] < 0.06


def test_the_residuals_are_those_of_each_point_left_out():
    x = sample_points(BOX, 25, seed=4)
    y = _realizations(x, np.random.default_rng(4))["p"]
    law = fit_laws(BOX, x, {"p": y}).laws["p"]
    s = law._state
    k = s["chol"] @ s["chol"].T
    z = (y - s["shift"]) / s["scale"]
    for i in (0, 7, 24):
        o = np.arange(25) != i
        w = np.linalg.solve(k[np.ix_(o, o)], k[o, i])
        sd = math.sqrt(k[i, i] - w @ k[o, i])
        r = (z[i] - w @ z[o]) / sd
        assert law.residuals[i] == pytest.approx(r, rel=1e-6)
        density = stats.norm.logpdf(r) - math.log(sd * s["scale"])
        assert law.elpd[i] == pytest.approx(density, rel=1e-6)


def test_a_constant_scatter_is_told_from_one_that_varies():
    x = sample_points({"a": (0.0, 1.0)}, 150, seed=1)
    e = np.random.default_rng(1).standard_normal(150)
    flat = {"p": x[:, 0] + 0.1 * e}
    varying = {"p": x[:, 0] + np.exp(-3.0 + 2.5 * x[:, 0]) * e}
    degree = [
        fit_laws({"a": (0.0, 1.0)}, x, v, degree=None).laws["p"]._state["degree"]
        for v in (flat, varying)
    ]
    assert degree == [0, 1]


def test_laws_of_the_logarithms():
    """A lognormal property: its law, its mean, and the ratio of two exactly."""
    x = sample_points({"a": (0.0, 1.0)}, 200, seed=2)
    e = np.random.default_rng(2).standard_normal((200, 2))
    y = {"p": np.exp(x[:, 0] + 0.3 * e[:, 0]), "q": np.exp(0.5 + 0.2 * e[:, 1])}
    laws = fit_laws({"a": (0.0, 1.0)}, x, y, log=True)
    assert laws.mean([0.5])["p"][0] == pytest.approx(math.exp(0.5 + 0.045), rel=0.06)
    exact = ndtr((math.log(0.8) - 0.0) / math.hypot(0.3, 0.2))
    assert laws.failure([0.5], Requirement("p", at_least=0.8, over="q"))[0] == pytest.approx(
        exact, abs=0.07
    )
    with pytest.raises(ValueError, match="positive bound"):
        laws.failure([0.5], Requirement("p", at_least=-1.0))


def test_the_mean_of_a_lognormal_property_is_that_of_the_volume():
    """A median that falls along ``a`` and a scatter that grows: the largest mean is at the one
    end for parts of volume 1, at the other for parts of volume 64, and the means told are
    those of draws."""
    box = {"a": (0.0, 1.0)}
    x = sample_points(box, 200, seed=1)
    a, e = x[:, 0], np.random.default_rng(1).standard_normal(200)
    laws = fit_laws(box, x, {"k": np.exp(-0.15 * a + 0.3 * np.exp(a) * e)}, log=True)
    for volume, best in ((1.0, 1.0), (64.0, 0.0)):
        found = design(laws, Requirement("k", at_least=0.01), "-k", volume=volume, samples=256)
        drawn = laws.draw(found.point, 400_000, volume=volume)["k"]
        assert found.point["a"] == best
        assert found.mean["k"] == pytest.approx(drawn.mean(), rel=5e-3)
        assert found.scatter["k"] == pytest.approx(drawn.std(), rel=2e-2)
        told = laws.assess(np.full((2000, 1), best), {"k": drawn[:2000]}, volume=volume)["k"]
        right = np.abs(drawn[:2000] - drawn.mean()).mean()
        assert told["error"] == pytest.approx(right, rel=5e-3)


# -- the volume ------------------------------------------------------------------------------


def test_the_exponent_of_the_volume_is_found():
    x = sample_points(BOX, 240, seed=6)
    rng = np.random.default_rng(6)
    v = np.exp(rng.uniform(np.log(0.2), np.log(5.0), 240))
    fitted = fit_laws(BOX, x, _realizations(x, rng, v, 0.7), volumes=v, gamma=None).laws["p"]
    assert abs(fitted.gamma - 0.7) < 3.0 * math.sqrt(fitted.covariance[-1, -1])
    assert math.sqrt(fitted.covariance[-1, -1]) < 0.15


def test_the_scatter_goes_to_other_volumes_by_the_scaling_law(laws):
    a, b = (laws.scatter([1.0, 20.0], v)["p"][0] for v in (1.0, 8.0))
    assert a / b == pytest.approx(math.sqrt(8.0), rel=1e-12)
    bound = Requirement("p", at_least=2.0)
    v = laws.reliable_volume([1.0, 20.0], bound, 0.01)
    gap = laws.mean([1.0, 20.0])["p"][0] - 2.0
    assert v == pytest.approx((-ndtri(0.01) * a / gap) ** 2, rel=1e-5)
    assert laws.failure([1.0, 20.0], bound, volume=v)[0] == pytest.approx(0.01, rel=1e-4)
    assert laws.reliable_volume([0.1, 20.0], bound, 0.01) == math.inf  # the mean fails


@pytest.mark.parametrize("seed", [6, 11])
def test_the_reliable_volume_is_the_first_one_that_does(seed):
    """Volumes of 1 and 4, whose exponent is fitted with a large error: the margin of 99 % is
    held over a range of volumes only, whose lower end is that of a fine grid."""
    box = {"a": (0.0, 1.0)}
    x = sample_points(box, 40, seed=seed)
    v = np.where(np.arange(40) % 2 == 0, 1.0, 4.0)
    e = np.random.default_rng(seed).standard_normal(40)
    laws = fit_laws(box, x, {"p": 1.0 + x[:, 0] + 0.2 * v**-0.2 * e}, volumes=v, gamma=None)
    need = Requirement("p", at_least=1.1)
    grid = np.geomspace(1e-2, 1e6, 400)
    bound = np.array([laws.failure([0.5], need, volume=q, confidence=0.99)[0] for q in grid])
    first = int(np.argmax(bound <= 0.01))
    assert first > 0 and bound[-1] > 0.01
    found = laws.reliable_volume([0.5], need, 0.01, confidence=0.99)
    assert grid[first - 1] <= found <= grid[first]


# -- the probability of failure --------------------------------------------------------------


def test_the_bivariate_normal_distribution():
    rng = np.random.default_rng(3)
    for _ in range(40):
        h, k = rng.uniform(-4.0, 3.0, 2)
        r = rng.uniform(-0.95, 0.95)
        exact = stats.multivariate_normal.cdf([h, k], cov=[[1.0, r], [r, 1.0]])
        assert float(rel._bivariate(h, k, r)) == pytest.approx(exact, abs=2e-9)


def test_the_union_of_failures():
    rho = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, -0.2], [0.3, -0.2, 1.0]])
    beta = np.array([1.5, 1.2, 2.0])
    two = 1.0 - stats.multivariate_normal.cdf(beta[:2], cov=rho[:2, :2])
    assert float(union_probability(beta[:2], rho[:2, :2])) == pytest.approx(two, abs=1e-9)
    three = 1.0 - stats.multivariate_normal.cdf(beta, cov=rho, abseps=1e-9, releps=1e-9)
    bound = float(union_probability(beta, rho))
    assert three - 1e-6 <= bound <= 1.02 * three
    assert float(union_probability([2.0], [[1.0]])) == pytest.approx(ndtr(-2.0))


def test_the_probability_of_failure_is_that_of_draws(laws):
    bounds = [Requirement("p", at_least=2.0), Requirement("q", at_least=1.1, over="p")]
    point = [0.9, 15.0]
    p = laws.failure(point, bounds)[0]
    values = laws.draw(point, 400_000, seed=1)
    counted = 1.0 - np.mean(bounds[0].satisfied(values) & bounds[1].satisfied(values))
    assert p > 0.01
    assert abs(p - counted) < 4.0 * math.sqrt(p * (1.0 - p) / 400_000)
    upper = laws.failure(point, bounds, confidence=0.9)[0]
    assert upper > p > laws.failure(point, bounds, confidence=0.1)[0]


def test_a_map_of_the_probability_of_failure_takes_little_memory(laws):
    """2500 points at once, two requirements and a margin, or 64 points with 4096 draws: under
    100 MB, the values of points taken one by one."""
    axes = np.meshgrid(np.linspace(0.0, 2.0, 50), np.linspace(10.0, 30.0, 50))
    points = np.stack(axes, axis=-1).reshape(-1, 2)
    bounds = [Requirement("p", at_least=2.0), Requirement("q", at_least=1.1, over="p")]
    tracemalloc.start()
    p = laws.failure(points, bounds, confidence=0.9, draws=64)
    many = laws.failure(points[:64], bounds, confidence=0.9, draws=4096)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 1e8 and p.shape == (2500,) and many.shape == (64,)
    some = np.arange(0, 2500, 311)
    alone = [laws.failure(points[i], bounds, confidence=0.9, draws=64)[0] for i in some]
    assert min(alone) < 0.5 < max(alone) and p[some] == pytest.approx(alone, rel=1e-9)


def test_bounds_from_above():
    r = Requirement("p", at_most=3.0)
    assert list(r.satisfied({"p": np.array([2.0, 4.0])})) == [True, False]
    assert str(Requirement("p", at_least=0.5, over="q")) == "p/q >= 0.5"
    with pytest.raises(ValueError, match="one bound"):
        Requirement("p")


# -- the design ------------------------------------------------------------------------------


def test_the_design_is_the_best_of_the_known_laws(laws):
    """The least ``a`` for which ``p`` is below 2 once in a hundred: within the error of the
    laws of the one of the known laws; the design on the medians fails once in two."""
    bound = Requirement("p", at_least=2.0)
    found = design(laws, bound, "a")
    grid = np.stack(np.meshgrid(np.linspace(0, 2, 401), np.linspace(10, 30, 201)), -1)
    grid = grid.reshape(-1, 2)
    mean, sd = _truth(grid)
    ok = ndtr((2.0 - mean[:, 0]) / sd[:, 0]) <= 0.01
    assert found.feasible and found.bound == pytest.approx(0.01, rel=1e-3)
    assert found.cost == pytest.approx(grid[ok, 0].min(), abs=0.04)
    middle = design(laws, bound, "a", target=0.5)
    assert middle.probability == pytest.approx(0.5, rel=1e-3)
    assert middle.cost < found.cost
    careful = design(laws, bound, "a", confidence=0.95, samples=512)
    assert careful.cost > found.cost and careful.probability < 0.01


def test_a_cost_of_the_properties_and_a_target_out_of_reach(laws):
    found = design(laws, Requirement("q", at_most=2.9),
                   lambda x: np.abs(laws.mean(x)["p"] - 2.5), samples=1024)  # fmt: skip
    assert found.mean["p"] == pytest.approx(2.5, abs=1e-3) and found.feasible
    low = design(laws, Requirement("q", at_most=2.9), "p", samples=256)
    high = design(laws, Requirement("q", at_most=2.9), "-p", samples=256)
    assert low.cost == pytest.approx(low.mean["p"]) and high.cost == pytest.approx(-high.mean["p"])
    assert low.mean["p"] < found.mean["p"] < high.mean["p"]
    with pytest.raises(ValueError, match="cost"):
        design(laws, Requirement("q", at_most=2.9), "mass")
    out = design(laws, Requirement("p", at_least=10.0), "a", samples=256)
    assert not out.feasible and out.bound > 0.99


def test_a_target_far_out_of_reach_gives_the_point_nearest_to_it(laws):
    """Every probability of failure is 1 to round-off: the design has the largest mean over a
    grid. So it has where the scatter falls as the mean rises, although the widest scatter has
    the largest reliability index."""
    need = Requirement("p", at_least=10.0)
    grid = np.stack(np.meshgrid(np.linspace(0, 2, 101), np.linspace(10, 30, 101)), -1)
    grid = grid.reshape(-1, 2)
    assert laws.failure(grid, need).min() == 1.0
    best = grid[laws.mean(grid)["p"].argmax()]
    found = design(laws, need, "a", samples=256)
    assert not found.feasible and found.bound == 1.0
    assert list(found.point.values()) == pytest.approx(best, abs=0.1)
    careful = design(laws, need, "a", confidence=0.95, samples=256)
    assert careful.bound == 1.0 and careful.mean["p"] == pytest.approx(found.mean["p"], rel=0.02)
    box = {"angle": (0.0, 1.0)}
    x = sample_points(box, 60, seed=1)
    e = np.random.default_rng(0).standard_normal(60)
    y = 0.05 + 0.25 * x[:, 0] + 0.03 * np.exp(-1.3 * x[:, 0]) * e
    one = fit_laws(box, x, {"E2": y})
    index = [(one.mean([a])["E2"][0] - 0.6) / one.scatter([a])["E2"][0] for a in (0.0, 1.0)]
    assert index[0] > index[1]
    for confidence in (None, 0.95):
        found = design(one, Requirement("E2", at_least=0.6), "angle", confidence=confidence,
                       samples=256)  # fmt: skip
        assert found.point["angle"] == pytest.approx(1.0) and not found.feasible


def _volume_of_a_mean(point, seed):
    """The mean of ``n`` independent cells whose law depends on ``a``: a top-level function,
    for other processes."""
    e = np.random.default_rng(seed).standard_normal()
    return {"p": point["a"] + (0.2 - 0.1 * point["a"]) * e}


def test_realizations_checks_and_rounds():
    box = {"a": (0.0, 1.0)}
    x = sample_points(box, 30, seed=1)
    values = realize(_volume_of_a_mean, box, x, seed=5)
    again = realize(_volume_of_a_mean, box, x, seed=5, jobs=2)
    np.testing.assert_array_equal(values["p"], again["p"])
    bound = Requirement("p", at_least=0.4)
    laws = fit_laws(box, x, values)
    found, last, history = design_by_rounds(_volume_of_a_mean, laws, bound, "a", batch=30,
                                            rounds=2, width=0.2)  # fmt: skip
    beta = -ndtri(0.01)
    exact = (0.4 + 0.2 * beta) / (1.0 + 0.1 * beta)  # a - beta (0.2 - 0.1 a) = 0.4
    assert len(history) == 3 and len(last.points) == 90
    assert found.cost == pytest.approx(exact, abs=0.1)
    counted = check(_volume_of_a_mean, found, bound, n=4000)
    low, high = counted.interval
    a = found.point["a"]
    assert low <= ndtr((0.4 - a) / (0.2 - 0.1 * a)) <= high
    assert counted.verdict(0.5) == "kept" and counted.verdict(1e-9) != "kept"


def test_rounds_on_larger_parts_design_for_the_volume_of_the_laws():
    """Laws of parts of volume 1, rounds on parts of volume 8: every design is for volume 1,
    whose true probability of failure at the last one is about the target."""
    box = {"a": (0.0, 1.0)}
    x = sample_points(box, 100, seed=2)
    laws = fit_laws(box, x, realize(_volume_of_a_mean, box, x), volumes=1.0, restarts=0)

    def larger(point, seed):
        deviation = _volume_of_a_mean(point, seed)["p"] - point["a"]
        return {"p": point["a"] + deviation / math.sqrt(8.0)}

    found, last, history = design_by_rounds(
        larger, laws, Requirement("p", at_least=0.4), "a", realized=8.0, batch=50, confidence=None
    )
    assert [d.volume for d in history] == [1.0] * 4
    assert last.volume == pytest.approx(8.0**0.6)  # 150 realizations of 250
    a = found.point["a"]
    assert ndtr((0.4 - a) / (0.2 - 0.1 * a)) == pytest.approx(0.01, abs=0.01)


def test_rounds_that_go_on_draw_new_realizations():
    """Three calls of one round, each on the laws of the one before: the 24 realizations of
    the first seeds, then those of the next ones, never the same twice."""
    box = {"a": (0.0, 1.0)}
    x = sample_points(box, 30, seed=1)
    laws = fit_laws(box, x, realize(_volume_of_a_mean, box, x), restarts=0)
    for _ in range(3):
        _, laws, _ = design_by_rounds(_volume_of_a_mean, laws, Requirement("p", at_least=0.4), "a",
                                      rounds=1, confidence=None)  # fmt: skip
    a = laws.points[30:, 0]
    drawn = (laws.values["p"][30:] - a) / (0.2 - 0.1 * a)
    right = [np.random.default_rng(100_000 + i).standard_normal() for i in range(72)]
    np.testing.assert_allclose(drawn, right, rtol=1e-9)
    assert laws.added == 72 and len(np.unique(laws.points[30:, 0])) > 60


def test_intervals_of_a_count_of_failures():
    """The ends are where the binomial law leaves 2.5 % beyond the count; 34 failures in 870
    give the 0.0272 to 0.0542 of a design of Park et al. (2026, Table 3); no failure in ``n``
    gives ``1 - 0.025^(1/n)``."""
    low, high = failure_interval(34, 870)
    assert stats.binom.sf(33, 870, low) == pytest.approx(0.025, rel=1e-6)
    assert stats.binom.cdf(34, 870, high) == pytest.approx(0.025, rel=1e-6)
    assert low == pytest.approx(0.0272, abs=6e-5) and high == pytest.approx(0.0542, abs=6e-5)
    assert failure_interval(0, 300) == (0.0, pytest.approx(1.0 - 0.025 ** (1.0 / 300)))
    assert failure_interval(5, 5)[1] == 1.0


def test_sample_points():
    x = sample_points({"a": (10.0, 20.0)}, 100, seed=1, power=2.0)[:, 0]
    u = np.sort(np.sqrt((x - 10.0) / 10.0))
    assert np.all((u * 100).astype(int) == np.arange(100))  # one point per slice


@pytest.mark.parametrize("bc", ["periodic", "kubc"])
def test_the_properties_of_a_model(bc):
    f = ModelProperties("spinodoid", {"wavelength": 1.0, "cone_angles": [30.0, 90.0, 90.0]},
                        size=2.0, voxels=12, bc=bc)  # fmt: skip
    point = {"volume_fraction": 0.6, "cone_angles[1]": 20.0}
    assert list(f.build(point).cone_angles) == [30.0, 20.0, 90.0]
    a, b = f(point, 1), f(point, 1)
    assert a == b and a != f(point, 2)
    assert 0.0 < a["E1"] < a["C11"] < 1.35 and a["K"] > 0.0
    with pytest.raises(ValueError, match="give the list"):
        ModelProperties("spinodoid", {}).build({"cone_angles[0]": 20.0})


def _solid(pores, young=1.0):
    from morphogen.homogenization import VOID, Material

    return {0: Material(young=pores, poisson=0.0) if pores else VOID,
            1: Material(young=young, poisson=0.3)}  # fmt: skip


def test_plates_and_fibres_in_a_void_bear_along_themselves():
    """Plates across z and fibres along z, a share ``f`` of the volume: ``f E`` and ``f G``
    along them, nothing across. In soft pores, the shear across the plates is the harmonic
    mean of those of the two phases, however small."""
    plates = ("spinodoid", {"wavelength": 1.0, "cone_angles": [0.0, 0.0, 15.0]}, 3.0, 16)
    a = ModelProperties(*plates, materials=_solid(0.0, 2e5))({"volume_fraction": 0.5}, 0)
    f = a["volume_fraction"]
    right = {"E1": 2e5 * f, "E2": 2e5 * f, "G12": 2e5 / 2.6 * f, "nu12": 0.3, "nu21": 0.3}
    assert {k: a[k] for k in right} == pytest.approx(right, rel=1e-6)
    assert a["E3"] == a["G23"] == a["G31"] == 0.0 and abs(a["nu13"]) < 1e-6
    assert Requirement("E1", at_least=0.9e5).satisfied(a)
    assert not Requirement("E3", at_least=0.5, over="E1").satisfied(a)
    b = ModelProperties("long_fibers", {"radius": 0.15, "axis": 2}, 2.0, 16)(
        {"volume_fraction": 0.3}, 0
    )
    assert b["E3"] == pytest.approx(b["volume_fraction"], rel=1e-6)
    assert b["E1"] == b["E2"] == b["G23"] == b["G31"] == b["G12"] == 0.0
    soft = ModelProperties(*plates, materials=_solid(1e-5))({"volume_fraction": 0.5}, 0)
    assert soft["G23"] == pytest.approx(1.0 / (f * 2.6 + (1.0 - f) * 2e5), rel=1e-4)


def test_spheres_that_do_not_touch_bear_nothing():
    """Their stiffness is the noise of the solver: every modulus is 0, and so are the ratios of
    Poisson, which noise would take for those of an auxetic part."""
    part = ModelProperties("hardcore_spheres", {"radius": 0.3}, size=3.0, voxels=16)
    for seed in range(4):
        a = part({"volume_fraction": 0.1}, seed)
        names = [k for k in a if k[0] in "EG" or k.startswith("nu")]
        assert [a[k] for k in names if k != "G"] == [0.0] * 12
        assert not Requirement("nu12", at_most=-0.05).satisfied(a)


def test_layers_that_touch_nothing_are_those_of_a_soft_matrix():
    """A lamellar spinodoid whose layers do not touch: along them the constants of the same
    image with pores of 1e-6, solved a hundred times finer."""
    settings = {"wavelength": 1.0, "cone_angles": [0.0, 0.0, 21.66]}
    a, b = (
        ModelProperties("spinodoid", settings, 3.0, 16, materials=_solid(pores), tol=tol)(
            {"volume_fraction": 0.4267}, 8
        )
        for pores, tol in ((0.0, 1e-4), (1e-6, 1e-6))
    )
    assert a["volume_fraction"] == b["volume_fraction"] and b["E3"] < 1e-5
    along = ("E1", "E2", "G12", "nu12", "nu21")
    assert {k: a[k] for k in along} == pytest.approx({k: b[k] for k in along}, rel=2e-4)
    assert a["E3"] == a["G23"] == a["G31"] == 0.0 and abs(a["nu13"]) < 1e-3


def test_refusals():
    x = sample_points(BOX, 20)
    y = {"p": x[:, 0]}
    with pytest.raises(ValueError, match="each lower bound"):
        sample_points({"a": (1.0, 1.0)}, 3)
    with pytest.raises(ValueError, match="factor of 2"):
        fit_laws(BOX, x, y, gamma=None)
    with pytest.raises(ValueError, match="8 realizations at least"):
        fit_laws(BOX, x[:5], {"p": x[:5, 0]})
    with pytest.raises(ValueError, match="same value"):
        fit_laws(BOX, x, {"p": np.ones(20)})
    with pytest.raises(ValueError, match="positive for laws"):
        fit_laws(BOX, x, {"p": x[:, 0] - 1.0}, log=True)


@pytest.mark.slow
def test_the_share_of_reliable_designs_with_a_margin_for_the_laws():
    """150 fits to 60 realizations each: the designs on the fitted laws keep the target about
    once in two or less, those with the margin of 95 % at least 80 times in a hundred."""
    box = {"a": (0.0, 1.0)}
    bound = Requirement("p", at_least=0.10)
    kept = {None: 0, 0.95: 0}
    for i in range(150):
        x = sample_points(box, 60, seed=i)
        a = x[:, 0]
        e = np.random.default_rng(i).standard_normal(60)
        y = 0.03 + 0.25 * a**1.5 + np.exp(-4.9 + 0.9 * a) * e
        laws = fit_laws(box, x, {"p": y}, restarts=1)
        for c in kept:
            t = design(laws, bound, "a", confidence=c, samples=256).point["a"]
            kept[c] += ndtr((0.07 - 0.25 * t**1.5) / math.exp(-4.9 + 0.9 * t)) <= 0.01
    assert kept[None] < 90
    assert kept[0.95] > 120
