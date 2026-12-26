"""The random fatigue-limit model (:mod:`morphogen.homogenization.random_fatigue_limit`): its
likelihood against adaptive integration, its limiting cases against Basquin's line of
:mod:`morphogen.homogenization.sn_curves`, the published lives of Pascual and Meeker's fit, its
fit to samples drawn from it, the weakest link, the intervals of the profile of the likelihood
against a closed form, and the staircase of Dixon and Mood."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy import integrate, optimize, stats

from morphogen.homogenization.random_fatigue_limit import (
    LIMIT_LAWS,
    RandomLimit,
    fit_random_limit,
    staircase,
)
from morphogen.homogenization.sn_curves import fit_sn

#: Stresses (MPa) about the limit of the models below
STRESS = np.repeat([90.0, 95.0, 100.0, 110.0, 120.0, 140.0, 160.0, 180.0], 5)


def _laws(model):
    """scipy's laws of the fatigue limit and of the error of ``ln N``."""
    if model.limit_law == "weibull":
        limit = stats.weibull_min(1.0 / model.spread, scale=model.limit)
    elif model.limit_law == "lognormal":
        limit = stats.lognorm(model.spread, scale=model.limit)
    else:
        limit = stats.norm(model.limit, model.spread)
    error = stats.norm if model.life_law == "lognormal" else stats.gumbel_l
    return limit, error(0.0, model.scatter)


@pytest.mark.parametrize("limit_law", ["weibull", "lognormal", "normal"])
@pytest.mark.parametrize("life_law", ["lognormal", "weibull"])
@pytest.mark.parametrize("scatter, spread", [(0.3, 0.06), (0.02, 0.2), (1.0, 0.01)])
def test_the_likelihood_against_adaptive_integration(limit_law, life_law, scatter, spread):
    tau = spread * 100.0 if limit_law == "normal" else spread
    model = RandomLimit(20.0, -1.7, scatter, 100.0, tau, limit_law, life_law)
    limit, error = _laws(model)
    for stress, w in ((97.0, 18.0), (110.0, 15.0), (150.0, 13.2)):

        def of(g, law, w=w, stress=stress):
            return limit.pdf(g) * law(w - 20.0 + 1.7 * math.log(stress - g))

        low, high = limit.ppf(1e-14), min(stress, limit.isf(1e-14))
        z = scatter * np.array([-9.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 9.0])
        knots = np.concatenate([stress - np.exp((w - 20.0 - z) / -1.7),
                                limit.ppf([1e-9, 1e-5, 1e-3, 0.05, 0.5, 0.95, 0.999])])  # fmt: skip
        knots = np.unique([low, *knots[(knots > low) & (knots < high)], high])

        def total(law, knots=knots, of=of):
            return sum(integrate.quad(of, a, b, args=(law,), epsabs=0, epsrel=1e-10, limit=200)[0]
                       for a, b in itertools.pairwise(knots))  # fmt: skip

        density, survival = total(error.pdf), total(error.sf) + limit.sf(stress)
        cycles = math.exp(w)
        if density > 1e-12:
            assert math.exp(model.log_likelihood([stress], [cycles])) == pytest.approx(
                density, rel=1e-6
            )
        assert model.survival(cycles, stress) == pytest.approx(survival, rel=1e-6)
        assert model.log_likelihood([stress], [cycles], [True]) == pytest.approx(
            math.log(survival), rel=1e-6, abs=1e-12
        )


def test_the_published_lives_of_the_laminate_panel():
    # Pascual & Meeker, preprint 97-18 of the Department of Statistics of Iowa State University,
    # Table 1 (lognormal limits and lives) and the lives that 95 % of the panels outlast, in
    # thousands of cycles: read here at the parameters as they are printed, to three decimals
    model = RandomLimit(30.272, -5.100, 0.289, math.exp(5.366), 0.031, "lognormal")
    lives = {270.0: 6136.0, 280.0: 2963.0, 300.0: 884.0, 340.0: 144.0, 380.0: 38.0}
    for stress, life in lives.items():
        assert model.life(stress, 0.95) == pytest.approx(life, rel=0.03)


def test_without_a_limit_it_is_basquins_line():
    rng = np.random.default_rng(3)
    stress = np.repeat([100.0, 130.0, 170.0, 220.0], 6)
    life = np.exp(45.0 - 6.0 * np.log(stress) + 0.4 * rng.standard_normal(stress.size))
    stop = 1.5e7
    runout, life = life > stop, np.minimum(life, stop)
    assert 0 < runout.sum() < stress.size
    fit = fit_random_limit(stress, life, runout, limit_law="none")
    level, slope, scatter = fit_sn(stress, life, runout).estimate
    ln10 = math.log(10.0)
    assert -fit.model.slope == pytest.approx(slope, rel=1e-4)
    assert fit.model.intercept / ln10 == pytest.approx(level, rel=1e-4)
    assert fit.model.scatter / ln10 == pytest.approx(scatter, rel=1e-3)
    # the likelihood written out, and the other laws as their limit or their spread vanishes
    z = (np.log(life) - fit.model.intercept - fit.model.slope * np.log(stress)) / fit.model.scatter
    terms = np.where(
        runout, stats.norm.logsf(z), stats.norm.logpdf(z) - math.log(fit.model.scatter)
    )
    assert fit.log_likelihood == pytest.approx(terms.sum(), rel=1e-10)
    line = (fit.model.intercept, fit.model.slope, fit.model.scatter)
    for law in ("weibull", "lognormal", "normal", "constant"):
        spread = {"constant": 0.0, "normal": 1e-6}.get(law, 0.1)
        near = RandomLimit(*line, 1e-5, spread, law)
        assert near.log_likelihood(stress, life, runout) == pytest.approx(terms.sum(), abs=1e-4)
    limit = RandomLimit(*line, 80.0, 0.0, "constant").log_likelihood(stress, life, runout)
    for law in ("weibull", "lognormal", "normal"):
        near = RandomLimit(*line, 80.0, 80e-7 if law == "normal" else 1e-7, law)
        assert near.log_likelihood(stress, life, runout) == pytest.approx(limit, rel=1e-5)
    # the nested laws in the order of their likelihoods
    others = {law: fit_random_limit(stress, life, runout, limit_law=law, starts=2)
              for law in LIMIT_LAWS}  # fmt: skip
    assert others["constant"].log_likelihood >= fit.log_likelihood - 1e-3
    assert others["weibull"].log_likelihood >= others["constant"].log_likelihood - 1e-3
    assert [others[law].parameters for law in LIMIT_LAWS] == [5, 5, 5, 4, 3]
    assert others["none"].aic == pytest.approx(6.0 - 2.0 * fit.log_likelihood)


@pytest.mark.parametrize("limit_law, life_law", [("weibull", "lognormal"), ("lognormal", "weibull"),
                                                 ("normal", "lognormal")])  # fmt: skip
def test_the_law_of_a_sample_is_found_again(limit_law, life_law):
    spread = 6.0 if limit_law == "normal" else 0.06
    truth = RandomLimit(19.7, -1.65, 0.3, 90.0, spread, limit_law, life_law)
    stress = np.tile(STRESS, 15)
    life, runout = truth.sample(stress, stop=1e8, seed=5)
    fit = fit_random_limit(stress, life, runout, limit_law=limit_law, life_law=life_law, starts=1)
    assert (fit.failures, fit.runouts) == (int((~runout).sum()), int(runout.sum()))
    assert 20 < fit.runouts < 300
    assert fit.model.limit == pytest.approx(90.0, rel=0.02)
    assert fit.model.spread == pytest.approx(spread, rel=0.15)
    assert fit.model.scatter == pytest.approx(0.3, rel=0.25)
    assert fit.model.slope == pytest.approx(-1.65, rel=0.1)
    assert fit.strength(1e8) == pytest.approx(truth.strength(1e8), rel=0.01)
    # a maximum: above the truth by half a chi-square on five degrees, and above its neighbours
    gain = fit.log_likelihood - truth.log_likelihood(stress, life, runout)
    assert 0.0 <= gain < 0.5 * stats.chi2.ppf(0.999, 5)
    m = fit.model
    for change in ({"intercept": 1e-3}, {"slope": 1e-3}, {"scatter": 0.02}, {"limit": 2e-3},
                   {"spread": 0.02}):  # fmt: skip
        ((name, by),) = change.items()
        for sign in (-1, 1):
            values = {**m.__dict__, name: getattr(m, name) * (1 + sign * by)}
            assert RandomLimit(**values).log_likelihood(stress, life, runout) < fit.log_likelihood


def test_strengths_lives_and_their_moments():
    model = RandomLimit(19.7, -1.65, 0.3, 90.0, 0.06)
    assert model.modulus == pytest.approx(1.0 / 0.06)
    for survival in (0.05, 0.5, 0.95):
        stress = model.strength(1e6, survival)
        assert model.survival(1e6, stress) == pytest.approx(survival, rel=1e-9)
        assert model.life(stress, survival) == pytest.approx(1e6, rel=1e-6)
    assert model.life(80.0) == math.inf  # more than half have their limit over it
    # the strength tends to the fatigue limit at long lives
    assert model.strength(1e30, 0.3) == pytest.approx(model.limit_quantile(0.3), rel=1e-6)
    assert model.limit_quantile(math.exp(-1.0)) == pytest.approx(90.0)
    # its moments are those of its survival, for every law
    grid = np.linspace(1.0, 400.0, 6000)
    for limit_law in LIMIT_LAWS:
        for life_law in ("lognormal", "weibull"):
            limit = 0.0 if limit_law == "none" else 90.0
            spread = {"normal": 5.0, "constant": 0.0, "none": 0.0}.get(limit_law, 0.06)
            each = RandomLimit(19.7, -1.65, 0.3, limit, spread, limit_law, life_law)
            above = each.survival(1e6, grid)
            mean = grid[0] + integrate.trapezoid(above, grid)
            second = grid[0] ** 2 + integrate.trapezoid(2.0 * grid * above, grid)
            expected = (mean, math.sqrt(second - mean**2))
            assert each.strength_moments(1e6) == pytest.approx(expected, rel=2e-3)


def test_the_weakest_link():
    model = RandomLimit(19.7, -1.65, 0.3, 90.0, 0.06)
    one = model.survival(1e6, 105.0)
    assert model.survival(1e6, 105.0, size=4.0) == pytest.approx(one**4)
    assert model.strength(1e6, 0.5**0.25) == pytest.approx(model.strength(1e6, size=4.0))
    # the Weibull limits keep their modulus, their scale by size^(-1/k)
    assert model.strength(1e30, size=10.0) / model.strength(1e30) == pytest.approx(10.0**-0.06)
    # the weakest of whole numbers of links drawn, and the density of its life
    stress = np.full(4000, 112.0)
    life, _ = model.sample(stress, size=5, seed=2)
    for cycles in (3e5, 1e6):
        share = np.mean(life > cycles)
        expected = model.survival(cycles, 112.0, size=5)
        assert share == pytest.approx(expected, abs=4 * math.sqrt(0.25 / 4000))
    step = 1e-5
    ends = [model.survival(1e6 * math.exp(d), 112.0, size=5) for d in (-step, step)]
    density = (ends[0] - ends[1]) / (2 * step)
    assert math.exp(model.log_likelihood([112.0], [1e6], size=5)) == pytest.approx(
        density, rel=1e-5
    )
    # specimens of two sizes fitted together give the model of size 1
    stress = np.tile(STRESS, 6)
    first = model.sample(stress, stop=1e8, seed=1)
    second = model.sample(stress, stop=1e8, size=8, seed=2)
    sizes = np.repeat([1.0, 8.0], stress.size)
    fit = fit_random_limit(np.tile(stress, 2), np.concatenate([first[0], second[0]]),
                           np.concatenate([first[1], second[1]]), size=sizes, starts=1)  # fmt: skip
    assert fit.model.limit == pytest.approx(90.0, rel=0.02)
    assert fit.model.spread == pytest.approx(0.06, rel=0.15)


def test_the_interval_of_a_strength_against_its_closed_form():
    # Basquin's line without run-outs: the line forced through (S, w) has the sum of squares
    # SSR + (a + b x - w)² / h(x), h = 1/n + (x - mean)²/Sxx, and -2 ln of the ratio is n ln of
    # the ratio of the two sums
    rng = np.random.default_rng(8)
    stress = np.repeat([100.0, 130.0, 170.0, 220.0], 5)
    x = np.log(stress)
    y = 45.0 - 6.0 * x + 0.4 * rng.standard_normal(x.size)
    fit = fit_random_limit(stress, np.exp(y), limit_law="none")
    b, a = np.polyfit(x, y, 1)
    n, ssr, sxx = x.size, np.sum((y - a - b * x) ** 2), np.sum((x - x.mean()) ** 2)
    w = math.log(1e7)

    def excess(at):
        h = 1.0 / n + (at - x.mean()) ** 2 / sxx
        return n * math.log1p((a + b * at - w) ** 2 / h / ssr) - stats.chi2.ppf(0.9, 1)

    centre = (w - a) / b
    assert fit.strength(1e7) == pytest.approx(math.exp(centre), rel=1e-5)
    ends = [math.exp(optimize.brentq(excess, centre, centre + d)) for d in (-0.5, 0.5)]
    assert fit.strength_interval(1e7, confidence=0.9) == pytest.approx(ends, rel=1e-3)
    with pytest.raises(ValueError, match="spread"):
        fit.spread_interval()


def test_the_intervals_of_a_sample():
    truth = RandomLimit(19.7, -1.65, 0.3, 90.0, 0.06)
    life, runout = truth.sample(STRESS, stop=1e8, seed=11)
    fit = fit_random_limit(STRESS, life, runout, starts=2)
    low, high = fit.strength_interval(1e8)
    assert low < fit.strength(1e8) < high
    assert low < truth.strength(1e8) < high
    # the likelihood at the best spread for an end of its interval is 1.92 under the maximum
    ends = fit.spread_interval()
    assert ends[0] < fit.model.spread < ends[1]

    def held(theta, spread):
        model = RandomLimit(theta[0], -math.exp(theta[1]), math.exp(theta[2]), theta[3], spread)
        return -model.log_likelihood(STRESS, life, runout)

    m = fit.model
    start = [m.intercept, math.log(-m.slope), math.log(m.scatter), m.limit]
    found = optimize.minimize(held, start, args=(ends[1],), method="Nelder-Mead",
                              options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 1500})  # fmt: skip
    drop = found.fun + fit.log_likelihood
    assert drop == pytest.approx(0.5 * stats.chi2.ppf(0.95, 1), abs=0.02)


def test_samples_are_repeated_and_stopped():
    model = RandomLimit(19.7, -1.65, 0.3, 90.0, 0.06)
    life, runout = model.sample(STRESS, stop=1e7, seed=4)
    again = model.sample(STRESS, stop=1e7, seed=4)
    assert np.array_equal(life, again[0]) and np.array_equal(runout, again[1])
    assert np.all(life[runout] == 1e7) and np.all(life[~runout] <= 1e7)
    endless, unbroken = model.sample(np.full(2000, 90.0), seed=4)
    assert np.all(np.isinf(endless) == unbroken)
    assert unbroken.mean() == pytest.approx(math.exp(-1.0), abs=0.04)


def test_the_staircase_of_dixon_and_mood():
    # 100F 90F 80R 90R 100F 90F 80F 70R 80R: four run-outs, the less frequent, at 80, 90, 70, 80;
    # over 70: n = 1, 2, 1, F = 4, A = 4, B = 6, so 70 + 10 (4/4 + 1/2) = 85, (24 - 16)/16 = 0.5
    stress = [100.0, 90.0, 80.0, 90.0, 100.0, 90.0, 80.0, 70.0, 80.0]
    failed = [True, True, False, False, True, True, True, False, False]
    found = staircase(stress, failed)
    assert (found.count, found.failures, found.step, found.valid) == (4, False, 10.0, True)
    assert found.mean == pytest.approx(85.0)
    assert found.deviation == pytest.approx(16.2 * 0.529)
    # its mirror: the failures are the less frequent
    mirror = staircase([170.0 - s for s in stress], [not f for f in failed])
    assert mirror.failures and mirror.mean == pytest.approx(85.0)
    assert mirror.deviation == pytest.approx(found.deviation)
    # the error is that of the curvature of the likelihood in the mean, its expected value
    z = (np.array(stress) - found.mean) / found.deviation
    p = stats.norm.cdf(z)
    information = np.sum(stats.norm.pdf(z) ** 2 / (p * (1 - p))) / found.deviation**2
    assert found.error == pytest.approx(information**-0.5)
    # levels added step by step, with their round-off
    rough = staircase([s + 1e-13 * (-1) ** k for k, s in enumerate(stress)], failed)
    assert rough.mean == pytest.approx(85.0) and rough.step == pytest.approx(10.0)
    # two levels cannot give the deviation
    narrow = staircase([100.0, 90.0, 100.0, 90.0], [True, False, True, False])
    assert not narrow.valid and narrow.mean == pytest.approx(95.0)
    assert narrow.deviation == pytest.approx(5.3)


def test_wrong_input():
    with pytest.raises(ValueError, match="negative slope"):
        RandomLimit(20.0, 1.7, 0.3, 100.0, 0.1)
    with pytest.raises(ValueError, match="law"):
        RandomLimit(20.0, -1.7, 0.3, 100.0, 0.1, "gamma")
    with pytest.raises(ValueError, match="law"):
        RandomLimit(20.0, -1.7, 0.3, 100.0, 0.1, life_law="normal")
    with pytest.raises(ValueError, match="no limit"):
        RandomLimit(20.0, -1.7, 0.3, 100.0, 0.0, "none")
    with pytest.raises(ValueError, match="no spread"):
        RandomLimit(20.0, -1.7, 0.3, 100.0, 0.1, "constant")
    model = RandomLimit(20.0, -1.7, 0.3, 100.0, 0.1)
    with pytest.raises(ValueError, match="survival"):
        model.strength(1e6, 1.0)
    with pytest.raises(ValueError, match="size"):
        model.log_likelihood([100.0, 110.0], [1e6, 1e6], size=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="whole number"):
        model.sample([100.0], size=1.5)
    with pytest.raises(ValueError, match="three failures"):
        fit_random_limit([100.0, 110.0, 120.0], [1e6, 1e5, 1e7], [False, False, True])
    with pytest.raises(ValueError, match="laws"):
        fit_random_limit([100.0, 110.0, 120.0], [1e6, 1e5, 1e4], limit_law="gamma")
    with pytest.raises(ValueError, match="run-out"):
        staircase([100.0, 90.0], [True, True])
    with pytest.raises(ValueError, match="steps"):
        staircase([100.0, 90.0, 83.0], [True, False, True])
