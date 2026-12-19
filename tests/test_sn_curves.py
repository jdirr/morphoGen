"""S–N curves and their fits (:mod:`morphogen.homogenization.sn_curves`).

Basquin's curve and its inverse, its knee and its endurance limit. The fit that keeps
the run-outs: without them its characteristic life is the one-sided tolerance limit of
the noncentral t exactly; with them, on tests drawn from a known curve and stopped at a
life the curve crosses, it finds the curve again where dropping the run-outs flattens it;
its estimate is the maximum of the censored likelihood; a slope held or given a prior.
ASTM E739 against the least squares of scipy, its band and its test of linearity.
"""

import math

import numpy as np
import pytest
from scipy import optimize, special, stats

from morphogen.homogenization.sn_curves import (
    CHARACTERISTIC,
    REFERENCE,
    SNCurve,
    astm_e739,
    curve_from_config,
    fit_sn,
)

SLOPE, STRENGTH, SCATTER = 8.0, 300.0, 0.25


def _tests(levels, replicates, seed, stop=None):
    """Tests drawn from the curve of :data:`STRENGTH` and :data:`SLOPE` at ``levels``,
    ``replicates`` each, the lives scattered by :data:`SCATTER`, stopped at ``stop``."""
    rng = np.random.default_rng(seed)
    stress = np.repeat(np.asarray(levels, dtype=float), replicates)
    log_life = (math.log10(REFERENCE) + SLOPE * math.log10(STRENGTH) - SLOPE * np.log10(stress)
                + SCATTER * rng.standard_normal(stress.size))  # fmt: skip
    life = 10.0**log_life
    if stop is None:
        return stress, life, np.zeros(stress.size, dtype=bool)
    runout = life > stop
    return stress, np.where(runout, stop, life), runout


def test_curve_its_inverse_and_its_knee():
    curve = SNCurve(STRENGTH, SLOPE)
    lives = np.array([1e3, 1e5, REFERENCE, 1e9])
    assert curve.stress(REFERENCE) == pytest.approx(STRENGTH)
    assert curve.life(curve.stress(lives)) == pytest.approx(lives, rel=1e-12)
    assert curve.stress(1e5) == pytest.approx(STRENGTH * 20.0 ** (1 / SLOPE))
    assert curve.endurance == 0.0 and curve.life(0.0) == math.inf
    # a knee: the endurance limit below which the life is infinite, or a second slope
    flat = SNCurve(STRENGTH, SLOPE, knee=1e7)
    limit = STRENGTH * 0.2 ** (1 / SLOPE)
    assert flat.endurance == pytest.approx(limit)
    assert flat.stress([1e7, 1e8, 1e12]) == pytest.approx([limit] * 3)
    assert flat.life(0.999 * limit) == math.inf and flat.life(1.001 * limit) < 1e7
    falling = SNCurve(STRENGTH, SLOPE, knee=1e7, after=2 * SLOPE - 1)
    assert falling.endurance == 0.0
    assert falling.stress(1e8) == pytest.approx(limit * 10.0 ** (-1 / (2 * SLOPE - 1)))
    assert falling.life(falling.stress(np.array([1e8, 1e10]))) == pytest.approx([1e8, 1e10])
    assert curve.scaled(2.0).stress(1e5) == pytest.approx(2.0 * curve.stress(1e5))
    assert curve_from_config({"strength": 300, "slope": 8, "knee": 1e7}) == flat
    for bad in ({"strength": 300}, {"strength": 300, "slope": 8, "kne": 1}, [300, 8]):
        with pytest.raises(ValueError):
            curve_from_config(bad)
    for args in ((0.0, SLOPE), (STRENGTH, -1.0), (STRENGTH, SLOPE, REFERENCE, None, 5.0)):
        with pytest.raises(ValueError):
            SNCurve(*args)


def test_without_runouts_the_characteristic_life_is_the_tolerance_limit():
    stress, life, _ = _tests([200, 250, 300, 350, 400], 4, seed=1)
    fit = fit_sn(stress, life, draws=40000)
    x, y = np.log10(stress), np.log10(life)
    line = stats.linregress(x, y)
    n = x.size
    s = math.sqrt(np.sum((y - line.intercept - line.slope * x) ** 2) / (n - 2))
    # the maximum of the likelihood: least squares, the scatter on n degrees of freedom
    assert fit.estimate[0] == pytest.approx(line.intercept, rel=1e-6)
    assert fit.estimate[1] == pytest.approx(-line.slope, rel=1e-6)
    assert fit.estimate[2] == pytest.approx(s * math.sqrt((n - 2) / n), rel=1e-5)
    survival, confidence = CHARACTERISTIC
    for level in (220.0, 300.0, 380.0):
        x0 = math.log10(level)
        h = 1.0 / n + (x0 - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2)
        k = math.sqrt(h) * stats.nct.ppf(confidence, n - 2, stats.norm.ppf(survival) / math.sqrt(h))
        exact = line.intercept + line.slope * x0 - k * s
        assert math.log10(fit.life(level, survival, confidence)) == pytest.approx(exact, abs=2e-3)
        # the median: the line of least squares
        assert math.log10(fit.life(level)) == pytest.approx(line.intercept + line.slope * x0,
                                                            abs=2e-3)  # fmt: skip
    # the characteristic curve: parallel to the median, through the characteristic strength
    char = fit.characteristic
    assert char.slope == fit.slope and char.cycles == REFERENCE
    assert fit.life(char.strength, survival, confidence) == pytest.approx(REFERENCE, rel=1e-6)
    assert char.strength < fit.median.strength
    low, high = fit.band(300.0)
    assert low < fit.life(300.0) < high
    wide_low, wide_high = fit.band(300.0, predictive=True)
    assert wide_low < low and wide_high > high


def test_runouts_kept_find_the_curve_again():
    stress, life, runout = _tests([260, 280, 300, 320, 340], 10, seed=3, stop=3e6)
    assert runout.sum() == 16
    kept = fit_sn(stress, life, runout, draws=3000)
    dropped = fit_sn(stress[~runout], life[~runout], draws=3000)
    counted = fit_sn(stress, life, draws=3000)  # the run-outs taken for failures
    assert kept.runouts == runout.sum() and kept.failures == (~runout).sum()
    deviation = float(np.std(kept.draws[:, 1]))
    assert abs(kept.slope - SLOPE) < 2.5 * deviation
    assert dropped.slope < kept.slope and counted.slope < kept.slope
    assert kept.strength() == pytest.approx(STRENGTH, rel=0.03)
    # at the lowest stress, where most tests ran out, the lives are underestimated when
    # the run-outs are dropped or taken for failures, and found again when kept
    truth = REFERENCE * (STRENGTH / 260.0) ** SLOPE
    assert kept.life(260.0) == pytest.approx(truth, rel=0.25)
    assert dropped.life(260.0) < 0.6 * truth and counted.life(260.0) < 0.6 * truth
    # the estimate is the maximum of the censored likelihood
    x, y = np.log10(stress), np.log10(life)

    def loglik(theta):
        a, m, log_s = theta
        z = (y - a + m * x) / math.exp(log_s)
        return np.sum(np.where(runout, special.log_ndtr(-z), -0.5 * z**2 - log_s))

    best = np.array([kept.estimate[0], kept.estimate[1], math.log(kept.estimate[2])])
    gradient = optimize.approx_fprime(best, loglik, 1e-7)
    assert np.abs(gradient).max() < 1e-2
    for delta in np.eye(3) * 1e-3:
        assert loglik(best) >= max(loglik(best + delta), loglik(best - delta))
    # the same draws at each call
    again = fit_sn(stress, life, runout, draws=3000)
    assert np.array_equal(again.draws, kept.draws)


def test_slope_held_or_given_a_prior():
    stress, life, runout = _tests([250, 300], 3, seed=5, stop=1e7)
    held = fit_sn(stress, life, runout, slope=SLOPE)
    assert np.all(held.draws[:, 1] == SLOPE) and held.estimate[1] == SLOPE
    assert held.strength() == pytest.approx(STRENGTH, rel=0.1)
    tight = fit_sn(stress, life, runout, slope_prior=(SLOPE, 0.05))
    assert tight.slope == pytest.approx(SLOPE, abs=0.1)
    free = fit_sn(stress, life, runout)
    assert np.std(free.draws[:, 1]) > 5 * np.std(tight.draws[:, 1])
    with pytest.raises(ValueError, match="not both"):
        fit_sn(stress, life, slope=8.0, slope_prior=(8.0, 1.0))
    with pytest.raises(ValueError, match="three tests"):
        fit_sn([300.0, 300.0, 300.0], [1e5, 2e5, 3e5])
    with pytest.raises(ValueError, match="one run-out flag"):
        fit_sn(stress, life, [True])
    with pytest.raises(ValueError, match="positive"):
        fit_sn([300.0, -1.0, 200.0], [1e5, 2e5, 3e5])


def test_astm_e739():
    stress, life, _ = _tests([200, 250, 300, 350, 400], 4, seed=7)
    runout = np.zeros(stress.size, dtype=bool)
    runout[0] = True  # left out by E739
    result = astm_e739(stress, life, runout)
    x, y = np.log10(stress[1:]), np.log10(life[1:])
    line = stats.linregress(x, y)
    assert result.count == 19 and result.levels == 5
    assert result.replication == pytest.approx(100 * (1 - 5 / 19))
    assert result.intercept == pytest.approx(line.intercept)
    assert result.slope == pytest.approx(line.slope)
    t = stats.t.ppf(0.975, 17)
    assert result.slope_interval[1] - result.slope == pytest.approx(t * line.stderr)
    assert result.intercept - result.intercept_interval[0] == pytest.approx(
        t * line.intercept_stderr
    )
    # the band of the whole line is wider than the interval of the mean at one point
    _, high = result.band(300.0)
    h = 1 / 19 + (math.log10(300) - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2)
    point = t * result.scatter * math.sqrt(h)
    assert math.log10(high / result.life(300.0)) > point
    assert math.log10(high / result.life(300.0)) == pytest.approx(
        math.sqrt(2 * stats.f.ppf(0.95, 2, 17)) * result.scatter * math.sqrt(h)
    )
    assert result.linear is True
    assert result.curve().life(stress[3]) == pytest.approx(result.life(stress[3]))
    # a curved set of tests fails the test of linearity
    curved = 10.0 ** (6.0 + 3.0 * (np.log10(stress) - math.log10(300.0)) ** 2 * 40)
    rng = np.random.default_rng(0)
    curved = curved * 10.0 ** (0.02 * rng.standard_normal(stress.size))
    assert astm_e739(stress, curved).linear is False
    # without replicates the test cannot be made
    assert astm_e739([200.0, 300.0, 400.0], [1e7, 1e6, 1e5]).linear is None
