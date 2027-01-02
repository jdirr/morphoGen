"""The analysis of variance of factorial designs and the power laws (theory.md §474). The
reference values are those of statsmodels 0.14 (``anova_lm`` of type III with sum-to-zero
contrasts, classical and HC3, and ``get_influence``)."""

import itertools
import json
import math

import numpy as np
import pytest
from scipy import stats

from morphogen.validation.factorial import factorial_anova, same_exponent, scaling_law

# unequal numbers of specimens of each design
TESTS = {
    ("sheet", "soft"): [12.1, 13.4], ("sheet", "medium"): [18.9, 17.2, 20.3],
    ("sheet", "hard"): [31.0, 28.4], ("network", "soft"): [7.9, 8.8, 8.1],
    ("network", "medium"): [15.2, 13.9], ("network", "hard"): [29.5, 33.1, 30.7],
}  # fmt: skip
TABLE = [{"shape": a, "filler": b, "modulus": v} for (a, b), vs in TESTS.items() for v in vs]


def _table(means, scatter, number, rng):
    """``number`` specimens of each design of the ``means`` (an array of logarithms)."""
    rows = []
    for index in np.ndindex(means.shape):
        rows += [{**{f"f{i}": k for i, k in enumerate(index)},
                  "y": math.exp(means[index] + scatter * rng.normal())}
                 for _ in range(number)]  # fmt: skip
    return rows


@pytest.mark.parametrize("log, covariance, expected", [
    (False, "classical", [(11.35040063, 0.00826963537), (262.5946258, 1.04583492e-8),
                          (7.027340238, 0.01451026381)]),
    (False, "HC3", [(6.666666667, 0.02959989243), (137.849299, 1.775649791e-7),
                    (2.962828993, 0.1026574818)]),
    (True, "classical", [(37.04614753, 0.0001821948303), (319.1003207, 4.409771302e-9),
                         (15.79364852, 0.001138507008)]),
    (True, "HC3", [(20.82860291, 0.001358800965), (193.6397602, 4.009442262e-8),
                   (9.638326429, 0.005789823059)]),
])  # fmt: skip
def test_against_a_reference(log, covariance, expected):
    found = factorial_anova(TABLE, "modulus", ("shape", "filler"), log=log, covariance=covariance)
    assert [t.name for t in found.terms] == ["shape", "filler", "shape:filler"]
    assert found.residual_df == 9 and [t.df for t in found.terms] == [1, 2, 2]
    for term, (f, p) in zip(found.terms, expected, strict=True):
        assert (term.f, term.p) == pytest.approx((f, p), rel=1e-8)
        assert term.adjusted == pytest.approx(min(1, 3 * p), rel=1e-8)  # (three tests)
    squares = [0.1649522062, 2.841661301, 0.1406460504] if log else [21.51111111, 995.3308889,
                                                                     26.63622222]  # fmt: skip
    residual = 0.04007352868 if log else 17.05666667
    assert [t.squares for t in found.terms] == pytest.approx(squares, rel=1e-8)
    assert [t.eta2 for t in found.terms] == pytest.approx([s / (s + residual) for s in squares])
    assert found.r2 == pytest.approx(0.9887379230 if log else 0.9851411547)
    checks = found.checks()
    assert checks["cook"] == pytest.approx(0.2108040662 if log else 0.2972444792)
    assert checks["largest_residual"] == pytest.approx(1.7685249093 if log else 2.0835719891)
    assert checks["specimen"] in ((3,) if log else (5, 6))  # (the two of one design, alike)


def test_one_factor():
    """One factor: the test of scipy, and the comparison of two levels that of Student."""
    groups = {k: TESTS["sheet", k] for k in ("soft", "medium", "hard")}
    data = {
        "filler": [k for k, v in groups.items() for _ in v],
        "e": [e for v in groups.values() for e in v],
    }
    term = factorial_anova(data, "e", "filler").term("filler")
    expected = stats.f_oneway(*groups.values())
    assert (term.f, term.p) == pytest.approx((expected.statistic, expected.pvalue))
    two = {k: np.array(v)[:5] for k, v in data.items()}  # (the first two levels)
    (pair,) = factorial_anova(two, "e", "filler").compare("filler")
    student = stats.ttest_ind(groups["medium"], groups["soft"])
    interval = student.confidence_interval()
    assert (pair.effect, pair.p) == pytest.approx(
        (np.mean(groups["medium"]) - np.mean(groups["soft"]), student.pvalue))  # fmt: skip
    assert (pair.low, pair.high) == pytest.approx((interval.low, interval.high))


def test_balanced_design():
    """As many specimens of each design: the sums of squares add up; four architectures, three
    fillers, four fractions and three specimens leave 96 degrees of freedom."""
    rng = np.random.default_rng(5)
    a, b, c = np.ix_([0.0, -0.1, 0.25, 0.15], [0.0, 0.3, 0.6], [0.0, 0.4, 0.8, 1.1])
    means = 4.0 + a + b + c - 0.3 * b * c
    found = factorial_anova(_table(means, 0.03, 3, rng), "y", ("f0", "f1", "f2"), log=True)
    assert found.residual_df == 96 and len(found.terms) == 7
    total = np.sum((found.response - found.response.mean()) ** 2)
    assert sum(t.squares for t in found.terms) + np.sum(found.residuals**2) == pytest.approx(total)
    # the terms that the means hold, and those that they do not
    assert all(found.term(n).adjusted < 1e-6 for n in ("f0", "f1", "f2", "f2:f1"))
    assert all(found.term(n).adjusted > 0.01 for n in ("f0:f1", "f0:f2", "f0:f1:f2"))
    # the ratios of the fillers at each fraction, inside their simultaneous intervals
    pairs = found.compare("f1", within="f2")
    assert len(pairs) == 12 and "%" in pairs[0].report()
    for pair in pairs:
        k = pair.within["f2"]
        true = math.exp(float(np.mean(means[:, pair.second, k] - means[:, pair.first, k])))
        assert pair.low < true < pair.high
        assert pair.effect == pytest.approx(true, rel=0.06)
    wider = found.compare("f1", within="f2", tests=192)[0]
    assert wider.low < pairs[0].low and wider.adjusted >= pairs[0].adjusted
    # the means of an architecture: the geometric mean of its designs
    first = found.means("f0")[0]
    mine = found.response.reshape(4, -1)[0]
    assert first.mean == pytest.approx(math.exp(mine.mean()))
    assert first.low < first.mean < first.high
    assert "96 residual" in found.report() and "f0:f1:f2" in found.report()


def test_probabilities_without_effect():
    """Without any effect, the probabilities are uniform: one test in twenty is below 5 %."""
    rng = np.random.default_rng(11)
    labels = np.array(list(itertools.product(range(2), range(3), range(4))))
    found = {"classical": [], "HC3": []}
    for _ in range(300):
        data = {"a": labels[:, 0], "b": labels[:, 1], "y": rng.normal(size=len(labels))}
        for kind, values in found.items():
            values.append(factorial_anova(data, "y", ("a", "b"), covariance=kind).term("a:b").p)
    assert stats.kstest(found["classical"], "uniform").pvalue > 0.01
    assert np.mean(np.array(found["classical"]) < 0.05) == pytest.approx(0.05, abs=0.035)
    assert np.mean(np.array(found["HC3"]) < 0.05) < 0.08


def test_scaling_laws():
    x = np.array([0.2, 0.3, 0.4, 0.5])
    exact = scaling_law(x, 1457.0 * x**1.785)
    assert (exact.amplitude, exact.exponent, exact.r2) == pytest.approx((1457.0, 1.785, 1.0))
    assert exact(0.25) == pytest.approx(1457.0 * 0.25**1.785)
    found = scaling_law(x, [85, 158, 294, 425])
    assert (found.amplitude, found.exponent) == pytest.approx((1457.06881, 1.785232452))
    assert found.exponent_interval == pytest.approx((1.4010481865, 2.1694167183))
    assert found.amplitude_interval == pytest.approx((math.exp(6.8394614617),
                                                      math.exp(7.7289026037)))  # fmt: skip
    assert found.r2 == pytest.approx(0.9950217171) and "x^1.785" in found.report()
    # three lattices: their exponents are not shown to differ on four points each
    same = same_exponent({"a": (x, [120, 228, 354, 473]), "b": (x, [85, 158, 294, 425]),
                          "c": (x, [104, 273, 437, 594])})  # fmt: skip
    assert same == pytest.approx({"common": 1.7337052563, "F": 3.2828098911, "p": 0.1088684420})
    far = same_exponent({"a": (x, x**1.0 * [1, 1.01, 0.99, 1]), "b": (x, 3 * x**2)})
    assert far["p"] < 1e-4


def test_refusals():
    for data, factors, options, message in (
        (TABLE, ("shape", "colour"), {}, "no column"),
        (TABLE[:7], ("shape", "filler"), {}, "two levels at least"),
        (TABLE[2:], ("shape", "filler"), {}, "1 designs without a specimen"),
        (TABLE, ("shape", "filler"), {"covariance": "HC1"}, "covariance: one of"),
        (TABLE, ("shape", "filler"), {"interactions": 3}, "interactions: from 1"),
        ([*TABLE, {"shape": "sheet", "filler": "soft", "modulus": -1.0}], ("shape", "filler"),
         {"log": True}, "positive values"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            factorial_anova(data, "modulus", factors, **options)
    one = [{"shape": a, "filler": b, "modulus": v[0]} for (a, b), v in TESTS.items()]
    with pytest.raises(ValueError, match="measures no scatter"):
        factorial_anova(one, "modulus", ("shape", "filler"))
    found = factorial_anova(one, "modulus", ("shape", "filler"), interactions=1)
    assert found.residual_df == 2 and len(found.terms) == 2
    with pytest.raises(ValueError, match="a factor of"):
        found.compare("shape", within="shape")
    with pytest.raises(ValueError, match="three points"):
        scaling_law([0.1, 0.2], [1, 2])


def test_command_line(tmp_path, capsys):
    from morphogen.cli import main

    path = tmp_path / "tests.csv"
    path.write_text("shape,fraction,modulus\n" + "".join(
        f"{shape},{x},{a * x**n * k}\n" for shape, a, n in (("sheet", 900, 1.4), ("net", 700, 2.0))
        for x in (0.2, 0.3, 0.4) for k in (0.98, 1.0, 1.03)), encoding="utf-8")  # fmt: skip
    arguments = ["anova", str(path), "--response", "modulus", "--factors", "shape", "fraction"]
    assert main([*arguments, "--log", "--compare", "shape", "--within", "fraction",
                 "--scaling", "fraction"]) == 0  # fmt: skip
    text = capsys.readouterr().out
    assert "shape:fraction" in text and "fraction 0.2: net against sheet" in text
    assert "sheet: y = " in text and "x^1.400" in text and "x^2.000" in text
    assert main([*arguments, "--log", "--json", "--scaling", "fraction"]) == 0
    found = json.loads(capsys.readouterr().out)
    assert found["terms"][0]["term"] == "shape" and found["residual_df"] == 12
    assert found["scaling"]["net"]["exponent"] == pytest.approx(2.0)
    assert found["same_exponent"]["p"] < 1e-3
