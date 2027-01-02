"""The test of two fillers together against each alone (`homogenization.hybrid_fillers`): laws
whose additive rule is exact, the intervals of Welch's test, the rate of false claims, the
bounds of the interaction index, the files and the computed hybrids."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy import stats

from morphogen.cli import main
from morphogen.config import load_config
from morphogen.domain import Domain
from morphogen.homogenization.hybrid_fillers import (
    Repeats,
    hybrid_of,
    hybrid_study,
    read_compositions,
    synergy,
)

#: The contents at which the fillers of these laws alone reach 1, and the exponent of both
A, B, POWER = 0.04, 0.10, 3.0


def _law(a, b, index=1.0):
    """A property of which the interaction index of every mixture is ``index``."""
    load = a / A + b / B
    return (load / (index if a > 0 and b > 0 else 1.0)) ** POWER


def _data(hybrid, index=1.0, contents=(0.01, 0.03, 0.06, 0.12, 0.25), noise=None):
    keys = [hybrid, *[(c, 0.0) for c in contents], *[(0.0, c) for c in contents]]
    if noise is None:
        return {k: [_law(*k, index)] * 3 for k in keys}
    return {k: _law(*k, index) * 10.0 ** noise(k) for k in keys}


@pytest.mark.parametrize("index", [0.5, 0.8, 1.0, 1.25])
def test_exact_index_and_gains(index):
    """Power laws, straight lines between logarithms: the index comes back, and the gains at the
    same total content in closed form; the verdicts that follow from them."""
    a, b = 0.02, 0.05
    (found,) = synergy(_data((a, b), index))
    assert found.index.value == pytest.approx(index, rel=1e-9)
    assert found.index.low == pytest.approx(index) and found.index.high == pytest.approx(index)
    for gain, alone in zip(found.gains, ((a + b, 0.0), (0.0, a + b)), strict=True):
        exact = math.log10(_law(a, b, index) / _law(*alone))
        assert gain.value == pytest.approx(exact, abs=1e-12)
        assert gain.low == pytest.approx(exact) and gain.high == pytest.approx(exact)
    # the first filler alone holds 0.07 / 0.04 = 1.75, the hybrid 1 / index
    expected = {0.5: "synergy", 0.8: "better than additive", 1.0: "undetermined",
                1.25: "worse than additive"}  # fmt: skip
    assert found.verdict == expected[index]
    assert found.total == pytest.approx(0.07) and found.verdict in found.text()
    # a resistance: the same test on the inverse values
    inverse = {k: [1.0 / v for v in values] for k, values in _data((a, b), index).items()}
    (other,) = synergy(inverse, better="lower")
    assert other.verdict == found.verdict
    assert other.index.value == pytest.approx(index) and other.gains[0].value == pytest.approx(
        found.gains[0].value
    )


def test_a_hybrid_that_beats_both_fillers_is_better_than_additive():
    """Whatever the increasing curves of the fillers alone: a value above both at the total
    content has an index below 1."""
    rng = np.random.default_rng(0)
    beat = 0
    for _ in range(300):
        contents = np.sort(rng.random(5))
        curves = np.sort(rng.normal(size=(2, 5)), axis=1)
        a, b = rng.uniform(0.0, 0.5, 2)
        data = {(a, b): [rng.normal(0.5)]}
        for c, u, v in zip(contents, *curves, strict=True):
            data[c, 0.0], data[0.0, c] = [u], [v]
        (found,) = synergy(data, log10=True)
        if None not in found.gains and min(g.value for g in found.gains) > 0:
            beat += 1
            assert found.index.value < 1.0
    assert beat > 20


def test_intervals_are_those_of_welch():
    """The gain at a content that was measured: the interval of Welch's test; between two
    contents, the weights of the straight line; means, deviations and numbers of repeats."""
    rng = np.random.default_rng(1)
    h, a, b = rng.normal(1.0, 0.3, 4), rng.normal(0.2, 0.1, 6), rng.normal(0.5, 0.6, 3)
    data = {(1.0, 1.0): 10.0**h, (2.0, 0.0): 10.0**a, (0.0, 2.0): 10.0**b}
    (found,) = synergy(data, level=0.9)
    for gain, x in zip(found.gains, (a, b), strict=True):
        exact = stats.ttest_ind(h, x, equal_var=False).confidence_interval(0.9)
        assert gain.value == pytest.approx(h.mean() - x.mean())
        assert gain.low == pytest.approx(exact.low) and gain.high == pytest.approx(exact.high)
    del data[2.0, 0.0]
    low, high = rng.normal(0.0, 0.1, 5), rng.normal(0.8, 0.1, 5)
    data |= {(1.0, 0.0): 10.0**low, (4.0, 0.0): 10.0**high}
    (found,) = synergy(data)
    middle = h.mean() - 0.5 * (low.mean() + high.mean())
    assert found.gains[0].value == pytest.approx(middle)
    error = math.sqrt(h.var(ddof=1) / 4 + (low.var(ddof=1) + high.var(ddof=1)) / 20)
    assert found.gains[0].high - middle > 1.96 * error
    assert any("between two contents" in note for note in found.notes)

    # a log-normal law: its mean and deviation give back those of its logarithm
    mu, sigma, n = 0.7, 0.5, 5
    mean = math.exp(mu + 0.5 * sigma**2)
    given = Repeats(mean, mean * math.sqrt(math.expm1(sigma**2)), n)
    unit = math.log(10.0)
    (found,) = synergy({(1, 1): given, (2, 0): [1.0, 1.0], (0, 2): [1.0, 1.0]})
    half = stats.t.ppf(0.975, n - 1) * sigma / math.sqrt(n) / unit
    assert found.gains[0].value == pytest.approx(mu / unit)
    assert found.gains[0].high - found.gains[0].value == pytest.approx(half)


def test_rate_of_false_claims():
    """Noisy values: on an additive hybrid, the index is declared below 1 in some 2.5 % of the
    tests, above it in as many; a hybrid level with the better filler alone is called a synergy
    in 2.5 % of them at most; a strong one is found."""
    rng = np.random.default_rng(2)

    def noise(_):
        return rng.normal(0.0, 0.15, 4)

    def verdicts(index, count, hybrid=(0.02, 0.05)):
        return [synergy(_data(hybrid, index, noise=noise))[0] for _ in range(count)]

    additive = verdicts(1.0, 250)
    below = np.mean([t.index.high < 1.0 for t in additive])
    above = np.mean([t.index.low > 1.0 for t in additive])
    assert below < 0.065 and above < 0.065  # (2.5 % and 4 standard errors)
    assert not any(t.verdict == "synergy" for t in additive)
    a, b = 0.02, 0.05
    level = (a / A + b / B) * A / (a + b)  # as good as the first filler alone at this total
    even = [t.verdict == "synergy" for t in verdicts(level, 250)]
    assert np.mean(even) < 0.065
    assert np.mean([t.verdict == "synergy" for t in verdicts(0.35, 20)]) > 0.9


def test_what_is_missing():
    """A filler alone that is missing at the total content: untestable; the fillers alone that
    do not reach the hybrid: a bound of the index; a single value: no interval."""
    hybrid = (1.0, 1.0)
    (found,) = synergy({hybrid: [5.0, 6.0], (1.0, 0.0): [1.0, 1.1]})
    assert found.verdict == "untestable" and found.gains == (None, None) and found.index is None
    (found,) = synergy({hybrid: [5.0, 6.0], (2.0, 0.0): [1.0, 1.1]})
    assert found.verdict == "untestable" and found.gains[0].low > 0
    # both fillers alone at the same total only: 1/2 + 1/2 bounds the index
    values = {hybrid: [50.0, 60.0, 55.0], (2.0, 0.0): [1.0, 1.1, 1.2], (0.0, 2.0): [2.0, 2.1, 2.2]}
    (found,) = synergy(values)
    assert found.verdict == "synergy" and found.index.value == found.index.high == 1.0
    assert any("a bound" in note for note in found.notes)
    assert found.bound == "at most" and "index at most 1 (" in found.text()
    # two repeats: a wide interval of the index, which the gains over both still bound by 1
    few = {hybrid: [50.0, 50.1], (2.0, 0.0): [1.0, 1.1], (0.0, 2.0): [2.0, 2.1]}
    (found,) = synergy(few)
    assert found.verdict == "synergy" and found.index.high <= 1.0
    values[hybrid] = [0.1, 0.11, 0.12]
    (found,) = synergy(values)
    assert found.verdict == "undetermined" and math.isinf(found.index.high)
    assert found.bound == "at least"
    assert found.index.value == pytest.approx(1.0) and found.gains[0].high < 0
    (found,) = synergy({k: v[:1] for k, v in values.items()})
    assert found.verdict == "undetermined" and math.isinf(found.gains[0].low)
    for data, message in (
        ({(1.0, 0.0): [1.0]}, "both fillers"),
        ({hybrid: [-1.0]}, "positive"),
        ({hybrid: []}, "without a value"),
        ({(-1.0, 2.0): [1.0]}, "zero or more"),
    ):
        with pytest.raises(ValueError, match=message):
            synergy(data)
    with pytest.raises(ValueError, match="higher or lower"):
        synergy(values, better="best")


def test_files_and_command_line(tmp_path, capsys):
    """A row per repeat, or means and deviations; decimal commas after a semicolon; the text and
    the JSON of ``morphogen synergy``."""
    path = tmp_path / "values.csv"
    path.write_text("# tests\nplatelets,black,S/m\n3,2,1.0\n3,2,1.4\n5,0,0.01\n5,0,0.02\n0,5,0.1\n"
                    "0,5,0.2\n0,0,1e-12\n")  # fmt: skip
    data, names = read_compositions(path)
    assert names == ("platelets", "black") and data[3.0, 2.0] == [1.0, 1.4]
    assert main(["synergy", str(path)]) == 0
    text = capsys.readouterr().out
    assert "platelets 3 + black 2: " in text and "interaction index" in text
    other = tmp_path / "means.csv"
    other.write_text("a;b;mean;std;n\n3;2;10,5;1;3\n5;0;40;2;3\n0;5;60;2;3\n", encoding="utf-8")
    assert read_compositions(other)[0][3.0, 2.0] == Repeats(10.5, 1.0, 3)
    assert main(["synergy", str(other), "--better", "lower", "--json"]) == 0
    (test,) = json.loads(capsys.readouterr().out)["tests"]
    assert test["verdict"] == "synergy" and test["contents"] == {"a": 3.0, "b": 2.0}
    assert main(["synergy", str(other), "--length", "1"]) != 0
    for content, message in (("a,b,v\n1,2\n", "line 2"), ("a,b\n1,2\n", "three columns"),
                             ("a,b,mean,std,n\n1,1,2,1,3\n1,1,2,1,3\n", "twice")):  # fmt: skip
        path.write_text(content)
        with pytest.raises(ValueError, match=message):
            read_compositions(path)


def test_computed_hybrids(tmp_path, capsys):
    """Half of the spheres called another filler: nothing gained, an index near 1. The same
    study from the configuration of the mixture."""
    spheres = {"shape": "sphere", "diameter": 1.0}
    domain = Domain(size=10.0, periodic=True)
    study = hybrid_study([spheres, spheres], domain, [(0.08, 0.12)], length=0.1,
                         alone=[0.15, 0.2, 0.25], realizations=4)  # fmt: skip
    (test,) = study.tests
    assert study.names == ("sphere 1", "sphere 2") and test.verdict == "undetermined"
    assert all(abs(g.value) < 0.25 for g in test.gains)
    assert test.index.value == pytest.approx(1.0, abs=0.08)
    rows = study.rows()
    assert len(rows) == 7 and all(r["realizations"] == 4 for r in rows)
    each = [r["log10_conductivity"] for r in rows[1:4]]
    assert each[0] < each[1] < each[2]

    path = tmp_path / "hybrid.yaml"
    path.write_text("""model:
  type: granular
  packing: random
  volume_fraction: 0.1
  mixture:
    - {shape: plate, aspect_ratio: 0.1, diameter: 0.5, volume_share: 3}
    - {shape: sphere, diameter: 0.25, volume_share: 2}
domain: {size: 3, periodic: true}
seed: 1
""")
    fillers, contents, options = hybrid_of(load_config(path).model)
    assert contents == pytest.approx((0.06, 0.04)) and fillers[1]["diameter"] == 0.25
    assert options["packing"] == "random" and "volume_fraction" not in options
    command = ["synergy", str(path), "--length", "0.05", "--realizations", "2", "--alone", "0.1"]
    assert main([*command, "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["compositions"]) == 3 and out["tests"][0]["contents"]["plate"] == 0.06
    assert main(command[:2]) != 0  # no tunnelling length
    with pytest.raises(ValueError, match="volume_share"):
        hybrid_of(load_config(path).model.__class__())
