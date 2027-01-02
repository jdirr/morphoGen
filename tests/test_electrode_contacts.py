"""The resistance of the electrodes apart from that of the material
(`homogenization.electrode_contacts`, `homogenization.repeats`): exact lines, the intervals of a
regression and of Welch's test, their coverage, and what the readings do not tell."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy import stats

from morphogen.cli import main
from morphogen.homogenization.electrode_contacts import electrode_contacts, read_spacings
from morphogen.homogenization.repeats import Repeats, Sample, interval


def test_exact_line():
    """Readings on a line: both parts, the resistivity and the shares in closed form."""
    readings = {length: [3.0 + 2.0 * length] * 2 for length in (1.0, 2.0, 5.0)}
    found = electrode_contacts(readings, section=0.5)
    assert found.contacts.value == pytest.approx(3.0) and found.slope.value == pytest.approx(2.0)
    assert found.resistivity.value == pytest.approx(1.0)
    assert found.conductivity.value == pytest.approx(1.0)
    assert [s.value for s in found.shares] == pytest.approx([3 / 5, 3 / 7, 3 / 13])
    assert not found.notes
    row = found.rows()[1]
    assert row["apparent_resistivity"] == pytest.approx(7.0 * 0.5 / 2.0)
    # what one spacing overstates is the share of the contacts
    assert row["apparent_resistivity"] * (1.0 - row["contacts"]) == pytest.approx(1.0)


def test_intervals():
    """Two spacings: the slope is a difference of two means, with the interval of Welch's test;
    single readings: those of the least squares of a straight line."""
    rng = np.random.default_rng(0)
    a, b = rng.normal(10.0, 0.3, 4), rng.normal(14.0, 1.0, 5)
    found = electrode_contacts({2.0: a, 4.0: b}, level=0.9)
    exact = stats.ttest_ind(b, a, equal_var=False).confidence_interval(0.9)
    assert found.slope.low == pytest.approx(exact.low / 2)
    assert found.slope.high == pytest.approx(exact.high / 2)
    means = {2.0: Repeats(a.mean(), a.std(ddof=1), 4), 4.0: Repeats(b.mean(), b.std(ddof=1), 5)}
    again = electrode_contacts(means, level=0.9)
    assert again.contacts.low == pytest.approx(found.contacts.low)

    x = np.array([1.0, 2.0, 3.0, 5.0, 8.0])
    y = 4.0 + 1.5 * x + rng.normal(0.0, 0.2, 5)
    found = electrode_contacts(dict(zip(x, y, strict=True)))
    fit = stats.linregress(x, y)
    half = stats.t.ppf(0.975, 3)
    assert found.slope.value == pytest.approx(fit.slope)
    assert found.slope.high - found.slope.value == pytest.approx(half * fit.stderr)
    assert found.contacts.value == pytest.approx(fit.intercept)
    assert found.contacts.high - fit.intercept == pytest.approx(half * fit.intercept_stderr)
    assert "single reading" in found.notes[0]
    # some spacings repeated, others not: the least squares of all the readings
    data = {1.0: [5.4, 5.7], 2.0: [7.1], 4.0: [9.8, 10.1, 9.9]}
    fit = stats.linregress([1, 1, 2, 4, 4, 4], [5.4, 5.7, 7.1, 9.8, 10.1, 9.9])
    found = electrode_contacts(data)
    assert found.slope.value == pytest.approx(fit.slope)
    assert found.slope.high - fit.slope == pytest.approx(stats.t.ppf(0.975, 4) * fit.stderr)


def test_coverage():
    """Three readings at each of two spacings, which scatter in proportion to their value: the
    intervals hold the truth in 95 % of the cases or a little more, that of the shares too."""
    rng = np.random.default_rng(1)
    count, inside = 1000, np.zeros(3)
    for k in range(count):
        data = {x: (5.0 + 2.0 * x) * rng.normal(1.0, 0.1, 3) for x in (2.0, 10.0)}
        found = electrode_contacts(data, seed=k)
        for m, (e, truth) in enumerate(
            ((found.contacts, 5.0), (found.slope, 2.0), (found.shares[0], 5 / 9))
        ):
            inside[m] += e.low <= truth <= e.high
    assert np.all(inside / count > 0.935) and np.all(inside[:2] / count < 0.985)


def test_what_the_readings_do_not_tell():
    """Scatter that hides one of the two parts, specimens that differ, negative contacts, points
    off the line, a single reading at two spacings; and what is refused."""
    found = electrode_contacts({2.5: Repeats(36.0, 7.0, 3), 5.0: Repeats(48.3, 16.0, 3)})
    assert found.contacts.value == pytest.approx(23.7) and found.contacts.low < 0
    assert any("resistivity is not determined" in n for n in found.notes)
    assert any("not told apart from zero" in n for n in found.notes)
    found = electrode_contacts({1.0: [10.0, 10.1], 2.0: [5.0, 5.1]}, section=1.0)
    assert any("specimens differ" in n for n in found.notes) and found.conductivity is None
    found = electrode_contacts({1.0: [1.0, 1.01], 2.0: [5.0, 5.01]})
    assert any("negative contacts" in n for n in found.notes)
    found = electrode_contacts({1.0: [1.0, 1.01], 2.0: [2.0, 2.01], 3.0: [4.0, 4.01]})
    assert any("do not lie on a line" in n for n in found.notes)
    found = electrode_contacts({1.0: 2.0, 2.0: 3.0})
    assert found.contacts.value == pytest.approx(1.0) and math.isinf(found.contacts.high)
    assert "no error" in found.notes[0] and "no interval" in found.text()
    for data, message in (({1.0: [1.0]}, "two positive spacings"),
                          ({0.0: [1.0], 1.0: [2.0]}, "two positive spacings"),
                          ({1.0: [-1.0], 2.0: [1.0]}, "positive resistances"),
                          ({1.0: [], 2.0: [1.0]}, "without a value")):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            electrode_contacts(data)
    with pytest.raises(ValueError, match="positive area"):
        electrode_contacts({1.0: 1.0, 2.0: 2.0}, section=0.0)
    with pytest.raises(ValueError, match="Repeats"):
        Repeats(1.0, -1.0, 3)
    assert interval([(2.0, Sample(1.5, 0.0, 2.0))]).high == 3.0


def test_files_and_command_line(tmp_path, capsys):
    """A material per name, or one; the text and the JSON of ``morphogen electrodes``."""
    path = tmp_path / "readings.csv"
    path.write_text("sample;cm;kOhm\nA;2,5;10,0\nA;2,5;10,2\nA;5;15,0\nA;5;15,2\n"
                    "B;2,5;3\nB;5;4\nB;10;6\n")  # fmt: skip
    data = read_spacings(path)
    assert data["A"] == {2.5: [10.0, 10.2], 5.0: [15.0, 15.2]} and set(data) == {"A", "B"}
    assert main(["electrodes", str(path)]) == 0
    text = capsys.readouterr().out
    assert text.startswith("A:\ncontacts: 5.1 (95 %") and "B:\ncontacts: 2 " in text
    path.write_text("spacing,mean,std,n\n2.5,10,1,3\n5,20,1,3\n")
    assert main(["electrodes", str(path), "--section", "0.5", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["resistivity"]["value"] == pytest.approx(2.0)
    path.write_text("spacing,resistance\n2.5,ten\n")
    with pytest.raises(ValueError, match="line 2"):
        read_spacings(path)
