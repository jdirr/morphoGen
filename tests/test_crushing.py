"""The measures of crushed absorbers and the comparison of a hybrid with its parts (theory
notes, §458), against closed forms and the published tests of tubes filled with lattices."""

import math

import numpy as np
import pytest

from morphogen.homogenization import (
    Absorber,
    compare_hybrid,
    crush_measures,
    mass_exponent,
    stated_measures,
)
from morphogen.homogenization.crushing import Estimate, filling_compression

# Lv et al. (2027), three tests of each: energies (kJ), peaks (kN), masses (kg), a stroke of
# 180 mm: the printed lattice alone, the carbon and the glass tubes, and the tubes filled
LATTICE = Absorber((1.76, 1.65, 1.72), 0.092, (17.33, 16.98, 17.55), 0.18, "lattice")
CARBON = Absorber((4.90, 4.84, 4.85), 0.091, (60.06, 63.00, 61.70), 0.18, "tube")
GLASS = Absorber((3.36, 3.21, 3.25), 0.109, (38.88, 42.71, 40.29), 0.18, "tube")
IN_CARBON = Absorber((9.02, 7.87, 7.66), 0.183, (101.98, 91.31, 89.57), 0.18, "filled")
IN_GLASS = Absorber((6.44, 5.87, 5.91), 0.201, (59.65, 57.50, 50.66), 0.18, "filled")


def test_measures_of_a_curve():
    """A peak of 5 at 1, a fall to a plateau of 2 from 2 on: energies by hand."""
    u = np.array([0.0, 1.0, 2.0, 10.0])
    f = np.array([0.0, 5.0, 2.0, 2.0])
    m = crush_measures(u, f, mass=0.5, height=12.0, solid_fraction=0.1)
    assert m.energy == pytest.approx(2.5 + 3.5 + 16.0) and m.stroke == 10.0
    assert (m.peak_force, m.peak_stroke) == (5.0, 1.0) == (m.first_peak, m.first_peak_stroke)
    assert m.mean_force == pytest.approx(2.2) and m.force_efficiency == pytest.approx(0.44)
    assert m.energy_per_mass == pytest.approx(44.0) and m.compression == pytest.approx(10 / 12)
    assert not m.warnings and m.values()["compression that fills the box"] == pytest.approx(0.9)
    short = crush_measures(-u, -f, stroke=1.5)  # the signs of a path; a stroke between points
    assert short.energy == pytest.approx(2.5 + 0.5 * (5.0 + 3.5) / 2)
    assert "absorbed energy per mass" not in short.values()
    rising = crush_measures(u, u)
    assert rising.first_peak is None and "first peak" not in rising.values()
    # the largest force is that of the densification, the first peak that of the yield
    late = crush_measures([0, 1, 2, 8, 9], [0, 5, 2, 2, 9])
    assert late.peak_force == 9.0 and late.first_peak == 5.0
    with pytest.raises(ValueError, match="stops at 10"):
        crush_measures(u, f, stroke=11.0)
    with pytest.raises(ValueError, match="positive mass"):
        crush_measures(u, f, mass=0.0)


def test_a_stroke_beyond_the_solid():
    """At the compression ``1 - φ`` the solid fills its box."""
    u, f = np.array([0.0, 9.0]), np.array([1.0, 1.0])
    beyond = crush_measures(u, f, height=10.0, solid_fraction=0.27)
    assert "beyond 0.73" in beyond.warnings[0]
    assert not crush_measures(u, f, stroke=7.0, height=10.0, solid_fraction=0.27).warnings
    assert filling_compression(0.27) == pytest.approx(0.73)
    with pytest.raises(ValueError, match="volume fraction"):
        filling_compression(0.0)
    tested = Absorber.of_curves([(u, f), (u, 1.1 * f)], 0.1, height=10.0, solid_fraction=0.27)
    assert tested.energies == pytest.approx((9.0, 9.9)) and len(tested.warnings) == 1
    assert Absorber.of_curves([(u, f), ([0, 5], [1, 1])], 0.1).stroke == 5.0


def test_the_synergy_of_published_tests():
    """The synergies and the energies at the same mass, by hand from the published tests."""
    found = compare_hybrid(IN_CARBON, [LATTICE, CARBON])
    assert found.synergy.value == pytest.approx(24.55 / 19.72 - 1.0)  # the sums of the tests
    assert 0.06 < found.synergy.error < 0.07 and 2.0 < found.synergy.freedom < 2.2
    assert found.synergy.differs_from_zero() is False  # three tests: 24 % within its interval
    assert found.synergy.differs_from_zero(0.9) is True
    # the tube alone at the mass of the hybrid: more than the hybrid absorbs
    reference = np.mean(CARBON.energies) * 0.183 / 0.091
    assert found.references["tube"] == pytest.approx(reference) and found.best_part == "tube"
    assert found.gain.value == pytest.approx(np.mean(IN_CARBON.energies) / reference - 1.0)
    assert found.gain.value < 0 and abs(found.mass_gap) < 1e-12 and not found.warnings
    glass = compare_hybrid(IN_GLASS, [LATTICE, GLASS])
    assert glass.synergy.value == pytest.approx(0.219, abs=1e-3) and glass.synergy.error < 0.045
    assert glass.synergy.differs_from_zero()
    # the force: its mean over its peak, alone and in the hybrid
    rows = found.rows()
    assert [r["name"] for r in rows] == ["filled", "lattice", "tube"]
    assert rows[2]["mean / peak force"] == pytest.approx(4.8633 / 0.18 / 61.587, rel=1e-3)
    assert "over tube alone at the same mass: -" in found.report()


def test_errors_against_many_draws():
    """The standard errors are those of the ratios over simulated series of tests."""
    rng = np.random.default_rng(3)
    a, b = rng.normal(10.0, 0.4, (20000, 3)), rng.normal(20.0, 0.5, (20000, 3))
    h = rng.normal(36.0, 1.0, (20000, 3))
    drawn = h.mean(axis=1) / (a.mean(axis=1) + b.mean(axis=1)) - 1.0
    parts = [Absorber((9.6, 10, 10.4), 1.0, name="a"), Absorber((19.5, 20, 20.5), 2.0, name="b")]
    one = compare_hybrid(Absorber((35, 36, 37), 3.0), parts)
    assert one.synergy.value == pytest.approx(0.2) == pytest.approx(drawn.mean(), abs=1e-3)
    assert one.synergy.error == pytest.approx(drawn.std(), rel=0.02)
    at_mass = h.mean(axis=1) / (b.mean(axis=1) * 1.5) - 1.0
    assert one.same_mass["b"].error == pytest.approx(at_mass.std(), rel=0.02)


def test_the_exponent_of_the_mass():
    """A power law found again, its error carried to the gain at the same mass."""
    m = np.array([1.0, 2.0, 4.0])
    exact = mass_exponent(m, 3.0 * m**1.31)
    assert exact.value == pytest.approx(1.31) and exact.error < 1e-12 and exact.freedom == 1
    assert mass_exponent(m[:2], m[:2]).error is None
    hybrid, parts = Absorber(30.0, 2.0), [Absorber(10.0, 1.0, name="wall")]
    found = compare_hybrid(hybrid, parts, exponents={"wall": Estimate(1.31, 0.1, 4)})
    ratio = 30.0 / (10.0 * 2.0**1.31)
    assert found.same_mass["wall"].value == pytest.approx(ratio - 1.0)
    assert found.same_mass["wall"].error == pytest.approx(ratio * math.log(2.0) * 0.1)
    assert found.same_mass["wall"].freedom == pytest.approx(4)
    assert found.synergy.error is None and found.synergy.interval() is None
    assert found.synergy.differs_from_zero() is None
    assert found.same_mass["wall"].value < compare_hybrid(hybrid, parts).same_mass["wall"].value
    with pytest.raises(ValueError, match="two masses"):
        mass_exponent([1.0, 1.0], [1.0, 2.0])


def test_what_weakens_a_comparison():
    parts = [Absorber(1.0, 1.0, stroke=1.0, name="a"), Absorber((2.0, 2.1), 1.0, name="b")]
    found = compare_hybrid(Absorber((4.0, 4.1), 2.2, stroke=1.1), parts,
                           energies_in_hybrid={"a": 1.5, "b": 2.46})  # fmt: skip
    assert len(found.warnings) == 3
    assert "same stroke" in found.warnings[0] and found.warnings[1].startswith("a: one test")
    assert "+10.0 %" in found.warnings[2]
    assert found.in_hybrid == pytest.approx({"a": 1.5, "b": 1.2})
    assert "a in the hybrid absorbs 1.50 times" in found.report()
    with pytest.raises(ValueError, match="distinct names"):
        compare_hybrid(parts[0], [parts[1], parts[1]])
    with pytest.raises(ValueError, match="no part named c"):
        compare_hybrid(parts[0], parts, energies_in_hybrid={"c": 1.0})
    with pytest.raises(ValueError, match="positive energies"):
        Absorber((1.0, -1.0), 1.0)


def test_the_undulation_and_the_useful_stroke():
    """The mean distance of the force from its mean, by hand; a stroke read on the curve."""
    u = np.array([0.0, 1.0, 1.0 + 1e-12, 2.0])
    steps = crush_measures(u, [3.0, 3.0, 1.0, 1.0])  # 1 above the mean, then 1 under it
    assert steps.undulation == pytest.approx(0.5)
    assert crush_measures([0, 1], [0, 2]).undulation == pytest.approx(0.5)  # straight through it
    assert crush_measures([0, 1], [2, 2]).undulation == 0.0
    x = np.linspace(0.0, 1.0, 4001)
    wave = crush_measures(x, 1.0 + 0.2 * np.sin(20.0 * np.pi * x))
    assert wave.undulation == pytest.approx(0.4 / np.pi, rel=1e-4)
    assert wave.values()["undulation of the force"] == wave.undulation
    # a peak, a plateau, and the densification from 8 on: E / F is the largest there
    curve = ([0, 1, 2, 8, 9], [0, 5, 2, 2, 9])
    useful = crush_measures(*curve, stroke="densification", height=12.0)
    assert useful.stroke == 8.0 and useful.peak_force == 5.0
    with pytest.raises(ValueError, match="stops before the densification"):
        crush_measures([0, 1, 2, 8], [0, 5, 2, 2], stroke="densification")
    with pytest.raises(ValueError, match="a stroke, or"):
        crush_measures(*curve, stroke="end")


def test_the_measures_of_a_table():
    """Measures completed by their relations, and the lines of a table that do not agree."""
    given = {"stroke": 40.0, "mean force": 2.5, "peak force": 4.0, "mass": 20.0, "height": 80.0}
    found, notes = stated_measures(given, solid_fraction=0.3)
    assert found["absorbed energy"] == 100.0 and found["absorbed energy per mass"] == 5.0
    assert found["mean / peak force"] == 0.625 and found["compression"] == 0.5 and not notes
    back, _ = stated_measures({"compression": 0.5, "height": 80.0, "absorbed energy": 100.0,
                               "mean / peak force": 0.625})  # fmt: skip
    assert back["peak force"] == pytest.approx(4.0) and back["stroke"] == 40.0
    _, notes = stated_measures({**given, "absorbed energy": 110.0})
    assert len(notes) == 1 and "+10.0 % from the mean force times the stroke (100)" in notes[0]
    assert not stated_measures({**given, "absorbed energy": 101.0})[1]
    _, notes = stated_measures({**given, "peak force": 2.0, "stroke": 60.0}, solid_fraction=0.3)
    assert "1.25 times the peak force" in notes[0] and "beyond 0.7" in notes[1]
    for bad in ({"force": 1.0}, {"stroke": -1.0}):
        with pytest.raises(ValueError, match="stated measures"):
            stated_measures(bad)
    with pytest.raises(ValueError, match="tolerance"):
        stated_measures(given, tolerance=0.0)
