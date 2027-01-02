"""The tests of printed stayed lattices (:mod:`morphogen.validation.stayed_lattices`, docs/theory.md
§498): their impacts and masses found again, and the loads that need no stay nor fill."""

import numpy as np
import pytest

from morphogen.lattices import Fill
from morphogen.validation import stayed_lattices as sl


def test_the_published_impacts_and_masses():
    prints = [t for t in sl.TESTS if t.year == 2026]
    assert {(t.stay_depth, t.filled) for t in prints} == set(sl.IMPACTS)
    for test in prints:
        found = list(test.footprint().impacts.values())
        assert found == pytest.approx(sl.IMPACTS[test.stay_depth, test.filled], rel=0.011)
        # the mass of the drawing, at the 1.24 g/cm3 of polylactic acid
        assert 1.24e-3 * test.lattice.volume() == pytest.approx(test.mass, rel=0.03)
    with pytest.raises(ValueError, match="no mass"):
        sl.TESTS[0].footprint()


def test_the_fill_and_its_mould():
    soft = sl.fill()
    assert (soft.young, soft.poisson) == (pytest.approx(0.6), 0.2)
    test = next(t for t in sl.TESTS if t.filled)
    volume = test.model(soft=Fill(0.6, 0.2, density=1.0)).masses()[1]  # mm3
    assert 190.0 < 1e6 * test.fill_mass / volume < 230.0  # kg/m3, denser than that of the library
    assert np.mean(sl.FIRST_PEAKS) < 0.95 * test.peak  # its mean is that of the second peaks


def test_the_plain_lattices_and_the_strands():
    yields = {"strength": sl.STRENGTH, "steps": 20}
    peaks = {}
    for test in sl.TESTS:
        if test.stay_depth <= 0.8 and not test.filled:
            peaks[test.year, test.name] = test.model().press(0.5, **yields).peak / test.peak
    for key in ((2024, "cell"), (2024, "plain"), (2026, "plain")):
        assert peaks[key] == pytest.approx(1.0, abs=0.08), key
    assert peaks[2024, "cell, strands"] == pytest.approx(1.17, abs=0.05)
    assert peaks[2024, "strands"] == pytest.approx(1.47, abs=0.08)
