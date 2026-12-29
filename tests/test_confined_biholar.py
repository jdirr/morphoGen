"""The confined biholar sheets of Florijn et al. (2014, 2016) and of Dal & Göktepe (2027)
(:mod:`morphogen.validation.confined_biholar`): the published numbers, the slab in three
dimensions, and a coarse plane model against them."""

import numpy as np
import pytest

from morphogen.validation import confined_biholar as case


def test_published_numbers():
    """The four tests lie in their regimes by the published limits; the first limit of the two
    trends is that of the sheet where they meet; the slab in three dimensions has the
    published regime at its three squeezes."""
    f = case.FLORIJN
    assert [case.published_regime(k) for k in f["tests"]] == list(f["tests"].values())
    assert list(f["limits"]) == sorted(f["limits"])
    at_t = {t: (ex, ey) for t, ex, ey in case.THICKNESS}
    at_chi = {chi: (ex, ey) for chi, ex, ey in case.DIFFERENCE}
    assert at_t[0.15] == at_chi[0.2] == (f["limits"][0], 0.0195)
    assert all(np.diff([row[1] for row in case.THICKNESS]) > 0)
    assert all(np.diff([row[1] for row in case.DIFFERENCE]) < 0)
    for squeeze, rows in case.SOLID.items():
        assert np.all(np.diff([e for e, _ in rows]) > 0)
        assert case.solid_regime(squeeze) == case.published_regime(squeeze)


def test_sheets():
    """The sheets of the two articles: their holes, their rubber, what holds them."""
    a = case.florijn_sheet(h=2.0, across=1.0)
    assert (a.biholar.t, a.biholar.chi) == pytest.approx((0.15, 0.2))
    assert a.biholar.span == pytest.approx(50.5) and a.hold == "arcs"
    assert a.sheet.rubber.plane == "generalized" and a.travel == pytest.approx(50.0)
    b = case.dal_goktepe_sheet(h=2.0, across=1.0)
    assert b.hold == "rods" and b.sheet.rubber.shear == pytest.approx(0.073)
    assert b.biholar.pitch == 10.1


@pytest.mark.slow
def test_against_the_tests():
    """A coarse thin sheet: the limits come before the published ones, a constant shift apart,
    and the four tests moved by it fall in their four regimes."""
    found = case.compare("stress", h=1.5, across=1.0)
    assert -0.03 < found.shift[0] < -0.01
    assert found.shift[1] == pytest.approx(found.shift[0], abs=0.006)
    assert found.limits.strain == pytest.approx(case.FLORIJN["nose"], abs=0.004)
    assert found.agree, found.report()
    assert "limit (i)-(ii)" in found.report()


@pytest.mark.slow
def test_energy_of_the_squeeze():
    """The energy of the squeeze of the thin sheet of Dal & Göktepe, within 4 %."""
    sheet = case.dal_goktepe_sheet(h=1.5, across=1.0)
    for (_, squeeze), energy in case.DAL_GOKTEPE["energies"].items():
        assert sheet.squeezed(squeeze).energy == pytest.approx(energy, rel=0.04)
