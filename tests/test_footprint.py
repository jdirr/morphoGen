"""The environmental impact of printed parts (:mod:`morphogen.printing.footprint`, docs/theory.md
§497), against the impacts that Panjalipoursangari et al. (2026) publish."""

import numpy as np
import pytest

from morphogen.printing import Footprint, ImpactFactors, compare_footprints, impact_factors
from morphogen.printing.footprint import FACTORS, INDICATORS

GRID = {"GWP": 0.5, "AP": 1e-3}


def test_a_footprint_by_hand():
    part = Footprint("part", {"PLA": (0.010, {"GWP": 0.6, "AP": 7e-3, "other": 1.0})}, time=7200.0,
                     power=100.0, electricity=GRID)  # fmt: skip
    assert part.energy == pytest.approx(0.2)
    assert part.indicators == ["GWP", "AP"]  # those that all the factors have
    assert part.impacts == pytest.approx({"GWP": 0.006 + 0.1, "AP": 7e-5 + 2e-4})
    assert part.contributions["electricity"] == pytest.approx({"GWP": 0.1, "AP": 2e-4})
    assert part.share("electricity") == pytest.approx(0.1 / 0.106)
    same = Footprint("same", {"PLA": (0.010, {"GWP": 0.6})}, energy=0.2, electricity=GRID)
    assert same.impacts["GWP"] == pytest.approx(part.impacts["GWP"])
    text = str(part)
    assert "10 g, 0.2 kWh" in text and "GWP 0.106 kg CO2-eq (PLA 6%, electricity 94%)" in text
    alone = Footprint("material", {"PLA": (0.010, "pla")})
    assert alone.impacts == pytest.approx({k: 0.01 * v for k, v in FACTORS["pla"].values.items()})
    assert set(alone.indicators) == set(INDICATORS)


def test_the_impacts_published():
    """Masses and times of the print files of the paper; the impacts of its figure 12, to the
    rounding of their labels and of the masses."""
    masses, times = (4.92e-3, 6.49e-3, 7.29e-3), (2248.0, 2814.0, 3050.0)
    published = np.array([[3.85e-2, 9.45e-5, 11.47e-6], [4.84e-2, 12.15e-5, 14.98e-6],
                          [5.25e-2, 13.25e-5, 16.38e-6]])  # fmt: skip
    for mass, time, expected in zip(masses, times, published, strict=True):
        part = Footprint("PLA", {"PLA": (mass, "pla")}, time=time, power=80.0,
                         electricity="germany_electricity")  # fmt: skip
        assert list(part.impacts.values()) == pytest.approx(expected, rel=0.01)


def test_parts_beside_a_reference():
    light = Footprint("light", {"PLA": (1.0, {"GWP": 1.0})}, energy=1.0, electricity={"GWP": 3.0})
    heavy = Footprint("heavy", {"PLA": (2.0, {"GWP": 1.0})}, energy=2.0, electricity={"GWP": 3.0})
    better = Footprint("better", {"PLA": (1.5, {"GWP": 1.0})}, energy=1.0, electricity={"GWP": 3.0})
    found = compare_footprints([light, heavy, better], [10.0, 80.0, 50.0], exponent=3.0)
    one, two, three = found.rows
    assert one["ratio"]["GWP"] == one["equal_mass"] == one["equal_impact"]["GWP"] == 1.0
    # the reference made twice as heavy: a better ratio, and no gain at equal mass or impact
    assert two["ratio"]["GWP"] == pytest.approx(4.0)
    assert two["equal_mass"] == pytest.approx(1.0)
    assert two["equal_impact"]["GWP"] == pytest.approx(1.0)
    assert three["equal_mass"] == pytest.approx(5.0 / 1.5**3)
    assert three["impact"]["GWP"] == pytest.approx(4.5 / 4.0)
    assert "over light" in str(found) and "better" in str(found)
    other = compare_footprints([light, heavy], [10.0, 80.0], reference=1)
    assert other.rows[0]["performance"] == pytest.approx(1.0 / 8.0)
    for loads, match in (([1.0], "one performance"), ([1.0, 0.0], "positive")):
        with pytest.raises(ValueError, match=match):
            compare_footprints([light, heavy], loads)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"time": 1.0}, "together"),
        ({"time": 1.0, "power": 1.0, "energy": 1.0}, "or an energy"),
        ({"time": -1.0, "power": 1.0}, "0 or more"),
        ({"energy": -1.0, "electricity": GRID}, "energy of 0"),
        ({"energy": 1.0}, "factors of the electricity"),
        ({"energy": 1.0, "electricity": "pla"}, "per kWh"),
        ({"energy": 1.0, "electricity": {"x": 1.0}}, "no indicator"),
        ({"materials": {"PLA": (-1.0, "pla")}}, "mass of 0"),
        ({"materials": {"PLA": (1.0, "gold")}}, "one of pla"),
        ({"materials": {}}, "at least one"),
    ],
)
def test_what_a_footprint_refuses(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Footprint(**{"name": "part", "materials": {"PLA": (1.0, "pla")}, **kwargs})


def test_the_factors():
    for factors in FACTORS.values():
        assert factors.source and set(factors.values) == set(INDICATORS)
    assert impact_factors("PLA").values["GWP"] == 0.620
    for args in (({}, "kg"), ({"GWP": np.nan}, "kg"), ({"GWP": 1.0}, "litre")):
        with pytest.raises(ValueError, match="impact factors"):
            ImpactFactors(*args)
