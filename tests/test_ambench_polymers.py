"""The stiffness of printed polymers from their pores (validation.ambench_polymers)."""

import numpy as np
import pytest

from morphogen.validation.ambench_polymers import (
    BEADS,
    POLYAMIDE,
    POLYCARBONATE,
    PRESSED,
    bead_moduli,
    beads,
    flat_pore_moduli,
)


def test_the_channels_between_beads():
    for shape in ("triangle", "circle"):
        cells, side = beads(shape, points=88)
        assert cells.shape == (88, 51) and side == pytest.approx(BEADS["pitch"] / 88)
        assert np.mean(cells == 0) == pytest.approx(BEADS["porosity"], abs=2e-4)
        assert np.count_nonzero(cells != cells[::-1]) <= 6  # but for ties at its corners
    triangle = beads("triangle", points=88)[0] == 0
    widths = triangle.sum(axis=0)[triangle.any(axis=0)]
    assert np.all(np.diff(widths) >= 0) and widths[-1] > 5 * widths[0]  # points down
    with pytest.raises(ValueError, match="triangle or a circle"):
        beads("square")


def test_the_moduli_of_the_extruded_sheets():
    """Along the beads the rule of mixtures; across them the channels cost more, as much as a
    third to a half of what the tests lose."""
    solid = POLYCARBONATE["moulded"][0]
    along, at45, across = bead_moduli(points=88)
    assert along == pytest.approx((1 - BEADS["porosity"]) * solid, rel=1e-3)
    assert (at45, across) == pytest.approx((2.25, 2.16), abs=0.02)
    assert bead_moduli((90.0,), points=88, shape="circle")[0] > across
    lost = [(solid - found) / (solid - POLYCARBONATE[angle][0])
            for angle, found in ((0, along), (45, at45), (90, across))]  # fmt: skip
    assert lost == pytest.approx([0.27, 0.37, 0.47], abs=0.02)


def test_flat_pores():
    """Spheres: the closed form of Mori and Tanaka; none: the polymer; flat ones: softer across
    the layers than along them."""
    assert flat_pore_moduli(0.0, 0.4) == pytest.approx((PRESSED[0],) * 3)
    young, nu, f = 2.0, 0.3, 0.1
    k, g = young / (3 * (1 - 2 * nu)), young / (2 * (1 + nu))
    bulk = k * (1 - f) / (1 + f * 3 * k / (4 * g))
    shear = g * (1 - f) / (1 + f * 6 * (k + 2 * g) / (9 * k + 8 * g))
    spheres = flat_pore_moduli(f, 1.0, modulus=young, poisson=nu)
    assert spheres == pytest.approx((9 * bulk * shear / (3 * bulk + shear),) * 3, rel=1e-6)
    across, _, along = flat_pore_moduli(0.07, 0.4)
    assert across < flat_pore_moduli(0.07, 1.0)[0] < along < 0.93 * PRESSED[0]


def test_the_sintered_bars_are_stiffer_than_their_pores_allow():
    for bar in POLYAMIDE.values():
        found = flat_pore_moduli(bar.porosity, bar.aspect, (bar.angle,))[0]
        assert found < (1 - bar.porosity) * PRESSED[0] <= bar.modulus[0]
    found = {
        name: flat_pore_moduli(bar.porosity, bar.aspect, (bar.angle,))[0]
        for name, bar in POLYAMIDE.items()
    }
    assert found == pytest.approx({"Z-Y": 1.859, "45": 2.011, "Y-X": 2.154, "Y-Z": 2.169}, abs=2e-3)
