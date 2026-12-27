"""The stiffness of sintered polyamide 12 from its pores (validation.ambench_polyamide)."""

import pytest

from morphogen.validation.ambench_polyamide import POLYAMIDE, PRESSED, flat_pore_moduli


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
