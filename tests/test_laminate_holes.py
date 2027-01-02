"""Holes in laminates: the fields of Lekhnitskii and Savin, the strength of Whitney and Nuismer."""

import math

import numpy as np
import pytest

from morphogen.laminates import Laminate, Ply
from morphogen.laminates.failure import mode_ratios, strength_ratio, strength_ratios
from morphogen.laminates.holes import (
    HoledPlate,
    characteristic_distance,
    orthotropic_concentration,
    width_factor,
)

ISOTROPIC = np.array([[1, 0.3, 0], [0.3, 1, 0], [0, 0, 0.35]]) / 0.91
PLY = Ply("carbon", "ud", 0.125, E1=150e3, E2=9e3, G12=5e3, nu12=0.3, G13=5e3, G23=3e3,
          density=1.6e-9, Xt=1500.0, Xc=900.0, Yt=40.0, Yc=150.0, S=70.0)  # fmt: skip


def laminate(*angles):
    return Laminate([(PLY, a) for a in angles], symmetric=True)


def test_kirsch():
    """An isotropic plate pulled along x: Kirsch's closed form, anywhere."""
    rng = np.random.default_rng(0)
    r, th = 1 + 3 * rng.random(60), 2 * math.pi * rng.random(60)
    c, s = np.cos(th), np.sin(th)
    n = HoledPlate(ISOTROPIC, 2.0).resultants(np.column_stack([r * c, r * s]), (1, 0, 0))
    radial = n[:, 0] * c * c + n[:, 1] * s * s + 2 * n[:, 2] * c * s
    hoop = n[:, 0] * s * s + n[:, 1] * c * c - 2 * n[:, 2] * c * s
    shear = (n[:, 1] - n[:, 0]) * c * s + n[:, 2] * (c * c - s * s)
    cos, sin = np.cos(2 * th), np.sin(2 * th)
    exact = (
        0.5 * (1 - 1 / r**2) + 0.5 * (1 - 4 / r**2 + 3 / r**4) * cos,
        0.5 * (1 + 1 / r**2) - 0.5 * (1 + 3 / r**4) * cos,
        -0.5 * (1 + 2 / r**2 - 3 / r**4) * sin,
    )
    for mine, theirs in zip((radial, hoop, shear), exact, strict=True):
        np.testing.assert_allclose(mine, theirs, atol=1e-8)


def test_concentrations():
    """Round holes under a pull, equal pulls and shear: 3, 2, 4; an ellipse: 1 + 2 b / a."""
    round_ = HoledPlate(ISOTROPIC, 2.0)
    assert round_.concentration() == pytest.approx((3.0, 90.0), rel=1e-7)
    assert round_.concentration((1, 1, 0))[0] == pytest.approx(2.0, rel=1e-7)
    assert round_.concentration((0, 0, 1)) == pytest.approx((4.0, 45.0), rel=1e-7)
    assert HoledPlate(ISOTROPIC, 2.0, 6.0).concentration()[0] == pytest.approx(7.0, rel=1e-7)


@pytest.mark.parametrize("angles", [(0,), (90,), (0, 90), (0, 45, -45, 90)])
def test_orthotropic_laminates(angles):
    plate = HoledPlate(laminate(*angles), 5.0)
    s = plate.compliance
    k = orthotropic_concentration(1 / s[0, 0], 1 / s[1, 1], 1 / s[2, 2], -s[0, 1] / s[0, 0])
    assert plate.peak(0.0) == pytest.approx(k, rel=1e-7)


def test_free_edge_and_balance():
    """No force on the edge of a hole in any laminate under any load; the forces of the section
    beside a hole balance the load that the hole interrupts."""
    plate = HoledPlate(laminate(30, 0, -60), 4.0, 2.5)
    angles = np.arange(0.0, 360.0, 7.0)
    t = np.radians(angles)
    normal = np.column_stack([1.25 * np.cos(t), 2.0 * np.sin(t)])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    n = plate.resultants(plate.curve(angles), (1.0, -0.4, 0.6))
    assert np.abs(n[:, 0] * normal[:, 0] + n[:, 2] * normal[:, 1]).max() < 1e-9
    assert np.abs(n[:, 2] * normal[:, 0] + n[:, 1] * normal[:, 1]).max() < 1e-9
    y = np.linspace(1.25, 3.25, 4001)
    line = plate.resultants(np.column_stack([0 * y, y]), (1, 0, 0))[:, 0]
    assert plate.peak(2.0, "average") == pytest.approx(np.trapezoid(line, y) / 2.0, rel=1e-5)
    far = 1e4  # the mean over a long section, its surplus the width of the hole
    assert (plate.peak(far, "average") - 1) * far == pytest.approx(1.25, rel=1e-3)
    assert np.all(np.isnan(plate.resultants([[0.0, 0.0]], (1, 0, 0))))


def test_whitney_nuismer():
    """The closed forms of 1974 for an isotropic plate; small holes weaken less than large ones."""
    for d in (2.0, 10.0):
        hole = HoledPlate(ISOTROPIC, d)
        x1 = 0.5 * d / (0.5 * d + 1.0)
        point = 2 / (2 + x1**2 + 3 * x1**4)
        x2 = 0.5 * d / (0.5 * d + 3.8)
        average = 2 * (1 - x2) / (2 - x2**2 - x2**4)
        assert hole.strength(1.0, 1.0) == pytest.approx(point, rel=1e-7)
        assert hole.strength(1.0, 3.8, "average") == pytest.approx(average, rel=1e-7)
    small, large = (HoledPlate(laminate(0, 45, -45, 90), d).strength(500.0, 1.0) for d in (1, 50))
    assert 500.0 / 3 < large < small < 500.0
    d0 = characteristic_distance(laminate(0, 90), 6.0, 0.5, width=36.0)
    assert HoledPlate(laminate(0, 90), 6.0).strength(1.0, d0, width=36.0) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="characteristic_distance"):
        characteristic_distance(laminate(0, 90), 6.0, 0.05)


def test_finite_width():
    """Howland's concentrations for an isotropic strip, over the stress far from the hole."""
    for q, k in ((0.1, 3.03), (0.2, 3.14), (0.3, 3.36), (0.4, 3.74), (0.5, 4.32)):
        assert 3.0 / width_factor(q) == pytest.approx(k, rel=0.02)


def test_first_ply_around_a_hole():
    """Unidirectional plies pulled along their fibres: at the edge the fibres break first at the
    ligament, by the concentration; at a distance the worst point is off it, in the band of
    fibres that carries the load of those cut; the shear cracks the matrix long before."""
    lam = laminate(0)
    plate = HoledPlate(lam, 6.0)
    load = (lam.thickness, 0, 0)
    edge = plate.ply_failure(load, modes="fibre", criterion="max_stress")
    assert (edge.mode, edge.angle) == ("fibre tension", 90.0)
    assert edge.load_factor == pytest.approx(PLY.Xt / plate.concentration()[0], rel=1e-9)
    fibre = plate.ply_failure(load, 0.5, modes="fibre", criterion="max_stress", angles=720)
    along = plate.resultants(plate.curve(np.arange(0.0, 360.0, 0.5), 0.5), (1, 0, 0))[:, 0]
    assert fibre.load_factor == pytest.approx(PLY.Xt / along.max(), rel=1e-9)
    assert along.max() > 1.05 * plate.peak(0.5) and abs(fibre.place[0]) > 1.0
    assert 3.0 < abs(fibre.place[1]) < 3.5
    first = plate.ply_failure(load, 0.5)
    assert first.load_factor < 0.6 * fibre.load_factor and "fibre" not in first.mode


@pytest.mark.parametrize("criterion", ["max_stress", "hashin", "tsai_wu"])
def test_ratios_by_mode(criterion):
    """The ratios of the modes apart: the least is the strength ratio, one by one."""
    stress = np.random.default_rng(1).standard_normal((40, 3)) * [800.0, 60.0, 40.0]
    stress[:3] = [[0, -10, 0], [10, 0, 0], [-5, 0, 0]]
    each = mode_ratios(PLY, stress, criterion)
    least = np.min(np.stack(list(each.values())), axis=0)
    one = np.array([strength_ratio(PLY, s, criterion=criterion)[0] for s in stress])
    np.testing.assert_allclose(least, one, rtol=1e-9)
    every, modes = strength_ratios(PLY, stress, criterion=criterion)
    np.testing.assert_allclose(every, one, rtol=1e-9)
    assert list(modes) == [strength_ratio(PLY, s, criterion=criterion)[1] for s in stress]
