"""Penrose's rhombi as springs (validation.penrose_springs): the moduli printed by Rieger &
Danescu found again, the closed form of stiff corners on two tilings, by springs and by
beams, and the disks whose border is held."""

import math

import numpy as np
import pytest

from morphogen.design.frames import Framework
from morphogen.domain import Domain
from morphogen.homogenization.frames import Frame
from morphogen.homogenization.networks import frame_stiffness
from morphogen.models.aperiodic import AperiodicTiling, mean_tile
from morphogen.validation.penrose_springs import (
    CORNERS,
    LOWEST,
    PAPER,
    compare,
    corners,
    disk_moduli,
    lame,
    lowest_poisson,
    penrose_moduli,
    spring_stiffness,
    stiff_corners,
)


def test_corners_of_the_rhombi():
    """Four corners per rhombus: as many tiles as vertices, the angles of 36 to 144 degrees of
    the thin and thick rhombi, in the shares of their numbers; a full turn around each node."""
    model = AperiodicTiling(tiling="penrose", radius=0.01, approximant=3)
    p = model.period()
    framework = model.framework(Domain(size=(p[0], p[1], 1.0)), np.random.default_rng(0))[0]
    pairs, starts, opening = corners(framework)
    assert len(pairs) == 4 * framework.n_nodes == 2 * framework.n_bars
    degrees, counts = np.unique(np.rint(np.degrees(opening)), return_counts=True)
    assert degrees.tolist() == [36, 72, 108, 144]
    assert counts[0] == counts[3] and counts[1] == counts[2]
    node = framework.bars[pairs, np.where(starts, 0, 1)]
    assert np.all(node[:, 0] == node[:, 1])
    turn = np.bincount(node[:, 0], weights=opening)
    np.testing.assert_allclose(turn, 2.0 * math.pi)


def test_square_lattice_of_springs():
    """Squares of unit edges: C11 = k1 (the corners do not change), and a shear of the four
    corners of each square, each of angle 90 degrees: C66 = 4 k2 for the springs of
    Kirkwood and Keating and for the joints, over (pi/2)^2 for the relative angles."""
    nodes = [(i, j, 0.0) for i in range(2) for j in range(2)]
    bars, shifts = [], []
    for i in range(2):
        for j in range(2):
            bars += [(2 * i + j, 2 * ((i + 1) % 2) + j), (2 * i + j, 2 * i + (j + 1) % 2)]
            shifts += [((i + 1) // 2, 0, 0), (0, (j + 1) // 2, 0)]
    square = Framework(nodes, bars, shifts, (2, 2, 1.0))
    for law in CORNERS:
        c = spring_stiffness(square, 3.0, 0.2, law)
        shear = 0.8 / (math.pi / 2.0) ** 2 if law == "angular" else 0.8
        np.testing.assert_allclose(c, np.diag([3.0, 3.0, shear]), atol=1e-12)
    with pytest.raises(ValueError, match="one of"):
        spring_stiffness(square, law="springs")


def test_moduli_of_rieger_and_danescu():
    """The Lame moduli of the paper within 4e-4 on the approximant of order 8 (2e-4 on that of
    order 9), and the lowest Poisson's ratio of its figure at the same angle."""
    for law, found in compare(8).items():
        assert found["paper"] == PAPER[law]
        np.testing.assert_allclose(found["computed"], PAPER[law], atol=4e-4)
    for law, (ratio, angle) in LOWEST.items():
        found, where = lowest_poisson(law, 5)
        assert where == angle
        assert found == pytest.approx(ratio, abs=0.007)


@pytest.mark.parametrize(("tiling", "order"), [("penrose", 4), ("ammann_beenker", 3)])
def test_stiff_corners(tiling, order):
    """Corners that keep their angles: a Poisson's ratio of -1/3 and the moduli in closed form
    on both tilings, for both laws of the angle; the same for welded beams that stretch
    far more easily than they bend. The springs of Kirkwood and Keating, which resist the
    lengthening too, have moduli that grow with their stiffness."""
    limit = stiff_corners(tiling, 2.0)
    expected = limit["lambda"], limit["mu"]
    assert limit["poisson"] == pytest.approx(-1.0 / 3.0)
    assert limit["young"] == pytest.approx(4.0 / 3.0 * 2.0 / mean_tile(tiling))
    for law in ("angular", "joint"):
        found = penrose_moduli(order, 2.0, 1e5, law, tiling=tiling)
        np.testing.assert_allclose(found, expected, rtol=3e-3)
    assert penrose_moduli(order, 2.0, 1e5, "keating", tiling=tiling)[1] > 1e3 * limit["mu"]
    model = AperiodicTiling(tiling=tiling, radius=0.01, approximant=order)
    p = model.period()[:2]
    g = model.framework(Domain(size=(*p, 1.0)), np.random.default_rng(0))[0]
    one = np.ones(g.n_bars)
    beams = Frame(g.nodes[:, :2], g.bars, g.shifts[:, :2], np.diag(p), 2.0 * one, 1e5 * one,
                  np.zeros(2), [(np.eye(2), np.zeros(2))], one)  # fmt: skip
    np.testing.assert_allclose(lame(frame_stiffness(beams).stiffness), expected, rtol=3e-3)


def test_soft_edges_need_large_approximants():
    """The springs of Kirkwood and Keating alone, on the tiles of Ammann and Beenker: a motion
    of no mean strain in the infinite tiling has one in its approximants, whose bulk modulus
    is zero. Soft edges hinder it, the softer the larger the approximant."""
    ratios = []
    for order in (2, 3, 4):
        lam, mu = penrose_moduli(order, 0.0, 1.0, tiling="ammann_beenker")
        assert lam + mu == pytest.approx(0.0, abs=1e-9) and mu > 0.5
        lam, mu = penrose_moduli(order, 1e-4, 1.0, tiling="ammann_beenker")
        ratios.append(lam / (lam + 2.0 * mu))
    assert ratios[0] < -0.8 and ratios[0] < ratios[1] < ratios[2]
    assert -0.03 < ratios[2] < 0.0


def test_disks_whose_border_is_held():
    """The disks of the paper: above the infinite tiling, closer as they grow. Without edge
    springs, a dilatation of a disk is free (a ratio of -1) and its shear modulus falls with
    its radius: that of the infinite tiling is zero."""
    small, large = disk_moduli(11.0), disk_moduli(30.0)
    assert small[1] > large[1] > PAPER["keating"][1]
    assert sum(small) > sum(large) > sum(PAPER["keating"])
    sun = disk_moduli(30.0, pattern="sun")
    np.testing.assert_allclose(sun, large, atol=4e-3)
    shear = []
    for radius in (11.0, 44.0):
        lam, mu = disk_moduli(radius, 0.0, 1.0, "angular")
        assert lam + mu == pytest.approx(0.0, abs=1e-9)
        shear.append(mu)
    assert 2.5 < shear[0] / shear[1] < 5.0  # the radius is four times larger
