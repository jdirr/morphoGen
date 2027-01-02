"""Folding against crushing (§522): the domain of sections in compression and bending against the
closed forms and the limit analysis, and the folding mechanisms against their work, closed forms and
a column of elastic and plastic fibres followed in large rotations."""

import math

import numpy as np
import pytest
from scipy.optimize import brentq

from morphogen.homogenization.column_collapse import (
    AxialBending,
    column_collapse,
    column_strength,
    folding_height,
    folding_path,
    held_offset,
)
from morphogen.homogenization.limit_analysis import LimitAnalysis, LimitCell, StrengthDomain

STRENGTH = 3.0


def thin(radius=1.0, t=0.01, **options):
    return AxialBending.of_tube(radius + 0.5 * t, radius - 0.5 * t, STRENGTH, **options)


def constant(moment, squash):
    """A moment that hardly depends on the force until the squash load."""
    return AxialBending([0.0, squash * (1.0 - 1e-9), squash], [moment * (1.0 + 1e-9), moment, 0.0])


# -- the section ----------------------------------------------------------------------------


def test_the_section_of_a_tube():
    """N_p = 2π R t σ and M_p = 4 R² t σ for a thin wall, M = M_p cos(π P / 2 N_p); the exact
    plastic moment 4/3 σ (R³ - r³) of a thick one; a rod."""
    t = 0.01
    section = thin(t=t)
    assert section.squash == pytest.approx(2.0 * math.pi * t * STRENGTH, rel=1e-12)
    assert section.bending == pytest.approx(4.0 * t * STRENGTH, rel=1e-4)
    p = np.linspace(-0.95, 0.95, 9) * section.squash
    law = section.bending * np.cos(0.5 * math.pi * p / section.squash)
    assert section.moment(p) == pytest.approx(law, rel=2e-3)
    thick = AxialBending.of_tube(25.0, 15.0, STRENGTH)
    assert thick.bending == pytest.approx(4.0 / 3.0 * STRENGTH * (25.0**3 - 15.0**3), rel=1e-5)
    assert thick.moment(1.01 * thick.squash) == 0.0
    rod = AxialBending.of_tube(2.0, 0.0, STRENGTH)
    assert rod.bending == pytest.approx(4.0 / 3.0 * STRENGTH * 8.0, rel=1e-5)
    assert rod.scaled(2.0).moment(0.0) == pytest.approx(2.0 * rod.bending)


def test_a_wall_weaker_in_tension():
    """A wall that carries half in tension: the neutral line where the two forces are equal."""
    section = thin(tension=0.5 * STRENGTH)
    half = brentq(lambda a: a - 0.5 * (math.pi - a), 0.0, math.pi)  # crushed over 2 a
    assert section.bending == pytest.approx(1.5 * STRENGTH * 0.01 * 2.0 * math.sin(half), rel=1e-4)
    assert -section.forces[0] == pytest.approx(0.5 * section.squash)
    assert section.moments.max() > section.bending  # the largest under some compression


def test_the_domain_of_the_limit_analysis():
    """A square tube of voxels, periodic along its axis: the domain of its limit analysis, exact for
    bending and force together, and the section that is made of it."""
    b = 4
    image = np.ones((b, b, 2), dtype=int)
    image[1:3, 1:3] = 0
    cell = LimitCell.from_image(image, size=(b, b, 1.0), periodic=(False, False, True))
    analysis = LimitAnalysis(cell, {0: None, 1: STRENGTH})
    assert analysis.kind == "beam" and analysis.names == ("N", "M1", "M2", "M3")
    full, core = (b**3 / 4.0, 2.0**3 / 4.0)
    for name, exact in (("N", 12.0), ("M2", full - core), ("M3", full - core)):
        load = analysis.strength({name: 1.0})
        assert load.lower == pytest.approx(STRENGTH * exact, rel=1e-5)
        assert load.upper == pytest.approx(STRENGTH * exact, rel=1e-5)
    torque = analysis.strength({"M1": 1.0})
    # the heap of sand of the square less that of its hole (Nadai 1923), on a coarse mesh
    heap = STRENGTH / math.sqrt(3.0) * (b**3 - 2.0**3) / 3.0
    assert 0.8 * heap < torque.lower < heap < torque.upper < 1.25 * heap
    angles = np.linspace(0.0, math.pi, 9)
    lower = []
    for a in angles:
        direction = np.array([-math.cos(a), math.sin(a) * b])
        load = analysis.strength({"N": direction[0], "M2": direction[1]}, bounds="static")
        lower.append(load.lower * direction)
    section = AxialBending.of_domain(StrengthDomain(("N", "M2"), angles, np.array(lower), None))
    assert section.squash == pytest.approx(12.0 * STRENGTH, rel=1e-5)
    # the neutral line in the walls: y from the middle, 2 y wide walls of 1 on each side
    for y in (0.5, 1.0, 1.5):
        inside = 2.0 * 2.0 * min(y, 1.0) + 2.0 * b * max(y - 1.0, 0.0)
        moment = full - core - (2.0 * min(y, 1.0) ** 2 + b * max(y - 1.0, 0.0) * (1.0 + y))
        # (the section made of a few rays is inside the domain)
        found = section.moment(STRENGTH * inside)
        assert 0.88 * moment * STRENGTH < found <= moment * STRENGTH * (1.0 + 1e-5)


def test_a_bar_with_a_window():
    """A bar cut by a window along a part of its length: what its two legs carry, N = 2 A s and M =
    A s d about the axis across them."""
    image = np.ones((4, 2, 4), dtype=int)
    image[1:3, :, 1:3] = 0
    cell = LimitCell.from_image(image, size=(4.0, 2.0, 8.0), periodic=(False, False, True))
    analysis = LimitAnalysis(cell, {0: None, 1: STRENGTH})
    # M2 about the axis x, across which the legs are 2 deep; M3 about y, the legs 3 apart
    for name, exact in (("N", 4.0), ("M2", 2.0), ("M3", 6.0)):
        load = analysis.strength({name: 1.0})
        assert load.lower == pytest.approx(STRENGTH * exact, rel=1e-4)
        assert STRENGTH * exact * (1.0 - 1e-6) < load.upper < 1.4 * STRENGTH * exact
    # about another point of the section, the force has a moment
    moved = LimitAnalysis(cell, {0: None, 1: STRENGTH}, reference=(1.0, 1.0))
    load = moved.strength({"N": 1.0, "M3": -1.0}, bounds="static")
    assert load.lower == pytest.approx(4.0 * STRENGTH, rel=1e-4)


# -- folding --------------------------------------------------------------------------------


@pytest.mark.parametrize("ends", ["clamped", "pinned", "free"])
def test_the_work_of_the_force_is_that_of_the_hinges(ends):
    section, height = AxialBending.of_tube(25.0, 15.0, STRENGTH), 120.0
    path = folding_path(section, height, ends=ends, points=4000)
    arm, share, turns = {"clamped": (0.5, 2.0, 4.0), "pinned": (0.5, 1.0, 2.0),
                         "free": (1.0, 1.0, 1.0)}[ends]  # fmt: skip
    assert path.forces[0] == section.squash and path.offsets[0] == 0.0
    # at every turn the force and the moment of the hinges are on the domain and in equilibrium
    moments = section.moment(path.forces)
    assert share * moments == pytest.approx(path.forces * arm * height * np.sin(path.angles),
                                            rel=1e-3, abs=1e-6 * moments.max())  # fmt: skip
    # the hinges: n (M dθ + P du), du the shortening of each per radian, normal to the domain
    shrink = (path.shortening - height * (1.0 - np.cos(path.angles))) / turns
    bent = 0.5 * (moments[1:] + moments[:-1]) @ np.diff(path.angles)
    pressed = 0.5 * (path.forces[1:] + path.forces[:-1]) @ np.diff(shrink)
    assert path.work[-1] == pytest.approx(turns * (bent + pressed), rel=2e-3)
    # the first turns are about the edge of the tube
    assert shrink[40] / path.angles[40] == pytest.approx(25.0, rel=0.05)
    assert path.mean_force(path.shortening[-1]) == pytest.approx(
        path.work[-1] / path.shortening[-1])  # fmt: skip


def test_a_moment_that_does_not_depend_on_the_force():
    """P = 4 M / (H sin θ) between clamped ends, and its work 4 M θ; the height 32 M² / (P² δ) from
    which folding costs less than crushing over a stroke δ."""
    moment, height, offset = 7.0, 50.0, 0.01
    path = folding_path(constant(moment, 1e4), height, offset=offset)
    law = 2.0 * moment / (offset + 0.5 * height * np.sin(path.angles))
    assert path.forces == pytest.approx(law, rel=1e-6)
    drop = height * (1.0 - math.cos(1.0))
    assert path.force_at(drop) == pytest.approx(4.0 * moment / (height * math.sin(1.0)), rel=1e-3)
    # a section whose squash load is far above the crushing force
    section, stroke = AxialBending.of_tube(1.01, 0.99, 1.0), 1e-3
    gaps = []
    for share in (0.1, 0.02):
        force = share * section.squash
        law = 32.0 * section.bending**2 / (force**2 * stroke)
        gaps.append(folding_height(section, force, stroke) / law - 1.0)
        pinned = folding_height(section, force, stroke, ends="pinned")
        assert pinned == pytest.approx(0.25 * folding_height(section, force, stroke), rel=1e-2)
    assert abs(gaps[1]) < 0.05 and abs(gaps[1]) < 0.3 * abs(gaps[0])


def _fibre_column(height, radius, young, sides, links=6, fibres=200, hardening=2e-5):
    """An independent column hinged at both ends: half of it, rigid links joined by sections of
    elastic-plastic fibres (a ring of unit area and strength, hardly hardening) in large rotations.
    Its forces and its shortenings at the sideways offsets ``sides`` of its middle, the first that
    of its unloaded axis, by Newton's method on the slopes of the links, the axial strains of the
    sections and the force, the plastic strains of the fibres followed step by step."""
    n, link = links, 0.5 * height / links
    lever = radius * np.cos((np.arange(fibres) + 0.5) * math.pi / fibres)
    bow = sides[0] * np.sin(0.5 * math.pi * np.arange(n + 1) / n)
    first = np.arcsin(np.diff(bow) / link)
    # the turn of each joint: to the next link, and at the middle to the mirror image of the last
    turn = np.eye(n) - np.eye(n, k=1)
    turn[-1, -1] = 2.0
    weight = np.r_[np.ones(n - 1), 0.5]  # the middle section counts for its two halves

    def state(x, held, aside):
        slope, axial, force = x[:n], x[n:-1], x[-1]
        trial = young * (axial[:, None] + (turn @ (slope - first))[:, None] / link * lever - held)
        stress = np.clip(trial, -1.0, 1.0)
        over = trial - stress
        soft = np.where(over == 0.0, young, hardening * young)
        stress = stress + hardening * over
        side = link * np.cumsum(np.sin(slope))
        gap = np.r_[(stress * lever).mean(axis=1) - force * side, stress.mean(axis=1) + force,
                    side[-1] - aside]  # fmt: skip
        k = np.zeros((2 * n + 1, 2 * n + 1))
        both = (soft * lever).mean(axis=1)
        k[:n, :n] = (soft * lever**2).mean(axis=1)[:, None] / link * turn
        k[:n, :n] -= force * link * np.tril(np.ones((n, n))) * np.cos(slope)
        k[n:-1, :n], k[:n, n:-1] = both[:, None] / link * turn, np.diag(both)
        k[n:-1, n:-1] = np.diag(soft.mean(axis=1))
        k[:n, -1], k[n:-1, -1], k[-1, :n] = -side, 1.0, link * np.cos(slope)
        down = 2.0 * link * (np.sum(np.cos(first) - np.cos(slope)) - weight @ axial)
        return gap, k, down, held + (1.0 - hardening) * over / young

    held, x, at, out = np.zeros((n, fibres)), np.r_[first, np.zeros(n), 0.0], sides[0], []
    for aside in sides[1:]:
        step = aside - at
        while at < aside - 1e-12:
            step, y = min(step, aside - at), x
            for _ in range(40):
                gap, k, down, new = state(y, held, at + step)
                if np.abs(gap).max() < 1e-11:
                    break
                y = y - np.linalg.solve(k, gap)
            else:  # fibres that yield and unload in turn: a shorter step
                step *= 0.5
                assert step > 1e-9
                continue
            x, held, at, step = y, new, at + step, 2.0 * step
        out.append((x[-1], down))
    return np.array(out).T


def test_an_elastic_plastic_column_folds_along_the_mechanism():
    """A slightly bent column of stiff elastic-plastic fibres, in large rotations: its strength, and
    the force of the mechanism for its offset and for its shortening."""
    height, offset, young = 20.0, 0.05, 2000.0
    sides = np.r_[offset, offset + np.geomspace(1e-4, 8.0, 60)]
    force, drop = _fibre_column(height, 1.0, young, sides)
    t = 1e-3
    section = AxialBending.of_tube(1.0 + 0.5 * t, 1.0 - 0.5 * t, 1.0 / (2.0 * math.pi * t))
    assert section.squash == pytest.approx(1.0, rel=1e-9)
    path = folding_path(section, height, ends="pinned", offset=offset, points=2000)
    sides = sides[1:]
    formed = sides > 0.1
    law = np.interp(sides[formed], path.offsets, path.forces)
    assert force[formed] == pytest.approx(law, rel=1e-2)
    # the elastic shortening left out, and the force follows that of the mechanism
    later = drop > 0.25
    assert force[later] == pytest.approx(path.force_at(drop[later]), rel=1.5e-2)
    peak = column_strength(section, math.pi**2 * 0.5 * young / height**2, offset, ends="pinned")
    assert force.max() == pytest.approx(peak, rel=1.5e-2)


# -- the choice -----------------------------------------------------------------------------


def test_the_strength_of_a_crooked_column():
    section = thin()
    for critical in (0.3 * section.squash, 4.0 * section.squash, math.inf):
        least = min(critical, section.squash)
        assert column_strength(section, critical, 0.0) == least
        loads = [column_strength(section, critical, w) for w in (1e-6, 0.01, 0.1, 1.0)]
        assert np.all(np.diff(loads) < 0.0) and loads[0] == pytest.approx(least, rel=1e-2)
        # its hinges hold the offset grown by the elastic bending, no more
        w = 0.1 / (1.0 - loads[2] / critical)
        assert held_offset(section, loads[2]) == pytest.approx(w, rel=1e-6)
    # without elastic bending, the force of the folding path at no turn
    path = folding_path(section, 30.0, offset=0.4)
    assert column_strength(section, math.inf, 0.4) == pytest.approx(path.forces[0], rel=1e-6)


def test_the_collapse_of_a_column():
    """Each height is where the work of folding is that of crushing, over a layer or the whole."""
    section, close, layer = AxialBending.of_tube(25.0, 15.0, 5.0), 0.6, 6.0
    force = 0.75 * section.squash
    tall = folding_height(section, force, close * layer)
    low = folding_height(section, force, compression=close)
    for height, stroke in ((tall, close * layer), (low, close * low)):
        path = folding_path(section, height, points=40000)
        assert path.mean_force(stroke) == pytest.approx(force, rel=2e-3)
    assert low < tall and folding_height(section, 0.5 * force, compression=close) > low
    assert folding_height(section, 1.01 * section.squash, close * layer) == 0.0
    assert folding_height(section, force, compression=close, ends="free") < 0.5 * low

    def collapse(height, **options):
        return column_collapse(height, section, force, close, layer_height=layer, **options)

    short = collapse(0.9 * low)
    assert short.mode == "crushing" and short.strength == section.squash
    assert collapse(1.1 * low).mode == "either" and collapse(1.1 * tall).mode == "folding"
    held = held_offset(section, force)
    assert short.held == held == pytest.approx(2.0 * section.moment(force) / force)
    assert collapse(0.9 * low, offset=1.01 * held).mode == "folding"
    slender = column_collapse(low, section, force, close, critical=0.9 * section.squash)
    assert slender.mode == "buckling" and slender.strength == 0.9 * section.squash
    assert "folds above" not in slender.summary()
    assert short.summary()["crushes below"] == low


def test_the_critical_load_of_the_cell():
    """The buckling of the cell, for the height of the column and its ends."""
    from morphogen.homogenization.beam_buckling import beam_buckling
    from test_beam_buckling import SOLID, bar

    buckling = beam_buckling(bar(1.0, 1.0, (1, 1), 1.0, 1), SOLID, half_waves=[5.0, 10.0, 20.0],
                             axis=2, modes=1)  # fmt: skip
    section = AxialBending([0.0, 0.5, 1.0], [0.25, 0.1875, 0.0]).scaled(10.0)  # a square
    found = column_collapse(20.0, section, 5.0, 0.6, critical=buckling)
    assert found.critical == buckling.critical(20.0, "clamped") and found.mode == "buckling"
    pinned = column_collapse(20.0, section, 5.0, 0.6, critical=buckling, ends="pinned")
    assert pinned.critical == pytest.approx(0.25 * found.critical, rel=0.1)


def test_what_a_collapse_needs():
    section = thin()
    for bad in (lambda: AxialBending([0.0, 1.0], [1.0, 0.0]),
                lambda: AxialBending([0.0, 1.0, 2.0], [1.0, 0.1, 0.0]),  # not convex
                lambda: AxialBending([0.0, 1.0, 2.0], [1.0, 0.9, 0.5]),
                lambda: AxialBending([0.5, 1.0, 2.0], [1.0, 0.9, 0.0]),
                lambda: AxialBending.of_tube(1.0, 1.0, 1.0),
                lambda: AxialBending.of_tube(1.0, 0.5, 1.0, points=3),
                lambda: folding_path(section, 1.0, ends="held"),
                lambda: folding_path(section, 1.0, offset=-1.0),
                lambda: folding_path(section, 1.0, angle=2.0),
                lambda: folding_path(section, 1.0, points=3),
                lambda: folding_path(section, 1.0).mean_force(100.0),
                lambda: held_offset(section, 0.0),
                lambda: folding_height(section, 1.0),
                lambda: folding_height(section, 1.0, 1.0, compression=0.5),
                lambda: folding_height(section, 1.0, compression=1.0),
                lambda: column_strength(section, -1.0, 0.0),
                lambda: column_strength(section, 1.0, -1.0),
                lambda: AxialBending.of_domain(StrengthDomain(("N", "M1"), None, None, None)),
                lambda: AxialBending.of_domain(StrengthDomain(("N", "M2"), None, None, None),
                                               bound="middle"),
                lambda: AxialBending.of_domain(StrengthDomain(
                    ("N", "M2"), None, np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.4]]), None)),
                ):  # fmt: skip
        with pytest.raises(ValueError):
            bad()
