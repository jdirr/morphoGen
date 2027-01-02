"""The lattice wingboxes of Sharqi et al. (arXiv:2612.47337): the lattices and the loads rebuilt
against what the paper states, and the designs shipped, checked again."""

import math
from dataclasses import replace

import numpy as np
import pytest

from morphogen.lattices import damage_check
from morphogen.validation import wing_lattices as w


def test_lattices_of_the_paper():
    """The joints, the struts and the joints to hit of the paper; every lattice holds its
    two skins of the same joints, one depth apart."""
    for lattice, name, struts in (
        (w.square_lattice(), "square", 317),
        (w.hexagonal_lattice(), "hexagonal", 531),
        (w.voronoi_lattice(), "voronoi", None),
    ):
        known = w.PUBLISHED[name]
        assert len(lattice.nodes) == known["joints"]
        assert len(lattice.nodes) - lattice.root.sum() == known["hits"]
        assert struts in (None, len(lattice.struts))
    lattices = w.controls()
    for lattice in lattices.values():
        n = lattice.skin
        assert np.allclose(lattice.nodes[:n] - lattice.nodes[n:], [0, 0, w.DEPTH])
        y = lattice.nodes[:, 1]
        assert y.min() == 0 and y.max() == pytest.approx(w.SPAN)
        assert np.array_equal(lattice.root, y == 0)
        assert len(np.unique(np.sort(lattice.struts, axis=1), axis=0)) == len(lattice.struts)
        assert np.bincount(lattice.struts.ravel()).min() >= w.LEAST_STRUTS
    assert lattices["voronoi 0"].lengths.min() >= w.SHORTEST
    # the controls: as many joints, and fewer struts where they are said to be sparse
    size = {k: len(v.nodes) for k, v in lattices.items()}
    assert size["voronoi 0"] == 268 and size["ordered"] == size["ordered, disorder 1"] == 264
    links = {k: v.coordination for k, v in lattices.items()}
    assert links["ordered"] == pytest.approx(links["voronoi 0"], rel=0.05)
    assert links["ordered, sparse"] < 0.85 * links["ordered"]


def test_flight_conditions():
    """Table S4 of the paper: the ranges of speed, load factor and deflection of each line."""
    lines = {}
    for c in w.flight_conditions():
        lines.setdefault(c.line, []).append(c)
    table = {
        "maneuver up": (10, 32.0, 47.0, 5.0, 5.0, 0),
        "maneuver down": (10, 25.8, 47.0, -2.0, -1.0, 0),
        "gust up": (10, 35.0, 47.0, 4.4, 6.0, 0),
        "gust down": (10, 35.0, 47.0, -3.9, -2.4, 0),
        "roll, aileron down": (10, 32.0, 47.0, 3.3, 3.3, 20),
        "roll, aileron up": (10, 32.0, 47.0, 3.3, 3.3, 20),
        "level flight": (1, 35.0, 35.0, 1.0, 1.0, 0),
    }
    assert set(lines) == set(table) and sum(map(len, lines.values())) == 61
    for name, (count, slow, fast, low, high, aileron) in table.items():
        speed = [c.speed for c in lines[name]]
        factor = [c.factor for c in lines[name]]
        assert len(speed) == count
        assert [min(speed), max(speed)] == pytest.approx([slow, fast], abs=0.051)
        assert [min(factor), max(factor)] == pytest.approx([low, high], abs=0.051)
        assert max(abs(c.aileron) for c in lines[name]) == pytest.approx(aileron)
    # the same rate of roll up to the cruising speed, a third of it at the diving speed
    roll = {c.speed: c.aileron * c.speed for c in lines["roll, aileron down"]}
    assert roll[max(roll)] == pytest.approx(roll[min(roll)] / 3)


def test_lift():
    """The slope of the lift of the vortex lattice (the paper: 4.87 per radian) and that of an
    elliptic wing for a slender one; every distribution carries a unit load."""
    assert w.lift_slope() == pytest.approx(w.LIFT_SLOPE, rel=0.006)
    assert w.lift_slope(50) == pytest.approx(w.lift_slope(), rel=0.003)
    eta = (np.arange(4000) + 0.5) / 4000
    for name, share in w.lift_distributions(eta).items():
        assert share.mean() * w.SPAN == pytest.approx(1.0, abs=2e-3), name
        assert share[0] > share[-1] > 0


@pytest.mark.parametrize("build", [w.square_lattice, w.hexagonal_lattice, w.voronoi_lattice])
def test_load_cases(build):
    """Each case holds half the weight times its load factor, and what the aileron adds; the two
    skins share it; every lattice receives the same resultants."""
    lattice = build()
    loads = w.load_cases(lattice)
    conditions = w.flight_conditions()
    assert loads.shape == (183, len(lattice.nodes), 3)
    assert np.allclose(loads[:, : lattice.skin], loads[:, lattice.skin :])
    lift = loads[:, :, 2].sum(axis=1).reshape(61, 3)
    _, _, turned = w.vortex_lattice()
    added = turned.mean() * w.SPAN
    for c, found in zip(conditions, lift, strict=True):
        weight = 0.5 * c.factor * w.MASS * w.GRAVITY
        aileron = c.pressure * math.radians(c.aileron) * added
        assert found == pytest.approx(np.full(3, weight + aileron), rel=2e-3)
    assert np.allclose(loads[:, :, 1], 0)
    # the bending moment at the root of a case without aileron: the load at the
    # centre of the elliptic distribution, 4 / 3π of the span
    root = (loads[0, :, 2] * lattice.nodes[:, 1]).sum() / lift[0, 0]
    assert root == pytest.approx(4 / (3 * math.pi) * w.SPAN, rel=0.02)


def test_whole_design_of_the_square_lattice():
    """The least mass of the square lattice whole, sized here in seconds, is the shipped
    design, and the paper's within 1 %; its stress, its share of the buckling load and its
    deflection (93.5 MPa, 0.512, 77.4 mm), none of which is at its limit, within 2 %."""
    lattice = w.square_lattice()
    found = w.size_wing(lattice)
    shipped = next(d for d in w.designs() if (d.lattice, d.any_joint) == ("square", False))
    assert found.converged
    assert found.mass == pytest.approx(shipped.mass, rel=2e-3)
    assert found.mass == pytest.approx(w.PUBLISHED["square"]["whole"], rel=0.01)
    frame = found.frame
    assert frame.whole.stress.max() == pytest.approx(93.5e6, rel=0.02)
    assert 1 / frame.critical_factor()[0] == pytest.approx(0.512, abs=0.003)
    tip = np.abs(frame.whole.motion[:, lattice.tip, 2]).max()
    assert tip == pytest.approx(77.4e-3, rel=0.02)


def test_designs_as_stored():
    """Each design has a section per strut, its mass, and sections within the bounds and the
    ratio at a joint."""
    lattices = w.controls()
    for d in w.designs():
        lattice = lattices[d.lattice]
        assert len(d.areas) == len(lattice.struts)
        assert lattice.mass(d.areas) == pytest.approx(d.mass, rel=2e-4)
        assert d.areas.min() >= 0.9999 * d.least_area
        assert d.areas.max() <= 1.0001 * w.LARGEST_AREA
        top, least = np.zeros(len(lattice.nodes)), np.full(len(lattice.nodes), np.inf)
        for end in lattice.struts.T:
            np.maximum.at(top, end, d.areas)
            np.minimum.at(least, end, d.areas)
        assert np.max(top / least) <= w.AREA_RATIO * 1.002


def test_the_table_of_the_study():
    """Whole, the square lattice is the lightest of the paper's three; for the loss of any joint
    the disordered lattice pays the least of them, and an ordered one of the same
    connections less still. A least section ten times smaller changes little for the coarse
    lattices and makes the loss dearer for the fine ones, which still pay less."""
    rows = {(r["lattice"], r["least_area"]): r for r in w.study()}
    at = {name: r for (name, least), r in rows.items() if least == w.LEAST_AREA}
    assert at["square"]["whole"] < at["hexagonal"]["whole"] < at["voronoi 0"]["whole"]
    assert at["voronoi 0"]["premium"] < 0.5 * at["square"]["premium"]
    assert at["ordered"]["premium"] < at["voronoi 0"]["premium"]
    assert at["ordered"]["any_joint"] < min(at[k]["any_joint"] for k in ("square", "voronoi 0"))
    for name in ("square", "hexagonal"):
        assert at[name]["whole"] == pytest.approx(w.PUBLISHED[name]["whole"], rel=0.01)
        assert at[name]["any_joint"] == pytest.approx(w.PUBLISHED[name]["any_joint"], rel=0.04)
    moved = [at[k]["premium"] for k in ("ordered", "ordered, disorder 0.5", "ordered, disorder 1")]
    assert moved == sorted(moved) and moved[-1] < min(
        at[f"voronoi {i}"]["premium"] for i in range(3)
    )
    thin = {name: r for (name, least), r in rows.items() if least < w.LEAST_AREA}
    coarse, fine = {"square", "hexagonal"}, {"voronoi 0", "ordered", "square 26 x 4"}
    fine |= {"voronoi 0, sparse", "ordered, sparse"}
    assert set(thin) == coarse | fine
    for group in (at, thin):
        dear = min(group[k]["premium"] for k in coarse)
        assert max(group[k]["premium"] for k in fine) < dear
    for name, row in thin.items():
        assert row["whole"] < at[name]["whole"] and row["any_joint"] < at[name]["any_joint"]
        more = row["premium"] - at[name]["premium"]
        assert 0 < more < 0.1 if name in coarse else 0.09 < more < 0.4
        assert row["at_least_area"] < 0.5 * at[name]["at_least_area"]


def _checked(name, *, least=w.LEAST_AREA, whole_hit=False):
    """The two designs of a lattice at a ``least`` section, by default that of the paper, checked
    anew under the limits aimed at (0.2 % for the rounded sections): both keep them whole, that
    for the loss of any joint after every hit too, and the other not (``whole_hit``)."""
    lattice = w.controls()[name]
    aim = w.wing_limits(lattice)
    limits = replace(
        aim,
        stress=1.002 * aim.stress,
        factor=aim.factor / 1.002,
        displacement=1.002 * aim.displacement,
    )
    both = [d for d in w.designs() if d.lattice == name and math.isclose(d.least_area, least)]
    assert [d.any_joint for d in both] == [False, True]
    for d in both:
        frame = w.wing_frame(lattice, d.areas)
        assert frame.whole.stress.max() <= limits.stress
        assert not len(frame.unstable_cases(frame.whole.force, limits.factor))
        if d.any_joint or whole_hit:
            report = damage_check(
                frame, limits=limits, hits="joints", radius=w.HIT_RADIUS, least=w.LEAST_STRUTS
            )
            assert report.fails.any() != d.any_joint


def test_the_square_designs_checked():
    _checked("square", whole_hit=True)


@pytest.mark.parametrize("name", ["square", "hexagonal"])
def test_the_designs_of_thinner_struts_checked(name):
    _checked(name, least=0.1 * w.LEAST_AREA)


@pytest.mark.slow
@pytest.mark.parametrize("name", [n for n in w.controls() if n != "square"])
def test_the_designs_checked(name):
    _checked(name)
