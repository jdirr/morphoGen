"""Fail-safe layouts (``morphogen.lattices.failsafe``, theory notes §464): trusses whose least
volume is known, an independent program with every bar and every loss, and frames."""

import numpy as np
import pytest
from scipy.optimize import linprog

from morphogen.lattices import (
    Hit,
    Limits,
    failsafe_layout,
    fixed,
    force,
    ground_structure,
    load_factor,
    pinned,
    size_struts,
    truss_layout,
    zone_hits,
)
from morphogen.lattices.failsafe import _interior
from morphogen.lattices.layout import GroundStructure, _fixed_dofs, _load_cases, _part_program

WALL = [pinned({"plane": {"x": "min"}})]


def cantilever(nx, ny):
    """A wall, a grid and a unit load down at the middle of the far side."""
    ground = ground_structure((float(nx), float(ny)), (nx, ny))
    return ground, [force({"point": [nx, ny / 2, 0]}, [0, -1.0, 0])]


def hanging(angle):
    """Three bars from a ceiling to a joint at a depth of 1 (a vertical one between two at
    ``angle``), the ceiling held and the joint pulled down by 1."""
    x = np.tan(angle)
    nodes = np.array([[-x, 1.0], [0.0, 1.0], [x, 1.0], [0.0, 0.0]])
    ground = GroundStructure(nodes, np.array([[0, 3], [1, 3], [2, 3]]))
    held = np.zeros((4, 2), dtype=bool)
    held[:3] = True
    load = np.zeros((4, 2))
    load[3, 1] = -1.0
    return ground, held, load


def every_state(ground, held, cases, losses, tension=1.0, compression=1.0):
    """The least volume with every bar and every loss at once: a program written apart, in
    the tensions and compressions of each state (one row per bar and state)."""
    d = ground.dimension
    length = ground.lengths()
    e = ground.directions()
    free = np.flatnonzero(~held.ravel())
    b = np.zeros((ground.n_nodes * d, ground.n_bars))
    for i, (p, q) in enumerate(ground.bars):
        b[d * p : d * p + d, i], b[d * q : d * q + d, i] = -e[i], e[i]
    b = b[free]
    m, n = ground.n_bars, len(free)
    states = [(f, lost) for f in cases for lost in [[], *losses]]
    k = len(states)
    a_eq = np.zeros((k * n, m + 2 * k * m))
    a_ub = np.zeros((k * m, m + 2 * k * m))
    upper = np.full(m + 2 * k * m, np.inf)
    for s, (_, lost) in enumerate(states):
        at = m + 2 * s * m
        a_eq[s * n : (s + 1) * n, at : at + 2 * m] = np.hstack([b, -b])
        rows = np.arange(m)
        a_ub[s * m + rows, rows] = -1.0
        a_ub[s * m + rows, at + rows] = 1 / tension
        a_ub[s * m + rows, at + m + rows] = 1 / compression
        for i in lost:
            upper[[at + i, at + m + i]] = 0.0
    right = np.concatenate([f.ravel()[free] for f, _ in states])
    res = linprog(
        np.r_[length, np.zeros(2 * k * m)], A_eq=a_eq, b_eq=right, A_ub=a_ub,
        b_ub=np.zeros(k * m), bounds=np.column_stack([np.zeros(len(upper)), upper]),
        method="highs",
    )  # fmt: skip
    assert res.status == 0
    return res.fun


@pytest.mark.parametrize("angle", [np.pi / 6, np.pi / 4, 1.2])
def test_three_hanging_bars(angle):
    """Whole, the vertical bar alone carries the load (volume 1); without it the two others
    do (1/cos² θ), and without one of these only the vertical can: both sets are there."""
    ground, held, load = hanging(angle)
    safe = failsafe_layout(ground, held, load)
    assert safe.converged
    assert safe.whole.volume == pytest.approx(1.0, rel=1e-9)
    assert safe.price == pytest.approx(1 + 1 / np.cos(angle) ** 2, rel=1e-7)
    assert safe.bound() == pytest.approx(safe.volume, rel=1e-6)
    assert safe.areas == pytest.approx([0.5 / np.cos(angle), 1, 0.5 / np.cos(angle)], rel=1e-6)
    assert safe.summary()["whole_least_factor"] == 0.0


def test_the_load_that_a_truss_bears():
    """The plastic load of the three bars is the sum of what they bear along the load."""
    ground, held, load = hanging(np.pi / 3)
    a = np.array([0.5, 0.3, 0.5])
    assert load_factor(ground, a, held, load) == pytest.approx(0.3 + 2 * 0.5 * 0.5)
    assert load_factor(ground, a, held, load, tension=2.0) == pytest.approx(1.6)
    assert load_factor(ground, a, held, -load, tension=2.0, compression=0.5) == pytest.approx(0.4)
    gone = np.array([True, False, False])
    assert load_factor(ground, a, held, load, lost=gone) == pytest.approx(0.3)
    assert load_factor(ground, a, held, load, lost=gone | [False, True, False]) == 0.0
    assert load_factor(ground, 100 * a, held, load) == 10.0  # (the ceiling)


@pytest.mark.parametrize("compression", [1.0, 0.4])
@pytest.mark.parametrize("hits", ["bars", "joints"])
def test_against_every_state_at_once(hits, compression):
    """The states and the bars added when they are called for give the least volume of the
    program with all of them."""
    ground, _ = cantilever(3, 2)
    loads = [
        [force({"point": [3, 1, 0]}, [0, -1.0, 0])],
        [force({"point": [3, 1, 0]}, [0.7, 0, 0])],
    ]
    held, cases = _fixed_dofs(ground, WALL), _load_cases(ground, loads)
    if hits == "bars":
        losses = [[i] for i in range(ground.n_bars)]
    else:
        kept = held.any(axis=1) | cases.any(axis=(0, 2))
        losses = [np.flatnonzero((ground.bars == j).any(axis=1)) for j in np.flatnonzero(~kept)]
    least = every_state(ground, held, cases, losses, compression=compression)
    safe = failsafe_layout(ground, WALL, loads, hits=hits, compression=compression)
    assert safe.converged
    assert safe.volume == pytest.approx(least, rel=1e-6)
    assert safe.bound() == pytest.approx(least, rel=1e-6)
    assert safe.bound() <= least * (1 + 1e-9)
    assert safe.price >= 1 - 1e-9 if hits == "joints" else safe.price > 1.05
    # the truss bears every loss, of the bars it does not have too
    for lost in losses:
        gone = np.isin(np.arange(ground.n_bars), lost)
        for f in cases:
            factor = load_factor(ground, safe.areas, held, f, compression=compression, lost=gone)
            assert factor >= 1 - 2e-5


def test_the_states_count_few():
    """Few of the losses enter the program, and a vertex has fewer bars than the middle of
    the optimal trusses, for the same volume."""
    ground, load = cantilever(4, 2)
    safe = failsafe_layout(ground, WALL, load, hits="bars")
    middle = failsafe_layout(ground, WALL, load, hits="bars", vertex=False)
    assert safe.volume == pytest.approx(197 / 9, rel=1e-7)
    assert middle.volume == pytest.approx(safe.volume, rel=1e-6)
    assert len(safe.members()) <= len(middle.members())
    assert len(safe.pairs) < ground.n_bars / 2
    assert safe.whole.volume == pytest.approx(15.0)
    assert np.all(safe.factors >= 1 - 1e-5)
    volumes = [h["volume"] for h in safe.history]
    assert safe.history[-1]["failing"] == 0
    assert volumes[-1] >= volumes[0]


def test_the_interior_point_against_the_general_solver():
    ground, loads = cantilever(4, 3)
    loads = [force({"point": [4, 1, 0]}, [0.2, -1.0, 0])]
    held, cases = _fixed_dofs(ground, WALL), _load_cases(ground, loads)
    lost = np.zeros((12, ground.n_bars), dtype=bool)
    picks = np.random.default_rng(4).choice(ground.n_bars, (12, 15))
    lost[np.arange(12)[:, None], picks] = True
    program = _part_program(ground, held, np.repeat(cases, 12, axis=0), 1.0, 0.6, "highs-ipm", lost)
    bars = np.arange(ground.n_bars)
    own, other = _interior(program, bars), program.solve(bars, central=False)
    assert own["objective"] == pytest.approx(other["objective"], rel=1e-7)
    # its forces balance the loads, within the areas, none in a bar that is lost
    b = program._equilibrium(bars)
    assert np.abs(own["forces"] @ b.T - program.loads).max() < 1e-7
    a = own["areas"] * (1 + 1e-6)
    assert np.all(own["forces"] <= a) and np.all(own["forces"] >= -0.6 * a)
    assert not own["forces"][lost].any()


def test_an_impossible_loss_is_told():
    """Two bars carry the load of a bracket: no other truss of these survives a loss."""
    nodes = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    ground = GroundStructure(nodes, np.array([[0, 2], [1, 2]]))
    held = np.array([[True, True], [True, True], [False, False]])
    load = np.array([[0, 0], [0, 0], [0, -1.0]])
    with pytest.raises(ValueError, match=r"no truss .* without bar"):
        failsafe_layout(ground, held, load)
    alone = failsafe_layout(ground, held, load, hits=[])
    assert alone.converged and alone.price == 1.0


def test_hits_given():
    ground, load = cantilever(4, 2)
    with pytest.raises(ValueError, match="a loaded joint"):
        failsafe_layout(
            ground, WALL, load, hits=[Hit((int(ground.nodes.tolist().index([4.0, 1.0])),), ())]
        )
    with pytest.raises(ValueError, match="indices of the ground"):
        failsafe_layout(ground, WALL, load, hits=[Hit((), (ground.n_bars,))])
    with pytest.raises(ValueError, match="bars, joints"):
        failsafe_layout(ground, WALL, load, hits="struts")
    # a blow of some size takes the bars that pass too: dearer than the loss of a joint
    inner = np.flatnonzero((ground.nodes[:, 0] > 0) & (ground.nodes[:, 0] < 4))
    joints = failsafe_layout(ground, WALL, load, hits=[Hit((int(j),), ()) for j in inner])
    zones = zone_hits(ground.nodes, ground.bars, ground.nodes[inner], 0.3)
    wide = failsafe_layout(ground, WALL, load, hits=zones)
    assert joints.volume == pytest.approx(17.0) and wide.volume > 17.5
    for p, (_, h) in enumerate(wide.pairs):
        if h is not None:
            assert not wide.layout.forces[p, list(h.struts)].any()


def test_zones():
    nodes = np.array([[0.0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0]])
    struts = np.array([[0, 1], [0, 2], [1, 3], [0, 3]])
    hits = zone_hits(nodes, struts, [[1, 0, 0], [0, 0, 0], [9, 9, 9], [1, 1.2, 0]], 0.2)
    assert [(h.joints, h.struts) for h in hits] == [
        ((), (0,)),
        ((0,), (0, 1, 3)),
        ((), (3,)),
    ]
    with pytest.raises(ValueError, match="coordinates"):
        zone_hits(nodes, struts, [[1, 0]], 0.2)


def test_a_slender_frame_stays_above_the_layout():
    """The three hanging bars sized as a frame, rigidly joined, for the loss of any one: a
    little above the volume of the fail-safe truss, by their bending."""
    ground, held, load = hanging(np.pi / 4)
    stress = 1000.0
    safe = failsafe_layout(ground, held, load, tension=stress)
    structure = safe.structure()
    result = size_struts(
        structure,
        [pinned({"plane": {"y": "max"}}), fixed({"plane": {"y": "min"}}, "z")],
        [force({"point": [0, 0, 0]}, [0, -1.0, 0])],
        {"young": 1e6, "poisson": 0.3},
        limits=Limits(stress=stress),
        bounds=(1e-4, 0.1),
        hits="struts",
    )
    assert 1.0 < result.volume / safe.volume < 1.12


def test_whole_layouts_are_unchanged():
    """One case without any loss is the layout of a whole truss."""
    ground, load = cantilever(4, 2)
    layout = truss_layout(ground, WALL, load)
    assert layout.lost is None
    safe = failsafe_layout(ground, WALL, load, hits=[])
    assert safe.volume == layout.volume and safe.price == 1.0
    assert safe.summary()["losses"] == 0
