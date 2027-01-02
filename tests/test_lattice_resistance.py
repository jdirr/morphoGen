"""Networks of resistors (``morphogen.lattices.resistance``, theory notes §466): closed forms,
Foster's theorem, and every broken strut solved anew."""

import itertools

import numpy as np
import pytest

from morphogen.lattices import Hit, StrutNetwork, lattice_structure
from morphogen.lattices.buckling import StrutFrame

ENDS = ({"plane": {"x": "min"}}, {"plane": {"x": "max"}})
SIDES = ({"plane": {"y": "min"}}, {"plane": {"y": "max"}})


def frame_of(nodes, struts, radii=None):
    """A frame whose struts have the conductance 1 (resistivity 1), or ``π r²/L``."""
    nodes = np.array(nodes, dtype=float)
    struts = np.array(struts)
    length = np.linalg.norm(nodes[struts[:, 0]] - nodes[struts[:, 1]], axis=1)
    radii = np.sqrt(length / np.pi) if radii is None else radii
    return StrutFrame(nodes, struts, radii, 1.0, 0.3, 1.0)


def cube():
    nodes = np.array(list(itertools.product((0, 1), repeat=3)))
    struts = [(a, b) for a, b in itertools.combinations(range(8), 2)
              if np.abs(nodes[a] - nodes[b]).sum() == 1]  # fmt: skip
    return frame_of(nodes, struts)


def tower(seed=0):
    """A random braced tower with unequal struts, and a strut that hangs from it."""
    rng = np.random.default_rng(seed)
    grid = np.array(list(itertools.product(range(3), range(3), range(4))), dtype=float)
    d = np.linalg.norm(grid[:, None] - grid[None], axis=2)
    i, j = np.nonzero(np.triu((d > 0) & (d < 1.5)))
    pick = rng.random(len(i)) < 0.45
    nodes = np.vstack([grid + 0.1 * rng.uniform(-1, 1, grid.shape), [[3.5, 1, 1]]])
    struts = np.vstack([np.c_[i, j][pick], [[30, 36]]])
    return frame_of(nodes, struts, 0.05 * rng.uniform(0.5, 2, len(struts)))


@pytest.mark.parametrize(
    ("joints", "resistance"), [((0, 1), 7 / 12), ((0, 3), 3 / 4), ((0, 7), 5 / 6)]
)
def test_the_cube_of_resistors(joints, resistance):
    """Across an edge, a diagonal of a face and the diagonal of the cube."""
    net = StrutNetwork(cube(), [(joints[:1], joints[1:])])
    assert net.resistance[0] == pytest.approx(resistance, rel=1e-12)
    # Foster: Σ g r is the number of joints less one (the electrodes are single joints)
    assert net.sharing[0].sum() == pytest.approx(7, rel=1e-12)
    # the power of the struts is that of the source
    assert np.sum(net.currents[0] ** 2 / net.conductance) == pytest.approx(resistance, rel=1e-12)


def test_a_plain_bar_and_its_material():
    """Two struts in a row: R = ρ L/A, and the loss of either opens the circuit."""
    frame = frame_of([[0, 0, 0], [2, 0, 0], [5, 0, 0]], [[0, 1], [1, 2]], [0.1, 0.1])
    net = StrutNetwork(frame, {"length": ([0], [2])}, resistivity=3.0)
    assert net.resistance[0] == pytest.approx(3.0 * 5 / (np.pi * 0.01), rel=1e-12)
    assert net.currents[0] == pytest.approx([1, 1])
    assert np.isinf(net.changes).all() and net.bridges.all()
    assert np.isinf(net.without([0])).all()
    coated = StrutNetwork(frame, {"length": ([0], [2])}, resistivity=[1.0, 2.0], areas=0.5)
    assert coated.resistance[0] == pytest.approx(2 / 0.5 + 2 * 3 / 0.5, rel=1e-12)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_every_broken_strut_solved_anew(seed):
    """The change of each strut is that of the network without it, for faces and for single
    joints, bridges and hanging struts included."""
    frame = tower(seed)
    low, high = [0, 12, 24], [3, 15, 27]
    used = np.unique(frame.struts)
    low, high = np.intersect1d(low, used), np.intersect1d(high, used)
    net = StrutNetwork(frame, [(low, high), (ENDS[0], [36]), ([low[0]], [high[-1]])])
    again = np.array([net.without([e]) for e in range(frame.n_struts)]).T
    with np.errstate(invalid="ignore"):
        change = again / net.resistance[:, None] - 1
        gap = np.abs(net.changes - change)
    openings = np.isinf(again)
    assert np.array_equal(np.isinf(net.changes), openings)
    assert gap[~openings].max() < 1e-8
    assert openings[1, -1] and not openings[0, -1]  # the strut that hangs
    assert net.changes[0, -1] == 0.0 and net.bridges[0, -1]
    assert np.all(net.changes >= 0)


def test_currents_balance_at_the_joints():
    frame = tower(1)
    net = StrutNetwork(frame, [([0], [36])])
    at = np.zeros(frame.n_nodes)
    np.add.at(at, frame.struts[:, 0], net.currents[0])
    np.add.at(at, frame.struts[:, 1], -net.currents[0])
    assert at[0] == pytest.approx(1) and at[36] == pytest.approx(-1)
    at[[0, 36]] = 0
    assert np.abs(at).max() < 1e-12
    v = net.potentials[0]
    drop = v[frame.struts[:, 0]] - v[frame.struts[:, 1]]
    assert np.allclose(net.conductance * drop, net.currents[0], equal_nan=False, atol=1e-12)


def test_a_cubic_lattice_between_its_faces():
    """The struts along the current alone carry it, R = ρ L/(16 A) for 4 x 4 columns, and only
    their loss is seen."""
    structure = lattice_structure((6, 3, 3), 1.0, ("cubic",), 0.05)
    net = StrutNetwork(structure, [ENDS], resistivity=2.0)
    assert net.resistance[0] == pytest.approx(2.0 * 6 / (16 * np.pi * 0.05**2), rel=1e-12)
    along = np.abs(np.diff(net.frame.nodes[net.frame.struts, 0], axis=1)).ravel() > 0.5
    assert np.abs(net.currents[0][~along]).max() < 1e-12
    assert np.all(net.changes[0][~along] == 0) and np.all(net.changes[0][along] > 0)
    assert net.summary()["detected"] == int(along.sum())


def test_locating_a_broken_strut():
    """Three pairs of faces see every strut of a braced block, and tell which one broke but
    for its symmetric twins."""
    rng = np.random.default_rng(3)
    structure = lattice_structure((3, 3, 2), 1.0, ("bcc", "cubic"), 0.05)
    frame = StrutNetwork(structure, [ENDS]).frame
    radii = frame.radii * rng.uniform(0.95, 1.05, frame.n_struts)
    frame = StrutFrame(frame.nodes, frame.struts, radii, 1.0, 0.3, 1.0)
    tops = ({"plane": {"z": "min"}}, {"plane": {"z": "max"}})
    net = StrutNetwork(frame, {"x": ENDS, "y": SIDES, "z": tops})
    assert net.names == ["x", "y", "z"]
    one, all_ = StrutNetwork(frame, [ENDS]), net.detected(1e-4)
    assert one.detected(1e-4).sum() < all_.sum()
    for e in np.flatnonzero(all_)[::17]:
        order, miss = net.locate(net.without([int(e)]))
        assert order[0] == e and miss[0] < 1e-9
    order, _ = net.locate(net.resistance)  # nothing broke: struts that none would miss
    assert net.changes[:, order[0]].max() == net.changes.max(axis=0).min()


def test_joints_lost_with_their_struts():
    frame = cube()
    net = StrutNetwork(frame, [([0], [7])])
    assert net.without(Hit((7,)))[0] == np.inf
    # without one joint next to the first, two of its three paths are left
    a = net.without(Hit((1,)))[0]
    struts = [e for e, s in enumerate(frame.struts) if 1 in s]
    assert a == pytest.approx(net.without(struts)[0], rel=1e-12)
    assert a > net.resistance[0]


def test_wrong_arguments():
    frame = cube()
    with pytest.raises(ValueError, match="in common"):
        StrutNetwork(frame, [([0, 1], [1, 2])])
    with pytest.raises(ValueError, match="two selections"):
        StrutNetwork(frame, [[0]])
    with pytest.raises(ValueError, match="indices"):
        StrutNetwork(frame, [([0], [8])])
    with pytest.raises(ValueError, match="resistivity"):
        StrutNetwork(frame, [([0], [7])], resistivity=0.0)
    with pytest.raises(ValueError, match="no joint"):
        StrutNetwork(frame, [([], [7])])
    with pytest.raises(ValueError, match="one per pair"):
        StrutNetwork(frame, [([0], [7])]).locate([1.0, 2.0])


def test_plot():
    ax = StrutNetwork(tower(0), [(ENDS[0], [36])]).plot()
    assert len(ax.collections) == 1
