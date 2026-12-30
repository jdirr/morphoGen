"""A deformed cell taken as a new reference configuration, its pores filled (theory
notes, §432)."""

import logging

import numpy as np
import pytest

from helpers import box_mesh
from morphogen.domain import Domain
from morphogen.homogenization import Material, NonlinearFEProblem, simulate_point
from morphogen.homogenization.behaviours import STATE_P, Plasticity
from morphogen.homogenization.filling import FILLER, SOLID, DeformedCell, Start
from morphogen.homogenization.laws import Hyperelasticity
from morphogen.mesh.conforming import conforming_mesh
from morphogen.mesh.tetra import TetMesh
from morphogen.models import TPMS

METAL = Material(young=1000.0, poisson=0.3, plasticity=Plasticity(10.0, hardening=50.0))
SOFT = Material(hyperelasticity=Hyperelasticity("neo_hookean", {"mu": 1.0}, bulk=20.0))
SHEARS = {"23": 0, "31": 0, "12": 0}


def moved(mesh, state: DeformedCell) -> TetMesh:
    """The mesh of a path at its end, as a mesh of its own."""
    grow = 1.0 + state.strain[:3]
    lower, upper = np.asarray(mesh.lower) * grow, np.asarray(mesh.upper) * grow
    nodes = mesh.nodes + state.displacement
    return TetMesh(nodes, mesh.elements, mesh.phase, tuple(lower), tuple(upper))


@pytest.mark.parametrize("order, integration", [(1, "full"), (2, "bbar")])
def test_a_path_goes_on_from_the_deformed_mesh(order, integration):
    """A heterogeneous cell whose faces keep an affine displacement, loaded to ``F0``, then
    from its deformed mesh by ``F``: the stresses of the path that goes on to ``F F0``
    from the first mesh, ``P' = P F0^T / J0``, to the tolerance of the equilibria. (On
    10-node elements the interior nodes stay on straight edges only for a homogeneous
    solid: that of the second case.)"""
    mesh = box_mesh((3, 3, 3), perturb=0.15, order=order, upper=(1.0, 1.0, 1.0),
                    phase=lambda c: (c[:, 0] > 0.5).astype(int))  # fmt: skip
    materials = {0: METAL, 1: SOFT if order == 1 else METAL}
    options = {"kinematics": "finite", "integration": integration, "newton_tol": 1e-9}
    first = {"33": -0.10, "11": 0.03, "22": 0.02}
    then = {"33": 0.04, "11": -0.01, "22": 0.05}
    f0 = 1.0 + np.array([first[k] for k in ("11", "22", "33")])
    whole = f0 * (1.0 + np.array([then[k] for k in ("11", "22", "33")])) - 1.0
    names = ("11", "22", "33")
    cell = NonlinearFEProblem(mesh, materials, "kubc", **options)
    through = cell.run({"times": [0, 1, 2], "increments": [4, 4],
                        "strain": {k: [0, first[k], w] for k, w in zip(names, whole, strict=True)}
                        | SHEARS})  # fmt: skip
    state = DeformedCell()
    cell.run({"times": [0, 1], "increments": 4, "strain": first | SHEARS}, monitor=state)
    start = Start(state.gradients, state.state, np.ones(len(state.weights), dtype=bool),
                  state.stress)  # fmt: skip
    again = NonlinearFEProblem(moved(mesh, state), materials, "kubc", start=start, **options)
    res = again.run({"times": [0, 1], "increments": 4, "strain": then | SHEARS})
    exact = through.stress[4:] * np.r_[f0, 0, 0, 0] / f0.prod()
    scale = np.abs(exact).max()
    assert np.allclose(res.stress[:, :3], exact[:, :3], atol=1e-7 * scale)
    if order == 2:  # (the means over the volumes of each reference: alike if uniform)
        assert np.allclose(res.plastic, through.plastic[4:], atol=1e-7)
    assert np.allclose(res.cauchy, through.cauchy[4:], atol=1e-7 * scale)
    for phase, found in res.phases.items():
        assert np.allclose(found["cauchy"], through.phases[phase]["cauchy"][4:], atol=1e-6 * scale)
    # held at the stress that it has, the cell stays as it is
    names = {k: state.stress[i] for i, k in enumerate(names)}
    rest = again.run({"times": [0, 1], "increments": 2, "stress": names, "strain": SHEARS})
    assert np.abs(rest.strain).max() < 1e-7


def crushed(mesh, strain=-0.12, bc="periodic", along="11"):
    """A porous cell pressed and let go."""
    state = DeformedCell()
    path = {"times": [0, 1, 1.2], "increments": [6, 2], "strain": {along: [0, strain, None]}}
    if bc == "mixed":
        path["strain"] |= SHEARS
    res = NonlinearFEProblem(mesh, {1: METAL}, bc, kinematics="finite").run(path, monitor=state)
    return state, res


def porous(n=6, order=1):
    """A cubic hole through the middle of a cell, all along the third axis."""
    whole = box_mesh((n, n, 2), upper=(1.0, 1.0, 0.4), order=order)
    centres = whole.nodes[whole.elements[:, :4]].mean(axis=1)
    keep = np.abs(centres[:, :2] - 0.5).max(axis=1) > 1.0 / 3.0
    nodes, elements = np.unique(whole.elements[keep], return_inverse=True)
    return TetMesh(whole.nodes[nodes], elements.reshape(-1, whole.elements.shape[1]),
                   np.ones(int(keep.sum()), dtype=np.int64), whole.lower, whole.upper)  # fmt: skip


@pytest.mark.parametrize("bc", ["periodic", "mixed"])
def test_the_pores_are_filled_and_the_solid_goes_on(bc):
    """The volumes, the state carried over, the equilibrium of the cell at rest, and the
    response of a filler far softer than the solid: that of the empty cell that goes on."""
    mesh = porous(order=2)
    state, res = crushed(mesh, bc=bc)
    assert np.allclose(state.stress, 0.0, atol=1e-4)
    assert state.strain[0] < -0.08 and np.allclose(state.box / mesh.size, 1 + res.strain[-1, :3])
    both = state.filled(size=0.25, resolution=32)
    assert isinstance(both.mesh, TetMesh) and set(np.unique(both.mesh.phase)) == {FILLER, SOLID}
    assert np.allclose(both.mesh.size, state.box)
    assert both.deformed_fraction == pytest.approx(state.fraction)
    assert both.fraction == pytest.approx(state.fraction, rel=0.01)
    assert np.abs(both.mesh.volumes()).sum() == pytest.approx(np.prod(state.box), rel=1e-9)
    carried = both.start.state[both.start.carried]
    assert (
        0 < carried[:, STATE_P].max() <= state.state[:, STATE_P].max()
        and not both.start.carried.all()
    )
    faint = Material(young=0.01, poisson=0.2)
    composite = NonlinearFEProblem(both.mesh, {SOLID: METAL, FILLER: faint}, bc, start=both.start,
                                   kinematics="finite")  # fmt: skip
    free = {} if bc == "periodic" else SHEARS
    again = composite.run({"times": [0, 0.1, 1], "increments": [1, 3],
                           "strain": {"11": [0, None, -0.03]} | free})  # fmt: skip
    weights = np.repeat(np.abs(both.mesh.volumes()), 4)
    p = weights[both.start.carried] @ carried[:, STATE_P] / weights.sum()
    assert again.plastic[0] == pytest.approx(p, rel=1e-9)
    assert abs(again.strain[1, 0]) < 3e-3  # (what the transfer had left out of balance)
    # the empty cell pressed further by the same share
    reach = (1.0 + res.strain[-1, 0]) * (1.0 - 0.03) - 1.0
    on = {"times": [0, 1, 1.2, 2.2], "increments": [6, 2, 3],
          "strain": {"11": [0, -0.12, None, reach]} | free}  # fmt: skip
    empty = NonlinearFEProblem(mesh, {1: METAL}, bc, kinematics="finite").run(on)
    assert again.cauchy[-1, 0] == pytest.approx(empty.cauchy[-1, 0], rel=0.05)
    # the annealed solid, at rest in its new shape, has lost its hardening
    anew = state.filled(size=0.25, resolution=32, history=False)
    assert anew.start is None
    rest = NonlinearFEProblem(anew.mesh, {SOLID: METAL, FILLER: faint}, bc, kinematics="finite")
    fresh = rest.run({"times": [0, 1], "increments": 3, "strain": {"11": -0.03} | free})
    assert abs(fresh.cauchy[-1, 0]) < 0.95 * abs(again.cauchy[-1, 0])


def test_a_solid_free_of_stress_starts():
    """Walls along the loading deform evenly and unload to no stress at all: the first
    residuals of the filled cell are round-off."""
    state, _ = crushed(porous(), along="33")
    both = state.filled(size=0.2, resolution=32)
    cell = NonlinearFEProblem(both.mesh, {SOLID: METAL, FILLER: SOFT}, "periodic", start=both.start,
                              kinematics="finite", integration="bbar")  # fmt: skip
    path = {"times": [0, 0.1, 1], "increments": [1, 3], "strain": {"33": [0, None, -0.02]}}
    res = cell.run(path)
    assert np.abs(res.strain[1]).max() < 1e-6 and res.stress[-1, 2] < -1.0


def test_a_cell_filled_with_its_own_solid_is_whole():
    """Filled with the material of the solid, both at rest: the homogeneous solid."""
    state, _ = crushed(porous())
    both = state.filled(size=0.2, resolution=32, history=False, order=1)
    path = {"times": [0, 1], "increments": 5, "strain": {"33": -0.05}}
    res = NonlinearFEProblem(both.mesh, {SOLID: METAL, FILLER: METAL}, "periodic",
                             kinematics="finite").run(path)  # fmt: skip
    point = simulate_point(METAL, path, kinematics="finite")
    assert np.allclose(res.stress, point.stress, atol=1e-5 * np.abs(point.stress).max())


def test_the_walls_that_cross_the_faces_come_back(caplog):
    """The image of a cell at rest is that of its solid, at the places that its period
    gives it; elements gone through each other are told, and only they."""
    mesh = porous(order=2)
    state, _ = crushed(mesh, strain=-1e-4)
    image, steps = state.image(48)
    assert state._painted(48)[1] == 0.0
    assert image.mean() == pytest.approx(5.0 / 9.0, abs=0.01) and image.shape == (48, 48, 19)
    x = (np.arange(48) + 0.5) * steps[0]
    hole = np.abs(x - 0.5) < 0.31
    assert not image[np.ix_(hole, hole)].any() and image[~(np.abs(x - 0.5) < 0.35)].all()
    state.displacement[:, 0] += 0.4  # (the whole cell moved: the same solid, moved)
    shifted, _ = state.image(48)
    assert np.mean(shifted != np.roll(image, round(0.4 / steps[0]), axis=0)) < 0.05
    state.displacement[:, 0] -= 0.4 + 0.5 * mesh.nodes[:, 0] * (mesh.nodes[:, 0] > 0.5)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="morphogen"):
        state.level_set(32)
    assert "overlap" in caplog.text


def test_holes_through_a_wall_are_told(caplog):
    """The curved wall between the two pores of a Schwarz P sheet: sealed by small
    elements, pierced by large ones."""
    micro = TPMS(surface="schwarz_p", variant="sheet", cell_size=5.0, volume_fraction=0.25)
    octant = micro.generate(Domain((2.5, 2.5, 2.5), periodic=False))
    fine = {"size": 0.7, "hausdorff": 0.05, "order": 1}
    mesh = conforming_mesh(octant, min_size=0.25, phases="solid", **fine)
    state = DeformedCell()
    path = {"times": [0, 1], "increments": 1, "strain": {"33": -0.01} | SHEARS}
    NonlinearFEProblem(mesh, {1: METAL}, "mixed", kinematics="finite").run(path, monitor=state)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="morphogen"):
        both = state.filled(resolution=48, **fine)
        assert not caplog.records and both.fraction == pytest.approx(state.fraction, rel=0.02)
        state.filled(size=1.2, min_size=0.6, hausdorff=0.3, resolution=48, order=1)
    assert "in 1 part(s) in the mesh and the pores in 2" in caplog.text


def test_what_cannot_be_filled():
    mesh = porous(4)
    with pytest.raises(ValueError, match="give it to a path first"):
        DeformedCell().filled(0.1)
    small = NonlinearFEProblem(mesh, {1: METAL}, "periodic")
    with pytest.raises(ValueError, match="in finite strains"):
        small.run({"times": [0, 1], "strain": {"33": 0.01}}, monitor=DeformedCell())
    state = DeformedCell(time=0.5)
    cell = NonlinearFEProblem(mesh, {1: SOFT}, "periodic", kinematics="finite")
    cell.run({"times": [0, 1], "increments": 4, "strain": {"33": -0.1, "12": 0.02},
              "temperature": 0.0}, monitor=state)  # fmt: skip
    assert state.time == 0.5
    with pytest.raises(ValueError, match="sheared"):
        state.filled(0.1)
    two = box_mesh((2, 2, 2), phase=lambda c: (c[:, 0] > 0.5).astype(int))
    pair = DeformedCell()
    whole = NonlinearFEProblem(two, {0: SOFT, 1: METAL}, "periodic", kinematics="finite")
    whole.run({"times": [0, 1], "increments": 1, "strain": {"33": -0.01}}, monitor=pair)
    with pytest.raises(ValueError, match="skeleton of one solid"):
        pair.filled(0.2)
    warm = DeformedCell()
    cell.run({"times": [0, 1], "increments": 1, "strain": {"33": -0.01}, "temperature": 20.0},
             monitor=warm)  # fmt: skip
    with pytest.raises(ValueError, match="reference temperature"):
        warm.filled(0.1)
    ones = np.ones(3, dtype=bool)
    with pytest.raises(ValueError, match="positive determinants"):
        Start(np.full((3, 9), -2.0), np.zeros((3, 4)), ones, np.zeros(6))
    start = Start(np.zeros((3, 9)), np.zeros((3, 4)), ones, np.zeros(6))
    with pytest.raises(ValueError, match="integration points"):
        NonlinearFEProblem(mesh, {1: SOFT}, "periodic", kinematics="finite", start=start)
    with pytest.raises(ValueError, match="in finite strains"):
        NonlinearFEProblem(mesh, {1: SOFT}, "periodic", start=start)
