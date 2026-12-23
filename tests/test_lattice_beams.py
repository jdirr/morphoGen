"""Lattice structures as frames of beams (morphogen.lattices.joints, conditions, analysis):
the stiffness of a strut against the beams of morphoGen's periodic frames, the joints of
Cadart et al. (2025), the static analysis under conditions, the sensitivities of the
compliance and the effective stiffness of periodic cells."""

import numpy as np
import pytest

from morphogen._utils import is_list
from morphogen.homogenization.frames import (
    SpaceFrame,
    _rigid_ends,
    cowper_coefficient,
    space_beam_matrices,
)
from morphogen.homogenization.networks import frame_stiffness
from morphogen.lattices import (
    BeamModel,
    analyze,
    displacement,
    effective_stiffness,
    fixed,
    force,
    gravity,
    joint_lengths,
    lattice_structure,
    moment,
    pinned,
)
from morphogen.lattices.conditions import Load, NodeSelection, components_of, loads_of
from morphogen.models.lattice import CellSpec

STEEL = {"young": 200.0, "poisson": 0.3, "density": 8.0e-6}


@pytest.mark.parametrize("shear", ["none", "cowper"])
def test_a_strut_is_the_exact_beam_of_the_frames(shear):
    d = np.array([0.3, -0.7, 0.45])
    r, young, nu = 0.11, 2.0, 0.3
    model = BeamModel(
        [[0, 0, 0], d], [[0, 1]], r, young=young, poisson=nu, shear=shear, joints="none"
    )
    area, inertia = np.pi * r**2, np.pi * r**4 / 4
    g = young / (2 * (1 + nu))
    kga = None if shear == "none" else cowper_coefficient(nu) * g * area
    ke, _ = space_beam_matrices(d, young * area, young * inertia, g * 2 * inertia, shear=kga)
    np.testing.assert_allclose(model.elements().matrices()[0], ke, atol=1e-12 * abs(ke).max())


def test_joint_lengths_follow_the_angles():
    # the centre of a bcc cell: the diagonals meet at 70.5 degrees, L = r / tan(35.3) = √2 r
    s = lattice_structure((2, 2, 2), 1.0, "bcc", 0.05)
    joints = joint_lengths(s.nodes, s.struts, s.radii)
    centre = np.all(np.isclose(s.nodes, 1.0), axis=1)
    at_centre = np.isin(s.struts, np.flatnonzero(centre))
    np.testing.assert_allclose(joints.lengths[at_centre], np.sqrt(2) * 0.05)
    # a free corner of the block: no joint
    corner = np.flatnonzero(np.all(s.nodes == 0.0, axis=1))[0]
    assert np.all(joints.lengths[s.struts == corner] == 0)
    # aligned struts (a straight line of cubic edges with nothing else) have no joint
    nodes = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])
    line = joint_lengths(nodes, [[0, 1], [1, 2]], 0.1)
    assert np.all(line.lengths == 0)
    # a rule c r, scaled down to END_FRACTION of short struts
    rule = joint_lengths(s.nodes, s.struts, s.radii, rule=8.0)
    total = rule.lengths.sum(axis=1)
    np.testing.assert_allclose(total.max(), 0.9 * np.sqrt(3) / 2)
    with pytest.raises(ValueError, match="joints"):
        joint_lengths(s.nodes, s.struts, s.radii, kind="glued")


def test_selections_and_conditions():
    s = lattice_structure((2, 2, 2), 1.0, ("bcc", "cubic"), 0.05)
    bottom = NodeSelection.from_config({"plane": {"z": "min"}})
    assert len(bottom.select(s)) == 9
    corner = NodeSelection.from_config({"point": [2.1, 2.1, 2.2]})
    np.testing.assert_allclose(s.nodes[corner.select(s)], [[2, 2, 2]])
    middle = NodeSelection.from_config({"box": [[0.4, 0.4, 0.4], [0.6, 0.6, 0.6]]})
    assert len(middle.select(s)) == 1
    both = NodeSelection.from_config(
        {"plane": {"x": 0.0}, "sphere": {"center": [0, 0, 0], "radius": 1.0}}
    )
    assert len(both.select(s)) == 3
    assert components_of("xyz") == (0, 1, 2) and components_of("rz") == (5,)
    assert components_of(["x", "ry"]) == (0, 4)
    for several in (("x", "ry"), np.array(["x", "ry"]), {"ry", "x"}, iter(["x", "ry"])):
        assert sorted(components_of(several)) == [0, 4]  # (from Python, whatever holds them)
    for one in ({"x": "ry"}, 3, None):
        assert not is_list(one)
    loads = loads_of(
        [
            {"type": "fixed", "where": {"plane": {"z": "min"}}, "components": "xyz"},
            {"type": "force", "where": {"cells": [7]}, "value": [0, 0, -1]},
        ]
    )
    assert loads[0].prescribed() == {0: 0.0, 1: 0.0, 2: 0.0}
    assert loads_of(loads[1].to_dict())[0] == loads[1]
    assert loads_of(loads[1]) == [loads[1]] and loads_of(None) == []  # (one alone, or none)
    for axis in ("z", "Z", 2, "2", 2.0):
        assert np.array_equal(NodeSelection.from_config({"plane": {axis: "min"}}).select(s),
                              bottom.select(s))  # fmt: skip
    where = {"plane": {"z": "min"}}
    for wrong, message in (({"type": "fixed", "components": 3}, "components: names of x, y"),
                           ({"type": "displacement", "value": {"x": True}},
                            "displacement.x: expected a number, got True"),
                           ({"type": "displacement", "value": ["a", 0, 0]},
                            "displacement: expected numbers")):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            loads_of({"where": where, **wrong})
    with pytest.raises(ValueError, match="unknown keys"):
        NodeSelection.from_config({"plane": {"z": "min"}, "edge": 1})
    with pytest.raises(ValueError, match="three"):
        force({"plane": {"z": "max"}}, [0, 1])
    with pytest.raises(ValueError, match="selects nothing"):
        loads_of({"type": "gravity", "where": {"nodes": [0]}, "value": [0, 0, -9.81]})


def test_a_cantilever_strut_bends_as_a_timoshenko_beam():
    # one strut along z through the cell, clamped at its foot, loaded at its top
    column = CellSpec("custom", struts=((0.5, 0.5, 0.0, 0.5, 0.5, 1.0),))
    s = lattice_structure((1, 1, 1), 10.0, (column,), 0.5)
    load = 0.01
    result = analyze(
        s,
        [fixed({"plane": {"z": "min"}}), force({"plane": {"z": "max"}}, [load, 0, 0])],
        STEEL,
        joints="none",
    )
    length, r, young, nu = 10.0, 0.5, 200.0, 0.3
    inertia, area = np.pi * r**4 / 4, np.pi * r**2
    kga = cowper_coefficient(nu) * young / (2 * (1 + nu)) * area
    expected = load * length**3 / (3 * young * inertia) + load * length / kga
    top = np.argmax(s.nodes[:, 2])
    assert result.u[top, 0] == pytest.approx(expected, rel=1e-12)
    assert result.u[top, 4] == pytest.approx(load * length**2 / (2 * young * inertia))
    assert result.compliance == pytest.approx(load * expected)
    assert result.energy == pytest.approx(0.5 * result.compliance)
    np.testing.assert_allclose(result.supports()[0]["force"], [-load, 0, 0], atol=1e-15)
    # the moment at the clamp, and the largest stress of the strut there
    np.testing.assert_allclose(result.moments(np.zeros(1))[0], [-load * length, 0], atol=1e-14)
    assert result.stress()[0] == pytest.approx(load * length * r / inertia)
    # a moment at the top bends the strut uniformly
    bent = analyze(
        s, [fixed({"plane": {"z": "min"}}), moment({"plane": {"z": "max"}}, [0, 0.02, 0])], STEEL
    )
    assert bent.u[top, 4] == pytest.approx(0.02 * length / (young * inertia))


def test_penalized_and_rigid_joints_stiffen_the_lattice():
    s = lattice_structure((3, 3, 3), 1.0, "bcc", 0.08)
    conditions = [
        fixed({"plane": {"z": "min"}}),
        displacement({"plane": {"z": "max"}}, {"z": -0.01}),
    ]
    work = {
        j: -analyze(s, conditions, STEEL, joints=j).compliance
        for j in ("none", "penalized", "rigid")
    }
    assert work["none"] < work["penalized"] and work["none"] < work["rigid"]
    euler = -analyze(s, conditions, STEEL, joints="none", shear="none").compliance
    assert euler > work["none"]  # without shear, stiffer
    result = analyze(s, conditions, STEEL)
    # the reactions balance; the bottom pushes up as the top is pressed down
    supports = result.supports()
    np.testing.assert_allclose(
        np.add(supports[0]["force"], supports[1]["force"]),
        0,
        atol=1e-12 * abs(supports[0]["force"][2]),
    )
    assert supports[1]["force"][2] < 0 < supports[0]["force"][2]
    assert result.axial_force.min() < 0


def test_gravity_and_the_reactions_of_a_pinned_slab():
    s = lattice_structure((2, 2, 1), 1.0, ("bcc", "cubic"), 0.05)
    result = analyze(s, [pinned({"plane": {"z": "min"}}), gravity([0, 0, -9.81])], STEEL)
    weight = (STEEL["density"] * np.pi * result.elements.radii**2 * result.model.lengths).sum()
    np.testing.assert_allclose(
        result.supports()[0]["force"], [0, 0, 9.81 * weight], rtol=1e-10, atol=1e-12 * weight
    )
    # pins: the rotations free, also where the components are left empty
    assert np.abs(result.rotations[result.prescribed.reshape(-1, 6)[:, 0]]).max() > 0
    spec = {"type": "pinned", "where": {"plane": {"z": "min"}}}
    for more in ({}, {"components": None}):
        assert Load.from_config({**spec, **more}).components == (0, 1, 2)


def test_mechanisms_and_bad_conditions_are_refused():
    s = lattice_structure((2, 1, 1), 1.0, "bcc", 0.05)
    with pytest.raises(ValueError, match="fixed or prescribed"):
        analyze(s, [force({"plane": {"x": "max"}}, [1, 0, 0])])
    split = lattice_structure((3, 1, 1), 1.0, "bcc", 0.05).remove_cells([1])
    with pytest.raises(ValueError, match="move freely"):
        analyze(split, [fixed({"plane": {"x": "min"}})])
    with pytest.raises(ValueError, match="selects no node"):
        analyze(s, [fixed({"box": [[5, 5, 5], [6, 6, 6]]})])


@pytest.mark.parametrize(
    ("joints", "rule"),
    [("penalized", "angle"), ("rigid", "angle"), ("penalized", 1.0), ("none", "angle")],
)
def test_the_sensitivities_of_the_compliance(joints, rule):
    s = lattice_structure((2, 2, 2), 1.0, ("bcc", "cubic"), (0.08, 0.05))
    s = s.random_radii(cv=0.2, seed=3)
    conditions = [fixed({"plane": {"z": "min"}}), force({"plane": {"z": "max"}}, [0.3, 0.1, -1.0])]
    model = BeamModel.from_structure(s, STEEL, joints=joints, rule=rule)
    g = model.solve(conditions).gradient()
    r0 = model.radii
    for i in np.random.default_rng(1).choice(len(r0), 6, replace=False):
        h = 1e-6 * r0[i]
        up, down = r0.copy(), r0.copy()
        up[i] += h
        down[i] -= h
        fd = (
            model.solve(conditions, radii=up).compliance
            - model.solve(conditions, radii=down).compliance
        ) / (2 * h)
        assert g[i] == pytest.approx(fd, rel=1e-5, abs=1e-8 * np.abs(g).max())


@pytest.mark.parametrize("joints", ["penalized", "rigid"])
def test_the_sensitivities_where_the_joint_lengths_tie(joints):
    # uniform radii: several neighbours set the length of an end at once; the largest
    # length is not differentiable there, its derivative is shared among them, exact
    # along a change of the radii of a family together
    s = lattice_structure((3, 2, 2), 1.0, ("bcc", "cubic"), (0.06, 0.05))
    conditions = [
        fixed({"plane": {"x": "min"}}),
        force({"plane": {"x": "max"}}, [0.0, 0.0, -1.0]),
        gravity([0.0, 0.0, -9.81e3]),
    ]
    model = BeamModel.from_structure(s, STEEL, joints=joints)
    g = s.radius_weights().T @ model.solve(conditions).gradient()
    g = g.reshape(s.cell_radii.shape)
    for f in range(s.n_families):
        h = 1e-6
        up, down = s.cell_radii.copy(), s.cell_radii.copy()
        up[:, f] += h
        down[:, f] -= h

        def compliance(cell_radii):
            return model.solve(conditions, radii=s.radii_of(cell_radii)).compliance

        fd = (compliance(up) - compliance(down)) / (2 * h)
        assert g[:, f].sum() == pytest.approx(fd, rel=1e-7)


def test_the_sensitivities_of_a_displacement_by_its_adjoint():
    s = lattice_structure((2, 2, 2), 1.0, "octet", 0.06).random_radii(cv=0.2, seed=5)
    conditions = [
        fixed({"plane": {"z": "min"}}),
        displacement({"plane": {"z": "max"}}, {"z": -0.01}),
    ]
    model = BeamModel.from_structure(s, STEEL)
    # the mean lateral displacement of the nodes of the face x max
    nodes = NodeSelection.from_config({"plane": {"x": "max"}}).select(s)
    weights = np.zeros(model.n_dofs)
    weights[6 * nodes] = 1.0 / len(nodes)
    result = model.solve(conditions, adjoint=weights)
    g = result.gradient(result.adjoint)
    r0 = model.radii
    for i in (0, 17, 40):
        h = 1e-6 * r0[i]
        up, down = r0.copy(), r0.copy()
        up[i] += h
        down[i] -= h
        fd = (
            model.solve(conditions, radii=up).u.ravel() @ weights
            - model.solve(conditions, radii=down).u.ravel() @ weights
        ) / (2 * h)
        assert g[i] == pytest.approx(fd, rel=1e-5, abs=1e-9 * np.abs(g).max())


@pytest.mark.parametrize("kind", ["bcc", "cubic", "octet"])
def test_periodic_cells_are_those_of_the_frames(kind):
    r = 0.05
    frame = SpaceFrame.lattice_of(
        kind,
        (1, 1, 1),
        size=1.0,
        elements=1,
        young=1.0,
        poisson=0.3,
        radius=r,
        shear_coefficient="cowper",
    )
    reference = frame_stiffness(frame).stiffness
    for cells in ((1, 1, 1), (2, 1, 2)):
        s = lattice_structure(cells, 1.0, kind, r)
        h = effective_stiffness(s, joints="none")
        np.testing.assert_allclose(h.stiffness, reference, atol=1e-12 * abs(reference).max())
    # the rigid joints c r of the frames are the rigid ends of the rule c
    vectors = (
        frame.nodes[frame.beams[:, 1]]
        + frame.shifts @ frame.lattice.T
        - frame.nodes[frame.beams[:, 0]]
    )
    frame.rigid = _rigid_ends(1.0, np.full(len(frame.beams), r), np.linalg.norm(vectors, axis=1))
    rigid = effective_stiffness(
        lattice_structure((1, 1, 1), 1.0, kind, r), joints="rigid", rule=1.0
    )
    np.testing.assert_allclose(
        rigid.stiffness, frame_stiffness(frame).stiffness, atol=1e-12 * abs(reference).max()
    )


def test_the_penalized_cells_are_stiffer_and_cubic():
    s = lattice_structure((1, 1, 1), 1.0, "bcc", 0.06)
    plain = effective_stiffness(s, joints="none")
    stiff = effective_stiffness(s, joints="penalized")
    assert stiff.stiffness[0, 0] > plain.stiffness[0, 0]
    c = stiff.stiffness
    assert c[0, 0] == pytest.approx(c[1, 1]) == pytest.approx(c[2, 2])
    e = stiff.directional_modulus(np.eye(3))
    np.testing.assert_allclose(e, stiff.engineering_constants()["E1"])
    with pytest.raises(ValueError, match="not periodic"):
        effective_stiffness(_half_cell())


def _half_cell():
    half = CellSpec("custom", struts=((0.0, 0.0, 0.0, 0.5, 0.5, 1.0),))
    return lattice_structure((1, 1, 1), 1.0, (half,), 0.05)


def test_vtu_of_the_results(tmp_path):
    from morphogen.io.vtk import read_vtu

    s = lattice_structure((2, 1, 1), 1.0, ("bcc", "cubic"), 0.05)
    result = analyze(
        s, [fixed({"plane": {"x": "min"}}), force({"plane": {"x": "max"}}, [0, 0, -1e-3])], STEEL
    )
    path = result.write_vtu(tmp_path / "frame.vtu", scale=10.0)
    grid = read_vtu(path)
    assert len(grid["points"]) == s.n_nodes
    summary = result.summary()
    assert summary["struts"] == s.n_struts and summary["max_stress"] > 0
