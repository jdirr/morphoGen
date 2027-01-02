"""The linear buckling of finite strut structures (morphogen.lattices.buckling) and of
hierarchical ones (morphogen.lattices.hierarchy): the beams against the periodic frames,
Euler's columns, the rigid nodes, the level that governs each mode (global, a level of
members, the struts) and where it lies (near the ends, at the lateral faces, inside)."""

import json

import numpy as np
import pytest

from morphogen.homogenization.frames import space_beam_matrices
from morphogen.lattices import lattice_structure
from morphogen.lattices.buckling import (
    DENSE_LIMIT,
    BucklingModel,
    Level,
    StrutFrame,
    beam_matrices,
    column_conditions,
    linear_buckling,
    mesh_frame,
    section_stiffness,
    strut_frame,
    with_plates,
)
from morphogen.lattices.conditions import NodeSelection, fixed, force, gravity
from morphogen.lattices.hierarchy import LatticeBeam, _fractal, fractal_column, nested_lattice
from morphogen.models.hierarchical import frame as fractal_frame


@pytest.mark.parametrize("shear", [None, 0.37])
def test_the_beams_are_those_of_the_periodic_frames(shear):
    rng = np.random.default_rng(3)
    d = rng.normal(size=(5, 3))
    d[0] = [0.0, 0.0, 1.3]  # along an axis
    ea, ei, gj, n, polar = 2.0, 0.03, 0.02, -0.4, 0.05
    ke, kg = beam_matrices(d, ea, ei, gj, shear, np.full(5, n), polar)
    for i in range(5):
        ke0, kg0 = space_beam_matrices(d[i], ea, ei, gj, n, polar, shear=shear)
        np.testing.assert_allclose(ke[i], ke0, atol=1e-12 * abs(ke0).max())
        np.testing.assert_allclose(kg[i], kg0, atol=1e-12 * abs(kg0).max())


def _column(struts=1, length=2.0, radius=0.02):
    """A straight column of ``struts`` struts along z, one member from its bottom node to
    its top node."""
    nodes = np.c_[np.zeros(struts + 1), np.zeros(struts + 1), np.linspace(0.0, length, struts + 1)]
    pairs = [[i, i + 1] for i in range(struts)]
    return StrutFrame(
        nodes, pairs, radius, 1.0, 0.3, 1.0, levels=[Level.whole(struts, [0], [struts])]
    )


@pytest.mark.parametrize(("ends", "factor"), [("pinned", 1.0), ("free", 0.25), ("clamped", 4.0)])
def test_euler_columns(ends, factor):
    length, r = 2.0, 0.02
    frame = _column(1, length, r)
    res = linear_buckling(
        frame,
        column_conditions(frame, ends=ends, axis="z"),
        modes=2,
        elements=8,
        shear="none",
        joints="none",
    )
    euler = factor * np.pi**2 * (np.pi * r**4 / 4) / length**2
    assert res.critical == pytest.approx(euler, rel=1e-3)
    assert res.report(0).multiplicity == 2  # the two planes of bending of a round column


def test_the_shear_of_timoshenko_beams_lowers_the_load_as_engesser():
    length, r, nu = 0.5, 0.05, 0.3
    frame = _column(1, length, r)
    res = linear_buckling(
        frame,
        column_conditions(frame, ends="pinned", axis="z"),
        modes=1,
        elements=48,
        joints="none",
    )
    _, ei, _, kga, _ = section_stiffness(r, 0.0, 1.0, nu)
    pe = np.pi**2 * ei / length**2
    assert res.critical == pytest.approx(
        pe / (1.0 + pe / kga), rel=1e-4
    )  # not Haringx's, 0.4 % above
    assert res.critical < pe


def test_a_column_of_struts_buckles_globally():
    frame = _column(4)
    res = linear_buckling(
        frame,
        column_conditions(frame, ends="pinned", axis="z"),
        modes=2,
        shear="none",
        joints="none",
    )
    euler = np.pi**2 * (np.pi * 0.02**4 / 4) / 2.0**2
    assert res.critical == pytest.approx(euler, rel=1e-4)
    report = res.report(0)
    assert report.is_global and report.level == 0 and report.shares[0] > 0.9
    assert "global buckling" in report.describe()


def test_short_lattice_columns_buckle_locally_and_long_ones_globally():
    short = with_plates(strut_frame(lattice_structure((2, 2, 2), 1.0, ("cubic",), 0.06), axis="z"))
    res = linear_buckling(short, column_conditions(short, ends="pinned"), modes=3, joints="none")
    report = res.report(0)
    assert report.name == "struts" and report.shares[-1] > 0.9 and not report.is_global
    long = with_plates(strut_frame(lattice_structure((2, 2, 8), 1.0, ("bcc",), 0.05), axis="z"))
    res = linear_buckling(long, column_conditions(long, ends="pinned"), modes=3, joints="none")
    report = res.report(0)
    assert report.is_global and report.shares[0] > 0.9 and report.multiplicity == 2
    assert report.where == "throughout"


def _graded(where):
    """An octet column between plates whose bottom cell, or middle cells, have thinner
    struts."""
    frame = with_plates(strut_frame(lattice_structure((2, 2, 4), 1.0, ("octet",), 0.04), axis="z"))
    mid = 0.5 * (frame.nodes[frame.struts[:, 0]] + frame.nodes[frame.struts[:, 1]])
    mask = mid[:, 2] < 1.0 if where == "bottom" else (mid[:, 2] > 1.0) & (mid[:, 2] < 3.0)
    frame.radii[mask] *= 0.8
    return frame


def test_local_modes_near_an_end_or_inside():
    frame = _graded("bottom")
    report = linear_buckling(frame, column_conditions(frame), modes=4, joints="none").report(0)
    assert report.name == "struts" and report.where == "ends" and report.bottom_share > 0.9
    assert "near its bottom end" in report.describe()
    assert report.span[1] < 0.3
    frame = _graded("middle")
    report = linear_buckling(frame, column_conditions(frame), modes=4, joints="none").report(0)
    assert report.where == "inside" and report.end_share < 0.1
    assert 0.2 < report.span[0] < report.span[1] < 0.8


def test_local_modes_at_the_rims_of_the_end_faces_and_in_the_core():
    # between plates, the struts of an octet column at the rims of its end faces buckle first
    frame = with_plates(strut_frame(lattice_structure((4, 4, 4), 1.0, ("octet",), 0.04), axis="z"))
    report = linear_buckling(frame, column_conditions(frame), modes=4, joints="none").report(0)
    assert report.where == "edges" and report.edge_share > 0.8
    # those of a bcc column in its core
    frame = with_plates(strut_frame(lattice_structure((4, 4, 4), 1.0, ("bcc",), 0.05), axis="z"))
    report = linear_buckling(frame, column_conditions(frame), modes=2, joints="none").report(0)
    assert report.in_core and report.face_share < 0.1 and "core" in report.describe()


def test_a_weak_layer_localizes_a_global_mode():
    frame = with_plates(strut_frame(lattice_structure((2, 2, 6), 1.0, ("cubic",), 0.1), axis="z"))
    mid = 0.5 * (frame.nodes[frame.struts[:, 0]] + frame.nodes[frame.struts[:, 1]])
    frame.radii[(mid[:, 2] > 2.0) & (mid[:, 2] < 4.0)] *= 0.5
    report = linear_buckling(frame, column_conditions(frame), modes=2, joints="none").report(0)
    assert report.is_global and report.where == "inside"
    assert report.span[1] - report.span[0] < 0.3


def test_the_plates_move_their_faces_as_rigid_bodies():
    frame = with_plates(strut_frame(lattice_structure((2, 2, 3), 1.0, ("bcc",), 0.05), axis="z"))
    top = frame.metadata["plates"][1]
    conditions = [
        *column_conditions(frame, ends="free"),
        force(NodeSelection(nodes=(top,)), (0.3, -0.2, 0.0)),
    ]
    res = linear_buckling(frame, conditions, modes=1, joints="none")
    u = res.u0
    master, slaves = frame.links[-1]
    r = frame.nodes[slaves] - frame.nodes[master]
    expected = u[master, :3] + np.cross(u[master, 3:], r)
    np.testing.assert_allclose(u[slaves, :3], expected, atol=1e-9 * abs(u).max())
    np.testing.assert_allclose(
        u[slaves, 3:], np.broadcast_to(u[master, 3:], (len(slaves), 3)), atol=1e-12
    )


def test_the_results_report_and_export(tmp_path):
    frame = with_plates(strut_frame(lattice_structure((2, 2, 2), 1.0, ("bcc",), 0.05), axis="z"))
    res = linear_buckling(frame, column_conditions(frame), modes=3, joints="penalized")
    assert np.all(np.diff(res.factors) >= 0) and np.all(res.factors > 0)
    assert np.allclose(np.linalg.norm(res.modes[:, :, :3], axis=2).max(axis=1), 1.0)
    json.dumps(res.summary())
    assert "struts" in res.table().splitlines()[0]
    res.write_vtu(tmp_path / "mode.vtu", 0, scale=0.1)
    assert (tmp_path / "mode.vtu").stat().st_size > 0
    import matplotlib

    matplotlib.use("Agg")
    res.plot(0)


def test_the_sparse_solver_gives_the_same_modes_from_one_run_to_the_next():
    # it starts from a seeded vector: in a cluster, the same combination of the modes
    frame = with_plates(strut_frame(lattice_structure((2, 2, 3), 1.0, ("octet",), 0.04), axis="z"))
    runs = [
        linear_buckling(frame, column_conditions(frame), modes=3, joints="none") for _ in range(2)
    ]
    assert runs[0].info["dofs"] > DENSE_LIMIT
    np.testing.assert_allclose(runs[0].factors, runs[1].factors, rtol=1e-12)
    np.testing.assert_allclose(runs[0].modes, runs[1].modes, atol=1e-9)


def test_errors():
    frame = _column(2)
    with pytest.raises(ValueError, match="fixed"):
        linear_buckling(frame, [force(NodeSelection(nodes=(2,)), (0, 0, -1))])
    with pytest.raises(ValueError, match="joints"):
        mesh_frame(frame, joints="glued")
    with pytest.raises(ValueError, match="beam per strut"):
        mesh_frame(frame, 0)
    with pytest.raises(ValueError, match="ends"):
        column_conditions(frame, ends="welded")


# -- hierarchical structures ----------------------------------------------------------------


def test_the_fractal_frames_are_those_of_the_hierarchical_lattices():
    p, q = np.zeros(3), np.array([0.2, -0.1, 1.0])
    tubes, owners = fractal_frame(p, q, 2, (3, 2))
    out = {"tubes": [], "owners": [], "paths": [], "frames": {}}
    _fractal(p, q, 2, (3, 2), {}, out)
    np.testing.assert_allclose(np.array(out["tubes"]), np.array(tubes))
    assert out["owners"] == owners


def test_the_levels_of_a_fractal_column():
    column = fractal_column(2, (2, 3), (0.004, 0.002, 0.001))
    names = [level.name for level in column.levels]
    assert names == ["column", "generation-1 frames"]
    frames = column.levels[1]
    assert frames.n_members == 6 * 2 + 6  # the compressed edges of the outer frame
    # each holds the 3 (3 + 1) tubes of its triangles and its 6 x 3 + 6 compressed tubes
    assert np.all(np.bincount(frames.member[frames.member >= 0]) == 12 + 24)
    assert np.sum(frames.member < 0) == 3 * 3  # the triangles of the outer frame
    assert column.radii.max() == 0.004 and column.radii.min() == 0.001


def test_the_end_tetrahedra_of_a_fractal_column_buckle_first():
    # the edges of its end tetrahedra carry twice the compression of its lateral edges
    column = fractal_column(1, 4, 0.004)
    res = linear_buckling(column, column_conditions(column, ends="pinned"), modes=2, joints="none")
    forces = res.strut_forces()
    assert forces.min() == pytest.approx(2.0 * np.sort(np.unique(np.round(forces, 9)))[1], rel=0.05)
    report = res.report(0)
    assert report.name == "struts" and report.where == "ends"


def test_a_nested_lattice_names_the_level_that_buckles():
    coarse = with_plates(strut_frame(lattice_structure((1, 1, 2), 1.0, ("bcc",), 0.05), axis="z"))
    nested = nested_lattice(coarse, LatticeBeam("bcc", cells=4, radius=0.05))
    assert [level.name for level in nested.levels] == ["structure", "level-0 struts"]
    per_beam = nested.n_struts // coarse.n_struts
    assert nested.n_struts == per_beam * coarse.n_struts
    assert len(nested.links) == len(coarse.links) + 2 * coarse.n_struts
    assert np.all(np.bincount(nested.levels[1].member) == per_beam)
    res = linear_buckling(
        nested, column_conditions(nested, ends="pinned"), modes=3, joints="none", elements=2
    )
    report = res.report(0)
    assert report.name == "level-0 struts" and report.shares[1] > 0.9
    assert len(report.shares) == 3
    assert res.report(1).is_global


@pytest.mark.parametrize("joints", ["none", "penalized", "rigid"])
def test_a_frame_weighs_its_struts_whatever_its_joints(joints):
    # the stiffened ends are wider beams, not more matter
    nodes, struts = [[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10]], [[0, 1], [0, 2], [0, 3]]
    frame = StrutFrame(nodes, struts, [0.5, 0.6, 0.7], 2000.0, 0.35, 1.2e-9, [0.0, 0.2, 0.3])
    model = BucklingModel(frame, 4, joints=joints)
    mass = 1.2e-9 * np.pi * 10.0 * (0.25 + 0.36 - 0.04 + 0.49 - 0.09)
    assert model.masses().sum() == pytest.approx(mass)
    forces, _ = model.loads([fixed({"nodes": [0]}), gravity([0.0, 0.0, -9810.0])])
    assert forces.reshape(-1, 6)[:, 2].sum() == pytest.approx(-9810.0 * mass)


def test_a_lattice_beam():
    beam = LatticeBeam("octet", cells=3, across=2, radius=0.05, gap=0.5)
    a = beam.cell_size(5.0)
    assert a == pytest.approx(5.0 / (3 + 2 * 0.5 * 2))
    with pytest.raises(ValueError):
        LatticeBeam(radius=0.6)
