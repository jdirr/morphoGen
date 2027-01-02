"""Flat struts in finite lattices (docs/theory.md §495): their sections against closed forms and
against the plane beams of :mod:`morphogen.homogenization.frames`, the buckling of a flat column
about its two axes, and their large rotations about each."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from morphogen.homogenization import frames
from morphogen.lattices.buckling import (
    BucklingModel,
    StrutFrame,
    beam_matrices,
    column_conditions,
    linear_buckling,
    mesh_frame,
    section_stiffness,
    torsion_constant,
    with_plates,
)
from morphogen.lattices.conditions import fixed, force, gravity
from morphogen.lattices.nonlinear import NonlinearFrame, strut_strains

E, NU, T, W = 3000.0, 0.35, 0.8, 8.0


def _flat(nodes, struts, **kwargs):
    kwargs = {"flats": (T, W), **kwargs}
    return StrutFrame(nodes, struts, None, E, NU, 1.0, **kwargs)


def test_the_torsion_of_rectangles():
    # the table of Timoshenko & Goodier (1970, §109): J = k a b³
    for ratio, k in ((1.0, 0.1406), (2.0, 0.229), (4.0, 0.281), (10.0, 0.312)):
        assert torsion_constant(1.0, ratio) == pytest.approx(k * ratio, rel=3e-3)
        assert torsion_constant(ratio, 1.0) == pytest.approx(torsion_constant(1.0, ratio))
    assert torsion_constant(1e-4, 1.0) == pytest.approx(1e-12 / 3.0, rel=1e-3)


def test_the_sections():
    flats = np.array([[T, W], [np.nan, np.nan]])
    ea, ei, gj, kga, polar = section_stiffness(0.5, 0.0, E, NU, "cowper", flats)
    g = E / (2.0 * (1.0 + NU))
    assert ea[0] == pytest.approx(E * T * W)
    assert ei[0] == pytest.approx([E * T * W**3 / 12.0, E * W * T**3 / 12.0])
    assert kga[0] == pytest.approx(frames.cowper_coefficient(NU, "rectangular") * g * T * W)
    assert polar[0] == pytest.approx((T**2 + W**2) / 12.0)
    assert gj[0] == pytest.approx(g * torsion_constant(T, W))
    # a round strut among them is what it is alone
    alone = section_stiffness(0.5, 0.0, E, NU)
    for value, other in zip((ea, ei[:, 0], gj, kga, polar), alone, strict=True):
        assert value[1] == pytest.approx(float(other), rel=1e-14)
    assert section_stiffness(0.5, 0.0, E, NU, "none", flats)[3] is None


def test_a_wall_bends_in_its_plane_as_a_plane_beam():
    """In the plane x y, the walls of depth along z are the beams of the plane of
    homogenization.frames, their shear included; across it, those of the other inertia."""
    d = np.array([[1.3, 0.7, 0.0]])
    flats, across = np.array([[T, W]]), np.array([[0.0, 0.0, 1.0]])
    ea, ei, gj, kga, polar = section_stiffness(T / 2, 0.0, E, NU, "cowper", flats)
    n = np.array([-7.0])
    ke, kg = beam_matrices(d, ea, ei, gj, kga, n, polar, across)
    plane = np.ix_([0, 1, 5, 6, 7, 11], [0, 1, 5, 6, 7, 11])
    k0, g0 = frames.beam_matrices(d[0, :2], ea[0], E * W * T**3 / 12.0, n[0], kga[0])
    assert np.allclose(ke[0][plane], k0, rtol=1e-12, atol=1e-9 * abs(k0).max())
    assert np.allclose(kg[0][plane], g0, rtol=1e-12, atol=1e-9 * abs(g0).max())
    # the same strut turned in space with the direction of its depth
    turn = Rotation.from_rotvec([0.3, -1.1, 0.8]).as_matrix()
    ke1, kg1 = beam_matrices(d @ turn.T, ea, ei, gj, kga, n, polar, across @ turn.T)
    block = np.kron(np.eye(4), turn)
    assert np.allclose(ke1[0], block @ ke[0] @ block.T, atol=1e-9 * abs(ke).max())
    assert np.allclose(kg1[0], block @ kg[0] @ block.T, atol=1e-9 * abs(kg).max())


def test_a_flat_column_buckles_about_its_thin_side():
    length, width = 60.0, 1.5 * T  # the second about the other axis, not the second of the first
    line = ([[0, 0, 0], [length, 0, 0]], [[0, 1]])
    frame = with_plates(_flat(*line, flats=(T, width)), "x")
    found = linear_buckling(frame, column_conditions(frame, ends="pinned"), modes=2, elements=8,
                            shear="none", joints="none")  # fmt: skip
    euler = np.pi**2 * E * np.array([width * T**3, T * width**3]) / 12.0 / length**2
    assert found.factors == pytest.approx(euler, rel=1e-4)
    # the first bows in the plane x y, the second across it
    assert np.abs(found.modes[0][:, 1]).max() == pytest.approx(1.0, abs=1e-6)
    assert np.abs(found.modes[1][:, 2]).max() == pytest.approx(1.0, abs=1e-6)
    # the depth along y instead: the first across the plane
    frame = with_plates(_flat(*line, flats=(T, width), across=(0.5, 1.0, 0.0)), "x")
    other = linear_buckling(frame, column_conditions(frame, ends="pinned"), modes=1, elements=8,
                            shear="none", joints="none")  # fmt: skip
    assert other.factors[0] == pytest.approx(euler[0], rel=1e-4)
    assert np.abs(other.modes[0][:, 2]).max() == pytest.approx(1.0, abs=1e-6)


def test_the_frame_keeps_its_flats(tmp_path):
    nodes, struts = [[0, 0, 0], [10, 0, 0], [0, 10, 0]], [[0, 1], [0, 2]]
    frame = StrutFrame(nodes, struts, 0.3, E, NU, 2.0, flats=[[T, W], [np.nan, np.nan]])
    assert frame.flat.tolist() == [True, False]
    assert frame.radii.tolist() == [T / 2, 0.3]
    assert frame.areas() == pytest.approx([T * W, np.pi * 0.09])
    assert frame.volume() == pytest.approx(10.0 * (T * W + np.pi * 0.09))
    summary = frame.summary()
    assert summary["flat_struts"] == 1 and summary["depth"] == [W, W]
    assert summary["radius"] == [0.3, 0.3]
    mesh = mesh_frame(frame, 2, joints="rigid")
    ends = mesh.radius > 1.0  # the stiffened ends: both sides enlarged
    assert mesh.flats[ends & (mesh.strut == 0)] == pytest.approx(10.0 * np.array([[T, W]]))
    # they weigh as the strut
    model = BucklingModel(frame, 2, joints="rigid")
    assert model.masses().sum() == pytest.approx(2.0 * frame.volume())
    forces, _ = model.loads([fixed({"nodes": [0]}), gravity([0.0, -10.0, 0.0])])
    assert forces.reshape(-1, 6)[:, 1].sum() == pytest.approx(-20.0 * frame.volume())
    plated = with_plates(frame, "x")
    assert np.array_equal(plated.flats, frame.flats, equal_nan=True)
    found = linear_buckling(
        _flat([[0, 0, 0], [60, 0, 0], [120, 0, 0]], [[0, 1], [1, 2]]),
        [fixed({"nodes": [0]}), force({"nodes": [2]}, [-1.0, 0.0, 0.0])],
        modes=1,
    )
    found.write_vtu(tmp_path / "mode.vtu")
    assert (tmp_path / "mode.vtu").stat().st_size > 0


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"flats": (T, -W)}, "positive thickness"),
        ({"flats": (T, np.nan)}, "positive thickness"),
        ({"across": (1.0, 0.0, 0.0)}, "normal to it"),
        ({"bores": 0.1}, "round struts alone"),
        ({"flats": None, "across": (0.0, 0.0, 1.0)}, "flat struts"),
        ({"flats": None}, "positive radii"),
    ],
)
def test_what_a_flat_strut_refuses(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _flat([[0, 0, 0], [10, 0, 0]], [[0, 1]], **kwargs)


def test_the_tangent_at_rest_of_flat_struts():
    rng = np.random.default_rng(0)
    a, b, way = rng.normal(size=(3, 3))
    frame = _flat(np.array([a, b]), [[0, 1]], across=way)
    nf = NonlinearFrame(frame, elements=1, joints="none")
    rot = np.repeat(np.eye(3)[None], nf.n_owners, axis=0)
    *_, k = nf.derivatives(np.zeros((2, 3)), rot)
    ea, ei, gj, kga, _ = section_stiffness(T / 2, 0.0, E, NU, "cowper", frame.flats)
    ke, _ = beam_matrices((b - a)[None], ea, ei, gj, kga, across=frame.across)
    order = [0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11]
    found = k.toarray()[np.ix_(order, order)]
    assert np.abs(found - ke[0]).max() < 1e-6 * np.abs(ke[0]).max()


def test_the_compiled_energies_of_flat_struts():
    rng = np.random.default_rng(3)
    nodes = rng.uniform(0.0, 4.0, (5, 3))
    struts = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 0], [0, 2], [1, 3]])
    flats = np.column_stack([rng.uniform(0.05, 0.1, 7), rng.uniform(0.2, 0.4, 7)])
    flats[2] = np.nan
    frame = StrutFrame(nodes, struts, 0.1, 200.0, NU, 1.0, flats=flats, across=(0.2, 0.5, 1.0))
    nf = NonlinearFrame(frame, elements=2, joints="none")
    u = rng.normal(scale=0.2, size=(nf.n_nodes, 3))
    rot = Rotation.from_rotvec(rng.normal(scale=0.6, size=(nf.n_owners, 3))).as_matrix()
    total, _, _ = nf.derivatives(u, rot, tangent=False)
    assert total == pytest.approx(nf.element_energy(u, rot).sum(), rel=1e-12)


@pytest.mark.parametrize("axis, side", [(5, T), (4, W)])
def test_a_flat_strut_bent_into_a_circle(axis, side):
    """About each axis of its section: the moment E I θ / L of that axis, and the strain of its
    surface, half the side across the axis over the radius of the circle."""
    length = 100.0
    frame = _flat([[0, 0, 0], [length, 0, 0]], [[0, 1]])
    nf = NonlinearFrame(frame, elements=12, joints="none")
    held = {nf.dof(0, c): 0.0 for c in range(6)}
    path = nf.path(held, {nf.dof(1, axis): 1.0}, 2 * np.pi, steps=12, tol=1e-6)
    assert path.lam[-1] == pytest.approx(2 * np.pi)
    inertia = (T * W) * side**2 / 12.0
    assert np.allclose(path.force, E * inertia * path.lam / length, rtol=3e-4, atol=1e-6)
    from morphogen.lattices.nonlinear import state

    strains = nf.surface_strains(*state(nf, path, -1))
    assert strains == pytest.approx(np.pi * side / length, rel=1e-4)
    axial, bending = strut_strains(nf, path, -1)
    assert bending[0] == pytest.approx(np.pi * side / length, rel=1e-4)
    assert abs(axial[0]) < 1e-6


def test_a_flat_strut_breaks_in_bending():
    frame = _flat([[0, 0, 0], [20, 0, 0]], [[0, 1]])
    nf = NonlinearFrame(frame, elements=4, joints="none")
    held = {nf.dof(0, c): 0.0 for c in range(6)}
    path = nf.path(held, {nf.dof(1, 5): 1.0}, 1.0, steps=20, grow=1.0, rupture=0.01)
    first = path.info["fractures"][0]["lam"]
    assert 0.5 * T * first / 20.0 == pytest.approx(0.01, rel=0.11)  # within a step
    assert abs(path.force[-1]) < 1e-3 * path.force.max()
