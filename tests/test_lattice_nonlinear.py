"""Geometrically nonlinear frames (:mod:`morphogen.lattices.nonlinear`, docs/theory.md §350):
the tangent at rest against the linear Timoshenko beams, a cantilever bent into a circle by
its end, the Euler buckling of an imperfect column under end shortening, and the snap of a
pinned two-bar truss past its limit point against its closed form."""

import numpy as np
import pytest

from morphogen.lattices.buckling import StrutFrame, beam_matrices, section_stiffness
from morphogen.lattices.conditions import displacement, fixed, force
from morphogen.lattices.nonlinear import NonlinearFrame, node_rotations, strut_strains

E, NU, R = 200.0, 0.3, 0.1


def _column(length=10.0, elements=8, **kwargs):
    nodes = np.array([[0.0, 0.0, 0.0], [length, 0.0, 0.0]])
    frame = StrutFrame(nodes, np.array([[0, 1]]), R, E, NU, 1.0)
    return NonlinearFrame(frame, elements=elements, **kwargs)


def test_the_tangent_at_rest():
    """The Hessian of the energy at rest is the stiffness of the linear Timoshenko beam."""
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=3), rng.normal(size=3)
    frame = StrutFrame(np.array([a, b]), np.array([[0, 1]]), R, E, NU, 1.0)
    nf = NonlinearFrame(frame, elements=1, joints="none")
    rot = np.repeat(np.eye(3)[None], nf.n_owners, axis=0)
    energy, forces, k = nf.derivatives(np.zeros((2, 3)), rot)
    assert np.abs(forces).max() < 1e-6
    ea, ei, gj, kga, _ = section_stiffness(R, 0.0, E, NU, "cowper")
    ke, _ = beam_matrices((b - a)[None], ea, ei, gj, kga)
    order = [0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11]
    stiffness = k.toarray()[np.ix_(order, order)]
    assert energy == pytest.approx(0.0, abs=1e-20)
    assert np.abs(stiffness - ke[0]).max() < 1e-7 * np.abs(ke[0]).max()


def test_a_circle():
    """A cantilever turned at its end by a full turn bends into a circle: its moment EI θ/L
    all along, its end back at the clamp, half-way the polygon of its beams inscribed in
    the half circle."""
    length = 10.0
    nf = _column(length, elements=12, joints="none")
    fixed_ = {nf.dof(0, c): 0.0 for c in range(6)}
    path = nf.path(fixed_, {nf.dof(1, 5): 1.0}, 2 * np.pi, steps=12)
    _, ei, _, _, _ = section_stiffness(R, 0.0, E, NU, "cowper")
    assert path.lam[-1] == pytest.approx(2 * np.pi)
    assert np.allclose(path.force, ei * path.lam / length, rtol=1e-4, atol=1e-9)
    end = nf.X[1] + path.translations[-1][1]
    assert np.abs(end).max() < 1e-6 * length
    half = int(np.argmin(np.abs(path.lam - np.pi)))
    if abs(path.lam[half] - np.pi) < 1e-9:  # the polygon of 12 chords of the half circle
        radius = (length / 12) / (2 * np.sin(np.pi / 24))
        assert nf.X[1, 1] + path.translations[half][1, 1] == pytest.approx(2 * radius, rel=1e-6)


@pytest.mark.parametrize("shear", ["none", "cowper"])
def test_euler_buckling(shear):
    """An imperfect pinned column under end shortening: its load approaches Euler's, its
    bow grows on its own side by the elastica."""
    length = 10.0
    nf = _column(length, elements=16, joints="none", shear=shear)
    bow = np.zeros((1, nf.n_nodes, 3))
    bow[0, :, 1] = np.sin(np.pi * nf.X[:, 0] / length)
    nf.imperfect(bow, length / 1000)
    held = {nf.dof(0, c): 0.0 for c in (0, 1, 2, 3)}
    held.update({nf.dof(1, 1): 0.0, nf.dof(1, 2): 0.0})
    path = nf.path(held, {nf.dof(1, 0): -1.0}, 0.01 * length, steps=20)
    _, ei, _, _, _ = section_stiffness(R, 0.0, E, NU, "cowper")
    critical = np.pi**2 * ei / length**2
    load = path.force[-1] / critical
    mid = int(np.argmin(np.abs(nf.X[:, 0] - length / 2)))
    bow_now = path.translations[-1][mid, 1] / length
    assert 0.98 < load < 1.005
    assert bow_now == pytest.approx(2 / np.pi * np.sqrt(0.01), rel=0.05)  # Δ/L ≈ (πw/2L)²


def test_a_snapping_truss():
    """Two pinned bars meeting at an apex pushed down through their line: the force of the
    truss of their axial forces, ``2 EA (L₀ - L)/L₀ (h - v)/L``, past its limit point and
    back through zero (the bars, shallow, compressed to a quarter of their Euler load)."""
    h = 0.1
    nodes = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, h, 0.0]])
    frame = StrutFrame(nodes, np.array([[0, 2], [1, 2]]), R, E, NU, 1.0)
    nf = NonlinearFrame(frame, elements=4, joints="pinned")
    conditions = [fixed({"nodes": [0, 1]}, "xyz"), fixed({"nodes": [2]}, "xz"),
                  displacement({"nodes": [2]}, {"y": -1.0})]  # fmt: skip
    held, driven = nf.components(conditions)
    path = nf.path(held, driven, 2 * h, steps=40)
    ea, _, _, _, _ = section_stiffness(R, 0.0, E, NU, "cowper")
    l0 = np.hypot(1.0, h)
    v = path.lam
    length = np.hypot(1.0, h - v)
    exact = 2 * ea * (l0 - length) / l0 * (h - v) / length
    assert path.lam[-1] == pytest.approx(2 * h)
    assert np.abs(path.force - exact).max() < 1e-4 * np.abs(exact).max()
    assert path.force.max() > 0 > path.force[int(0.75 * len(v))]  # the snap
    axial, bending = strut_strains(nf, path, len(v) // 2, clear=0.0)
    assert np.allclose(axial, length[len(v) // 2] / l0 - 1.0, rtol=1e-4)
    assert np.abs(bending).max() < 1e-6  # straight bars: no moments at the pins
    assert node_rotations(nf, path, len(v) // 2).shape == (3, 3)


def test_errors():
    nf = _column(joints="pinned")
    with pytest.raises(ValueError, match="prescribed displacements"):
        nf.components([fixed({"nodes": [0]}, "xyz"), force({"nodes": [1]}, [1, 0, 0])])
    with pytest.raises(ValueError, match="rotations of pinned"):
        nf.components([fixed({"nodes": [0]})])
    with pytest.raises(ValueError, match="joints"):
        _column(joints="glued")
    frame = StrutFrame(np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]]), np.array([[0, 1]]), R, E,
                       NU, 1.0, links=[(1, [2])])  # fmt: skip
    with pytest.raises(ValueError, match="links"):
        NonlinearFrame(frame)
