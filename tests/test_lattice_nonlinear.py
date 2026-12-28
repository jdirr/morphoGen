"""Geometrically nonlinear frames (:mod:`morphogen.lattices.nonlinear`, docs/theory.md §350):
the tangent at rest against the linear Timoshenko beams, a cantilever bent into a circle by
its end, the Euler buckling of an imperfect column under end shortening, the snap of a
pinned two-bar truss past its limit point against its closed form, and bars that break."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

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


@pytest.mark.parametrize("joints", ["none", "pinned"])
def test_the_compiled_energies(joints):
    """Far from rest, the energy that ``derivatives`` compiles is that of ``energy``, its forces are
    the differences of the latter, and its tangent the differences of the forces."""
    rng = np.random.default_rng(3)
    nodes = rng.uniform(0.0, 4.0, (5, 3))
    struts = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 0], [0, 2], [1, 3]])
    frame = StrutFrame(nodes, struts, rng.uniform(0.05, 0.2, len(struts)), E, NU, 1.0)
    nf = NonlinearFrame(frame, elements=2, joints=joints)
    u = rng.normal(scale=0.2, size=(nf.n_nodes, 3))
    rot = Rotation.from_rotvec(rng.normal(scale=0.6, size=(nf.n_owners, 3))).as_matrix()
    total, forces, tangent = nf.derivatives(u, rot)
    assert total == pytest.approx(nf.element_energy(u, rot).sum(), rel=1e-12)
    way = rng.normal(size=nf.n_dofs)
    way /= np.linalg.norm(way)
    shift, turn = way[: 3 * nf.n_nodes].reshape(-1, 3), way[3 * nf.n_nodes :].reshape(-1, 3)

    def moved(h):
        return u + h * shift, Rotation.from_rotvec(h * turn).as_matrix() @ rot

    h = 1e-4
    slope = (nf.element_energy(*moved(h)).sum() - nf.element_energy(*moved(-h)).sum()) / (2 * h)
    assert float(forces @ way) == pytest.approx(slope, rel=1e-5)
    curve = (nf.element_energy(*moved(h)).sum() + nf.element_energy(*moved(-h)).sum()
             - 2 * total) / h**2  # fmt: skip
    assert float(way @ (tangent @ way)) == pytest.approx(curve, rel=1e-4)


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
    from morphogen.lattices.nonlinear import state

    surface = nf.surface_strains(*state(nf, path, len(path.lam) - 1))
    assert np.allclose(
        surface, R * 2 * np.pi / length, rtol=1e-5
    )  # the radius over that of the circle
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


def test_bars_that_break():
    """Two bars of lengths 1 and 2 pulled by the same displacement break in turn at their
    rupture strain, each where one of its beams reaches it: the force falls to the share
    of the longer, then to nothing."""
    nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 1.0, 0.0]])
    frame = StrutFrame(nodes, np.array([[0, 1], [2, 3]]), R, E, NU, 1.0)
    nf = NonlinearFrame(frame, elements=2, joints="none")
    held = {nf.dof(n, c): 0.0 for n in (0, 2) for c in range(6)}
    held.update({nf.dof(n, c): 0.0 for n in (1, 3) for c in (1, 2, 3, 4, 5)})
    driven = {nf.dof(1, 0): 1.0, nf.dof(3, 0): 1.0}
    path = nf.path(held, driven, 0.03, steps=12, grow=1.0, rupture=0.01)
    ea, _, _, _, _ = section_stiffness(R, 0.0, E, NU, "cowper")
    events = path.info["fractures"]
    assert [e["lam"] for e in events] == pytest.approx([0.01, 0.02])
    # a beam of each bar (the bar cut, its other beam unloads): first the shorter
    assert [set(nf.mesh.strut[e["beams"]].tolist()) for e in events] == [{0}, {1}]
    first = int(np.flatnonzero(np.isclose(path.lam, 0.01))[0])
    assert path.force[first] == pytest.approx(ea * 0.01 * (1 / 1.0 + 1 / 2.0), rel=1e-6)
    assert path.force[first + 1] == pytest.approx(ea * 0.01 / 2.0, rel=1e-4)  # after it
    assert abs(path.force[-1]) < 1e-4 * ea * 0.01
    assert set(nf.mesh.strut[nf.broken].tolist()) == {0, 1}
    assert not path.info["collapsed"] and path.lam[-1] == pytest.approx(0.03)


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
