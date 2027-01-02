"""Tensegrities (:mod:`morphogen.lattices.tensegrity`, docs/theory.md §500 and §503): their
self-stresses and mechanisms against the counts of the literature, the affine moduli of three
lattices against their closed forms, the stiffness under prestress against finite differences
and the finite-strain frames, and a pressed prism against its symmetric reduction."""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy import optimize

from morphogen.lattices import NonlinearFrame, StrutFrame, effective_stiffness, lattice_structure
from morphogen.lattices.tensegrity import (
    ORIENTATIONS,
    Tensegrity,
    expanded_octahedron,
    prism,
    truncated_tetrahedron,
)

MODULES = {
    "octahedron": (expanded_octahedron, {}, 1),
    "prism3": (prism, {"struts": 3, "height": 1.3, "radius": 0.4}, 1),
    "prism4": (prism, {"struts": 4}, 3),
    "prism6": (prism, {"struts": 6}, 7),
    "tetrahedron": (truncated_tetrahedron, {}, 7),
    "tetrahedron2": (truncated_tetrahedron, {"ratio": 2.0}, 7),
}


@pytest.mark.parametrize("name", MODULES)
def test_one_self_stress_and_its_mechanisms(name):
    """Every module has one self-stress, its cables in tension and its struts compressed, and
    as many mechanisms as Maxwell's count leaves (``m - s = b - (3 n - 6)``); the prestress
    stiffens them, and the module is super-stable."""
    make, options, count = MODULES[name]
    t = make(**options)
    assert len(t.self_stresses()) == 1
    assert len(t.mechanisms()) == count == 1 + 3 * t.n_nodes - 6 - t.n_members
    f = t.prestress()
    assert np.abs(t.equilibrium_matrix() @ f).max() < 1e-12
    assert f[t.cables].min() > 0 > f[~t.cables].max()
    assert f.min() == pytest.approx(-1.0)
    r = t.rigidity()
    assert r["prestress_stable"] and r["super_stable"]
    # the mechanisms lengthen no member
    for u in t.mechanisms():
        d = u[t.members[:, 1]] - u[t.members[:, 0]]
        assert np.abs((d * t.directions).sum(axis=1)).max() < 1e-12


def test_the_expanded_octahedron():
    """Its cables are of √(3/8) and bear 1/√6 of the force of its struts; with its cables
    pushed and its struts pulled it is unstable, and with one cable more as a strut no
    self-stress suits it."""
    t = expanded_octahedron()
    assert np.allclose(t.lengths[t.cables], math.sqrt(3 / 8))
    assert np.allclose(t.prestress()[t.cables], 1 / math.sqrt(6))
    assert not t.rigidity(-t.prestress())["super_stable"]
    with pytest.raises(ValueError, match="no self-stress"):
        replace(t, cables=np.arange(t.n_members) > 6).prestress()


#: The affine moduli of one module in its cell (Al Sabouni-Zawadzka et al. 2027): the entry of
#: the stiffness, then its parts of the struts, of the cables (per ``k``, their axial stiffness
#: over that of the struts) and of the prestress (per ``σ``, the struts at ``-σ/√10`` and the
#: cables at ``σ/√60``), in units of ``EA / a²``, ``a`` the length of the struts (the height of the
#: cell for ``rotated_2``)
AFFINE = {
    "regular": [(0, 0, 2.0, 2.44949, 0.31623), (1, 1, 2.0, 2.44949, 0.31623),
                (2, 2, 2.0, 2.44949, 0.31623), (0, 1, 0.0, 1.224745, -0.158114)],
    "rotated_1": [(0, 0, 1.36, 2.841408, 0.063245), (1, 1, 2.0, 2.44949, 0.3162),
                  (0, 1, 0.0, 1.224744, -0.158114), (0, 2, 0.64, 0.832828, 0.094869)],
    "rotated_2": [(0, 0, 0.857145, 2.624459, -0.067763), (2, 2, 0.5714, 2.799429, -0.1807),
                  (0, 1, 0.285714, 0.874819, -0.022588), (0, 2, 0.571431, 0.699856, 0.090351)],
}  # fmt: skip


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_the_affine_moduli(orientation):
    """The affine stiffness of one module in its cell is that of the closed forms published
    for the three orientations, and so is its change under prestress, for members of a given
    stiffness ``EA / L``."""
    t = expanded_octahedron(orientation)
    one = replace(t, periods=t.cell)
    a = t.cell[2] if orientation == "rotated_2" else 1.0
    k, sigma = 0.3, 1e-3
    ea = np.where(t.cables, k, 1.0)
    force = sigma * math.sqrt(0.1) * t.prestress()
    c0 = one.effective_stiffness(ea, affine=True) * a**2
    c1 = one.effective_stiffness(ea - force, force, affine=True) * a**2
    for i, j, struts, cables, stress in AFFINE[orientation]:
        assert c0[i, j] == pytest.approx(struts + cables * k, abs=1e-4)
        assert (c1 - c0)[i, j] / sigma == pytest.approx(stress, abs=1e-4)


def _repeated(orientation, radii=(0.075, 0.0425)):
    """The lattice of a module as a pin-jointed tensegrity (its mirror images with it)."""
    t = expanded_octahedron(orientation)
    n = tuple(2 if a in t.mirrored else 1 for a in range(3))
    return lattice_structure(n, t.cell, t.families(), radii)


def test_a_lattice_of_pinned_bars():
    """The stiffness of a repeated module without prestress is that of its frame of beams so
    thin that they do not bend; the prestress stiffens it, and its nodes never make it stiffer
    than the affine estimate."""
    s = _repeated("regular", (0.0075, 0.00425))
    t = Tensegrity.from_structure(s)
    assert (t.n_nodes, t.n_members, len(t.mechanisms())) == (6, 30, 1)
    ea = t.axial(1.0)
    pinned = t.effective_stiffness(ea)
    frame = effective_stiffness(s, {"young": 1.0, "poisson": 0.3}, joints="none").stiffness
    assert np.allclose(frame, pinned, atol=3e-3 * pinned.max())
    young = []
    for level in (0.0, 0.01, 0.05):
        f = level * ea.max() * t.prestress()
        free, affine = t.effective_stiffness(ea, f), t.effective_stiffness(ea, f, affine=True)
        assert np.linalg.eigvalsh(affine - free).min() > -1e-12 * affine.max()
        young.append(1 / np.linalg.inv(free)[0, 0])
    assert young[0] < young[1] < young[2]


def test_a_lattice_stiff_by_its_prestress_alone():
    """Pinned, the lattice of the octahedra on their triangles has no stiffness; prestressed it
    has one, which grows with the prestress."""
    t = Tensegrity.from_structure(_repeated("rotated_2"))
    ea = t.axial(1.0)
    top = t.effective_stiffness(ea, affine=True).max()
    least = [np.linalg.eigvalsh(t.effective_stiffness(ea, v * ea.max() * t.prestress()))[0]
             for v in (0.0, 0.01, 0.05)]  # fmt: skip
    assert abs(least[0]) < 1e-9 * top
    assert 1e-3 * top < least[1] < least[2]


def test_the_tangent_is_the_derivative_of_the_forces():
    """Central differences of the forces of the nodes of a prestressed prism."""
    t = prism(3, 1.1, 0.6)
    ea = np.where(t.cables, 0.2, 1.0)
    f = 0.02 * t.prestress()
    rest = t.rest_lengths(ea, f)

    def resultant(x):
        x = x.reshape(-1, 3)
        d = t.vectors_at(x)
        length = np.linalg.norm(d, axis=1)
        pull = (ea * (length / rest - 1) / length)[:, None] * d
        out = np.zeros_like(x)
        np.add.at(out, t.members[:, 1], pull)
        np.add.at(out, t.members[:, 0], -pull)
        return out.ravel()

    x, h = t.nodes.ravel(), 1e-6
    slope = np.array([(resultant(x + h * e) - resultant(x - h * e)) / (2 * h)
                      for e in np.eye(len(x))]).T  # fmt: skip
    k = t.tangent(ea, f).toarray()
    assert np.abs(slope - k).max() < 1e-8 * np.abs(k).max()


def test_the_shape_is_found_again():
    """From nodes moved at random, the members cut to their rest lengths pull the module back
    into the shape and the forces that they were cut for."""
    t = expanded_octahedron()
    ea = np.where(t.cables, 0.1, 1.0)
    f = 0.005 * t.prestress()
    rng = np.random.default_rng(1)
    start = t.nodes + 0.05 * rng.standard_normal(t.nodes.shape)
    state = t.equilibrium(ea, t.rest_lengths(ea, f), start=start)
    assert state.converged and not state.slack.any()
    assert np.allclose(state.forces, f, atol=1e-10)
    assert np.allclose(np.linalg.norm(t.vectors_at(state.nodes), axis=1), t.lengths)


@pytest.mark.parametrize("level", [0.0, 0.01, 0.05])
def test_a_pressed_prism(level):
    """A prism keeps its symmetry between plates: its force is that of the least energy of its
    height, radius and turn, here minimized by themselves."""
    height, radius = 1.1, 0.6
    t = prism(3, height, radius)
    strut, cable = 1.0, 0.2
    ea = np.where(t.cables, cable, strut)
    rest = t.rest_lengths(ea, level * t.prestress())
    path = t.press(ea, rest, shortening=0.1, steps=10)
    lengths = rest[0], rest[3], rest[-1]  # a strut, a cable of a triangle, one between them

    def energy(v, h):
        r, turn = v
        long = math.sqrt(h * h + 2 * r * r * (1 - math.cos(turn + 2 * math.pi / 3)))
        side = math.sqrt(h * h + 2 * r * r * (1 - math.cos(turn)))
        out = 0.0
        now = long, math.sqrt(3) * r, side
        for n, e, length, l0 in zip((3, 6, 3), (strut, cable, cable), now, lengths, strict=True):
            strain = length / l0 - 1
            out += n * 0.5 * e * strain**2 * l0 * (e == strut or strain > 0)
        return out

    def least(h):
        options = {"xatol": 1e-11, "fatol": 1e-17, "maxiter": 4000}
        start = [radius, math.pi / 6]
        return optimize.minimize(energy, start, (h,), method="Nelder-Mead", options=options).fun

    for step in (1, 5, 10):
        h, d = height - path.shortening[step], 1e-4
        expected = (least(h - d) - least(h + d)) / (2 * d)
        assert path.force[step] == pytest.approx(expected, rel=1e-5, abs=1e-8)


def test_cables_go_slack():
    """Pressed far, the octahedron loses tension in some cables, which bear nothing."""
    t = expanded_octahedron()
    ea = np.where(t.cables, 0.1, 1.0)
    path = t.press(ea, t.rest_lengths(ea, 0.005 * t.prestress()), shortening=0.3, steps=15)
    assert len(path.states) == 16
    last = path.states[-1]
    assert last.slack.any() and np.all(last.forces[last.slack] == 0.0)
    assert not last.slack[~t.cables].any()
    assert not path.states[1].slack.any()


def test_a_prestrained_frame():
    """The frames in large rotations with pinned joints, their struts given the same lengths at
    rest, find the same shape and forces as the tensegrity whose cables cannot go slack."""
    t = prism(3, 1.1, 0.6)
    radii = np.where(t.cables, 0.02, 0.05)
    young = 1.0
    ea = young * np.pi * radii**2
    strain = np.where(t.cables, -0.03, 0.0)
    frame = NonlinearFrame(StrutFrame(t.nodes, t.members, radii, young, 0.3, 1.0), elements=1,
                           joints="pinned").prestrain(strain)  # fmt: skip
    low, high = np.flatnonzero(t.nodes[:, 2] < 0), np.flatnonzero(t.nodes[:, 2] > 0)
    fixed = {frame.dof(n, 2): 0.0 for n in low}
    fixed.update({frame.dof(low[0], 0): 0.0, frame.dof(low[0], 1): 0.0, frame.dof(low[1], 0): 0.0})
    path = frame.path(fixed, {frame.dof(n, 2): -1.0 for n in high}, 0.05, steps=4)
    held = np.zeros(t.nodes.shape, dtype=bool)
    held[:, 2] = True
    values = np.zeros(t.nodes.shape)
    for lam, force in ((path.lam[0], path.force[0]), (path.lam[-1], path.force[-1])):
        values[high, 2] = -lam
        # the frame refers its strains to the lengths of the drawing, not to those at rest
        state = t.equilibrium(ea * (1 + strain), t.lengths * (1 + strain), held=held,
                              values=values, slack=False)  # fmt: skip
        assert state.converged
        assert force == pytest.approx(-state.reactions[high, 2].sum(), rel=1e-5)
    assert path.force[0] != 0.0


def test_from_a_finite_structure():
    """The finite structure as a tensegrity, its families its struts and its cables."""
    s = lattice_structure((2, 1, 1), 1.0, expanded_octahedron().families(), (0.075, 0.0425))
    t = Tensegrity.from_structure(s, cables=("regular_cables",), periodic=False)
    assert t.n_nodes == s.n_nodes and not t.periodic
    assert int((~t.cables).sum()) == 12
    assert np.allclose(t.radii[~t.cables], 0.075)


def test_a_module_in_a_larger_box():
    """In a box longer than its cell, a module keeps its size and is joined to the next ones by
    links along the axis, which carry what it carries."""
    t = expanded_octahedron()
    struts, cables = t.families((1.25, 1.0, 1.0))
    assert len(struts.struts) == 6 + 4 and len(cables.struts) == 24
    s = lattice_structure((1, 1, 1), (1.25, 1.0, 1.0), (struts, cables), (0.075, 0.0425))
    assert np.sort(np.unique(s.lengths().round(9)))[0] == pytest.approx(0.125)
    c = effective_stiffness(s, {"young": 1.0, "poisson": 0.3}, joints="none")
    assert np.linalg.eigvalsh(c.stiffness)[0] > 0
    with pytest.raises(ValueError, match="box"):
        t.families((0.9, 1.0, 1.0))


def test_refusals():
    t = expanded_octahedron()
    with pytest.raises(ValueError, match="orientation"):
        expanded_octahedron("tilted")
    with pytest.raises(ValueError, match="three struts"):
        prism(2)
    with pytest.raises(ValueError, match="periods"):
        t.effective_stiffness(1.0)
    one = replace(t, periods=t.cell)
    with pytest.raises(ValueError, match="equilibrium"):
        one.effective_stiffness(1.0, np.where(t.cables, 1.0, -1.0))
    with pytest.raises(ValueError, match="with its cell"):
        prism().families()
    with pytest.raises(ValueError, match="radii"):
        t.axial()
