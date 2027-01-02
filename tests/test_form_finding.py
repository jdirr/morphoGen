"""Form-finding of tensegrities (:mod:`morphogen.lattices.formfinding`, docs/theory.md §504),
from rough shapes: the known force densities and the longest struts of prisms, of the expanded
octahedron and of the truncated tetrahedron."""

import math

import numpy as np
import pytest
from scipy import optimize

from morphogen.lattices.formfinding import force_density_form, longest_struts
from morphogen.lattices.tensegrity import (
    Tensegrity,
    expanded_octahedron,
    prism,
    truncated_tetrahedron,
)


def _rough(t, size, seed=0):
    rng = np.random.default_rng(seed)
    return t.with_nodes(t.nodes + size * rng.standard_normal(t.nodes.shape))


def test_the_densities_of_the_octahedron():
    """From the densities ±1 and nodes moved at random: the cables at 2/3 of the density of
    the struts, and a super-stable shape in equilibrium near the one given."""
    t = expanded_octahedron()
    f = force_density_form(_rough(t, 0.05))
    assert np.allclose(f.densities[t.cables], 2 / 3, atol=1e-8)
    assert np.allclose(f.densities[~t.cables], -1.0)
    assert f.unbalance < 1e-8
    summary = f.summary()
    assert summary["super_stable"] and summary["self_stresses"] == 1
    assert np.abs(f.tensegrity.nodes - t.nodes).max() < 0.15


def test_grouped_densities():
    """Three groups of members (the struts, the triangles, the cables between them) leave a
    family of densities: those found are of it (the force densities of the closed form with the
    same ratio of its cables), and the shape is in equilibrium."""
    t = truncated_tetrahedron()
    groups = np.r_[np.zeros(6), np.ones(12), np.full(6, 2)]
    f = force_density_form(_rough(t, 0.02), [-1.5, 1.0, 1.0], groups=groups)
    strut, triangle, between = f.densities[0], f.densities[6], f.densities[-1]
    known = truncated_tetrahedron(between / triangle)
    q = known.prestress() / known.lengths
    assert triangle / strut == pytest.approx(q[6] / q[0], rel=1e-7)
    assert f.unbalance < 1e-8 and f.summary()["super_stable"]


def _longest_prism(n):
    """The strut of a prism whose cables are all of length 1, turned by π/2 - π/n."""
    r = 0.5 / math.sin(math.pi / n)
    turn = math.pi / 2 - math.pi / n
    height2 = 1 - 2 * r * r * (1 - math.cos(turn))
    return math.sqrt(height2 + 2 * r * r * (1 - math.cos(turn + 2 * math.pi / n)))


@pytest.mark.parametrize("n", [3, 4, 5])
def test_the_longest_struts_of_prisms(n):
    """The struts reach the length of the closed form, at the turn of the self-stress."""
    f = longest_struts(_rough(prism(n), 0.1, seed=n))
    t = f.tensegrity
    assert np.allclose(t.lengths[~t.cables], _longest_prism(n), rtol=1e-6)
    assert np.allclose(t.lengths[t.cables], 1.0, atol=1e-6)
    assert np.all(f.forces[t.cables] > 0) and f.unbalance < 1e-5


def test_the_longest_struts_of_the_octahedron():
    f = longest_struts(_rough(expanded_octahedron(), 0.1))
    t = f.tensegrity
    assert np.allclose(t.lengths[~t.cables], math.sqrt(8 / 3), rtol=1e-7)
    assert np.allclose(f.densities[t.cables], 2 / 3, atol=1e-5)
    # twice the cables, twice the struts; struts in other proportions, another shape
    twice = longest_struts(_rough(expanded_octahedron(), 0.1), cables=2.0)
    assert np.allclose(twice.tensegrity.lengths[~t.cables], 2 * math.sqrt(8 / 3), rtol=1e-7)
    share = np.array([1.0, 1.0, 1.1, 1.1, 1.0, 1.0])
    other = longest_struts(expanded_octahedron(), struts=share).tensegrity
    ratio = other.lengths[~t.cables] / share
    assert np.allclose(ratio, ratio[0], rtol=1e-6)


def test_the_longest_struts_of_the_tetrahedron():
    """The proportions of the closed form at which its two kinds of cables are equal."""

    def gap(ratio):
        length = truncated_tetrahedron(ratio).lengths
        return length[6] - length[-1]

    known = truncated_tetrahedron(optimize.brentq(gap, 0.5, 4.0))
    f = longest_struts(_rough(truncated_tetrahedron(), 0.05))
    struts = f.tensegrity.lengths[~f.tensegrity.cables]
    assert np.allclose(struts, 1.0 / known.lengths[6], rtol=1e-6)


def test_cut_cables_find_the_shape():
    """A module of unknown shape from its members: stiff struts of √(8/3) and short cables of
    rest length 0.99 settle near the longest struts, and the cables share their tension."""
    t = expanded_octahedron()
    rest = np.where(t.cables, 0.99, math.sqrt(8 / 3))
    rough = _rough(t, 0.05).with_nodes(1.6 * _rough(t, 0.05).nodes)
    state = rough.equilibrium(np.where(t.cables, 1.0, 1e3), rest)
    assert state.converged
    tension = state.forces[t.cables]
    assert np.allclose(tension, tension.mean(), rtol=1e-4) and tension.mean() > 0


def test_refusals():
    t = expanded_octahedron()
    one = Tensegrity(t.nodes, t.members, t.cables, periods=(1.0, 1.0, 1.0))
    for find in (force_density_form, longest_struts):
        with pytest.raises(ValueError, match="free in space"):
            find(one)
    with pytest.raises(ValueError, match="densities"):
        force_density_form(t, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="groups"):
        force_density_form(t, groups="length")
    with pytest.raises(ValueError, match="struts and cables"):
        longest_struts(Tensegrity(t.nodes, t.members, np.ones(t.n_members, dtype=bool)))
    with pytest.raises(ValueError, match="positive"):
        longest_struts(t, cables=0.0)
    flat = t.with_nodes(t.nodes * [1.0, 1.0, 1e-9])
    with pytest.raises(ValueError, match="flat"):
        force_density_form(flat)
