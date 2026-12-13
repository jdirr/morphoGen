"""Lattice gases of random media (Jeulin 2021, §16.5) and flooding trees of random
functions (§5.9.3): the collisions keep the mass and momentum of each node, the
decomposition keeps the particles, the Schlögl reaction leaves its nodes at its stable
states, the aggregate grows as a fractal; the flooding tree of known wells, and the maxima
of a Boolean random function at ``θ E[F(H)]`` per unit volume."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.analysis import boolean_maxima_density, flooding_tree
from morphogen.automata import lattice_gas as lg
from morphogen.distributions import Uniform
from morphogen.models import LatticeGas
from morphogen.models.base import Microstructure
from morphogen.models.random_functions import BooleanFunction


def test_collisions_keep_mass_and_momentum():
    """Every state of a node goes to a state of its class: the same number of particles and
    the same momentum; the 128 states fall into 80 classes."""
    members, start, size = lg.collision_classes()
    assert len(set(start.tolist())) == 80 and len(members) == 128
    for s in range(128):
        for m in members[start[s] : start[s] + size[s]]:
            assert bin(int(m)).count("1") == bin(s).count("1")
            for e in (lg.EX, lg.EY):
                assert sum(int(e[c]) for c in range(6) if m >> c & 1) == sum(
                    int(e[c]) for c in range(6) if s >> c & 1
                )


def test_the_three_gases():
    """Decomposition: the particles kept, three species in about equal shares; Schlögl:
    the nodes at 0 or 6 particles but a few; aggregation: a connected aggregate whose mass
    within ``r`` of its seed grows as ``r^α``, ``α`` near the book's 1.736 for the rule A."""
    rng = np.random.default_rng(3)
    occ, spec, _ = lg.simulate("decomposition", (64, 64), rng, steps=200, density=0.75)
    n0 = int(lg.counts(occ).sum())
    occ2, _, _ = lg.simulate("decomposition", (64, 64), np.random.default_rng(3), steps=0,
                                 density=0.75)  # fmt: skip
    assert n0 == int(lg.counts(occ2).sum())
    shares = [np.mean(spec[spec > 0] == s) for s in (1, 2, 3)]
    assert shares == pytest.approx([1 / 3] * 3, abs=0.06)
    occ, _, _ = lg.simulate("schlogl", (96, 96), np.random.default_rng(1), steps=150,
                            density=1.4)  # fmt: skip
    n = lg.counts(occ)
    assert np.mean((n == 0) | (n >= 5)) > 0.55
    _, _, solid = lg.simulate("aggregation", (160, 160), np.random.default_rng(2), steps=1500,
                              density=1.4)  # fmt: skip
    i, j = np.nonzero(solid)
    x = i + 0.5 * (j % 2) - 80.0
    y = (j - 80.0) * math.sqrt(3.0) / 2.0
    r = np.hypot(x, y)
    radii = np.array([4.0, 8.0, 16.0])
    mass = np.array([np.sum(r <= q) for q in radii])
    alpha = np.polyfit(np.log(radii), np.log(mass), 1)[0]
    assert solid.sum() > 500 and 1.5 < alpha < 1.95


def test_the_model_and_its_round_trip():
    """The model's phases (four for three species), periodic, read back from its dict."""
    domain = mg.Domain((32.0, 32.0, 1.0), periodic=True)
    m = LatticeGas(mode="decomposition", steps=100)
    micro = m.generate(domain, seed=1)
    img = micro.voxelize(shape=(32, 32, 1)).data
    assert set(np.unique(img)) <= {0, 1, 2, 3} and m.classes == 4
    back = Microstructure.from_dict(micro.to_dict())
    assert np.array_equal(back.voxelize(shape=(32, 32, 1)).data, img)
    assert LatticeGas(mode="schlogl").theory()["stable_high"] == 6.0
    with pytest.raises(ValueError, match="mode"):
        LatticeGas(mode="fhp")


def test_flooding_trees():
    """Three cone wells: three leaves, two joins at the saddles, the root last; the maxima of
    a Boolean random function of cones, ``θ E[F(H)]`` per unit volume (within 6 %)."""
    y, x = np.meshgrid(np.arange(60), np.arange(60))
    wells = [(10, 10, 0.0), (45, 15, 1.0), (30, 48, 2.0)]
    f = np.min([np.hypot(x - a, y - b) + d for a, b, d in wells], axis=0)
    tree = flooding_tree(f, periodic=False)
    assert tree.n_leaves == 3 and len(tree.levels) == 5
    assert sorted(tree.levels[tree.leaves].tolist()) == [0.0, 1.0, 2.0]
    assert list(tree.children()[3:]) == [2, 2] and tree.parents[-1] == -1
    assert tree.depths().max() == 2
    m = BooleanFunction(radius=Uniform(0.6, 1.4), coverage=1.0, volume_fraction=0.4)
    domain = mg.Domain.cube(8.0, periodic=True)
    counts = [flooding_tree(m.generate(domain, seed=s).field(shape=(100, 100, 100)),
                            maxima=True).n_leaves / 8.0**3 for s in range(2)]  # fmt: skip
    assert np.mean(counts) == pytest.approx(boolean_maxima_density(m), rel=0.06)
