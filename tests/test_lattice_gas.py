"""Lattice gases of random media (Jeulin 2021, §16.5) and flooding trees of random
functions (§5.9.3): the collisions keep the mass and momentum of each node, the
decomposition keeps the particles, the Schlögl reaction leaves its nodes at its stable
states, the aggregate grows as a fractal, and its variants (disintegration, germination,
a cold plate, colours, scatterers, the coating of a substrate); the flooding tree of known
wells, and the maxima of a Boolean random function at ``θ E[F(H)]`` per unit volume."""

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


def _neighbours(field):
    """The values of a field at the six neighbours of each node (periodic)."""
    j_odd = (np.arange(field.shape[1]) % 2 == 1)[None, :]
    return [np.where(j_odd, np.roll(np.roll(field, -int(lg.DI_ODD[c]), 0), -int(lg.DJ[c]), 1),
                     np.roll(np.roll(field, -int(lg.DI_EVEN[c]), 0), -int(lg.DJ[c]), 1))
            for c in range(6)]  # fmt: skip


def _mass_exponent(solid, centre):
    """The exponent of the mass of an aggregate within 4, 8 and 16 nodes of its seed."""
    i, j = np.nonzero(solid == 1)
    r = np.hypot(i + 0.5 * (j % 2) - centre, (j - centre) * math.sqrt(3.0) / 2.0)
    radii = np.array([4.0, 8.0, 16.0])
    return np.polyfit(np.log(radii), np.log([np.sum(r <= q) for q in radii]), 1)[0]


def test_the_variants_of_the_aggregation():
    """§16.5.5: the disintegration ``p-`` makes the aggregate more compact (the exponent of its
    mass nearer 2); the continuous germination adds ``p_g`` seeds per free node and cycle
    (within 25 %); a downward force deposits more of the suspension on a cold plate, and low;
    two colours sticking only to their own leave every grown node next to one of its colour."""
    kw = {"steps": 1200, "density": 1.4}
    _, _, plain = lg.simulate("aggregation", (120, 120), np.random.default_rng(2), **kw)
    _, _, compact = lg.simulate("aggregation", (120, 120), np.random.default_rng(2),
                                disintegration=0.02, **kw)  # fmt: skip
    assert _mass_exponent(compact, 60) > _mass_exponent(plain, 60) + 0.15
    *_, fixed = lg.simulate("aggregation", (120, 120), np.random.default_rng(3), steps=500,
                            density=1.4, germination=2e-5, full=True)  # fmt: skip
    assert fixed.sum() - 1 == pytest.approx(2e-5 * 500 * 120 * 120, rel=0.25)
    grown = []
    for deflection in (0.0, 0.1):
        *_, solid, _, fixed = lg.simulate("aggregation", (96, 96), np.random.default_rng(4),
                                          steps=800, density=1.4, plate=True,
                                          deflection=deflection, full=True)  # fmt: skip
        assert solid[:, 0].all() and (solid[:, -1] == 2).all()
        grown.append(np.nonzero((solid == 1) & (fixed == 0))[1])
    assert len(grown[1]) > 1.5 * len(grown[0]) and grown[1].mean() < 0.35 * 96
    *_, solid, colour, fixed = lg.simulate("aggregation", (96, 96), np.random.default_rng(5),
                                           steps=800, density=1.4, colours=2,
                                           seeds=[(30, 48), (66, 48)],
                                           affinities=(1.0, 0.0, 0.0, 1.0), full=True)  # fmt: skip
    near = _neighbours(np.where(solid == 1, colour, 0))
    for k in (1, 2):
        mine = (solid == 1) & (fixed == 0) & (colour == k)
        assert mine.sum() > 50 and all(np.any([n[mine] == k for n in near], axis=0))


def test_scatterers_and_the_coating():
    """Scatterers reverse the velocities and keep the particles: over scatterers everywhere,
    the gas is back to its start after two cycles. The coating (§16.5.6, Fig. 16.21): the
    collisions of an immiscible gas keep a dense droplet together, where those of a plain gas
    dissolve it; the projected droplets solidify on the substrate."""
    start, _, _ = lg.simulate("decomposition", (32, 32), np.random.default_rng(1), steps=0,
                              density=2.0, scatterers=1.0)  # fmt: skip
    back, _, _ = lg.simulate("decomposition", (32, 32), np.random.default_rng(1), steps=2,
                             density=2.0, scatterers=1.0, change=(0.0, 0.0, 0.0))  # fmt: skip
    assert np.array_equal(back, start)
    gas = [lg.simulate("decomposition", (64, 64), np.random.default_rng(1), steps=k,
                       density=0.75, scatterers=0.3)[0] for k in (0, 100)]  # fmt: skip
    n = [lg.counts(occ).sum() for occ in gas]
    assert n[0] == n[1] > 0
    share = {}
    for immiscible in (True, False):
        occ, spec, _ = lg.simulate("coating", (96, 96), np.random.default_rng(4), steps=300,
                                   density=3.5, droplets=3, droplet_radius=10.0,
                                   solidification=(0, 0, 0), immiscible=immiscible)  # fmt: skip
        bits = ((occ[:, :, None] >> np.arange(7)) & 1) > 0
        red = ((spec == 2) & bits).sum(axis=2).astype(float)
        blue = ((spec == 1) & bits).sum(axis=2).astype(float)
        nr, nb = lg.neighbourhood_sum(red), lg.neighbourhood_sum(blue)
        share[immiscible] = (red * nr / np.maximum(nr + nb, 1)).sum() / red.sum()
    assert share[True] > 0.85 and share[False] < 0.5
    *_, solid, _, fixed = lg.simulate("coating", (96, 96), np.random.default_rng(4), steps=400,
                                      density=0.7, deflection=0.15, droplets=3,
                                      droplet_radius=10.0, full=True)  # fmt: skip
    coat = (solid == 1) & (fixed == 0)
    assert coat.sum() > 50 and all(np.any([n[coat] == 1 for n in _neighbours(solid)], axis=0))
    m = LatticeGas(mode="coating", steps=60, droplet_radius=4.0)
    domain = mg.Domain((32.0, 32.0, 1.0), periodic=True)
    micro = m.generate(domain, seed=2)
    img = micro.voxelize(shape=(32, 32, 1)).data
    assert set(np.unique(img)) <= {0, 1, 2} and m.classes == 3
    back = Microstructure.from_dict(micro.to_dict())
    assert np.array_equal(back.voxelize(shape=(32, 32, 1)).data, img)
    assert m.theory()["deflection"] == 0.15 and m.theory()["mean_solidification"] == (
        pytest.approx(0.01 + 0.2 * 0.79)
    )
    agg = LatticeGas(mode="aggregation", colours=2, affinities=(1, 0.2, 0.2, 1), steps=50,
                     seeds=3, disintegration=0.01, germination=1e-4)  # fmt: skip
    assert agg.classes == 3 and set(np.unique(agg.generate(domain, seed=1).voxelize(
        shape=(32, 32, 1)).data)) <= {0, 1, 2}  # fmt: skip
    for bad in ({"colours": 7}, {"colours": 2, "affinities": (1.0,)},
                {"solidification": (0.1, 2.0, 0.5)}, {"deflection": 1.5}):  # fmt: skip
        with pytest.raises(ValueError):
            LatticeGas(mode="aggregation", **bad)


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
