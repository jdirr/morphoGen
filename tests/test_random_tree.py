"""Random trees of a binary branching process (Jeulin 2021, §5.9 and exercise 5.10.2): the
generations, extinction and size of Galton–Watson trees, the Markov tree of exponential
lengths (5.55), and the laws of the distances of the nodes of the random walks."""

import math

import numpy as np
import pytest
from scipy import stats

import morphogen as mg
from morphogen.distributions import Gamma
from morphogen.models import RandomTree
from morphogen.models.random_tree import catalan, grow


def test_galton_watson_generations_extinction_and_sizes():
    """``E N_k = (2p)^k``, ``Var N_k`` (5.50), the extinction probability ``q/p`` above
    ``p = 1/2``, and ``P(Y = 2n - 1) = C_(n-1) p^(n-1) q^n`` (5.52) with ``E Y = 1/(1 -
    2p)``."""
    rng = np.random.default_rng(1)
    n = 200_000
    m = RandomTree(branching_probability=0.4, generations=6)
    tree, generation, parent = grow(rng, n, 0.4, 6)
    assert np.all(parent[parent >= 0] < np.nonzero(parent >= 0)[0])  # parents first
    sizes = np.bincount(tree * 7 + generation, minlength=7 * n).reshape(n, 7)
    k = np.arange(7)
    assert sizes.mean(axis=0) == pytest.approx(m.generation_mean(k), rel=0.02)
    assert sizes.var(axis=0)[1:] == pytest.approx(m.generation_variance(k)[1:], rel=0.05)
    total = np.bincount(tree, minlength=n)
    law = m.total_law(np.arange(1, 5))
    assert [np.mean(total == 2 * j - 1) for j in range(1, 5)] == pytest.approx(law, abs=0.003)
    assert [catalan(j) for j in range(6)] == [1, 1, 2, 5, 14, 42]
    assert m.theory()["mean_total_branches"] == pytest.approx(5.0)
    assert m.theory()["mean_branches_per_tree"] == pytest.approx(sizes.sum(axis=1).mean(),
                                                                 rel=0.02)  # fmt: skip
    p = 0.6
    tree, generation, _ = grow(rng, 20_000, p, 25)  # (the rest dies out within 0.8^25)
    alive = np.zeros(20_000, dtype=bool)
    alive[tree[generation == 25]] = True
    assert 1.0 - alive.mean() == pytest.approx(
        RandomTree(branching_probability=p).extinction_probability(), abs=0.015
    )
    critical = RandomTree(branching_probability=0.5)
    assert critical.generation_variance(np.array([3.0])) == pytest.approx([3.0])


def test_markov_tree_of_exponential_lengths():
    """Exponential lengths of rate ``λ + μ`` and ``p = λ/(λ + μ)``: the branches crossing the
    distance ``t`` from the root along the paths, ``E N(t) = exp((λ - μ) t)`` and its
    variance (5.55)."""
    m = RandomTree(branching_probability=0.6, walk="isotropic",
                   length=Gamma(0.5, 0.5), generations=14)  # fmt: skip
    theory = m.theory()
    assert theory["birth_rate"] == pytest.approx(1.2) and theory["death_rate"] == pytest.approx(0.8)
    rng = np.random.default_rng(3)
    trees = 20_000
    tree, generation, parent = grow(rng, trees, 0.6, 14)  # paths to t = 2 take ~5
    lengths = rng.exponential(0.5, len(tree))
    start = np.zeros(len(tree))
    for k in range(1, 15):  # a generation after its parents
        child = generation == k
        start[child] = start[parent[child]] + lengths[parent[child]]
    end = start + lengths
    t = np.array([0.5, 1.0, 2.0])
    crossing = [np.bincount(tree[(start < x) & (end >= x)], minlength=trees) for x in t]
    mean, var = m.markov_moments(t)
    assert [c.mean() for c in crossing] == pytest.approx(mean, rel=0.03)
    assert [c.var() for c in crossing] == pytest.approx(var, rel=0.08)
    with pytest.raises(ValueError, match="exponential"):
        RandomTree(walk="gaussian").markov_moments(1.0)


def test_distances_of_the_nodes_of_the_walks():
    """Normal branches: ``|X|² / (d s²)`` of χ² law with 3 degrees of freedom at the depth
    ``d``; directed branches: the height of Gamma law ``Γ(d, s)`` (exercise 5.10.2)."""
    box = mg.Domain.cube(10.0, periodic=False)
    for walk in ("gaussian", "directed"):
        m = RandomTree(branching_probability=0.5, walk=walk, step=0.7, generations=4,
                       trees=4000)  # fmt: skip
        start, end, tree, generation, _ = m.nodes(np.random.default_rng(5), box)
        roots = start[generation == 0][tree[generation == 3]]  # the root of each node
        depth = 4  # the end of a branch of the generation 3: four branches from its root
        x = end[generation == 3] - roots
        if walk == "gaussian":
            stat = np.sum(x * x, axis=1) / (depth * 0.7**2)
            assert stats.kstest(stat, stats.chi2(3).cdf).pvalue > 0.01
        else:
            assert stats.kstest(x[:, 2], stats.gamma(depth, scale=0.7).cdf).pvalue > 0.01
            lateral = np.sum(x[:, :2] ** 2, axis=1) / (depth * 0.7**2)
            assert stats.kstest(lateral, stats.chi2(2).cdf).pvalue > 0.01


def test_realizations_and_errors():
    m = RandomTree(branching_probability=0.7, walk="directed", step=1.5, radius=0.3,
                   taper=2.0 ** (-1.0 / 3.0), generations=6, trees=3, roots="bottom")  # fmt: skip
    micro = m.generate(mg.Domain.cube(12.0, periodic=False), seed=4)
    assert micro.summary()["trees"] == 3 and micro.voxelize(shape=32).data.any()
    radii = micro.segments.radii
    assert radii.max() == pytest.approx(0.3) and radii.min() >= 0.3 * 0.79**6 - 1e-9
    periodic = m.generate(mg.Domain.cube(12.0, periodic=True), seed=4)
    assert periodic.voxelize(shape=32).data.any()
    assert m.expected_count(mg.Domain.cube(1.0)) == pytest.approx(3 * m.mean_branches())
    assert m.mean_branches() == pytest.approx(sum(1.4**k for k in range(7)))
    assert math.isinf(m.theory()["mean_total_branches"])
    with pytest.raises(ValueError, match="walk"):
        RandomTree(walk="brownian")
    with pytest.raises(ValueError, match="roots"):
        RandomTree(roots="top")
