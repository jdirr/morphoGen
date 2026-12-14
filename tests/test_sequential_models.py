"""The dead leaves and sequential models of Jeulin (2021), ch. 11–12: the packings of the
intact grains of the dead leaves, the dead leaves of rank m, the sequential Cox Boolean
models and the conditional dead leaves, set against their theory, their special cases
and a brute-force simulation."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.kernels.sequential import intact_grains, sequential_states
from morphogen.models import (
    ConditionalDeadLeaves,
    DeadLeavesModel,
    DeadLeavesPacking,
    SequentialCoxBoolean,
)
from morphogen.models.sequential import dilation_ratio
from morphogen.theory import sphere_covariogram


def _brute_states(c, r, t, u, rates, rate_max, mode, lengths, periodic):
    """The sequential implantation, each candidate against all the kept ones."""
    kept = np.zeros(len(r), dtype=bool)
    for s in range(len(r)):
        idx = np.nonzero(kept[:s])[0]
        d = c[s] - c[idx]
        if periodic:
            d -= lengths * np.round(d / lengths)
        cover = idx[np.einsum("ij,ij->i", d, d) <= r[idx] ** 2]
        if mode == 0:
            st = t[cover.min()] if len(cover) else 0
        elif mode == 1:
            st = t[cover.max()] if len(cover) else 0
        else:
            st = int(np.bitwise_or.reduce(1 << (t[cover] - 1))) if len(cover) else 0
        kept[s] = u[s] * rate_max[t[s]] < rates[st, t[s]]
    return kept


@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("periodic", [True, False])
def test_the_sequential_kernel_against_brute_force(mode, periodic):
    rng = np.random.default_rng(mode + 3 * periodic)
    lengths = np.array([8.0, 7.0, 9.0])
    n = 600
    c = rng.random((n, 3)) * lengths
    r = rng.uniform(0.4, 1.2, n)
    t = rng.integers(1, 3, n)
    u = rng.random(n)
    rates = rng.random((8 if mode == 2 else 3, 3))
    rate_max = np.array([0.0, 1.0, 1.0])
    kept, _ = sequential_states(c, r, t, u, rates, rate_max, mode, np.zeros(n, dtype=bool),
                                np.zeros(3), lengths, periodic, 2)  # fmt: skip
    assert np.array_equal(kept, _brute_states(c, r, t, u, rates, rate_max, mode, lengths,
                                              periodic))  # fmt: skip


def test_intact_grains_against_brute_force():
    rng = np.random.default_rng(7)
    lengths = np.array([6.0, 6.0, 6.0])
    c = rng.random((400, 3)) * lengths
    r = rng.uniform(0.2, 0.8, 400)
    order = rng.random(400)
    for box in (lengths, None):
        d = c[:, None, :] - c[None, :, :]
        if box is not None:
            d -= box * np.round(d / box)
        dist = np.linalg.norm(d, axis=-1)
        hit = (dist < r[:, None] + r[None, :]) & (order[None, :] < order[:, None])
        assert np.array_equal(intact_grains(c, r, order, box), ~hit.any(axis=1))


# -- packings of intact grains (§11.3) -------------------------------------------------


def test_packings_of_intact_grains_against_their_theory():
    """The exact theory: Matérn's type II for one radius at a constant intensity (at most
    1/8 of space), a population of radii below it, the moments of the radii and the
    pair correlation (its integral against the closed form), and the realizations."""
    one = DeadLeavesPacking(radius=1.0, intensity=1.0, time=0.5)
    a = one.germ_density(0.0) * one.time
    v8 = 4.0 / 3.0 * math.pi * 8.0
    assert one.number_density() == pytest.approx(-math.expm1(-a * v8) / v8, rel=1e-12)
    assert one.volume_fraction(math.inf) == pytest.approx(1.0 / 8.0, rel=1e-12)
    mixed = DeadLeavesPacking(radius={"type": "uniform", "low": 0.5, "high": 1.0}, time=50.0)
    assert mixed.theory()["volume_fraction_limit"] < 1.0 / 8.0
    h = np.linspace(1.0, 4.5, 15)
    assert one.pair_correlation(h) == pytest.approx(one.matern_pair_correlation(h), abs=1e-6)
    assert np.all(one.matern_pair_correlation(h[h < 2.0]) == 0.0)
    assert one.matern_pair_correlation([4.0, 6.0]) == pytest.approx([1.0, 1.0])
    # dense packings: shrinking sizes fill more than 1/8, the theory against realizations
    dense = DeadLeavesPacking(radius=1.0, intensity=0.5, time=3.0, schedule="power")
    assert dense.volume_fraction() > 0.16 and dense.beta == 3.0
    box = 14.0
    for model in (one, dense):
        p, n = [], []
        for seed in range(3):
            spheres = model.generate(mg.Domain.cube(box), seed=seed).spheres
            p.append(np.sum(4.0 / 3.0 * math.pi * spheres.radii**3) / box**3)
            n.append(len(spheres.radii) / box**3)
            d = spheres.centers[:, None] - spheres.centers[None]
            d -= box * np.round(d / box)
            dist = np.linalg.norm(d, axis=-1) + np.eye(len(spheres.radii)) * 1e9
            assert np.all(dist >= spheres.radii[:, None] + spheres.radii[None] - 1e-9)
        assert np.mean(p) == pytest.approx(model.volume_fraction(), rel=0.06)
        assert np.mean(n) == pytest.approx(model.number_density(), rel=0.08)
    with pytest.raises(ValueError, match="schedule"):
        DeadLeavesPacking(radius=1.0, schedule="linear")
    with pytest.raises(NotImplementedError, match="one radius"):
        mixed.pair_correlation([2.0])


@pytest.mark.slow
def test_the_pair_correlation_of_intact_grains_is_matern_not_the_books():
    """Near contact the centres of the intact spheres follow the corrected formula (the
    earlier sphere free of germs until its own time), not Corollary 11.1 of the book."""
    from scipy.spatial import cKDTree

    model = DeadLeavesPacking(radius=1.0, intensity=1.0, time=5.0)
    box, edges = 30.0, np.array([2.0, 2.2, 2.4, 2.7])
    counts, n = np.zeros(3), 0
    for seed in range(12):
        c = model.generate(mg.Domain.cube(box), seed=seed).spheres.centers
        tree = cKDTree(np.mod(c, box), boxsize=box)
        d = tree.sparse_distance_matrix(tree, 2.7, output_type="ndarray")["v"]
        counts += np.histogram(d[d > 0], edges)[0]
        n += len(c)
    rho = n / (12 * box**3)
    g = counts / (n * rho * 4.0 / 3.0 * math.pi * np.diff(edges**3))
    mid = 0.5 * (edges[1:] + edges[:-1])
    assert g == pytest.approx(model.matern_pair_correlation(mid), abs=0.04)
    v = 4.0 / 3.0 * math.pi * 8.0
    a = float(model.germ_density(0.0)) * model.time
    u = 2.0 * v - sphere_covariogram(mid, 2.0)
    book = (2 * v / u) ** 2 * (1 - np.exp(-a * u) * (1 + a * u)) / (1 - np.exp(-2 * a * v)
                                                                     * (1 + 2 * a * v))  # fmt: skip
    assert np.all(book - g > 0.08)


# -- dead leaves of rank m (§11.7) -------------------------------------------------------


def test_dead_leaves_of_rank_m():
    """Rank 1 gives back the closed forms; the probability of one leaf is the book's
    polynomial for m = 2 to 6; the covariances tend to p^2 (the book's do not); a
    realization of rank 2 against them."""
    h = np.linspace(0.05, 2.5, 9)
    for cfg in ({"radius": 1.0, "phase_fractions": (0.3, 0.7)},
                {"phase_radius": (0.5, 1.2), "phase_fractions": (0.4, 0.6)}):  # fmt: skip
        model = DeadLeavesModel(**cfg)
        q, kappa = model._rates(h)
        assert np.allclose(model._rank_bivariate(q, kappa), model.bivariate(h), atol=1e-12)
    book = {
        2: [2, -2, 1],
        3: [6, -12, 10, -4, 1],
        4: [20, -60, 78, -56, 24, -6, 1],
        5: [70, -280, 500, -520, 346, -152, 44, -8, 1],
        6: [252, -1260, 2870, -3920, 3560, -2252, 1010, -320, 70, -10, 1],
    }
    for m, coefficients in book.items():
        model = DeadLeavesModel(radius=1.0, phase_fractions=(0.5, 0.5), rank=m)
        q, kappa = model._rates(h)
        r = np.sum(q * kappa, axis=-1)
        poly = sum(c * r**k for k, c in enumerate(coefficients))
        assert model.same_leaf_probability(h) == pytest.approx(r * poly / (2 - r) ** (2 * m - 1))
        assert model.covariance([3.0])[0] == pytest.approx(0.25)
        assert model.phase_fraction(1) == 0.5
    model = DeadLeavesModel(radius=1.0, phase_fractions=(0.5, 0.5), rank=2)
    micro = model.generate(mg.Domain.cube(10.0), seed=2)
    labels = micro.labels(shape=60).data
    phase = micro.cell_phases[labels] == 1
    shifts = np.array([0, 3, 6, 9])
    measured = [np.mean(phase & np.roll(phase, s, axis=0)) for s in shifts]
    assert measured == pytest.approx(model.covariance(shifts / 6.0), abs=0.03)
    same = [np.mean(labels == np.roll(labels, s, axis=0)) for s in shifts]
    assert same == pytest.approx(model.same_leaf_probability(shifts / 6.0), abs=0.03)
    points = micro.grid(shape=12).center_points()
    assert np.array_equal(micro.contains(points),
                          micro.voxelize(shape=12).data.ravel() == 1)  # fmt: skip
    assert not model.has_level_set
    with pytest.raises(NotImplementedError, match="rank"):
        micro.phase_level_set(1, 8)
    # rank m in a finite fall: a point short of m leaves is background (fork H)
    finite = DeadLeavesModel(radius=1.0, rank=2, coverage=1.0)
    assert finite.theory()["background_fraction"] == pytest.approx(2.0 * np.exp(-1.0))


# -- sequential Cox Boolean models (§12.2) ------------------------------------------------


def test_the_first_order_gives_the_books_closed_forms():
    """The equations of the exposures at the first order give (12.8), (12.10), (12.11) and
    the two variants; the same intensities give back the Boolean model, at either order."""
    for cfg in ({"coverage_2": 2.0}, {"coverage_2": 1.0, "coverage_1": 3.0},
                {"coverage_2": 1.5, "coverage_1": 0.7, "variant": "first"},
                {"coverage_2": 1.5, "coverage_1": 0.7, "variant": "second"},
                {"coverage_2": 0.0, "coverage_1": 2.0,
                 "initial": {"type": "boolean_spheres", "radius": 1.0,
                             "volume_fraction": 0.3}}):  # fmt: skip
        model = SequentialCoxBoolean(radius_2=1.0, **cfg)
        j1, j2 = model.exposures("first")
        q = math.exp(-model.coverage_1 * j1 - model.coverage_2 * j2)
        assert q == pytest.approx(float(model.uncovered()), rel=1e-7)
    assert float(SequentialCoxBoolean(radius_2=1.0, coverage_2=2.0).uncovered()) == 1.0 / 3.0
    same = SequentialCoxBoolean(radius_2=1.0, coverage_2=1.2, coverage_1=1.2)
    for order in ("first", "pair"):
        assert same.matrix_capacity("ball", 0.5, order) == pytest.approx(
            math.exp(-1.2 * float(dilation_ratio(same.laws()[1], "ball", 0.5))), rel=1e-7
        )
    micro = same.generate(mg.Domain.cube(12.0), seed=1)
    assert micro.voxelize(shape=48).data.mean() == pytest.approx(-math.expm1(-1.2), abs=0.03)


def test_sequential_cox_boolean_against_simulations():
    """Grains only outside the union: the pair closure within 0.02 of the simulations where
    the book's first order is 0.05 off; the covariance has the shape of a Boolean model
    (12.9)."""
    model = SequentialCoxBoolean(radius_2=1.0, coverage_2=1.0)
    images = [model.generate(mg.Domain.cube(16.0), seed=s).voxelize(shape=64).data == 0
              for s in range(3)]  # fmt: skip
    q = np.mean([im.mean() for im in images])
    assert q == pytest.approx(1.0 - model.theory()["volume_fraction"], abs=0.02)
    assert abs(q - (1.0 - model.theory()["volume_fraction_first_order"])) > 0.03
    shifts = np.array([2, 4, 6])
    big_q = np.mean([[np.mean(im & np.roll(im, s, axis=1)) for s in shifts] for im in images], 0)
    assert big_q == pytest.approx(model.matrix_capacity("pair", shifts / 4.0), abs=0.02)
    with pytest.raises(ValueError, match="initial"):
        SequentialCoxBoolean(radius_2=1.0, coverage_2=0.0, coverage_1=1.0)
    with pytest.raises(ValueError, match="variant"):
        SequentialCoxBoolean(radius_2=1.0, coverage_2=1.0, variant="third")


@pytest.mark.slow
def test_sequential_cox_boolean_aggregates_against_the_closure():
    cases = (({"coverage_2": 1.0, "coverage_1": 2.0}, 0.02),
             ({"coverage_2": 2.0, "coverage_1": 1.0, "variant": "first"}, 0.015),
             ({"coverage_2": 2.0, "coverage_1": 1.0, "variant": "second"}, 0.015))  # fmt: skip
    for cfg, tol in cases:
        model = SequentialCoxBoolean(radius_2=1.0, **cfg)
        q = np.mean([(model.generate(mg.Domain.cube(24.0), seed=s).voxelize(shape=96).data == 0
                      ).mean() for s in range(3)])  # fmt: skip
        assert q == pytest.approx(1.0 - model.theory()["volume_fraction"], abs=tol)


# -- conditional dead leaves (§12.4–12.5) -------------------------------------------------


def test_conditional_dead_leaves_without_conditions_are_the_colour_dead_leaves():
    """The same intensities in every state: both orders give the colour dead leaves of a
    finite coverage exactly (fractions, covariances, one leaf), first colour or last."""
    cov = [[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]]
    leaves = DeadLeavesModel(phase_radius=(1.0, 1.0), phase_fractions=(1 / 3, 2 / 3),
                             coverage=3.0, background=0)  # fmt: skip
    h = np.array([0.3, 1.0, 1.7])
    exact = leaves.bivariate(h)  # families (phases 0, 1), then the background
    order = [2, 0, 1]  # background, colour 1, colour 2
    for keep in ("first", "last"):
        model = ConditionalDeadLeaves(coverage=cov, radius=1.0, keep=keep)
        for o in ("first", "pair"):
            p = model.fractions(o)
            assert p == pytest.approx([math.exp(-3.0), (1 - math.exp(-3.0)) / 3,
                                       2 * (1 - math.exp(-3.0)) / 3], abs=1e-6)  # fmt: skip
            pairs = model.bivariate(h, o)
            assert pairs == pytest.approx(exact[:, order][:, :, order], abs=1e-6)
        assert model.same_grain_probability(h, "first") == pytest.approx(
            leaves.same_leaf_probability(h), abs=1e-6
        )


def test_conditional_dead_leaves_against_simulations():
    """Colour 1 in the melt, colour 2 on colour 1 (the book's Fig. 12.10): the pair
    closure within 0.02 of the realizations, the first order 0.1 off."""
    model = ConditionalDeadLeaves(coverage=[[3.0, 0.0], [0.0, 3.0], [0.0, 0.0]], radius=1.0)
    images = [model.generate(mg.Domain.cube(14.0), seed=s).voxelize(shape=56).data
              for s in range(3)]  # fmt: skip
    measured = [np.mean([np.mean(im == k) for im in images]) for k in range(3)]
    assert measured == pytest.approx(model.fractions("pair"), abs=0.02)
    assert abs(measured[1] - model.fractions("first")[1]) > 0.08
    last = ConditionalDeadLeaves(coverage=model.coverage, radius=1.0, keep="last")
    micro = last.generate(mg.Domain.cube(8.0, periodic=False), seed=1)
    assert micro.background == 0 and set(np.unique(micro.leaf_phases)) <= {1, 2}
    with pytest.raises(ValueError, match="first row"):
        ConditionalDeadLeaves(coverage=[[0.0], [1.0]], radius=1.0)
    with pytest.raises(ValueError, match="rows"):
        ConditionalDeadLeaves(coverage=[[1.0, 1.0], [0.0, 1.0]], radius=1.0)


@pytest.mark.slow
def test_conditional_dead_leaves_of_the_last_colour_against_the_closure():
    for cov in ([[3.0, 0.0], [0.0, 3.0], [0.0, 0.0]], [[2.0, 1.0], [0.0, 3.0], [1.0, 0.0]]):
        model = ConditionalDeadLeaves(coverage=cov, radius=1.0, keep="last")
        images = [model.generate(mg.Domain.cube(20.0), seed=s).voxelize(shape=80).data
                  for s in range(3)]  # fmt: skip
        measured = [np.mean([np.mean(im == k) for im in images]) for k in range(3)]
        assert measured == pytest.approx(model.fractions("pair"), abs=0.02)
