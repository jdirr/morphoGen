"""Domains, grids, seeds, distributions, orientations and images."""

import math
import pickle

import numpy as np
import pytest
from scipy import stats

import morphogen as mg
from morphogen import distributions as dist
from morphogen import orientations as ori
from morphogen.seeding import derive_seed, make_rng, seed_from_description, seed_sequence

# -- domains and grids -------------------------------------------------------------------


def test_domain_basics():
    d = mg.Domain(size=(2.0, 3.0, 4.0), origin=(1.0, 0.0, -1.0), periodic=False, unit="um")
    assert d.volume == pytest.approx(24.0)
    assert d.surface_area == pytest.approx(2 * (6 + 12 + 8))
    np.testing.assert_allclose(d.upper, [3.0, 3.0, 3.0])
    np.testing.assert_allclose(d.center, [2.0, 1.5, 1.0])
    big = d.dilated(0.5)
    assert not big.periodic and big.size == (3.0, 4.0, 5.0) and big.origin == (0.5, -0.5, -1.5)
    assert mg.Domain.from_dict(d.to_dict()) == d


@pytest.mark.parametrize("bad", [0.0, -1.0, (1.0, 2.0), "abc", np.inf])
def test_domain_rejects_bad_sizes(bad):
    with pytest.raises(ValueError):
        mg.Domain(size=bad)


def test_domain_wrap_and_distance():
    d = mg.Domain.cube(2.0, origin=(1.0, 1.0, 1.0))
    w = d.wrap([[0.5, 3.5, 1.0], [-1e-17 + 1.0, 2.0, 2.999]])
    assert np.all(w >= d.lower) and np.all(w < d.upper)
    np.testing.assert_allclose(w[0], [2.5, 1.5, 1.0])
    dist_ = d.distance_to_box([[2.0, 2.0, 2.0], [4.0, 2.0, 2.0], [4.0, 4.0, 2.0]])
    np.testing.assert_allclose(dist_, [0.0, 1.0, np.sqrt(2.0)])
    assert d.contains([[1.0, 1.0, 1.0], [3.0, 2.0, 2.0]]).tolist() == [True, False]


def test_grid_from_shape_and_voxel_size():
    d = mg.Domain(size=(4.0, 2.0, 1.0))
    g = d.grid(8)  # 8 voxels along the longest edge, cubic voxels
    assert g.shape == (8, 4, 2)
    np.testing.assert_allclose(g.spacing, 0.5)
    g = d.grid(voxel_size=0.3)  # rounded, spacing adjusted to fit the box exactly
    assert g.shape == (13, 7, 3)
    np.testing.assert_allclose(g.spacing * g.shape, d.size)
    g = d.grid((3, 4, 5))
    assert g.n_voxels == 60
    np.testing.assert_allclose(g.centers(2), (np.arange(5) + 0.5) * 0.2)
    with pytest.raises(ValueError):
        d.grid()
    with pytest.raises(ValueError):
        d.grid(4, voxel_size=0.1)


def test_grid_center_points_order_matches_arrays():
    g = mg.Domain(size=(3.0, 2.0, 4.0)).grid((3, 2, 4))
    pts = g.center_points(1, 3).reshape(3, 2, 2, 3)
    np.testing.assert_allclose(pts[2, 1, 0], [2.5, 1.5, 1.5])
    np.testing.assert_allclose(pts[0, 0, 1], [0.5, 0.5, 2.5])


def test_the_parts_of_a_grid():
    """A plane and a block of a grid: voxels of the same size at the same centres, those of a
    plane bit for bit (a point on an interface is then on the same side of it)."""
    g = mg.Domain(size=(0.7, 1.1, 0.3), origin=(-0.1, 0.2, 1e3), unit="mm").grid((7, 11, 3))
    for axis in range(3):
        for index in range(g.shape[axis]):
            plane = g.plane(axis, index)
            assert plane.shape == tuple(1 if a == axis else n for a, n in enumerate(g.shape))
            assert plane.centers(axis)[0] == g.centers(axis)[index]
            for a in {0, 1, 2} - {axis}:
                np.testing.assert_allclose(plane.centers(a), g.centers(a), rtol=1e-12)
            assert not plane.domain.periodic and plane.domain.unit == "mm"
    first, end = (-2, 3, 1), (3, 13, 3)  # beyond two faces
    block = g.part(first, end)
    assert block.shape == (5, 10, 2)
    for a in range(3):
        at = g.origin[a] + (np.arange(first[a], end[a]) + 0.5) * g.spacing[a]
        np.testing.assert_allclose(block.centers(a), at, rtol=1e-12)


def test_a_block_has_the_voxels_of_its_grid():
    """To the last digit of their size and of their centres, beyond the faces too, for a block of
    a block, one that was pickled, and the voxels cut in several: where a surface passes by the
    centre of a voxel, it is on the same side of it in the block and in the whole image."""
    rng, times = np.random.default_rng(0), np.array([1, 2, 3])
    for _ in range(100):
        size, origin = rng.uniform(0.1, 9.0, 3), rng.uniform(-5.0, 5.0, 3)
        g = mg.Domain(tuple(size), origin=tuple(origin)).grid(tuple(rng.integers(2, 40, 3)))
        assert g.whole is g and g.first == (0, 0, 0)
        first = rng.integers(-3, 3, 3)
        block = pickle.loads(pickle.dumps(g.part(first, first + rng.integers(2, 6, 3))))
        inner = block.part((1, 1, 1), block.shape)
        for part, start in ((block, first), (inner, first + 1)):
            assert part.whole == g and part.first == tuple(start)
            for fine, of, at in (
                (part, g, start),
                (part.finer(times), g.finer(times), start * times),
            ):
                np.testing.assert_array_equal(fine.spacing, of.spacing)
                for a in range(3):
                    index = at[a] + np.arange(fine.shape[a])
                    centres = of.origin[a] + (index + 0.5) * of.spacing[a]
                    np.testing.assert_array_equal(fine.centers(a), centres)
        assert block.finer(2).shape == tuple(2 * n for n in block.shape)
        box = mg.Grid(block.domain, block.shape)  # (a grid of its own, equal to the block)
        assert box == block and box.whole is box


# -- seeds ---------------------------------------------------------------------------------


def test_what_a_seed_is():
    """A whole number (``2.0`` is one), a sequence, or none; the rest is refused by name."""
    given = np.random.SeedSequence(5, spawn_key=(1,))
    assert seed_sequence(given) is given
    assert seed_sequence(7.0).entropy == seed_sequence(np.int64(7)).entropy == 7
    assert seed_sequence(None).entropy != seed_sequence(None).entropy
    for wrong in (True, -1, 1.5, "7", [7], math.inf):
        with pytest.raises(ValueError, match="seed: expected a non-negative integer"):
            seed_sequence(wrong)


def test_seeds_are_reproducible_and_independent():
    r1, info = make_rng(42)
    r2, _ = make_rng(seed_from_description(info))
    assert np.array_equal(r1.random(5), r2.random(5))
    a = np.random.default_rng(derive_seed(7, 0, 1)).random(3)
    b = np.random.default_rng(derive_seed(7, 0, 1)).random(3)
    c = np.random.default_rng(derive_seed(7, 1, 0)).random(3)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    _, fresh = make_rng(None)  # fresh entropy is recorded
    assert fresh["entropy"] > 0
    with pytest.raises(ValueError):
        make_rng(-1)


# -- distributions ---------------------------------------------------------------------------

DISTRIBUTIONS = [
    dist.Constant(1.5),
    dist.Uniform(0.5, 1.5),
    dist.LogNormal(1.0, 0.3),
    dist.TruncatedNormal(20.0, 13.5),
    dist.Discrete((1.0, 2.0, 4.0), (0.5, 0.3, 0.2)),
]


@pytest.mark.parametrize("d", DISTRIBUTIONS, ids=lambda d: d.kind)
def test_distribution_moments_match_samples(d, rng):
    x = d.sample(rng, 200_000)
    assert np.all(x > 0) and x.max() <= d.upper()
    for k in (1, 2, 3):
        m = d.moment(k)
        assert np.mean(x**k) == pytest.approx(m, rel=0.02)
        nodes, weights = d.quadrature(256)
        assert np.sum(weights * nodes**k) == pytest.approx(m, rel=0.01)
    assert dist.distribution_from_config(d.to_config()) == d


@pytest.mark.parametrize("law", [
    dist.LogNormal(1.0, 0.3), dist.LogNormal(1.0, 1.0), dist.Gamma(1.0, 1.0),
    dist.Weibull(0.8, 1.0), dist.TruncatedNormal(1.0, 1.0),
    dist.TruncatedNormal(1.0, 0.5, high=1.2), dist.RadiusOfVolume(dist.Gamma(1.0, 2.0)),
], ids=str)  # fmt: skip
def test_the_largest_values_of_a_law_are_counted(law):
    """The largest grains, a few in a hundred, bear a part of the volume that the middles of 48
    equal parts of the probability leave out: 39 % for lognormal radii whose standard deviation is
    their mean, and more of its square."""
    for n, precision in ((6, 0.09), (16, 0.02), (48, 2e-3), (512, 5e-4)):
        x, w = law.quadrature(n)
        assert np.all(np.diff(x) > 0.0) and x[-1] <= law.upper() and np.all(w > 0.0)
        assert np.sum(w) == pytest.approx(1.0) and len(x) <= 1.5 * n + 1
        for k in (1, 2, 3):
            assert np.sum(w * x**k) == pytest.approx(law.moment(k), rel=precision)
    x[:], w[:] = 0.0, 0.0  # (the arrays of the caller)
    assert np.sum(law.quadrature(512)[1]) == pytest.approx(1.0)


def _listed(sizes) -> dist.Discrete:
    return dist.Discrete(tuple(sizes), (1.0,) * len(sizes))


@pytest.mark.filterwarnings("error")
def test_long_lists_of_sizes_are_grouped():
    """Thousands of measured sizes, in the integrals over their pairs: 64 at the most, that keep
    their number, mean, variance and third moment; a short list keeps its own values. The empty
    classes of a histogram count for nothing."""
    rng = np.random.default_rng(2)
    ranks = {"by ranks": lambda x, w: np.cumsum(w) / np.sum(w), "by ratios": None}
    for sizes in (rng.lognormal(0.0, 1.0, 3000), np.append(rng.uniform(0.0, 1.0, 500), 1000.0)):
        for place in ranks.values():
            x, w = dist.grouped_sizes(_listed(sizes), 32, 64, place)
            assert 2 < len(x) <= 64 and np.all(np.diff(x) >= 0.0) and np.all(w > 0.0)
            assert x[0] >= sizes.min() * (1.0 - 1e-12) and x[-1] <= sizes.max() * (1.0 + 1e-12)
            for k in range(7 if place is None else 4):  # the square of the volume at last
                precision = 1e-12 if k < 4 else 2e-4
                assert np.sum(w * x**k) == pytest.approx(np.mean(sizes**k), rel=precision)
    classes = np.linspace(0.1, 1.0, 300)
    counts = np.where(classes < 0.7, 0.0, classes)
    x, w = dist.grouped_sizes(dist.Discrete(tuple(classes), tuple(counts)), 32, 64)
    assert x[0] >= 0.7 and np.sum(w * x) == pytest.approx(counts @ classes / counts.sum())
    x, w = dist.grouped_sizes(_listed((2.0, 1.0, 2.0, 2.0)), 32, 64)
    assert x.tolist() == [1.0, 2.0] and w.tolist() == [0.25, 0.75]
    empty = dist.Discrete((0.5, 1.0, 2.0, 9.0), (0.0, 1.0, 3.0, 0.0))  # its largest size is 2
    assert empty.values == (1.0, 2.0) and empty.weights == (0.25, 0.75) and empty.upper() == 2.0


def test_what_a_law_has_beyond_a_value():
    """``E(X - x)+``: every value of a list, the closed forms of a uniform and an exponential law,
    ``E[X] - x`` below the least value, zero beyond the largest."""
    at = np.array([0.0, 0.05, 0.3, 0.8, 2.5])
    values = np.random.default_rng(1).uniform(0.1, 1.0, 300)
    exact = np.maximum(values[:, None] - at, 0.0).mean(axis=0)
    np.testing.assert_allclose(dist.mean_beyond(_listed(values))(at), exact, atol=1e-15)
    np.testing.assert_allclose(dist.mean_beyond(dist.Constant(0.5))(at), np.maximum(0.5 - at, 0.0))
    uniform = 0.5 * np.maximum(1.0 - at, 0.0) ** 2
    np.testing.assert_allclose(dist.mean_beyond(dist.Uniform(0.0, 1.0))(at), uniform, atol=1e-5)
    exponential = dist.mean_beyond(dist.Gamma(1.0, 1.0))(at)
    np.testing.assert_allclose(exponential, np.exp(-at), atol=2e-5)


def test_distribution_config_parsing():
    assert dist.distribution_from_config(2) == dist.Constant(2.0)
    u = dist.distribution_from_config({"type": "uniform", "low": 1, "high": 2})
    assert u.mean() == pytest.approx(1.5)
    ln = dist.distribution_from_config({"type": "lognormal", "mean": 2.0, "std": 0.5})
    assert ln.mean() == pytest.approx(2.0) and ln.std() == pytest.approx(0.5)
    for bad in [
        {"type": "gamma"},
        {"type": "uniform", "low": 1},
        {"low": 1},
        True,
        "x",
        {"type": "uniform", "low": 2, "high": 1},
        {"type": "constant", "value": -1},
    ]:
        with pytest.raises(ValueError):
            dist.distribution_from_config(bad)


# -- orientations ------------------------------------------------------------------------------


def test_orientation_distributions(rng):
    v = ori.Isotropic().sample(rng, 50_000)
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0)
    # uniform on the sphere: each coordinate is uniform on [-1, 1]
    assert stats.kstest(v[:, 2], "uniform", args=(-1, 2)).pvalue > 1e-3
    a = ori.Aligned((0, 2, 0)).sample(rng, 3)
    np.testing.assert_allclose(a, [[0, 1, 0]] * 3)
    p = ori.Planar((1, 1, 0)).sample(rng, 1000)
    np.testing.assert_allclose(p @ np.array([1, 1, 0]) / np.sqrt(2), 0.0, atol=1e-12)
    for cfg in ["isotropic", {"type": "aligned", "direction": [1, 0, 0]}, {"type": "planar"}]:
        o = ori.orientation_from_config(cfg)
        assert ori.orientation_from_config(o.to_config()) == o
    with pytest.raises(ValueError):
        ori.orientation_from_config({"type": "aligned", "direction": [0, 0, 0]})


def test_orthonormal_basis(rng):
    d = ori.uniform_unit_vectors(rng, 100)
    e1, e2 = ori.orthonormal_basis(d)
    for a, b in ((d, e1), (d, e2), (e1, e2)):
        np.testing.assert_allclose(np.einsum("ij,ij->i", a, b), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.einsum("ij,ij->i", np.cross(d, e1), e2), 1.0)


def test_random_orientations_are_uniform_and_invertible(rng):
    e = ori.random_orientations(rng, 20_000)
    assert stats.kstest(np.cos(np.radians(e[:, 1])), "uniform", args=(-1, 2)).pvalue > 1e-3
    g = ori.euler_to_matrix(e)
    np.testing.assert_allclose(
        g @ np.swapaxes(g, 1, 2), np.broadcast_to(np.eye(3), g.shape), atol=1e-12
    )
    np.testing.assert_allclose(ori.euler_to_matrix(ori.matrix_to_euler(g)), g, atol=1e-9)


# -- images ------------------------------------------------------------------------------------


def test_voxel_image_geometry():
    img = mg.VoxelImage(np.zeros((4, 5, 6), np.uint8), spacing=0.5, origin=(1, 2, 3))
    assert img.shape == (4, 5, 6) and img.volume == pytest.approx(2 * 2.5 * 3)
    sub = img.crop((1, 1, 1), (3, 4, 5))
    assert sub.shape == (2, 3, 4) and sub.origin == (1.5, 2.5, 3.5) and not sub.periodic
    assert img.grid().shape == img.shape
    with pytest.raises(ValueError):
        mg.VoxelImage(np.zeros((3, 3)))
