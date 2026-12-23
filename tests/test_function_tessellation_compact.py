"""The tessellations of random functions beyond pairs of points (Jeulin 2021, ch. 10): the
probability that any set of points lies in one class (its flower, Theorem 10.2), rough
boundaries included; the classes eroded by a ball (thick boundaries, §10.4.3); and the two
scales of §10.4.2 (composite functions, cells given to the class of their germ)."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.models import model_from_config
from morphogen.models.function_tessellation import InfluenceTessellation
from morphogen.viz import sections as vs

BASE = {"type": "function_tessellation", "intensity": 0.1}
GROWTHS = (
    {},
    {"growth": "johnson_mehl", "birth_time": 1.5},
    {"growth": "laguerre", "radius": {"type": "uniform", "low": 0.3, "high": 1.5}},
    {"aspect_ratio": 3.0},
)


@pytest.mark.parametrize("extra", GROWTHS)
def test_a_point_lies_in_one_class(extra):
    """A single point lies in exactly one class: ``P(K) = 1`` for every growth."""
    model = model_from_config({**BASE, **extra})
    p = model.compact_probability([[0.0, 0.0, 0.0]], directions=128, radial=32, samples=32)
    assert p == pytest.approx(1.0, abs=2e-3)


def test_two_points_by_their_flower_as_by_the_lens():
    """The flower of two points (the estimator of the union) gives the probability of two
    points that the lens of two balls gives (10.21)."""
    model = model_from_config(BASE)
    for h in (0.8, 1.6, 3.0):
        flower = model.compact_probability([[0.0, 0.0, 0.0], [0.0, 0.0, h]])
        assert flower == pytest.approx(model.same_class_probability(h), abs=4e-3)


@pytest.mark.slow
@pytest.mark.parametrize("extra", GROWTHS[1:])
def test_two_points_by_their_flower_for_other_growths(extra):
    model = model_from_config({**BASE, **extra})
    for h in (0.8, 1.6):
        flower = model.compact_probability([[0.0, 0.0, 0.0], [0.0, 0.0, h]])
        assert flower == pytest.approx(model.same_class_probability(h), abs=0.012)


def test_a_segment_lies_where_its_ends_lie_in_convex_cells():
    """Voronoi cells are convex: a segment lies in one cell when its two ends do; the points
    between them do not change its flower."""
    model = model_from_config(BASE)
    ends = model.compact_probability([[0.0, 0.0, 0.0], [0.0, 0.0, 1.2]], seed=1)
    dense = np.stack([np.zeros(9), np.zeros(9), np.linspace(0.0, 1.2, 9)], axis=1)
    assert model.compact_probability(dense, seed=1) == pytest.approx(ends, abs=4e-3)


def test_the_eroded_cells():
    """``P(B_r)``: 1 for a point, decreasing; against the germs drawn about a ball and the
    distance of its centre to the planes of its cell; the realizations eroded by ``r`` leave
    that fraction to their classes."""
    model = model_from_config(BASE)
    assert model.eroded_probability(0.0) == pytest.approx(1.0, abs=1e-9)
    values = [model.eroded_probability(r) for r in (0.1, 0.3, 0.6)]
    assert values[0] > values[1] > values[2] > 0.0
    rng = np.random.default_rng(5)
    r, big, n = 0.3, 9.0, 6000
    inside = 0
    for _ in range(n):  # the cell of the origin, its distance to the bisecting planes
        m = rng.poisson(0.1 * 4.0 / 3.0 * math.pi * big**3)
        u = rng.normal(size=(m, 3))
        p = u / np.linalg.norm(u, axis=1)[:, None] * (big * rng.random(m) ** (1 / 3))[:, None]
        d2 = np.sum(p * p, axis=1)
        k = np.argmin(d2)
        others = np.delete(p, k, axis=0)
        sep = np.linalg.norm(others - p[k], axis=1)
        inside += np.min((np.sum(others**2, axis=1) - d2[k]) / (2.0 * sep)) >= r
    assert inside / n == pytest.approx(model.eroded_probability(r), abs=0.02)
    eroded = model_from_config({**BASE, "erosion": r})
    micro = eroded.generate(mg.Domain.cube(20.0, periodic=True), seed=0)
    phase = micro.voxelize(shape=(60, 60, 60)).data
    expected = eroded.theory()["eroded_boundary_fraction"]
    assert np.mean(phase == eroded.boundary) == pytest.approx(expected, abs=0.02)
    level = micro.phase_level_set(eroded.boundary, shape=(60, 60, 60)).data
    assert np.array_equal(level < 0, phase == eroded.boundary)


def test_the_distance_to_the_boundary_of_a_cell():
    """The distances of the kernel are those of every bisecting plane (and of the power
    planes of Laguerre cells)."""
    for extra in ({}, {"growth": "laguerre", "radius": 1.0}):
        model = model_from_config({**BASE, **extra, "erosion": 0.4})
        micro = model.generate(mg.Domain.cube(16.0, periodic=True), seed=2)
        grid = micro.grid((24, 24, 24))
        dist = micro.boundary_distances(grid=grid).reshape(-1)
        micro.boundary_distances(grid=grid)[:] = 0.0  # (an array of its own at each call)
        assert np.array_equal(micro.boundary_distances(grid=grid).reshape(-1), dist)
        _, label = micro._evaluate(grid)
        pts = grid.center_points().reshape(-1, 3)
        c, w = micro.centers, micro.weights
        shifts = np.array(np.meshgrid(*[[-16.0, 0.0, 16.0]] * 3)).T.reshape(-1, 3)
        for i in np.random.default_rng(1).choice(len(pts), 60, replace=False):
            own = label.reshape(-1)[i]
            v = pts[i] - c
            v -= 16.0 * np.round(v / 16.0)
            mine = pts[i] - v[own]
            best = np.inf
            for shift in shifts:
                cl = c + shift
                sep = np.linalg.norm(cl - mine, axis=1)
                ok = sep > 1e-9
                gap = (np.sum((pts[i] - cl) ** 2, axis=1) - w
                       - np.sum((pts[i] - mine) ** 2) + w[own])  # fmt: skip
                best = min(best, float(np.min(gap[ok] / (2.0 * sep[ok]))))
            assert min(dist[i], 0.8) == pytest.approx(min(best, 0.8), abs=1e-9)


def test_two_scales():
    """Composite functions far above the coarse ones change nothing; nearer, they roughen
    the boundaries; the structures round trip and their sections are slices."""
    dom = mg.Domain.cube(16.0, periodic=True)
    shape = (32, 32, 32)
    plain = model_from_config(BASE).generate(dom, seed=3).labels(shape=shape).data
    far = model_from_config({**BASE, "fine_intensity": 1.0, "fine_offset": 50.0})
    assert np.array_equal(far.generate(dom, seed=3).labels(shape=shape).data, plain)
    full = vs.volume_grid(dom, 2, 32)
    plane = vs.plane_grid(dom, 2, 0.37, 32)
    index = vs.plane_index(dom, 2, 0.37, 32)
    for mode in ("composite", "germs"):
        model = model_from_config({**BASE, "fine_intensity": 1.5, "fine_offset": 0.3,
                                   "two_scale": mode})  # fmt: skip
        micro = model.generate(dom, seed=3)
        lab = micro.labels(shape=shape).data
        assert 0.05 < np.mean(lab != plain) < 0.5
        walls = np.mean(lab != np.roll(lab, 1, axis=0))
        assert walls > np.mean(plain != np.roll(plain, 1, axis=0))
        again = InfluenceTessellation._from_geometry(dom, micro._geometry())
        assert np.array_equal(again.labels(shape=shape).data, lab)
        volume = micro.labels(grid=full).data
        assert np.array_equal(micro.labels(grid=plane).data[..., 0], volume[..., index])


@pytest.mark.slow
def test_rough_boundaries_against_realizations():
    """Two points in one class with rough boundaries (no closed form): the flower against the
    labels of realizations."""
    model = model_from_config({**BASE, "roughness": 0.4, "modes": 4})
    expected = model.same_class_probability(1.6)
    same = []
    for seed in range(6):
        micro = model.generate(mg.Domain.cube(20.0, periodic=True), seed=seed)
        lab = micro.labels(shape=(50, 50, 50)).data
        same.append(np.mean(lab == np.roll(lab, -4, axis=2)))
    assert np.mean(same) == pytest.approx(expected, abs=0.01)


def test_watersheds_of_the_function():
    """The watershed of the infimum function from its germs gives back the zones of influence
    (up to the voxels); eroded by segments along x, its classes stretch along x (§10.4.2)."""
    model = model_from_config({**BASE, "intensity": 0.05})
    micro = model.generate(mg.Domain.cube(24.0, periodic=True), seed=4)
    shape = (48, 48, 48)
    basins = micro.watershed_labels(shape=shape).data
    assert basins.min() >= 0
    assert np.mean(basins == micro.labels(shape=shape).data) > 0.8
    stretched = micro.watershed_labels(shape=shape, erosions=[(1.0, 0.0, 0.0)], length=6.0).data

    def spread(labels):  # the variances of the cells along x and y, unwrapped
        sx, sy = [], []
        for k in np.unique(labels):
            ix, iy, _ = np.nonzero(labels == k)
            if len(ix) < 30:
                continue
            for values, out in ((ix, sx), (iy, sy)):
                angle = 2.0 * np.pi * values / shape[0]
                out.append(1.0 - np.hypot(np.cos(angle).mean(), np.sin(angle).mean()))
        return np.mean(sx) / np.mean(sy)

    assert spread(basins) == pytest.approx(1.0, abs=0.25)
    assert spread(stretched) > 2.0
