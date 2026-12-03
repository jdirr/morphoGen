"""Accumulative stacking (morphogen.models.stacking), the three-dimensional counterpart of the
bundling of wires: the sizes of the stacking, the phases of the voxels and of random points
against the volume fractions of the theory, the particles counted, the periodic sample
without a can, the round trips and the errors."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial import cKDTree

import morphogen as mg
from morphogen.models import Microstructure, model_from_config
from morphogen.models.implicit import band_of
from morphogen.models.stacking import AccumulativeStacking, stack_sizes

FRACTIONS = (0.2, 0.45, 0.2, 0.15)  # the particles, W-0, W-1, the can W-2


def test_sizes_of_the_stacking():
    """The stacks of each stage and the particles cover their fractions exactly; the walls
    are the gaps between the stacks; without a can the stacks fill the cube."""
    s = stack_sizes(2.0, 2, FRACTIONS, 3, "ball")
    w0, w1 = s.elements
    assert (3 * w1) ** 3 == pytest.approx(0.85 * 8.0, rel=1e-12)
    assert (3 * w0) ** 3 == pytest.approx(w1**3 * 0.65 / 0.85, rel=1e-12)
    assert 729 * math.pi / 6.0 * s.particle**3 == pytest.approx(0.2 * 8.0, rel=1e-12)
    assert s.walls == pytest.approx((w0 - s.particle, w1 - 3 * w0, 1.0 - 1.5 * w1), rel=1e-12)
    assert s.shares == pytest.approx((0.2 / 0.65, 0.65 / 0.85), rel=1e-12)
    cubes = stack_sizes(2.0, 2, FRACTIONS, 3, "cube")
    assert 729 * cubes.particle**3 == pytest.approx(0.2 * 8.0, rel=1e-12)
    assert cubes.elements == s.elements
    full = stack_sizes(1.0, 3, (0.1, 0.3, 0.2, 0.4, 0.0), 2)
    assert 2 * full.elements[-1] == pytest.approx(1.0) and full.walls[-1] == 0.0
    # the balls touch at a share pi / 6 of their elements; cubes fill theirs
    dense = (0.4, 0.2, 0.2, 0.2)
    with pytest.raises(ValueError, match="balls overlap"):
        stack_sizes(1.0, 2, dense, 3, "ball")
    assert stack_sizes(1.0, 2, dense, 3, "cube").walls[0] > 0.0


def test_phases_of_the_stacking():
    """The volume fractions of random points and of the voxels of two stages of 3 x 3 x 3
    balls against the theory, the 729 particles counted, the point queries."""
    model = AccumulativeStacking(stages=2, stack=3, fractions=FRACTIONS)
    domain = mg.Domain(size=(1.0, 1.2, 1.1), periodic=False)
    micro = model.generate(domain)
    assert micro.n_particles == 729 == model.expected_count(domain)
    theory = model.theory(domain)
    assert theory["volume_fraction_0"] == pytest.approx(1.0 - 1.0 / 1.32)
    rng = np.random.default_rng(2)
    points = domain.lower + rng.uniform(0.0, 1.0, (400_000, 3)) * domain.lengths
    phases = micro.phases_at(points)
    for phase, name in model.active_phases().items():
        measured = float(np.mean(phases == phase))
        assert measured == pytest.approx(theory[f"volume_fraction_{phase}"], abs=3e-3), name
    image = micro.voxelize(shape=(162, 194, 178))
    _, count = ndimage.label(image.data == 1)
    assert count == 729
    centres = image.grid().center_points()[::1009]
    assert np.array_equal(micro.phases_at(centres), image.data.reshape(-1)[::1009])
    assert np.array_equal(micro.contains(centres), image.data.reshape(-1)[::1009] == 1)
    fraction = micro.voxelize(shape=24, supersampling=3)
    assert fraction.data.max() <= 1.0 and fraction.data.min() >= 0.0
    summary = micro.summary()
    assert summary["n_particles"] == 729 and summary["wall_thickness_2"] == micro.sizes.walls[2]


def test_a_sample_without_a_can_is_periodic():
    """Without a can the stacks of the last stage fill the cube: the sample is the periodic
    tiling of one element of the last stage, the same across the faces of the box."""
    model = AccumulativeStacking(stages=2, stack=3, fractions=(0.15, 0.35, 0.5, 0.0),
                                 particle="cube")  # fmt: skip
    domain = mg.Domain.cube(3.0)
    micro = model.generate(domain)
    assert 2 + model.stages not in model.active_phases()
    assert "volume_fraction_4" not in model.theory(domain)
    rng = np.random.default_rng(5)
    points = rng.uniform(0.0, 3.0, (100_000, 3))
    period = micro.sizes.elements[-1]
    assert period == pytest.approx(1.0)
    for shift in ((period, 0.0, 0.0), (0.0, 2.0 * period, period), (1.5, 1.5, 1.5)):
        moved = np.mod(points + shift, 3.0)
        same = micro.phases_at(points) == micro.phases_at(moved)
        if shift == (1.5, 1.5, 1.5):  # not a period: half an element
            assert not same.all()
        else:
            assert same.all()
    assert np.all(micro.phases_at(points) > 0)


def test_implicit_functions_of_the_stacking():
    """The implicit functions of the phases, exact signed distances: their values at known
    points, negative in the phase of each point and nowhere else, never farther than the
    points of the other phases nor much nearer, the same at the centres of the voxels as on
    the grid; a sample filling its periodic box has no interface on the faces of the box."""
    model = AccumulativeStacking(stages=2, stack=3, fractions=FRACTIONS)
    domain = mg.Domain(size=(1.0, 1.2, 1.1), periodic=False)
    micro = model.generate(domain)
    s = micro.sizes
    r, w0, t1 = 0.5 * s.particle, s.elements[0], s.walls[1]
    centre = micro.center  # that of the middle particle (3 elements along an edge)
    points = centre + np.array([[0.0, 0.0, 0.0], [0.5 * w0, 0.0, 0.0],
                                [1.5 * w0 + 0.25 * t1, 0.0, 0.0], [0.0, -0.55, 0.0]])  # fmt: skip
    f = micro.phase_level_sets_at(points)
    assert sorted(f) == micro.implicit_phases() == [0, 1, 2, 3, 4]
    assert micro.phases_at(points).tolist() == [1, 2, 3, 0]
    assert (f[1][0], f[2][0]) == pytest.approx((-r, r))  # the centre of a particle
    assert (f[2][1], f[1][1]) == pytest.approx((r - 0.5 * w0, 0.5 * w0 - r))  # between two
    assert (f[3][2], f[2][2]) == pytest.approx((-0.25 * t1, 0.25 * t1))  # in a wall W-1
    assert (f[0][3], f[4][3]) == pytest.approx((-0.05, 0.05))  # outside the sample
    rng = np.random.default_rng(3)
    pts = domain.lower + rng.uniform(0.0, 1.0, (4000, 3)) * domain.lengths
    cloud = domain.lower - 0.1 + rng.uniform(0.0, 1.0, (300_000, 3)) * (domain.lengths + 0.2)
    phases, labels = micro.phases_at(pts), micro.phases_at(cloud)
    for k, value in micro.phase_level_sets_at(pts).items():
        assert np.array_equal(value < 0.0, phases == k), k
        inside = cKDTree(cloud[labels == k]).query(pts)[0]
        outside = cKDTree(cloud[labels != k]).query(pts)[0]
        nearest = np.where(phases == k, outside, inside)  # an upper bound of the distance
        assert np.all(np.abs(value) <= nearest + 1e-12), k
        assert np.mean(nearest - np.abs(value)) < 0.012, k  # the spacing of the cloud
    grid = micro.grid((29, 35, 32))  # no voxel centre on the faces of the sample
    band = band_of(grid)
    at = micro.phase_level_sets_at(grid.center_points(), band)
    image = micro.voxelize(grid=grid).data.ravel()
    for k in micro.implicit_phases():
        sampled = np.asarray(micro.phase_level_set(k, grid=grid).data, dtype=float).ravel()
        assert np.allclose(at[k], sampled, atol=1e-6 * band) and np.array_equal(
            sampled < 0.0, image == k)  # fmt: skip
    assert np.array_equal(micro.level_set_at(points), f[1])
    # a periodic sample without a can: the walls W-1 go on across the faces of the box
    cubes = AccumulativeStacking(stages=2, stack=2, fractions=(0.15, 0.35, 0.5, 0.0),
                                 particle="cube").generate(mg.Domain.cube(1.0))  # fmt: skip
    t1 = cubes.sizes.walls[1]
    face = np.array([[0.0, 0.25, 0.25], [1.0 - 1e-12, 0.25, 0.25]])
    assert cubes.phases_at(face).tolist() == [3, 3]
    assert cubes.phase_level_sets_at(face)[3] == pytest.approx([-0.5 * t1, -0.5 * t1])
    pts = rng.uniform(0.0, 1.0, (2000, 3))
    shift = np.array([1.0, -2.0, 3.0])
    a, b = cubes.phase_level_sets_at(pts), cubes.phase_level_sets_at(pts + shift)
    assert all(np.allclose(a[k], b[k], atol=1e-9) for k in a)
    assert np.all(a[0] > 0.0)  # nothing outside the sample


def test_round_trips_and_boxes():
    model = AccumulativeStacking(stages=1, stack=4, fractions=(0.3, 0.5, 0.2), size=0.8,
                                 center=(0.5, 0.6, 0.5))  # fmt: skip
    assert model_from_config(model.to_config()) == model
    domain = mg.Domain(size=(1.0, 1.2, 1.0), periodic=False)
    micro = model.generate(domain)
    assert micro.n_particles == 64
    back = Microstructure.from_dict(json.loads(json.dumps(micro.to_dict())))
    assert np.array_equal(back.voxelize(shape=40).data, micro.voxelize(shape=40).data)
    outside = micro.phases_at([[0.05, 0.6, 0.5], [0.5, 0.15, 0.5]])
    assert outside.tolist() == [0, 0]
    with pytest.raises(ValueError, match="does not fit"):
        AccumulativeStacking(size=1.1).generate(domain)
    with pytest.raises(ValueError, match="does not fit"):
        AccumulativeStacking(center=(0.4, 0.6, 0.5)).generate(domain)
    assert AccumulativeStacking().generate(domain).sizes.side == 1.0  # the narrowest side


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({"stages": 0}, "at least 1"),
        ({"stack": 0}, "at least 1 element"),
        ({"fractions": (0.5, 0.2, 0.3)}, "4 values"),
        ({"fractions": (0.5, 0.0, 0.3, 0.2)}, "positive but the last"),
        ({"fractions": (0.5, 0.2, 0.3, -0.1)}, "positive but the last"),
        ({"fractions": (0.5, 0.1, 0.2, 0.2)}, "balls overlap"),
        ({"particle": "rod"}, "ball or cube"),
        ({"size": -1.0}, "size"),
        ({"center": (0.5, 0.5)}, "three coordinates"),
    ],
)
def test_invalid_stackings(params, match):
    with pytest.raises(ValueError, match=match):
        AccumulativeStacking(**params)
