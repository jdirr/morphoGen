"""The prismatic layer of mollusc shells (Bayerlein et al. 2014): calcite prisms whose
sections coarsen along the growth axis as a two-dimensional polycrystal under normal
grain growth, by threshold dynamics with interfaces finer than the cells.

Checked: the curvature flow of a disc and the distances to a straight interface (the
scheme); on the sections of a periodic layer, von Neumann-Mullins (dA/dz = K' (n - 6)),
six sides on average, a mean area linear in the height at the asked rate, a stationary
distribution of R / <R>, triple junctions near 120 degrees; prisms that never appear and
end where their grain vanishes; walls of their thickness at a finer resolution than the
cells; the measurements of Bayerlein et al. in the example; the round trips of every
model (tests/test_models_base.py)."""

import json
import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

import morphogen as mg
from morphogen.automata.grain_growth import GrainGrowth, grain_sides, neighbour_pairs
from morphogen.models import Microstructure, model_from_config

# (importing the module registers the model)
from morphogen.models.prismatic import RADIUS_RATIO, PrismaticLayer, PrismaticStructure

#: The parameters of the generic checks of tests/test_models_base.py
CONFIG = {
    "radius": 1.0,
    "coarsening": 0.5,
    "wall_thickness": 0.1,
    "cell_size": 0.125,
    "precoarsening": 2.0,
    "misorientation": 5.0,
}


def ks_distance(a, b) -> float:
    """Kolmogorov-Smirnov distance of two samples."""
    a, b = np.sort(a), np.sort(b)
    x = np.concatenate([a, b])
    fa = np.searchsorted(a, x, side="right") / len(a)
    fb = np.searchsorted(b, x, side="right") / len(b)
    return float(np.max(np.abs(fa - fb)))


@pytest.mark.parametrize("periodic", [True, False])
def test_config_and_json_round_trips(periodic):
    """The checks of every model (tests/test_models_base.py)."""
    model = model_from_config({"type": "prismatic_layer", **CONFIG})
    assert model_from_config(model.to_config()) == model
    assert json.loads(json.dumps(model.to_config())) == model.to_config()
    for p in type(model).parameters():
        assert {"name", "kind", "default", "required", "unit", "doc"} <= set(p) and p["doc"]
    micro = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=3)
    data = json.loads(json.dumps(micro.to_dict()))
    back = Microstructure.from_dict(data)
    assert isinstance(back, PrismaticStructure)
    assert back.model == model and back.seed == micro.seed
    a, b = micro.voxelize(shape=24), back.voxelize(shape=24)
    assert np.array_equal(a.data, b.data)
    assert a.metadata["model"]["type"] == "prismatic_layer" and a.metadata["phases"]
    assert np.array_equal(micro.labels(shape=24).data, back.labels(shape=24).data)
    np.testing.assert_allclose(back.orientations, micro.orientations)
    again = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=3).voxelize(shape=24)
    assert np.array_equal(again.data, a.data)
    other = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=4).voxelize(shape=24)
    assert not np.array_equal(other.data, a.data)
    # point queries agree with the voxels; the lattice is the default grid
    img = micro.voxelize(shape=20)
    inside = micro.contains(img.grid().center_points()).reshape(img.shape)
    assert np.array_equal(inside, img.data == 1)
    assert micro.voxelize().shape == (64, 64, 64) and micro.has_labels


def test_parameter_checks():
    for kwargs, message in [
        ({"radius": -1.0}, "radius"),
        ({"wall_thickness": 1.5}, "wall_thickness"),
        ({"regularity": 0.99}, "regularity"),
        ({"precoarsening": 0.5}, "precoarsening"),
        ({"misorientation": 120.0}, "misorientation"),
        ({"axis": 3}, "axis"),
        ({"cell_size": 0.5}, "cell_size"),
        ({"cell_size": 0.125, "precoarsening": 18.0}, "cells of the germs"),
    ]:
        with pytest.raises(ValueError, match=message):
            PrismaticLayer(**kwargs)


# -- the scheme ------------------------------------------------------------------------------


def test_curvature_flow_of_a_disc():
    """A disc of 30 cells shrinks at the rate 2 pi of its curvature flow (dA/dt = -2 pi,
    v = kappa): within 6 %, steadily (no pinning by the grid, whose whole cells stop it)."""
    n = 96
    i, j = np.mgrid[0:n, 0:n]
    d = 30.0 - np.hypot(i + 0.5 - n / 2 + 0.3, j + 0.5 - n / 2 - 0.2)
    inside = (d > 0).astype(np.int32)
    growth = GrainGrowth(inside, 1 - inside, np.minimum(1.0, 0.5 + np.abs(d)))
    times, areas = [0.0], [growth.areas()[1]]
    assert areas[0] == pytest.approx(math.pi * 30.0**2, rel=1e-3)
    while areas[-1] > 0.4 * areas[0]:
        growth.step()
        times.append(growth.time)
        areas.append(growth.areas()[1])
    rate, intercept = np.polyfit(times, areas, 1)
    assert rate == pytest.approx(-2.0 * math.pi, rel=0.06)
    assert np.std(np.asarray(areas) - (rate * np.asarray(times) + intercept)) < 3.0
    assert np.all(np.diff(areas) < 0)


def test_distance_to_a_straight_interface():
    """After a step, the distances of the cells to a straight interface between two grains
    (which does not move) within a tenth of a cell up to one and a half sigma, a fiftieth
    up to half a sigma; with a wider Gaussian, a tenth up to four cells."""
    n = 64
    x = (np.arange(n) + 0.5)[:, None] * np.ones((1, n))
    for x0 in (31.0, 31.3, 31.5):  # an interface at x0 (and its periodic image at x = 0)
        d = x - x0
        lab = (d > 0).astype(np.int32)
        growth = GrainGrowth(lab, 1 - lab, np.minimum(1.0, 0.5 + np.abs(d)))
        growth.step()
        assert np.array_equal(growth.lab1, lab)
        dist, across, _, third = growth.distance(4.5)
        exact = np.abs(d)
        near = exact < 3.0
        assert np.max(np.abs(dist[near] - exact[near])) < 0.1
        assert np.max(np.abs(dist[exact < 1.0] - exact[exact < 1.0])) < 0.02
        assert np.array_equal(across[near], 1 - lab[near])
        assert np.array_equal(third, lab)  # no third grain: the grain of the cell
        far = growth.distance(8.0)[0]  # a wider Gaussian
        band = exact < 4.0
        assert np.max(np.abs(far[band] - exact[band])) < 0.1


# -- the sections of a periodic layer --------------------------------------------------------


@pytest.fixture(scope="module")
def layer():
    """A periodic layer whose mean area triples, from self-similar sections of about 730
    prisms of 8 cells of radius to about 240 (no walls)."""
    model = PrismaticLayer(radius=1.0, coarsening=1.0, wall_thickness=0.0, cell_size=0.125,
                           precoarsening=3.0)  # fmt: skip
    domain = mg.Domain(size=(48.0, 48.0, 2.0 * math.pi), periodic=True)
    return model, model.generate(domain, seed=7)


def _section_measures(micro, k):
    """Areas (by cells) and numbers of sides of the prisms of section k."""
    lab = micro.section(k)
    h = micro.spacing
    areas = np.bincount(lab.ravel(), minlength=micro.n_prisms) * float(h[0] * h[1])
    return lab, areas, grain_sides(lab, micro.n_prisms)


def test_mean_sides_and_kinetics(layer):
    """Six sides on average in each section (Euler's relation with triple junctions; the
    pixels make a few junctions of four), and a mean area linear in the height at the
    asked rate (Burke and Turnbull 1952), from that of the base."""
    model, micro = layer
    heights, means = [], []
    for k in range(0, micro.n_sections, 5):
        _, areas, sides = _section_measures(micro, k)
        alive = areas > 0
        assert abs(sides[alive].mean() - 6.0) < 0.04
        heights.append(micro.heights[k])
        means.append(float(micro.domain.lengths[0] * micro.domain.lengths[1] / alive.sum()))
    heights, means = np.asarray(heights), np.asarray(means)
    rate, base = np.polyfit(heights, means, 1)
    assert rate == pytest.approx(model.coarsening, rel=0.12)
    assert np.max(np.abs(means - (rate * heights + base))) < 0.05 * means[-1]
    expected = model.theory()["mean_area"] + model.coarsening * (heights - micro.domain.lower[2])
    assert means[0] == pytest.approx(expected[0], rel=0.03)
    assert means[-1] == pytest.approx(expected[-1], rel=0.12)
    assert micro.summary()["mean_area_base"] == pytest.approx(expected[0], rel=0.03)


def test_von_neumann_mullins(layer):
    """dA/dz = K' (n - 6) over the prisms of two sections half a radius apart (those that
    keep their number of sides): the rate of the prisms of six sides near zero, the slope
    that of the theory."""
    model, micro = layer
    xs, ys = [], []
    for k in range(0, micro.n_sections - 4, 8):
        _, a1, s1 = _section_measures(micro, k)
        _, a2, s2 = _section_measures(micro, k + 4)
        keep = (a1 > 0) & (a2 > 0) & (s1 == s2)
        xs.append(s1[keep])
        ys.append((a2[keep] - a1[keep]) / (micro.heights[k + 4] - micro.heights[k]))
    x, y = np.concatenate(xs), np.concatenate(ys)
    slope, intercept = np.polyfit(x, y, 1)
    expected = model.theory()["von_neumann_slope"]
    assert slope == pytest.approx(expected, rel=0.12)
    assert abs(slope * 6.0 + intercept) < 0.08 * slope
    for n in (4, 5, 7, 8):  # the means of each number of sides
        assert np.mean(y[x == n]) == pytest.approx(expected * (n - 6), rel=0.2)


def test_stationary_size_distribution(layer):
    """The distributions of R / <R> of the lowest and highest sections (the mean area
    tripled) are the same: a Kolmogorov-Smirnov distance below its 95 % quantile for
    independent samples; the ratio of the RMS radius to the mean radius as measured."""
    _, micro = layer
    scaled = []
    for k in (0, micro.n_sections - 1):
        _, areas, _ = _section_measures(micro, k)
        r = np.sqrt(areas[areas > 0] / math.pi)
        scaled.append(r / r.mean())
        assert math.sqrt(np.mean(r**2)) / r.mean() == pytest.approx(RADIUS_RATIO, abs=0.02)
    n1, n2 = len(scaled[0]), len(scaled[1])
    assert n1 > 2.5 * n2  # the mean area tripled
    critical = 1.36 * math.sqrt((n1 + n2) / (n1 * n2))
    assert ks_distance(*scaled) < critical


def test_prisms_taper_and_end(layer):
    """A prism never appears above the base; it ends where its grain vanishes, its section
    shrinking to nothing; the height of its end is recorded."""
    _, micro = layer
    seen = set(np.unique(micro.section(0)))
    areas = []
    for k in range(micro.n_sections):
        present = set(np.unique(micro.section(k)))
        assert present <= seen
        seen = present
        areas.append(np.bincount(micro.section(k).ravel(), minlength=micro.n_prisms))
    areas = np.array(areas)
    held = areas.max(axis=0) > 0  # the prisms of the cells of some section
    ended = np.flatnonzero(np.isfinite(micro.ends) & held)
    assert len(ended) > 0.5 * held.sum()
    mean = areas[0][areas[0] > 0].mean()
    for p in ended:
        last = np.flatnonzero(areas[:, p] > 0).max()
        assert micro.heights[last] < micro.ends[p] <= micro.heights[last + 1] + 1e-9
        assert areas[last, p] < 0.3 * mean  # it tapered before its end
    assert np.all(np.isnan(micro.ends[areas[-1] > 0]))


def _junction_angles(lab, inner: float, outer: float) -> np.ndarray:
    """The angles between the boundaries leaving the triple junctions of a periodic image
    of labels (degrees): at each corner of four pixels holding three grains, the
    directions of the midpoints of the sides of pixels between each pair of them from
    ``inner`` to ``outer`` pixels away (the steps of the pixels left out)."""
    shape = np.array(lab.shape)
    q = np.stack([lab, np.roll(lab, -1, 0), np.roll(lab, -1, 1), np.roll(lab, (-1, -1), (0, 1))])
    corners = []
    for i, j in zip(*np.nonzero((q[0] != q[1]) | (q[0] != q[2]) | (q[0] != q[3])), strict=True):
        g = np.unique(q[:, i, j])
        if len(g) == 3:
            corners.append((i + 1.0, j + 1.0, g))
    mids, pairs = [], []
    for axis in (0, 1):
        other = np.roll(lab, -1, axis=axis)
        ii, jj = np.nonzero(lab != other)
        mids.append(np.column_stack([ii + 0.5 + 0.5 * (axis == 0), jj + 0.5 + 0.5 * (axis == 1)]))
        pairs.append(np.sort(np.column_stack([lab[ii, jj], other[ii, jj]]), axis=1))
    mids, pairs = np.mod(np.concatenate(mids), shape), np.concatenate(pairs)
    tree = cKDTree(mids, boxsize=shape)
    angles = []
    for x, y, g in corners:
        near = np.asarray(tree.query_ball_point(np.mod([x, y], shape), outer), dtype=int)
        v = mids[near] - (x, y)
        v -= shape * np.round(v / shape)
        keep = np.hypot(v[:, 0], v[:, 1]) > inner
        v, p = v[keep], pairs[near][keep]
        directions = []
        for a, b in ((g[0], g[1]), (g[0], g[2]), (g[1], g[2])):
            sel = (p[:, 0] == a) & (p[:, 1] == b)
            if sel.sum() < 2:
                break
            m = v[sel].mean(axis=0)
            directions.append(math.atan2(m[1], m[0]))
        if len(directions) == 3:
            t = np.sort(np.mod(directions, 2 * math.pi))
            angles.extend(np.degrees(np.diff(np.append(t, t[0] + 2 * math.pi))))
    return np.asarray(angles)


def test_triple_junctions(layer):
    """The boundaries leave the triple junctions at 120 degrees: on the prisms of the middle
    section at four pixels per cell, the angles between the chords of the boundaries from
    one to three cells of the junctions (a tenth to a quarter of the mean radius) have the
    median 120 and lie within 7 degrees of it for half of them (19 for the Voronoi cells of
    Poisson germs of the same size)."""
    _, micro = layer
    shape = (4 * micro.grains.shape[1], 4 * micro.grains.shape[2], 1)
    section = micro.labels(grid=mg.Grid(micro.domain, shape)).data[:, :, 0]
    angles = _junction_angles(section, 4.0, 12.0)
    n = len(np.unique(section))
    rng = np.random.default_rng(5)
    germs = rng.random((n, 2)) * shape[:2]
    i, j = np.meshgrid(np.arange(shape[0]) + 0.5, np.arange(shape[1]) + 0.5, indexing="ij")
    _, poisson = cKDTree(germs, boxsize=shape[:2]).query(np.column_stack([i.ravel(), j.ravel()]))
    voronoi = _junction_angles(poisson.reshape(shape[:2]), 4.0, 12.0)
    assert len(angles) > 1.8 * n  # two triple junctions per grain
    assert np.median(angles) == pytest.approx(120.0, abs=1.5)
    spread = np.median(np.abs(angles - 120.0))
    assert spread < 7.0 and spread < 0.4 * np.median(np.abs(voronoi - 120.0))


# -- walls, orientations, windows ------------------------------------------------------------


@pytest.mark.parametrize("wall", [0.03, 0.1])
def test_walls_of_their_thickness(wall):
    """Walls of 0.24 and 0.8 cell around the prisms take, on voxels eight times finer than
    the cells, the fraction ``w L_A - N_V sqrt(3) w^2 / 4`` of a section within 3 %
    (``L_A``: the length of the boundaries per unit area, by Cauchy-Crofton from the sides
    of the voxels between prisms, ``pi / 4`` of their length; ``N_V``: the triple junctions
    per unit area, two per prism, where three walls overlap by ``sqrt(3) w^2 / 4``)."""
    model = PrismaticLayer(radius=1.0, coarsening=0.0, wall_thickness=wall, cell_size=0.125)
    domain = mg.Domain(size=(16.0, 16.0, 0.125), periodic=True)
    micro = model.generate(domain, seed=2)
    fine = micro.voxelize(shape=(1024, 1024, 1))
    labels = micro.labels(grid=fine.grid()).data[:, :, 0]
    _, _, counts = neighbour_pairs(labels)
    length = 0.25 * math.pi * counts.sum() * (16.0 / 1024) / 16.0**2
    junctions = 2.0 * len(np.unique(labels)) / 16.0**2
    expected = wall * length - junctions * math.sqrt(3.0) * wall**2 / 4.0
    assert 1.0 - fine.data.mean() == pytest.approx(expected, rel=0.03)
    # the walls lie on the boundaries of the prisms: where the labels change between two
    # voxels, the distance to the boundary is at most a voxel (99 %; two near junctions)
    level = micro.level_set(grid=fine.grid()).data
    assert np.array_equal(level < 0, fine.data == 1)
    change = (labels != np.roll(labels, 1, 0)) | (labels != np.roll(labels, 1, 1))
    distance = 0.5 * wall - level[:, :, 0][change]
    voxel = 16.0 / 1024
    assert np.percentile(distance, 99) <= voxel and distance.max() <= 2.5 * voxel


def test_orientations_and_windows():
    """The c-axes of the prisms about the growth axis at the asked RMS angle; a window of a
    larger periodic computation, along another axis."""
    model = PrismaticLayer(radius=1.0, coarsening=0.2, misorientation=10.0, axis=0,
                           cell_size=0.125, precoarsening=2.0)  # fmt: skip
    micro = model.generate(mg.Domain(size=(4.0, 12.0, 12.0), periodic=False), seed=1)
    g = mg.orientations.euler_to_matrix(micro.orientations)
    c_axes = g[:, 2, :]  # the third axis of each crystal, in the sample
    tilt = np.degrees(np.arccos(np.abs(c_axes[:, 0])))
    assert math.sqrt(np.mean(tilt**2)) == pytest.approx(10.0, rel=0.25)
    assert micro.lattice().shape == (32, 96, 96)
    assert micro.n_prisms == len(micro.orientations) == len(micro.ends)
    # the prisms run along x: the sections normal to it
    lab = micro.labels().data
    assert len(np.unique(lab[0])) > len(np.unique(lab[-1])) > 0.4 * len(np.unique(lab[0]))
    assert model.expected_count(micro.domain) == pytest.approx(144.0 / math.pi)
    frac = micro.voxelize(shape=40, supersampling=2).data
    assert 0.8 < frac.mean() < 1.0


# -- the shell of Pinna nobilis ----------------------------------------------------------------


def test_pinna_nobilis_example():
    """The example of the documentation (lengths in micrometres): prisms of mean radius
    24.3 um at the base, coarsening at 0.9 um^2/um, which grows their mean radius by about
    4.5 um per mm (Bayerlein et al. 2014: 24 to 33 um over 1.1 to 1.8 mm, 3.1 to 5.5 um
    per mm); walls of 1 um, about 4 % of the volume."""
    model = PrismaticLayer(radius=26.0, coarsening=0.9, wall_thickness=1.0, cell_size=3.25)
    theory = model.theory(mg.Domain(size=(500.0, 500.0, 1500.0)))
    assert 24.0 <= theory["mean_radius"] <= 25.5
    top = math.sqrt(theory["mean_area_top"] / math.pi) / RADIUS_RATIO
    slope = (top - theory["mean_radius"]) / 1.5
    assert 3.1 <= slope <= 5.5 and 29.0 <= top <= 33.0
    # the K' of a shrinking prism of Bayerlein et al. (about 1.5 to 1.7 um): the same order
    assert 0.5 <= theory["von_neumann_slope"] <= 1.7
    micro = model.generate(mg.Domain(size=(260.0, 260.0, 52.0), periodic=True, unit="um"),
                           seed=1)  # fmt: skip
    walls = 1.0 - micro.voxelize(voxel_size=0.65).data.mean()
    assert 0.03 < walls < 0.055
