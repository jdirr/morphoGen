"""Random tessellations from Boolean random functions (Jeulin 2021, ch. 10): the cones and
paraboloids against the Voronoi and Laguerre tessellations of morphoGen, the probability of
two points in the same class (10.21) against a direct quadrature and against simulations,
and the fraction of the points no germ reaches (the thick boundaries) against simulations."""

import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

import morphogen as mg
from morphogen.models.function_tessellation import FunctionTessellation, modulation_moments
from morphogen.models.random_functions import _ball_lens
from morphogen.models.tessellation import Tessellation, Voronoi
from morphogen.viz.sections import section, volume_grid

UNIFORM = {"type": "uniform", "low": 0.2, "high": 1.0}


def test_cones_and_paraboloids_are_the_voronoi_and_laguerre_cells():
    domain = mg.Domain.cube(8.0, periodic=True)
    micro = FunctionTessellation(n_cells=60).generate(domain, seed=2)
    reference = Tessellation(domain, micro.centers).labels(shape=40).data
    assert np.array_equal(micro.labels(shape=40).data, reference)
    model = FunctionTessellation(n_cells=60, growth="laguerre", radius=UNIFORM)
    micro = model.generate(domain, seed=3)
    reference = Tessellation(domain, micro.centers, weights=micro.weights).labels(shape=40)
    assert np.array_equal(micro.labels(shape=40).data, reference.data)


def _values_of_germs(micro, germs, points):
    """The function of every germ at points, the least of those of its images, computed
    plainly."""
    images = np.array(np.meshgrid(*[(-2, -1, 0, 1, 2)] * 3)).reshape(3, -1).T
    out = []
    for center, axis, q, frame, time, weight in zip(
            *(germs[k] for k in ("centers", "axes", "aspects", "frames", "times", "weights")),
            strict=True):  # fmt: skip
        v = points - center - (images * micro.domain.lengths)[:, None]
        e2, t = np.sum(v * v, axis=-1), v @ axis
        d = np.sqrt((e2 - t * t) * q ** (2.0 / 3.0) + t * t * q ** (-4.0 / 3.0))
        u = v / np.sqrt(e2)[..., None]
        x, y = u @ frame[0], u @ frame[1]
        d /= 1.0 + micro.roughness * np.hypot(x, y) ** micro.modes * np.cos(
            micro.modes * np.arctan2(y, x))  # fmt: skip
        z = {"voronoi": d, "johnson_mehl": d + time, "laguerre": d * d - weight}
        out.append(z[micro.growth].min(axis=0))
    return np.array(out)


@pytest.mark.parametrize(
    "params",
    [
        {"roughness": 0.4, "modes": 3},
        {"roughness": 0.4, "modes": 3, "growth": "johnson_mehl", "reach": 1.0},
        {"growth": "laguerre", "radius": UNIFORM, "fine_intensity": 0.4, "two_scale": "germs"},
        {"fine_intensity": 0.4, "fine_offset": 0.3},
    ],
)
def test_cells_and_functions_are_those_of_every_germ_and_image(params):
    """The classes, the values of the function (beyond the reach too) and the functions of
    the phases within the band, of germs of very different metrics, against the least over
    every germ and image: no germ that counts is left out, however far."""
    metrics = {"type": "uniform", "low": 0.2, "high": 4.0}
    model = FunctionTessellation(n_cells=30, phase_fractions=(0.5, 0.3, 0.2),
                                 aspect_ratio=metrics, **params)  # fmt: skip
    micro = model.generate(mg.Domain((8.0, 6.0, 5.0), periodic=True), seed=5)
    grid = micro.grid(shape=(16, 12, 10))
    points = grid.center_points()
    z, owner = _values_of_germs(micro, vars(micro), points), np.arange(micro.n_cells)
    if micro.fine is not None:
        fine = _values_of_germs(micro, micro.fine, points) + micro.fine["offset"]
        both = micro.fine["mode"] == "composite"
        z = np.concatenate([z, fine]) if both else fine
        owner = np.concatenate([owner, micro.fine["owner"]]) if both else micro.fine["owner"]
    least, reach = z.min(axis=0), np.inf if micro.reach is None else micro.reach
    label = np.where(least > reach, micro.n_cells, owner[z.argmin(axis=0)])
    assert np.array_equal(micro.labels(grid=grid).data.reshape(-1), label)
    assert np.allclose(micro.function_values(grid=grid).data.reshape(-1), least, atol=1e-5)
    band = min(4.0 * float(grid.spacing.max()), 2.0 * micro._cell_size())
    for phase in range(3):
        mine = micro.cell_phases[owner] == phase
        own = z[mine].min(axis=0)
        true = np.maximum(own - z[~mine].min(axis=0), own - reach) * micro._scale()
        found, near = micro.phase_level_set(phase, grid=grid).data.reshape(-1), abs(true) < band
        assert near.sum() > 1000
        assert np.allclose(found[near], true[near], atol=1e-5)
        assert np.all(np.abs(found[~near]) > 0.999 * band)
        assert np.all((found < 0) == (true < 0))


@pytest.mark.parametrize("mode", ["germs", "composite"])
def test_fine_germs_without_a_cell(mode):
    """Two scales in a box that no coarse germ falls in: the fine ones have no class to be given
    to, and the image is of the phases that the structure announces."""
    for reach, phase in ((None, 0), (0.6, 3)):
        model = FunctionTessellation(n_cells=1, fine_intensity=5.0, two_scale=mode, reach=reach,
                                     phase_fractions=(0.4, 0.3, 0.3))  # fmt: skip
        drawn = (model.generate(mg.Domain.cube(1.0), seed=seed) for seed in range(60))
        micro = next(m for m in drawn if not m.n_cells and len(m.fine["centers"]))
        assert micro.implicit_phases() == [phase]
        assert np.unique(micro.voxelize(shape=4).data).tolist() == [phase]
        assert (micro.phase_level_set(phase, shape=4).data < 0).all()


@pytest.mark.parametrize(
    "params",
    [
        {"roughness": 0.5, "modes": 3},
        {"aspect_ratio": 0.3},
        {"aspect_ratio": 2.5, "growth": "laguerre", "radius": UNIFORM},
    ],
)
def test_the_cell_of_a_fine_germ_through_the_faces(params):
    """Two scales: a fine germ is given to the cell of the least function over every image of the
    germs, not over their nearest alone: that of a stretched or rough metric may be farther."""
    model = FunctionTessellation(n_cells=20, fine_intensity=30.0, two_scale="germs", **params)
    micro = model.generate(mg.Domain((3.0, 3.0, 1.0)), seed=1)
    z = _values_of_germs(micro, vars(micro), micro.fine["centers"])
    np.testing.assert_array_equal(micro.fine["owner"], z.argmin(axis=0))


@pytest.mark.parametrize("growth", [{}, {"growth": "laguerre", "radius": 0.5}])
def test_voxels_larger_than_the_cells(growth, monkeypatch):
    """The functions on voxels much longer than wide are exact as far as twice the mean size of a
    cell from the interfaces, and no farther: every germ of the box and its images counted for
    each voxel within four of their lengths."""
    model = FunctionTessellation(n_cells=200, phase_fractions=(0.6, 0.4), **growth)
    micro = model.generate(mg.Domain.cube(8.0), seed=2)
    grid, size = micro.grid(shape=(32, 32, 3)), (512.0 / micro.n_cells) ** (1.0 / 3.0)
    margins, influence = [], micro._influence
    monkeypatch.setattr(
        micro, "_influence", lambda *args: margins.append(args[-1]) or influence(*args)
    )
    z = _values_of_germs(micro, vars(micro), grid.center_points())
    own = micro.cell_phases == 1
    true = (z[own].min(axis=0) - z[~own].min(axis=0)) * micro._scale()
    found = micro.phase_level_set(1, grid=grid).data.reshape(-1)
    assert margins == [pytest.approx(2.0 * size / micro._scale())]
    np.testing.assert_allclose(found, np.clip(true, -2.0 * size, 2.0 * size), atol=1e-5)


@pytest.mark.parametrize(("box", "size"), [
    ({"size": 8.0}, (512.0 / 40) ** (1 / 3)),
    ({"size": 8.0, "periodic": False}, (512.0 / 40) ** (1 / 3)),
    ({"size": (8.0, 8.0, 0.1)}, (64.0 / 40) ** 0.5),
    ({"size": (8.0, 0.1, 0.1)}, 8.0 / 40),
])  # fmt: skip
def test_the_functions_have_no_jump(box, size):
    """They vary by no more than the distance between two voxels, at the end of their band too:
    their jump to 1000 there drew around the cells, in the sections, lines of the colours of the
    phases of others. The band is not that of cells flattened in a sheet, or counted with those
    around a window."""
    model = FunctionTessellation(n_cells=40, phase_fractions=(0.4, 0.3, 0.3))
    micro = model.generate(mg.Domain(**box), seed=1)
    assert micro._cell_size() == pytest.approx(size, rel=0.25)
    for n in (16, 64):
        grid = volume_grid(micro.domain, 2, n).plane(2, 0)
        for phase in range(3):
            f = micro.phase_level_set(phase, grid=grid).data[..., 0]
            for axis in (0, 1):
                step = np.abs(np.diff(f, axis=axis))
                assert np.all(step <= 1.0001 * grid.spacing[axis])
        covers = section(micro, 2, 0.5, n).coverages
        own = np.choose(section(micro, 2, 0.5, n).phase, [covers[k] for k in range(3)])
        assert own.min() > 0.3


@pytest.mark.parametrize("shape", [(40, 40, 1), (256, 256, 1), (20, 30, 25)])
def test_the_search_goes_no_farther_than_the_germs(shape):
    """How far the germs of a grid are searched: the farthest that the nearest one of a voxel is,
    and half the diagonal of the coarse cells that stand for the voxels of a fine grid, in its
    plane alone (that of the thickness of the box made an image of one voxel through it take 70 to
    190 times longer)."""
    micro = FunctionTessellation(n_cells=1000).generate(mg.Domain.cube(8.0), seed=1)
    grid = micro.grid(shape=shape)
    farthest = cKDTree(micro.centers, boxsize=8.0).query(grid.center_points())[0].max()
    margin = 0.5 * 8.0 / 48 * np.sqrt(2.0) if max(shape) > 48 else 0.0
    bound = micro._nearest_bound(grid, micro.centers)
    assert farthest <= bound <= farthest + 2.0 * margin + 1e-6


def test_a_box_without_a_germ():
    """A small box may hold no germ: phase 0 everywhere, in the image and by its function (which
    said the contrary); a tessellation has no cell then, and says so."""
    sheet = mg.Domain((8.0, 7.0, 0.1), periodic=True)
    micro = FunctionTessellation(intensity=0.05).generate(sheet, seed=0)
    assert micro.n_cells == 0 and micro.implicit_phases() == [0]
    assert not micro.voxelize(shape=(8, 7, 1)).data.any()
    assert np.all(micro.phase_level_set(0, shape=(8, 7, 1)).data < 0)
    beyond = FunctionTessellation(intensity=0.05, reach=0.5).generate(sheet, seed=0)
    assert beyond.n_cells == 0 and beyond.implicit_phases() == [beyond.boundary_phase]
    assert np.all(beyond.voxelize(shape=(8, 7, 1)).data == beyond.boundary_phase)
    assert np.all(beyond.phase_level_set(beyond.boundary_phase, shape=(8, 7, 1)).data < 0)
    voronoi = Voronoi(intensity=0.05).generate(sheet, seed=0)
    with pytest.raises(ValueError, match="no germ fell in the box"):
        voronoi.voxelize(shape=(8, 7, 1))


def test_same_class_probability_of_the_poisson_voronoi_tessellation():
    """(10.21) for cones of the Euclidean metric: ``θ ∫ exp(-θ |B(x, |x - y|) ∪ B(x + h,
    |x + h - y|)|) dy``, here by a direct quadrature in the distance to ``x`` and the cosine
    of the angle; its slope at 0 is ``-S_V / 2``, ``S_V = (32π/3)^(1/3) Γ(5/3) θ^(1/3)``
    (Meijering 1953)."""
    theta = 0.1
    model = FunctionTessellation(intensity=theta, phase_fractions=(1.0,))
    assert model.same_class_probability(0.0) == pytest.approx(1.0, abs=2e-4)
    r0 = (40.0 / (theta * 4.0 / 3.0 * math.pi)) ** (1.0 / 3.0)
    x, w = np.polynomial.legendre.leggauss(300)
    r = 0.5 * r0 * (x + 1.0)
    wr = 0.5 * r0 * w * r * r
    c, wc = np.polynomial.legendre.leggauss(300)
    rr, cc = np.meshgrid(r, c, indexing="ij")
    for h in (0.05, 0.4, 1.6):
        d = np.sqrt(h * h + rr * rr + 2.0 * h * rr * cc)
        union = 4.0 / 3.0 * math.pi * (rr**3 + d**3) - _ball_lens(h, rr, d)
        direct = theta * 2.0 * math.pi * float(wr @ np.exp(-theta * union) @ wc)
        assert model.same_class_probability(h) == pytest.approx(direct, rel=2e-3)
    sv = (32.0 * math.pi / 3.0) ** (1.0 / 3.0) * math.gamma(5.0 / 3.0) * theta ** (1.0 / 3.0)
    h = 0.05
    assert (1.0 - model.same_class_probability(h)) / (sv * h / 2.0) == pytest.approx(1.0, abs=0.02)


def test_reach_and_phase_covariances_at_the_origin():
    """At ``h = 0``: the same class if reached (``1 - q``), the fractions of the phases; and
    their sums over the phases at any lag."""
    model = FunctionTessellation(intensity=0.1, phase_fractions=(0.6, 0.4), reach=1.2)
    q = model.unreached_fraction()
    assert q == pytest.approx(math.exp(-0.1 * 4.0 / 3.0 * math.pi * 1.2**3), rel=1e-12)
    assert model.same_class_probability(0.0) == pytest.approx(1.0 - q, abs=2e-4)
    fractions = [model.phase_covariance(0.0, k) for k in (0, 1, 2)]
    assert fractions == pytest.approx([0.6 * (1 - q), 0.4 * (1 - q), q], abs=2e-4)
    merged = FunctionTessellation(intensity=0.1, phase_fractions=(0.6, 0.4), reach=1.2,
                                  boundary_phase=0)  # fmt: skip
    assert merged.phase_covariance(0.0, 0) == pytest.approx(0.6 * (1 - q) + q, abs=2e-4)
    theory = model.theory()
    assert theory["unreached_fraction"] == pytest.approx(q)
    assert theory["phase_fraction_0"] + theory["phase_fraction_1"] + q == pytest.approx(1.0)
    # the modulation keeps the volumes in the mean: E[(1 + ρ g)^3] = 1 + 3 ρ^2 E[g^2]
    m2, m3 = modulation_moments(6)
    assert m3 == pytest.approx(0.0, abs=1e-12)
    rough = FunctionTessellation(intensity=0.1, roughness=0.3, modes=6, reach=1.0)
    assert rough.mean_reached_volume(1.0) == pytest.approx(
        4.0 / 3.0 * math.pi * (1.0 + 3.0 * 0.09 * m2), rel=1e-12
    )


def test_errors():
    for bad in (
        {},
        {"intensity": 0.1, "n_cells": 10},
        {"intensity": 0.1, "growth": "voronoi_cones"},
        {"intensity": 0.1, "growth": "laguerre"},
        {"intensity": 0.1, "roughness": 1.0},
        {"intensity": 0.1, "modes": 0},
        {"intensity": 0.1, "phase_fractions": (0.5, 0.4)},
    ):
        with pytest.raises(ValueError):
            FunctionTessellation(**bad)
    with pytest.raises(ValueError, match="domain"):
        FunctionTessellation(n_cells=10).theta()
    rough = FunctionTessellation(intensity=0.1, roughness=0.2)  # by the flower of the points
    pair = rough.compact_probability([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], directions=64,
                                     radial=24, samples=16)  # fmt: skip
    assert 0.0 < pair < 1.0
    micro = FunctionTessellation(n_cells=20, phase_fractions=(0.3, 0.3, 0.4)).generate(
        mg.Domain.cube(6.0, periodic=True), seed=1
    )
    with pytest.raises(NotImplementedError):
        micro.level_set(shape=8)
    with pytest.raises(ValueError):
        micro.phase_level_set(5, shape=8)


#: Laws of the tessellations against simulations: (parameters, lags)
CASES = [
    ({}, (0.8, 1.6, 2.4)),
    ({"aspect_ratio": 3.0}, (0.8, 1.6)),
    ({"aspect_ratio": {"type": "uniform", "low": 0.4, "high": 2.5}}, (0.8, 1.6)),
    ({"growth": "johnson_mehl", "birth_time": 2.0}, (0.8, 1.6, 2.4)),
    ({"growth": "laguerre", "radius": {"type": "uniform", "low": 0.2, "high": 1.2}}, (0.8, 1.6)),
    ({"reach": 0.9}, (0.8, 1.6)),
]


@pytest.mark.slow
@pytest.mark.parametrize("params, lags", CASES)
def test_same_class_probability_against_simulations(params, lags):
    """Two voxels at a lag along the axes in the same class, over 8 tessellations of 173
    cells on average, against the flower integral (10.21)."""
    model = FunctionTessellation(intensity=0.1, phase_fractions=(1.0,), **params)
    length, n = 12.0, 60
    found = {h: [] for h in lags}
    for seed in range(8):
        micro = model.generate(mg.Domain.cube(length, periodic=True), seed=seed)
        labels = micro.labels(shape=n).data
        for h in lags:
            k = round(h * n / length)
            same = [(labels == np.roll(labels, -k, a)) & (labels < micro.n_cells)
                    for a in range(3)]  # fmt: skip
            found[h].append(np.mean(same))
    for h in lags:
        mean, se = np.mean(found[h]), np.std(found[h]) / math.sqrt(len(found[h]))
        expected = model.same_class_probability(h)
        assert abs(mean - expected) < max(3.0 * se, 0.006), (params, h, mean, expected, se)


@pytest.mark.slow
def test_unreached_fractions_against_simulations():
    """The points beyond the reach: the complement of a Boolean model of the sets ``{Z_k <
    reach}``, of mean volume ``E|B|`` (cones, cones raised by birth times, paraboloids, the
    metrics stretched or modulated), and its covariance ``exp(-θ E|B(x) ∪ B(x + h)|)``."""
    cases = [
        {"reach": 0.9},
        {"reach": 0.9, "aspect_ratio": 2.5},
        {"reach": 0.9, "roughness": 0.4, "modes": 4},
        {"reach": 0.9, "growth": "johnson_mehl", "birth_time": 1.0},
        {"reach": 0.3, "growth": "laguerre", "radius": 0.5},
    ]
    for params in cases:
        model = FunctionTessellation(intensity=0.12, **params)
        found = []
        for seed in range(4):
            micro = model.generate(mg.Domain.cube(12.0, periodic=True), seed=seed)
            found.append(np.mean(micro.voxelize(shape=48).data == model.boundary))
        assert np.mean(found) == pytest.approx(model.unreached_fraction(), abs=0.02), params
    model = FunctionTessellation(intensity=0.1, phase_fractions=(0.6, 0.4), reach=1.2)
    found = {h: [] for h in (0.0, 0.8, 1.6)}
    for seed in range(12):
        image = model.generate(mg.Domain.cube(12.0, periodic=True), seed=seed).voxelize(60).data
        boundary = image == 2
        for h in found:
            k = round(h * 5)
            found[h].append(np.mean([np.mean(boundary & np.roll(boundary, -k, a))
                                     for a in range(3)]))  # fmt: skip
    for h, values in found.items():
        assert np.mean(values) == pytest.approx(model.phase_covariance(h, 2), abs=0.008), h
