"""Layered fibres: the model of non-woven gas-diffusion layers of Gaiselmann et al. (2012),
its courses and closed forms, and the law of the geometric tortuosity along the skeleton
of a phase (Thiedmann et al. 2009)."""

import math
import sys

import numpy as np
import pytest
from scipy.stats import norm

import morphogen as mg
from morphogen.analysis.morphology import skeleton_tortuosity
from morphogen.models.layered_fibers import (
    GAISELMANN_2012,
    LayeredFibers,
    curvature,
    fibre_courses,
    gaiselmann_intensity,
    intensity_from_fraction,
    midplane_fraction,
    slab_fraction,
    specific_surface,
)

R, L, LAM = 4.75, 50_000.0, 8.067e-7  # Gaiselmann et al. (2012): µm, µm, per µm²


def test_the_published_parameters():
    """The intercepts, matrices and covariances of the paper give back its stationary
    means (to their rounding) and stationary processes; its intensity is the fraction
    0.25 (pi/4 of the middle plane), 0.257 averaged across the layers."""
    eta = GAISELMANN_2012.means()
    np.testing.assert_allclose(eta[:, 1], [2.51, 51.94, 76.84], rtol=0.003)
    np.testing.assert_allclose(eta[:, 0], [-0.01, 0.26, 0.0003], atol=0.025)
    assert np.all(GAISELMANN_2012.spectral_radii() < 0.6)
    _, a1, a2, sigma = GAISELMANN_2012.matrices()
    for k, g in enumerate(GAISELMANN_2012.stationary_covariances()):
        f = np.zeros((4, 4))
        f[:2, :2], f[:2, 2:], f[2:, :2] = a1[k], a2[k], np.eye(2)
        q = np.zeros((4, 4))
        q[:2, :2] = sigma[k]
        np.testing.assert_allclose(f @ g @ f.T + q, g, atol=1e-9 * np.abs(g).max())
    assert gaiselmann_intensity(0.25, R, L) == pytest.approx(LAM, rel=1e-3)
    assert midplane_fraction(LAM, R, L) == pytest.approx(1.0 / math.pi, rel=1e-3)
    assert slab_fraction(LAM, R, L) == pytest.approx(0.2571, abs=2e-4)
    assert slab_fraction(LAM, R, L) < midplane_fraction(LAM, R, L)
    lam = intensity_from_fraction(0.235, R, L)
    assert slab_fraction(lam, R, L) == pytest.approx(0.235, rel=1e-9)
    assert lam == pytest.approx(7.26e-7, rel=2e-3)
    # thin layers: a fraction pi/4 that of the middle plane, the paper's approximation
    thin = slab_fraction(1e-9, R, L) / midplane_fraction(1e-9, R, L)
    assert thin == pytest.approx(math.pi / 4.0, rel=1e-3)
    # specific surface of sparse fibres: their perimeter 2 pi r per unit length
    assert specific_surface(1e-9, R, L) == pytest.approx(2 * math.pi * R * 1e-9 * L / (2 * R),
                                                         rel=1e-3)  # fmt: skip


def test_the_courses():
    """Courses of the published model: their length, parts of at least three segments in
    the proportions of the stationary law of the transitions, left parts turning left and
    right parts turning right."""
    c = fibre_courses(200, 5000.0, seed=1)
    assert len(c) == 200
    for f in range(len(c)):
        seg = np.linalg.norm(np.diff(c.polyline(f), axis=0), axis=1)
        assert seg.sum() == pytest.approx(5000.0)
    assert c.sizes.min() >= 3 and set(np.unique(c.kinds)) <= {-1, 0, 1}
    eta = GAISELMANN_2012.means()[0, 0]
    sd = math.sqrt(GAISELMANN_2012.stationary_covariances()[0][0, 0])
    p_right = norm.cdf((-0.5 - eta) / sd)
    p_left = norm.sf((0.5 - eta) / sd)
    fractions = c.kind_fractions()
    n = len(c.kinds)
    for key, p in (("right", p_right), ("left", p_left), ("straight", 1 - p_left - p_right)):
        assert abs(fractions[key] - p) < 4.0 * math.sqrt(p * (1 - p) / n) + 0.01
    turns = {}
    for kind in (-1, 0, 1):
        values = []
        for part in c.part_polylines(kind):
            d = np.diff(part, axis=0)
            a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
            values.extend(np.diff(a))
        turns[kind] = float(np.mean(values))
    assert turns[1] > 0.2 and turns[-1] < -0.2 and abs(turns[0]) < 0.05
    # curvature measure of fig. 12: a half disc, 1 / (8 / pi) of its chord squared
    t = np.linspace(0.0, math.pi, 2001)
    half_disc = np.column_stack([np.cos(t), np.sin(t)])
    assert curvature(half_disc) == pytest.approx(math.pi / 8, rel=1e-5)
    assert math.isnan(curvature([[0, 0], [1, 0], [0, 0]]))


def test_layers_of_straight_fibres():
    """Straight fibres: axes in the middle planes of the layers, plus sampling of the long
    fibres, and the fibre fraction of the closed form (mean of realizations)."""
    model = LayeredFibers(radius=0.5, length=12.0, intensity=0.06, course="straight")
    domain = mg.Domain(size=(12.0, 12.0, 4.0), periodic=False)
    assert model.layers(domain) == 4 and model.expected_count(domain) == pytest.approx(0.06 * 576)
    fractions = []
    for seed in range(6):
        micro = model.generate(domain, seed=seed)
        z = micro.segments.start[:, 2]
        assert np.allclose(np.unique(z), [0.5, 1.5, 2.5, 3.5])
        assert np.allclose(micro.segments.end[:, 2], z)
        fractions.append(micro.voxelize(voxel_size=0.1).data.mean())
    assert np.mean(fractions) == pytest.approx(model.theory()["volume_fraction"], abs=0.02)
    # the same realization from the same seed
    a = model.generate(domain, seed=3).voxelize(shape=24).data
    assert np.array_equal(a, model.generate(domain, seed=3).voxelize(shape=24).data)


def test_curved_fibres_and_the_axis():
    """Curved courses scaled with the radius; layers normal to another axis; the
    fraction a little below that of straight fibres."""
    model = LayeredFibers(radius=0.5, length=30.0, intensity=0.02)
    assert model.scale == pytest.approx(0.5 / 4.75)
    domain = mg.Domain(size=(3.0, 15.0, 15.0), periodic=False)
    tilted = LayeredFibers(radius=0.5, length=30.0, intensity=0.02, axis=0)
    micro = tilted.generate(domain, seed=2)
    x = micro.segments.start[:, 0]
    assert np.allclose(np.unique(x), [0.5, 1.5, 2.5])
    fractions = [tilted.generate(domain, seed=s).voxelize(voxel_size=0.1).data.mean()
                 for s in range(4)]  # fmt: skip
    theory = tilted.theory()["volume_fraction"]
    assert 0.8 * theory < np.mean(fractions) < 1.05 * theory


def test_periodic_layers():
    """In a periodic box the courses wrap around the faces of the layers, cut into pieces
    whose middles lie in the box; the thickness must be a whole number of diameters."""
    model = LayeredFibers(radius=0.5, length=20.0, intensity=0.05, course_scale=0.2)
    domain = mg.Domain.cube(8.0, periodic=True)
    micro = model.generate(domain, seed=4)
    middle = 0.5 * (micro.segments.start + micro.segments.end)
    assert np.all((middle[:, :2] >= 0.0) & (middle[:, :2] < 8.0))
    assert np.all(np.linalg.norm(micro.segments.end - micro.segments.start, axis=1) <= 4.0 + 1e-9)
    img = micro.voxelize(shape=32)
    assert 0.0 < img.data.mean() < 1.0
    straight = LayeredFibers(radius=0.5, length=20.0, intensity=0.05, course="straight")
    assert len(straight.generate(domain, seed=1).segments) > 0
    with pytest.raises(ValueError, match="whole number of fibre diameters"):
        model.generate(mg.Domain(size=(8.0, 8.0, 7.5), periodic=True))


def test_alignment_and_errors():
    model = LayeredFibers(radius=0.5, length=10.0, intensity=0.1, course="straight",
                          alignment=20.0)  # fmt: skip
    rng = np.random.default_rng(0)
    a = model.directions(rng, 4000)
    assert np.mean(np.abs(np.cos(a))) > 0.95
    iso = LayeredFibers(radius=0.5, length=10.0, intensity=0.1).directions(rng, 4000)
    assert np.mean(np.abs(np.cos(iso))) == pytest.approx(2.0 / math.pi, abs=0.02)
    assert LayeredFibers(volume_fraction=0.25).lam == pytest.approx(
        intensity_from_fraction(0.25, R, L)
    )
    for bad in ({"course": "wavy"}, {"course_parameters": "other"}, {"axis": 3},
                {"alignment": -1.0}, {"course_scale": 0.0}):  # fmt: skip
        with pytest.raises(ValueError):
            LayeredFibers(intensity=LAM, **bad)
    with pytest.raises(ValueError, match="exactly one"):
        LayeredFibers(intensity=LAM, volume_fraction=0.2)
    cfg = LayeredFibers(intensity=LAM, course="straight").to_config()
    assert mg.models.model_from_config(cfg) == LayeredFibers(intensity=LAM, course="straight")


# -- the law of the geometric tortuosity along the skeleton ---------------------------------


def _tubes(n: int = 40, nz: int = 60) -> np.ndarray:
    """Pores (phase 0) of tubes three voxels wide: vertical ones every ten voxels, joined
    by horizontal ones every ten voxels of height."""
    img = np.ones((n, n, nz), np.uint8)
    for i in range(5, n, 10):
        for j in range(5, n, 10):
            img[i - 1 : i + 2, j - 1 : j + 2, :] = 0
    for k in range(5, nz, 10):
        for i in range(5, n, 10):
            img[i - 1 : i + 2, :, k - 1 : k + 2] = 0
            img[:, i - 1 : i + 2, k - 1 : k + 2] = 0
    return img


def test_skeleton_tortuosity_of_tubes():
    """Vertical tubes: each path drops straight from the point to the bottom, its length
    the thickness plus the segment from the point to the axis of its tube; the capacity
    the half width of the tubes; the Voronoi cells tile the face."""
    pytest.importorskip("skimage")
    n, nz = 40, 60
    t = skeleton_tortuosity(_tubes(n, nz), phase=0, axis=2, starts=200, margin=5.0)
    axes = np.array([[i + 0.5, j + 0.5] for i in range(5, n, 10) for j in range(5, n, 10)])
    rho = np.min(np.linalg.norm(t.starts[:, None, :2] - axes[None], axis=2), axis=1)
    np.testing.assert_allclose(t.lengths, (np.sqrt(rho**2 + 0.25) + nz - 0.5) / nz, atol=1e-9)
    np.testing.assert_allclose(t.capacities, 1.5)
    assert t.areas.sum() == pytest.approx(30.0 * 30.0) and t.reached == 1.0
    assert np.allclose(t.starts[:, 2], nz) and t.thickness == nz
    assert t.mean() == pytest.approx(np.mean(t.lengths))
    assert t.mean("capacity") == pytest.approx(t.mean())
    edges, density = t.histogram(bins=5)
    assert np.sum(density * np.diff(edges)) == pytest.approx(1.0)
    lower = skeleton_tortuosity(_tubes(n, nz), phase=0, axis=2, starts=50, start_face="lower")
    assert np.allclose(lower.starts[:, 2], 0.0) and lower.reached == 1.0
    with pytest.raises(ValueError, match="start_face"):
        skeleton_tortuosity(_tubes(n, nz), starts=5, start_face="side")


def test_skeleton_tortuosity_of_inclined_tubes():
    """Tubes inclined at 45 degrees: sqrt(2), along the steps of the voxels or along the
    polygonal tracks."""
    pytest.importorskip("skimage")
    img = np.ones((70, 20, 40), np.uint8)
    for k in range(40):
        img[10 + k : 15 + k, 8:13, k] = 0
    for simplify in (0.0, 1.0):
        t = skeleton_tortuosity(img, phase=0, axis=2, starts=30, simplify=simplify)
        assert t.mean() == pytest.approx(math.sqrt(2.0), rel=0.02)
    # along the x axis, the tubes do not cross
    with pytest.raises(ValueError, match="both faces"):
        skeleton_tortuosity(img, phase=0, axis=0, starts=5)


def test_skeleton_tortuosity_without_scikit_image(monkeypatch):
    """scikit-image is optional (the surface extra): without it the error names it."""
    monkeypatch.setitem(sys.modules, "skimage", None)
    monkeypatch.setitem(sys.modules, "skimage.morphology", None)
    with pytest.raises(ImportError, match=r"morphogen\[surface\]"):
        skeleton_tortuosity(_tubes(), phase=0, starts=5)


@pytest.mark.slow
def test_gas_diffusion_layer_of_gaiselmann():
    """The published model (r = 4.75 µm, fibres of 50 mm, 8.067e-7 germs per µm²) in a
    window of 600 x 600 x 190 µm: its fibre fraction near the closed form 0.257 (the
    paper states 0.235), the spherical contact distribution of its pores near that of
    the paper's fig. 19, and its geometric tortuosity along the skeleton."""
    pytest.importorskip("skimage")
    model = LayeredFibers(intensity=LAM)
    domain = mg.Domain(size=(600.0, 600.0, 190.0), periodic=False)
    micro = model.generate(domain, seed=5)
    assert micro.metadata["summary"]["layers"] == 20
    img = micro.voxelize(voxel_size=1.5)
    assert img.data.mean() == pytest.approx(0.257, abs=0.04)
    # H(t), exact distances from points of the pores of the inner part of the window
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(150, 450, 40_000), rng.uniform(150, 450, 40_000),
                           rng.uniform(20, 170, 40_000)])  # fmt: skip
    d = micro.signed_distance(pts, 30.0)
    pores = d > 0.0
    h = {t: float(np.mean(d[pores] <= t)) for t in (1, 2, 4, 6, 8, 10)}
    paper = {1: 0.12, 2: 0.25, 4: 0.50, 6: 0.73, 8: 0.86, 10: 0.94}  # fig. 19, simulated
    for t, value in paper.items():
        assert h[t] == pytest.approx(value, abs=0.08)
    tort = skeleton_tortuosity(img, phase=0, axis=2, starts=300, margin=100.0, seed=1)
    assert tort.reached == 1.0
    assert 1.4 < tort.mean() < 2.0 and 0.05 < tort.std() < 0.2
