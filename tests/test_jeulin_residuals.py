"""The last models of Jeulin (2021): the indentation of a sheet (exercise 15.12.4) and the
roughness transfer of a rolling mill (§9.10.2), mixtures of particles in thick slices
(§15.6.3), the probability of a set in one class of a two-scale tessellation and the
watershed of a tessellation of random functions (ch. 10), and the covariance of the Poisson
cluster random set of exercise 15.12.1."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.analysis.covariance import covariance as image_covariance
from morphogen.models import model_from_config
from morphogen.models.aggregates import BooleanAggregates
from morphogen.models.function_tessellation import InfluenceTessellation
from morphogen.models.sheets import (
    RoughnessTransfer,
    SheetIndentation,
    SheetSurface,
    indentation_covariogram,
    indentation_profile,
)
from morphogen.models.thick_slice import SliceMixture, ThickSlice, fisher_frames
from morphogen.viz import sections as vs

# -- the indentation of a sheet (exercise 15.12.4) ------------------------------------------


@pytest.mark.parametrize("profile", ["difference", "hat"])
def test_indentation_covariogram_by_quadrature(profile):
    """The book's ``g(s)`` against the integral of ``Z'(x) Z'(x + h)`` over the plane, and its
    integral over the plane zero (the hole effect: the primary function has a zero integral)."""
    step = 0.02
    x = np.arange(-8.0, 8.0, step) + step / 2
    xx, yy = np.meshgrid(x, x, indexing="ij")
    z = indentation_profile(profile, np.hypot(xx, yy))
    assert np.sum(z) * step**2 == pytest.approx(0.0, abs=1e-6)
    for s in (0.0, 0.7, 1.5, 3.0):
        shifted = indentation_profile(profile, np.hypot(xx + s, yy))
        assert indentation_covariogram(profile, s) == pytest.approx(
            np.sum(z * shifted) * step**2, abs=1e-6)  # fmt: skip
    r = np.linspace(0.0, 12.0, 4001)
    assert np.trapezoid(2 * math.pi * r * indentation_covariogram(profile, r), r) == (
        pytest.approx(0.0, abs=1e-5))  # fmt: skip
    g0 = math.pi / 6 if profile == "difference" else math.pi / 4
    assert indentation_covariogram(profile, 0.0) == pytest.approx(g0, rel=1e-12)


def test_indentation_moments_and_realization():
    """The variance ``θ a² R² g(0)``, the cumulants and a realization: its mean height zero,
    its variance and the fraction of the sheet at its level."""
    m = SheetIndentation(intensity=0.3, radius=1.0, amplitude=0.4)
    t = m.theory(mg.Domain(size=(10.0, 10.0, 2.0), periodic=False))
    assert t["height_variance"] == pytest.approx(0.3 * 0.16 * math.pi / 6, rel=1e-9)
    assert m.cumulant(2) == pytest.approx(t["height_variance"], rel=1e-9)
    assert t["height_skewness"] == pytest.approx(m.cumulant(3) / m.cumulant(2) ** 1.5)
    assert t["integral_range"] == 0.0 and t["mean_height"] == 0.0
    assert float(m.covariance(0.0)) == pytest.approx(t["height_variance"])
    assert float(m.covariance(1.6)) < 0.0  # the rims of the neighbours
    dom = mg.Domain(size=(40.0, 40.0, 4.0), periodic=False)
    model = SheetIndentation(intensity=0.5, radius=1.0, amplitude=0.3)
    micro = model.generate(dom, seed=4)
    assert isinstance(micro, SheetSurface)
    s = micro.height_map((200, 200))
    assert abs(np.mean(s)) < 0.01
    assert np.var(s) == pytest.approx(float(model.covariance(0.0)), rel=0.1)
    image = micro.voxelize((80, 80, 40))
    assert np.mean(image.data) == pytest.approx(model.level, abs=0.01)
    again = SheetSurface._from_geometry(dom, micro._geometry())
    assert np.allclose(again.height_map((50, 50)), micro.height_map((50, 50)))


def test_sheet_sections_are_slices():
    """The sheets section on any plane as their voxels do."""
    dom = mg.Domain(size=(12.0, 12.0, 2.0), periodic=False)
    for model in (SheetIndentation(intensity=0.5, radius=0.8), RoughnessTransfer(resolution=48)):
        micro = model.generate(dom, seed=2)
        full = micro.voxelize(grid=vs.volume_grid(dom, 0, 24)).data
        index = vs.plane_index(dom, 0, 0.41, 24)
        plane = micro.voxelize(grid=vs.plane_grid(dom, 0, 0.41, 24)).data
        assert np.array_equal(np.squeeze(plane), full[index])


def test_indentation_rejects_bad_parameters():
    with pytest.raises(ValueError):
        SheetIndentation(profile="cone")
    with pytest.raises(ValueError):
        SheetIndentation(radius=0.0)
    with pytest.raises(ValueError):
        SheetIndentation(level=1.0)


# -- the roughness transfer (§9.10.2) -------------------------------------------------------


def test_roughness_transfer_keeps_the_volume():
    """The sheet keeps its volume (its mean height zero), the roll leaves no overlap, the
    rims raise the contact above that of a print without them, and the law of the roll is
    that of the Boolean random function of its peaks."""
    dom = mg.Domain(size=(30.0, 30.0, 3.0), periodic=False)
    m = RoughnessTransfer()
    heights, info = m.transfer(dom, np.random.default_rng(5))
    assert abs(np.mean(heights)) < 1e-12
    assert info["largest_overlap"] < 1e-9
    assert info["pushed_volume"] > 0.0
    assert info["contact_fraction"] >= 0.9 * m.contact_fraction()
    assert np.min(heights) >= -m.depth - 1e-12
    roll = info["roll"]
    for z in (0.1, 0.3, 0.5):
        assert np.mean(roll < z) == pytest.approx(float(m.roll_distribution(z)[0]), abs=0.03)
    assert m.theory()["contact_fraction_without_rims"] == pytest.approx(
        1.0 - float(m.roll_distribution(0.6 - 0.2)[0]))  # fmt: skip
    micro = m.generate(dom, seed=5)
    again = SheetSurface._from_geometry(dom, micro._geometry())
    assert np.allclose(again.height_map((64, 64)), micro.height_map((64, 64)))
    deeper = RoughnessTransfer(depth=0.35).transfer(dom, np.random.default_rng(5))[1]
    assert deeper["pushed_volume"] > info["pushed_volume"]


def test_roughness_transfer_rejects_bad_parameters():
    with pytest.raises(ValueError):
        RoughnessTransfer(depth=0.0)
    with pytest.raises(ValueError):
        RoughnessTransfer(increments=0)
    with pytest.raises(ValueError):
        RoughnessTransfer(resolution=4)


# -- mixtures in thick slices (§15.6.3) -----------------------------------------------------


def test_fisher_frames():
    """The edge e about z by a Fisher law: ``E cos θ = coth κ - 1/κ``, uniform at κ = 0."""
    rng = np.random.default_rng(0)
    for kappa, mean in ((0.0, 0.0), (3.0, 1 / math.tanh(3.0) - 1 / 3.0),
                        (30.0, 1 / math.tanh(30.0) - 1 / 30.0)):  # fmt: skip
        frames = fisher_frames(rng, 20000, kappa)
        assert np.allclose(np.einsum("nij,nkj->nik", frames, frames), np.eye(3), atol=1e-9)
        assert np.mean(frames[:, 2, 2]) == pytest.approx(mean, abs=0.01)


def test_slice_mixture_is_the_union_of_its_kinds():
    """The realization is the union of independent thick slices, its image the sum of their
    images, its mean and covariance the sums of theirs."""
    dom = mg.Domain(size=(20.0, 20.0, 6.0), periodic=True)
    m = SliceMixture()
    assert all(isinstance(k, ThickSlice) for k in m.kinds)
    assert m.mean(dom) == pytest.approx(sum(k.mean(dom) for k in m.kinds))
    micro = m.generate(dom, seed=1)
    image = m.projection(micro, (40, 40))
    parts = [k.projection(part, (40, 40)) for k, part in zip(m.kinds, micro.parts, strict=True)]
    assert np.allclose(image, parts[0] + parts[1]) and np.all(parts[0] > 0) is np.False_
    points = np.random.default_rng(0).uniform(0.0, 1.0, (2000, 3)) * dom.size
    inside = micro.contains(points)
    assert np.array_equal(inside, micro.parts[0].contains(points) | micro.parts[1].contains(points))
    with pytest.raises(ValueError):
        SliceMixture(kinds=())


@pytest.mark.slow
def test_slice_mixture_moments():
    """The mean and the covariance of the image of a mixture against realizations."""
    dom = mg.Domain(size=(40.0, 40.0, 6.0), periodic=True)
    m = SliceMixture()
    images = [m.projection(m.generate(dom, seed=s), (100, 100)) for s in range(6)]
    mean = np.mean(images)
    assert mean == pytest.approx(m.mean(dom), rel=0.03)
    lag = 2  # 0.8 on the grid of spacing 0.4
    c0 = np.mean([np.mean((i - mean) ** 2) for i in images])
    c1 = np.mean([np.mean((i - mean) * (np.roll(i, lag, a) - mean)) for i in images
                  for a in (0, 1)])  # fmt: skip
    assert c0 == pytest.approx(float(m.covariance(0.0, dom)), rel=0.05)
    assert c1 == pytest.approx(float(m.covariance(0.8, dom)), rel=0.1)


# -- tessellations of random functions (ch. 10) ---------------------------------------------


TWO = {"type": "function_tessellation", "intensity": 0.1, "fine_intensity": 1.5,
       "fine_offset": 0.3}  # fmt: skip


def test_two_scale_probability_local():
    """A point is in its class; the probability of two points decreases with their distance,
    and that of three points is at most that of two of them."""
    m = model_from_config(TWO)
    one, err = m.two_scale_probability([[0.0, 0.0, 0.0]], samples=200)
    assert one == 1.0 and err < 1e-6
    near, e1 = m.two_scale_probability([[0, 0, 0], [0.8, 0, 0]], samples=1500, seed=1)
    far, e2 = m.two_scale_probability([[0, 0, 0], [1.6, 0, 0]], samples=1500, seed=1)
    three, _ = m.two_scale_probability([[0, 0, 0], [0.8, 0, 0], [0, 0.8, 0]], samples=1500,
                                       seed=1)  # fmt: skip
    assert 0.0 < far < near < 1.0 and 0.0 < e1 < 0.03 and 0.0 < e2 < 0.03
    assert three <= near + 3 * e1
    assert float(m.same_class_probability(0.8)) == pytest.approx(near, abs=0.05)


def test_two_scale_probability_against_realizations():
    """The local estimate against the fraction of pairs of voxels in one class of periodic
    realizations."""
    m = model_from_config(TWO)
    dom = mg.Domain.cube(16.0, periodic=True)
    labels = [m.generate(dom, seed=s).labels(shape=(80, 80, 80)).data for s in range(3)]
    for h, lag in ((0.8, 4), (1.6, 8)):
        same = np.mean([np.mean(lab == np.roll(lab, lag, axis=a))
                        for lab in labels for a in range(3)])  # fmt: skip
        p, err = m.two_scale_probability([[0, 0, 0], [h, 0, 0]], samples=3000, seed=2)
        assert p == pytest.approx(same, abs=3 * err + 0.015)


def test_watershed_option():
    """The classes as the catchment basins of the watershed of the function on the whole
    grid: close to the zones of influence, eroded by segments if asked, the sections slices
    and the geometry round trips."""
    dom = mg.Domain.cube(16.0, periodic=True)
    base = {"type": "function_tessellation", "intensity": 0.05}
    zones = model_from_config(base).generate(dom, seed=3).labels(shape=(48, 48, 48)).data
    model = model_from_config({**base, "watershed": True, "watershed_resolution": 48})
    micro = model.generate(dom, seed=3)
    basins = micro.labels(shape=(48, 48, 48)).data
    assert np.mean(basins == zones) > 0.9
    full = micro.labels(grid=vs.volume_grid(dom, 2, 48)).data
    index = vs.plane_index(dom, 2, 0.37, 48)
    assert np.array_equal(micro.labels(grid=vs.plane_grid(dom, 2, 0.37, 48)).data[..., 0],
                          full[..., index])  # fmt: skip
    again = InfluenceTessellation._from_geometry(dom, micro._geometry())
    assert np.array_equal(again.labels(shape=(48, 48, 48)).data, basins)
    eroded = model_from_config({**base, "watershed": True, "watershed_resolution": 48,
                                "watershed_length": 6.0}).generate(dom, seed=3)  # fmt: skip
    assert np.mean(eroded.labels(shape=(48, 48, 48)).data == zones) < 0.8
    for bad in ({"watershed_resolution": 4}, {"watershed_length": -1.0}, {"reach": 2.0}):
        with pytest.raises(ValueError):
            model_from_config({**base, "watershed": True, **bad})


# -- the Poisson cluster random set of exercise 15.12.1 -------------------------------------


AGGREGATES = {"construction": "germs", "radius": 1.2, "grain_radius": 0.3,
              "grain_intensity": 2.0, "volume_fraction": 0.25}  # fmt: skip


def test_cluster_covariance_limits():
    """The two-point measure of an aggregate at 0 its dilated measure, and the covariance of
    the aggregates of germs ``p`` at 0 and ``p²`` far away."""
    m = BooleanAggregates(**AGGREGATES)
    assert m.pair_measure(0.0) == pytest.approx(m.dilated_measure(), rel=1e-3)
    assert float(m.covariance(0.0)) == pytest.approx(0.25, rel=1e-3)
    assert float(m.covariance(10.0)) == pytest.approx(0.25**2, rel=1e-3)
    c = np.asarray(m.covariance([0.2, 0.4, 0.8, 1.6]), dtype=float)
    assert np.all(np.diff(c) < 0.0)
    far = m.covariance(np.array([[0.0, 3.0], [300.0, 3e5]]))  # an array of any shape
    assert far.ravel() == pytest.approx([0.25, 0.25**2, 0.25**2, 0.25**2], rel=1e-3)


@pytest.mark.slow
def test_cluster_covariance_against_realizations():
    m = BooleanAggregates(**AGGREGATES)
    dom = mg.Domain.cube(16.0, periodic=True)
    lags = (1, 2, 4, 8)  # 0.2, 0.4, 0.8 and 1.6 on the grid of spacing 0.2
    sims = [image_covariance(m.generate(dom, seed=s).voxelize((80, 80, 80)), 1, max_lag=8).values
            for s in range(3)]  # fmt: skip
    for lag in lags:
        sim = np.mean([values[axis][lag] for values in sims for axis in "xyz"])
        assert sim == pytest.approx(float(m.covariance(0.2 * lag)), abs=0.006)
