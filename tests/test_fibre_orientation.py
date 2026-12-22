"""The orientation of fibres by the structure tensor (analysis.fibre_orientation): the tensor
of a linear ramp, the directions of tubes along known axes (anisotropic voxels, periodic
images, slabs), the misalignment of wavy long fibres against the exact directions of their
segments, Poisson fibres against the orientations of their own segments, the orientation
tensors and the laws fitted to them (orientations.fit_orientation), the tilts, the bounds
of a ply against rotations summed one by one, the measure of the registry, and a virtual
scan."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import spatial

import morphogen as mg
from morphogen.analysis import MEASURES, measure
from morphogen.analysis.fibre_orientation import (
    COMPONENTS,
    fibre_orientation,
    orientation_average,
    structure_tensor,
    ti_invariants,
    ti_tensor,
)
from morphogen.image import VoxelImage
from morphogen.orientations import (
    Beta,
    Girdle,
    VonMisesFisher,
    fit_orientation,
    orientation_tensors,
)


def _tube(direction, n=48, radius=6.0, supersampling=4, spacing=(1.0, 1.0, 1.0), shape=None):
    """Partial volumes of a cylinder of axis ``direction`` through the centre of the box."""
    shape = (n, n, n) if shape is None else shape
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    axes = [
        (np.arange(m * supersampling) + 0.5) / supersampling * h - 0.5 * m * h
        for m, h in zip(shape, spacing, strict=True)
    ]
    x = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    r = np.linalg.norm(x - (x @ d)[..., None] * d, axis=-1)
    s = supersampling
    fine = (r < radius).astype(float)
    return fine.reshape(shape[0], s, shape[1], s, shape[2], s).mean(axis=(1, 3, 5)), d


def _inner(o, margin):
    v = o.voxels
    return np.all((v >= margin) & (v < np.asarray(o.shape) - margin), axis=1)


def test_the_tensor_of_a_ramp_is_the_outer_product_of_its_slope():
    g = np.array([0.3, -0.2, 0.5])
    x = np.stack(np.meshgrid(*[np.arange(24.0)] * 3, indexing="ij"), -1)
    t = structure_tensor(x @ g, noise_scale=1.0, integration_scale=2.0)
    assert t.shape == (6, 24, 24, 24) and t.dtype == np.float32
    assert COMPONENTS == ("xx", "yy", "zz", "yz", "xz", "xy")
    core = t[:, 10:14, 10:14, 10:14].reshape(6, -1)
    expected = [g[0] ** 2, g[1] ** 2, g[2] ** 2, g[1] * g[2], g[0] * g[2], g[0] * g[1]]
    np.testing.assert_allclose(core.mean(axis=1), expected, rtol=1e-5)
    # a scale below a voxel: the derivative divided by its response to a ramp
    fine = structure_tensor(x @ g, noise_scale=0.5, integration_scale=1.0)
    np.testing.assert_allclose(fine[:, 10:14, 10:14, 10:14].reshape(6, -1).mean(axis=1),
                               expected, rtol=1e-5)  # fmt: skip
    # the slabs change nothing
    np.testing.assert_array_equal(
        t, structure_tensor(x @ g, noise_scale=1.0, integration_scale=2.0, slab=5)
    )


@pytest.mark.parametrize("tilt", [0.0, 10.0, 54.7356])
def test_the_direction_of_a_tube(tilt):
    a = math.radians(tilt)
    d0 = [math.sin(a) / math.sqrt(2), math.sin(a) / math.sqrt(2), math.cos(a)]
    img, d = _tube(d0)
    o = fibre_orientation(img, mask=img > 0.5, noise_scale=1.0, integration_scale=3.0, slab=7)
    inner = _inner(o, 16)
    assert o.angles(d)[inner].max() < 0.05
    assert np.degrees(math.acos(abs(o.mean_direction @ d))) < 0.5
    whole = fibre_orientation(img, mask=img > 0.5, noise_scale=1.0, integration_scale=3.0)
    np.testing.assert_allclose(o.directions, whole.directions, atol=1e-6)
    assert np.all(o.directions @ o.mean_direction >= 0.0)  # turned towards the mean


def test_anisotropic_voxels_give_physical_directions():
    spacing = (1.0, 1.0, 2.0)
    img, d = _tube([0.2, 0.1, 1.0], shape=(48, 48, 24), spacing=spacing)
    o = fibre_orientation(VoxelImage(img, spacing=spacing), mask=img > 0.5, noise_scale=1.0,
                          integration_scale=3.0)  # fmt: skip
    assert o.angles(d)[_inner(o, 10)].mean() < 0.1  # 1.8 if slopes were not set right
    assert o.spacing == spacing and o.integration_scale == pytest.approx(3.0)


def test_periodic_images_wrap_and_trimming_drops_the_faces():
    n = 40
    x = np.arange(n) + 0.5
    xx, yy = np.meshgrid(x, x, indexing="ij")
    # a tube along z, cut across the x faces of the box: periodic, it is whole
    r = np.hypot(np.minimum(np.abs(xx - 1.0), n - np.abs(xx - 1.0)), yy - 20.0)
    img = np.repeat((r < 5.0).astype(float)[:, :, None], n, axis=2)
    o = fibre_orientation(VoxelImage(img, periodic=True), mask=img > 0.5, noise_scale=1.0,
                          integration_scale=3.0, slab=4)  # fmt: skip
    assert o.angles((0.0, 0.0, 1.0)).max() < 1e-3
    centred = np.repeat((np.hypot(xx - 20.0, yy - 20.0) < 5.0).astype(float)[:, :, None], n, 2)
    whole = fibre_orientation(centred, mask=centred > 0.5, integration_scale=2.0)
    trimmed = fibre_orientation(centred, mask=centred > 0.5, integration_scale=2.0, trim=True)
    reach = 4 + 8 + 1
    assert trimmed.count < whole.count
    assert np.all((trimmed.voxels >= reach) & (trimmed.voxels < n - reach))
    with pytest.raises(ValueError, match="selects no voxel"):
        fibre_orientation(img, mask=np.zeros(img.shape, bool))


def _truth(micro, centres, step=0.05):
    """The direction of the segment nearest each point (the segments sampled every
    ``step``, nearest periodic images)."""
    seg = micro.segments
    box, lo = micro.domain.lengths, micro.domain.lower
    pts, dirs = [], []
    for s, e in zip(seg.start, seg.end, strict=True):
        length = np.linalg.norm(e - s)
        k = max(2, int(length / step) + 1)
        pts.append(s + np.linspace(0.0, 1.0, k)[:, None] * (e - s))
        dirs.append(np.repeat(((e - s) / length)[None], k, 0))
    tree = spatial.cKDTree(np.mod(np.concatenate(pts) - lo, box), boxsize=box)
    return np.concatenate(dirs)[tree.query(np.mod(centres - lo, box))[1]]


def test_the_misalignment_of_long_fibres():
    model = mg.models.LongFibers(volume_fraction=0.55, radius=2.0, misalignment=4.0,
                                 waviness_length=16.0)  # fmt: skip
    domain = mg.Domain(size=(20.0, 20.0, 32.0), periodic=True)
    micro = model.generate(domain, seed=5)
    h = 0.5
    img = micro.voxelize((40, 40, 64), supersampling=4)
    o = fibre_orientation(img, mask=img.data > 0.5, noise_scale=h, integration_scale=1.0)
    truth = _truth(micro, (o.voxels + 0.5) * h + np.asarray(domain.lower))
    error = np.degrees(np.arccos(np.clip(np.abs(np.sum(truth * o.directions, 1)), 0.0, 1.0)))
    true_rms = math.sqrt(np.mean(np.degrees(np.arccos(np.abs(truth[:, 2]))) ** 2))
    measured_rms = math.sqrt(np.mean(o.angles((0.0, 0.0, 1.0)) ** 2))
    assert error.mean() < 0.8
    assert measured_rms == pytest.approx(true_rms, rel=0.06)
    assert o.misalignment == pytest.approx(measured_rms, rel=0.05)
    assert abs(o.mean_direction[2]) > 0.999
    s = o.summary()
    assert s["misalignment_rms"] == pytest.approx(o.misalignment)
    assert s["misalignment_median"] == pytest.approx(np.median(o.angles()))
    assert s["misalignment_rms"] < s["misalignment_p95"]
    first, second = o.tilts()
    assert s["tilt_sd_1"] == pytest.approx(np.std(first))
    assert s["tilt_sd_2"] == pytest.approx(np.std(second))
    assert s["a2_1"] >= s["a2_2"] >= s["a2_3"] and sum(s[f"a2_{i}"] for i in (1, 2, 3)) == (
        pytest.approx(1.0)
    )
    p, edges = o.histogram()
    assert p.sum() == pytest.approx(1.0) and edges[1] - edges[0] == pytest.approx(0.1)
    field = o.field()
    assert field.shape == (40, 40, 64, 3) and np.isnan(field[~(img.data > 0.5)]).all()


def test_poisson_fibres_against_their_segments():
    law = Beta(beta=0.3)
    domain = mg.Domain(size=(30.0,) * 3, periodic=False)
    micro = mg.models.PoissonFibers(radius=1.0, volume_fraction=0.08,
                                    orientation=law).generate(domain, seed=2)  # fmt: skip
    seg = micro.segments
    lo, hi = np.asarray(domain.lower), np.asarray(domain.lower) + domain.lengths
    t = np.linspace(0.0, 1.0, 1001)[:, None]
    inside = [np.all(((s + t * (e - s)) >= lo) & ((s + t * (e - s)) <= hi), axis=1).mean()
              * np.linalg.norm(e - s) for s, e in zip(seg.start, seg.end, strict=True)]  # fmt: skip
    a2, _ = orientation_tensors(seg.end - seg.start, np.asarray(inside))
    img = micro.voxelize((120,) * 3, supersampling=2)
    o = fibre_orientation(img, mask=img.data > 0.5, noise_scale=0.25, integration_scale=0.5)
    np.testing.assert_allclose(np.diag(o.a2), np.diag(a2), atol=0.01)
    fitted = o.fit("beta").law
    direct = fit_orientation(seg.end - seg.start, "beta", weights=np.asarray(inside)).law
    assert fitted.beta == pytest.approx(direct.beta, rel=0.08)


def test_orientation_tensors():
    rng = np.random.default_rng(0)
    u = rng.normal(size=(500, 3))
    w = rng.random(500)
    a2, a4 = orientation_tensors(u, w)
    assert np.trace(a2) == pytest.approx(1.0)
    np.testing.assert_allclose(np.einsum("ijkk->ij", a4), a2, atol=1e-14)
    np.testing.assert_allclose(a4, np.transpose(a4, (1, 0, 2, 3)), atol=1e-15)
    np.testing.assert_allclose(a4, np.transpose(a4, (2, 3, 0, 1)), atol=1e-15)
    b2, _ = orientation_tensors(-u, w)  # axes have no sign
    np.testing.assert_allclose(a2, b2)
    with pytest.raises(ValueError, match="no axes"):
        orientation_tensors(np.zeros((0, 3)))


@pytest.mark.parametrize(
    ("law", "name", "value"),
    [
        (VonMisesFisher(kappa=30.0, axis=(0.0, 0.6, 0.8)), "von_mises_fisher", "kappa"),
        (VonMisesFisher(kappa=2.0), "von_mises_fisher", "kappa"),
        (Beta(beta=0.2), "beta", "beta"),
        (Beta(beta=4.0, axis=(1.0, 0.0, 0.0)), "beta", "beta"),
        (Girdle(sigma=0.3), "girdle", "sigma"),
    ],
)
def test_laws_fitted_to_their_own_draws(law, name, value):
    u = law.sample(np.random.default_rng(1), 20000)
    fits = {n: fit_orientation(u, n) for n in ("von_mises_fisher", "beta", "girdle")}
    fit = fits[name]
    assert getattr(fit.law, value) == pytest.approx(getattr(law, value), rel=0.04)
    assert abs(np.dot(fit.law.axis, law.axis)) > 0.999
    assert fit.ks < 0.015 and fit.count == 20000
    # the law drawn is the likeliest (the three densities on the sphere: f(c) / 2 pi)
    assert max(fits, key=lambda n: fits[n].log_likelihood) == name
    given = fit_orientation(u, name, axis=law.axis)
    assert getattr(given.law, value) == pytest.approx(getattr(law, value), rel=0.04)
    with pytest.raises(ValueError, match="law one of"):
        fit_orientation(u, "watson")


def test_tilts_split_the_misalignment_in_two_planes():
    a = math.radians(5.0)
    img, _ = _tube([math.sin(a), 0.0, math.cos(a)])
    o = fibre_orientation(img, mask=img > 0.5, noise_scale=1.0, integration_scale=3.0)
    inner = _inner(o, 16)
    in_xz, in_yz = o.tilts(reference=(1.0, 0.0, 0.0), direction=(0.0, 0.0, 1.0))
    assert np.abs(in_xz[inner] - 5.0).max() < 0.1 and np.abs(in_yz[inner]).max() < 0.1
    with pytest.raises(ValueError, match="not along the fibres"):
        o.tilts(reference=(0.0, 0.0, 1.0), direction=(0.0, 0.0, 1.0))


def test_the_bounds_of_a_ply():
    ply = mg.laminates.plies.catalog()["as4_3501_6"]
    rng = np.random.default_rng(3)
    u = VonMisesFisher(kappa=15.0, axis=(0.3, 0.2, 0.9)).sample(rng, 400)
    a2, a4 = orientation_tensors(u)
    from morphogen.analysis.fibre_orientation import _ply_stiffness, _tensor4, _voigt

    c = _ply_stiffness(ply)
    # invariants: the transversely isotropic tensor of its own axis rebuilt
    x = np.zeros((3, 3))
    x[0, 0] = 1.0
    np.testing.assert_allclose(ti_tensor(ti_invariants(_tensor4(c)), x, np.einsum(
        "i,j,k,l->ijkl", *[x[0]] * 4)), _tensor4(c), atol=1e-9 * c.max())  # fmt: skip
    # Voigt's mean against the rotations summed one by one
    c4 = _tensor4(c)
    total = np.zeros((3, 3, 3, 3))
    for p in u:
        e1 = np.cross(p, [0.3, 0.5, 0.8])
        e1 /= np.linalg.norm(e1)
        g = np.stack([p, e1, np.cross(p, e1)], axis=1)
        total += np.einsum("ip,jq,kr,ls,pqrs->ijkl", g, g, g, g, c4)
    bounds = orientation_average(c, a2, a4)
    np.testing.assert_allclose(bounds["voigt"], _voigt(total / len(u)), atol=1e-10 * c.max())
    # Voigt above Reuss, both the ply when the fibres are aligned along x
    assert np.linalg.eigvalsh(bounds["voigt"] - bounds["reuss"]).min() > -1e-6 * c.max()
    aligned = orientation_average(ply, x, np.einsum("i,j,k,l->ijkl", *[x[0]] * 4))
    np.testing.assert_allclose(aligned["voigt"], c, atol=1e-9 * c.max())
    np.testing.assert_allclose(aligned["reuss"], c, atol=1e-9 * c.max())
    with pytest.raises(ValueError, match="6 x 6"):
        orientation_average(np.eye(3), x, x)
    skewed = c.copy()
    skewed[3, 3] *= 1.3  # C44 no longer (C22 - C23) / 2
    with pytest.raises(ValueError, match="transversely isotropic"):
        orientation_average(skewed, x, x)


def test_the_measure_of_the_registry():
    assert "fibre_orientation" in MEASURES
    domain = mg.Domain(size=(16.0, 16.0, 16.0), periodic=True)
    micro = mg.models.LongFibers(volume_fraction=0.5, radius=2.0).generate(domain, seed=1)
    out = measure(micro.voxelize((32, 32, 32)), ["fibre_orientation"])
    assert out["mean_direction_z"] == pytest.approx(1.0, abs=1e-6)
    assert out["misalignment_rms"] < 0.5 and out["orientation_voxels"] > 0


def test_a_virtual_scan_of_long_fibres():
    pytest.importorskip("tomojax")
    from morphogen.imaging.tomography import Tomograph, scan
    from morphogen.morphology.segmentation import otsu

    model = mg.models.LongFibers(volume_fraction=0.55, radius=2.5, misalignment=3.0,
                                 waviness_length=20.0)  # fmt: skip
    domain = mg.Domain(size=(30.0, 30.0, 40.0), periodic=True)
    micro = model.generate(domain, seed=3)
    tomo = Tomograph(attenuation={0: 0.02, 1: 0.06}, views=180, photons=2000.0, blur=0.5, axis=0)
    rec = scan(micro, tomo, shape=(60, 60, 80), seed=1).reconstruction
    o = fibre_orientation(rec, mask=rec.data > otsu(rec.data.ravel()), noise_scale=0.5,
                          integration_scale=1.5, trim=True)  # fmt: skip
    truth = _truth(micro, (o.voxels + 0.5) * 0.5 + np.asarray(domain.lower))
    true_rms = math.sqrt(np.mean(np.degrees(np.arccos(np.abs(truth[:, 2]))) ** 2))
    # about the axis of the box: a region a few correlation lengths wide tilts as a whole
    assert math.sqrt(np.mean(o.angles((0.0, 0.0, 1.0)) ** 2)) == pytest.approx(true_rms, rel=0.1)
