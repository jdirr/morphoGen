"""Virtual X-ray tomography (morphogen.imaging.tomography), checked against closed forms:
the line integrals of a sphere through the three geometries, the variance of the measured
line integrals under Poisson counts, the position and attenuation of a reconstructed
sphere, and the series of images for digital volume correlation that the scans make.
TomoJAX runs on Linux and macOS: the tests are skipped where it does not import."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import ndimage

import morphogen as mg
from morphogen.imaging import deformations as dfm
from morphogen.imaging import series
from morphogen.imaging import tomography as T
from morphogen.imaging.render import Beads
from morphogen.models.union import PrimitiveUnion
from morphogen.primitives import Spheres

try:
    T._tomojax()
except ImportError as exc:  # not installed, or Windows
    pytest.skip(str(exc), allow_module_level=True)

MU = 0.2


def _sphere(centre, radius, *, size=(24.0, 20.0, 16.0), origin=(1.0, -2.0, 3.0)):
    domain = mg.Domain(size, origin=origin, periodic=False)
    return PrimitiveUnion(domain, spheres=Spheres(np.array([centre], float), np.array([radius])))


def test_tomograph_checks_and_record():
    tom = T.Tomograph(attenuation={0: 0, 1: 0.5}, geometry="cone", views=8)
    assert tom.angles[-1] == pytest.approx(315.0)
    assert T.Tomograph(views=4).angles.tolist() == [0.0, 45.0, 90.0, 135.0]
    d = tom.to_dict()
    assert d["attenuation"] == {"0": 0.0, "1": 0.5} and d["magnification"] == 4.0
    assert "tilt" not in d and "cone_angle" in d
    json.dumps(d)
    for bad in (
        {"geometry": "helical"},
        {"attenuation": {0: -1.0}},
        {"views": 0},
        {"tilt": 90.0},
        {"magnification": 1.0},
        {"photons": 0.0},
        {"axis": 3},
    ):
        with pytest.raises(ValueError):
            T.Tomograph(**bad)


@pytest.mark.parametrize("geometry", T.GEOMETRIES)
def test_projections_are_the_chords_of_a_sphere(geometry):
    """Each detector pixel records the mean transmission of its sub-pixels: against the
    chords ``2 μ sqrt(R^2 - d^2)`` of the sphere through each sub-pixel, the error is that
    of the partial volumes of the fine truth (a fraction of a percent of the longest
    chord)."""
    centre, radius = np.array([13.0, 8.0, 12.0]), 4.0
    micro = _sphere(centre, radius)
    tom = T.Tomograph(
        attenuation={0: 0.0, 1: MU}, geometry=geometry, views=6, oversampling=3, supersampling=3
    )
    run = T.scan(micro, tom, voxel_size=0.5, reconstruct=False)
    p, geom = run.projections, run.scan.geometry
    det = geom.detector
    nv, nu = p.shape[1:]
    s = 8
    sub = (np.arange(s) + 0.5) / s - 0.5
    u = ((np.arange(nu) - (nu / 2 - 0.5))[:, None] + sub[None]).ravel() * det.du
    v = ((np.arange(nv) - (nv / 2 - 0.5))[:, None] + sub[None]).ravel() * det.dv
    U, V = np.meshgrid(u, v)
    local = np.append(centre - micro.domain.center, 1.0)
    for i in range(tom.views):
        w = (np.asarray(geom.pose_matrix(i), float) @ local)[:3]
        if geometry == "cone":
            a, b = geom.beam.source_to_axis, geom.beam.source_to_detector
            ray = np.stack([U, np.full_like(U, b), V], -1)
            ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
            m = w + np.array([0.0, a, 0.0])
            dist2 = m @ m - (ray @ m) ** 2
        else:
            dist2 = (U - w[0]) ** 2 + (V - w[2]) ** 2
        chord = 2.0 * MU * np.sqrt(np.clip(radius**2 - dist2, 0.0, None))
        exact = -np.log(np.exp(-chord).reshape(nv, s, nu, s).mean(axis=(1, 3)))
        assert np.abs(p[i] - exact).max() < 0.015 * 2.0 * MU * radius
    assert p.max() == pytest.approx(2.0 * MU * radius, rel=0.01)


def test_photon_noise_is_poisson():
    """``-ln(N / N_0)`` with ``N`` Poisson of mean ``N_0 t``: variance ``1 / (N_0 t)``."""
    micro = _sphere((13.0, 8.0, 12.0), 4.0)
    base = {"attenuation": {0: 0.0, 1: MU}, "views": 200, "oversampling": 1, "supersampling": 1}
    clean = T.scan(micro, T.Tomograph(**base), voxel_size=0.5, reconstruct=False).projections
    noisy = T.scan(
        micro, T.Tomograph(**base, photons=1e4), voxel_size=0.5, seed=3, reconstruct=False
    ).projections
    residual = noisy - clean
    air = clean < 1e-9
    assert residual[air].var() == pytest.approx(1e-4, rel=0.03)
    deep = clean > 1.4
    assert (residual[deep] ** 2).mean() == pytest.approx(
        (np.exp(clean[deep]) / 1e4).mean(), rel=0.05
    )


@pytest.mark.parametrize(
    ("geometry", "axis", "method"),
    [
        ("parallel", 2, "fbp"),
        ("parallel", 0, "fbp"),
        ("cone", 1, "fbp"),
        ("laminography", 2, "cgls"),
    ],
)
def test_reconstruction_places_the_sphere(geometry, axis, method):
    """An off-centre sphere comes back where it lies, with its attenuation inside: the
    axes of the structure follow those of TomoJAX whichever axis it turns about."""
    centre, radius = np.array([9.0, 6.0, 9.5]), 4.0
    micro = _sphere(centre, radius)
    tom = T.Tomograph(
        attenuation={0: 0.0, 1: MU},
        geometry=geometry,
        views=120,
        axis=axis,
        method=method,
        iterations=40 if method == "cgls" else None,
    )
    run = T.scan(micro, tom, voxel_size=0.5)
    r = run.reconstruction
    assert r.shape == run.truth.shape == run.grid.shape
    found = np.asarray(r.origin) + (np.array(ndimage.center_of_mass(r.data)) + 0.5) * r.spacing
    assert np.abs(found - centre).max() < 0.1 * min(r.spacing)
    pos = np.asarray(r.origin) + (np.indices(r.shape).reshape(3, -1).T + 0.5) * r.spacing
    inside = np.linalg.norm(pos - centre, axis=1) < radius - 1.5
    assert r.data.ravel()[inside].mean() == pytest.approx(MU, rel=0.03)
    assert run.truth.data.sum() * np.prod(r.spacing) == pytest.approx(
        MU * 4.0 / 3.0 * np.pi * radius**3, rel=1e-3
    )
    assert run.error() < 0.25
    assert r.metadata["tomograph"]["geometry"] == geometry
    grey = run.grey(bits=8)
    assert grey.data.dtype == np.uint8 and grey.metadata["window"] == pytest.approx([-0.05, 0.25])


def test_reconstruct_again_and_series(tmp_path):
    micro = _sphere((13.0, 8.0, 12.0), 4.0)
    tom = T.Tomograph(attenuation={0: 0.0, 1: MU}, views=60, photons=2e4)
    run = T.scan(micro, tom, voxel_size=1.0, seed=1)
    again = run.reconstruct("cgls", iterations=20)
    assert again.tomograph.method == "cgls" and again.info["method"] == "cgls"
    assert np.array_equal(again.projections, run.projections)
    assert again.error() < run.error()
    # a static pair: the same scan with two draws of the noise
    shift = dfm.translation((0.0, 0.0, 0.0))
    pair = series.synthetic_series(micro, [shift], tomograph=tom, voxel_size=1.0, seed=5)
    a, b = (np.asarray(img.data, float) for img in (pair.reference, pair.deformed[0]))
    assert pair.reference.data.dtype == np.uint8
    assert not np.array_equal(a, b)
    assert abs(a.mean() - b.mean()) < 0.5
    assert pair.tomograph is tom
    meta = json.loads((pair.write(tmp_path, formats=("npy",)) / "metadata.json").read_text())
    assert meta["tomograph"]["photons"] == 2e4
    with pytest.raises(ValueError, match="beads"):
        beads = Beads(np.zeros((1, 3)), micro.domain)
        series.synthetic_series(beads, [shift], tomograph=tom, shape=8)
