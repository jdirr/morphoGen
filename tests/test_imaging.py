"""Synthetic images for digital volume correlation (morphogen.imaging), checked against
closed forms: the widths of the diffraction patterns, the partial volumes of the
realizations, the moments of the images of beads, the elastic field of a laminate, the
autocorrelation of filtered white noise, the noise floor of the subsets, and the round
trip of the rendered deformations through a correlation of subsets."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy import ndimage, optimize, special

import morphogen as mg
from morphogen.homogenization import Material
from morphogen.imaging import autocorrelation as ac
from morphogen.imaging import deformations as dfm
from morphogen.imaging import optics, registration, series
from morphogen.imaging.render import Beads, Imaging, acquire, bead_centres, render


@pytest.fixture(scope="module")
def spheres():
    model = mg.models.HardcoreSpheres(radius=2.0, volume_fraction=0.3)
    return model.generate(mg.Domain.cube(24.0, periodic=True), seed=2)


@pytest.fixture(scope="module")
def bead_image():
    """A clean image of beads (grey levels of 8 bits, background above zero so that the
    noise is never clipped)."""
    domain = mg.Domain.cube(56.0)
    beads = Beads(
        bead_centres(domain, density=0.01, min_distance=3.0, seed=1),
        domain,
        brightness=0.5,
        background=0.2,
    )
    img = render(beads, imaging=Imaging(psf=optics.PointSpread(1.2)), shape=56)
    return beads, img.data * 255.0


# -- optics ---------------------------------------------------------------------------


def test_widths_of_the_diffraction_patterns():
    half = optimize.brentq(lambda v: (2 * special.j1(v) / v) ** 2 - 0.5, 0.1, 3.0)
    assert optics.FWHM_LATERAL == pytest.approx(half / math.pi, rel=1e-6)
    x = optimize.brentq(lambda x: (math.sin(x) / x) ** 2 - 0.5, 0.1, 3.0)
    assert optics.FWHM_AXIAL == pytest.approx(4 * x / math.pi, rel=1e-6)
    psf = optics.PointSpread.widefield(0.5, 1.0, 1.33)
    assert psf.fwhm[0] == pytest.approx(0.5145 * 0.5, rel=1e-4)
    assert psf.fwhm[2] == pytest.approx(1.7718 * 1.33 * 0.5, rel=1e-4)
    # the confocal Gaussian is the product of the two: its variance the harmonic sum
    conf = optics.PointSpread.confocal(0.5, 0.6, 1.0, 1.33)
    ex = optics.PointSpread.widefield(0.5, 1.0, 1.33).sigma[0]
    em = optics.PointSpread.widefield(0.6, 1.0, 1.33).sigma[0]
    assert conf.sigma[0] ** -2 == pytest.approx(ex**-2 + em**-2)
    with pytest.raises(ValueError, match="numerical aperture"):
        optics.PointSpread.widefield(0.5, 1.4, 1.33)


def test_recording_and_noise_of_the_paper():
    acq = optics.Acquisition(bits=8, noise=0.05)
    assert acq.noise_sd == pytest.approx(0.05 * 255)
    out = acq.record(np.full((40, 40, 40), 0.5), seed=1)
    assert out.dtype == np.uint8
    assert out.astype(float).std() == pytest.approx(12.75, rel=0.03)
    assert out.astype(float).mean() == pytest.approx(127.5, abs=0.2)
    assert acq.record(np.array([[[-1.0, 2.0]]])).tolist() == [[[0, 255]]]
    assert optics.Acquisition(bits=16).record(np.ones((1, 1, 1))).dtype == np.uint16
    noisy = optics.add_noise(np.full((30, 30, 30), 100, np.uint8), 0.02, seed=3)
    assert noisy.data.astype(float).std() == pytest.approx(0.02 * 255, rel=0.05)
    shots = optics.Acquisition(bits=16, photons=1e4).record(np.full((40, 40, 40), 0.25), 2)
    # Poisson counts: variance = mean, here 2500 counts of 1e4 per full scale
    assert (shots / 65535.0).std() == pytest.approx(math.sqrt(2500) / 1e4, rel=0.05)


# -- rendering ------------------------------------------------------------------------


def test_partial_volumes_are_those_of_the_realization(spheres):
    imaging = Imaging(levels={0: 0.2, 1: 0.8}, supersampling=4)
    img = render(spheres, imaging=imaging, shape=32)
    fraction = spheres.voxelize(32, supersampling=4).data.astype(float)
    np.testing.assert_allclose(img.data, 0.2 + 0.6 * fraction, atol=1e-6)


def test_a_translation_by_whole_voxels_shifts_the_image(spheres):
    imaging = Imaging(levels={0: 0.1, 1: 0.9}, psf=optics.PointSpread(0.6), supersampling=2)
    ref = render(spheres, imaging=imaging, shape=32)
    moved = render(
        spheres, imaging=imaging, shape=32, deformation=dfm.translation((2 * 0.75, 0.0, 0.75))
    )
    np.testing.assert_allclose(moved.data[2:, :, 1:], ref.data[:-2, :, :-1], atol=1e-12)


def test_grey_levels_of_every_phase_are_needed(spheres):
    with pytest.raises(ValueError, match="no grey level"):
        render(spheres, imaging=Imaging(levels={0: 0.5}), shape=8)


def test_images_of_beads_have_the_moments_of_their_centres():
    domain = mg.Domain.cube(30.0)
    centre = np.array([[14.3, 15.1, 15.7]])
    sigma = (1.1, 1.3, 2.0)
    beads = Beads(centre, domain, brightness=0.6)
    img = render(beads, imaging=Imaging(psf=optics.PointSpread(sigma)), shape=30).data
    peak = np.prod([special.erf(0.5 / (math.sqrt(2) * s)) for s in sigma])
    # the Gaussian cut five deviations away loses 6e-7 of its mass along each axis
    assert img.sum() == pytest.approx(0.6 / peak, rel=3e-6)
    grid = np.indices(img.shape) + 0.5
    mean = [(g * img).sum() / img.sum() for g in grid]
    np.testing.assert_allclose(mean, centre[0], atol=1e-5)
    var = [((g - m) ** 2 * img).sum() / img.sum() for g, m in zip(grid, mean, strict=True)]
    # the Gaussian integrated over voxels: its variance plus that of a voxel, 1/12
    np.testing.assert_allclose(var, np.square(sigma) + 1 / 12, rtol=1e-4)
    moved = render(
        beads,
        imaging=Imaging(psf=optics.PointSpread(sigma)),
        shape=30,
        deformation=dfm.translation((0.4, -0.2, 0.1)),
    ).data
    mean = [(g * moved).sum() / moved.sum() for g in grid]
    np.testing.assert_allclose(mean, centre[0] + [0.4, -0.2, 0.1], atol=1e-5)


def test_bead_centres_keep_their_distance():
    from scipy.spatial import cKDTree

    domain = mg.Domain.cube(30.0, periodic=True)
    c = bead_centres(domain, count=800, min_distance=2.0, seed=4)
    assert len(c) == 800
    d, _ = cKDTree(c, boxsize=30.0).query(c, k=2)
    assert d[:, 1].min() >= 2.0
    with pytest.raises(ValueError, match="jams"):
        bead_centres(domain, count=4000, min_distance=2.0)


def test_periodic_beads_fill_the_faces_after_a_rotation():
    domain = mg.Domain.cube(32.0, periodic=True)
    beads = Beads(bead_centres(domain, density=0.02, seed=5), domain)
    turn = dfm.rotation(20.0, (0, 0, 1), domain.center)
    img = render(
        beads, imaging=Imaging(psf=optics.PointSpread(1.0)), shape=32, deformation=turn
    ).data
    corners = [img[:6, :6], img[-6:, :6], img[:6, -6:], img[-6:, -6:]]
    assert all(c.mean() > 0.3 * img.mean() for c in corners)


# -- deformations ---------------------------------------------------------------------


def _finite_differences(field, pts, e=1e-6):
    cols = [
        (field.displacement(pts + e * v) - field.displacement(pts - e * v)) / (2 * e)
        for v in np.eye(3)
    ]
    return np.stack(cols, axis=2)


def test_affine_maps_and_their_inverses():
    rng = np.random.default_rng(0)
    pts = rng.random((50, 3)) * 10
    turn = dfm.rotation(30.0, (1, 1, 0), (5, 5, 5))
    np.testing.assert_allclose(turn.matrix @ turn.matrix.T, np.eye(3), atol=1e-14)
    assert np.degrees(np.arccos((np.trace(turn.matrix) - 1) / 2)) == pytest.approx(30.0)
    for d in (turn, dfm.stretch((1.2, 1.0, 0.9), (5, 5, 5)), dfm.translation((1, 2, 3))):
        np.testing.assert_allclose(d.inverse(d.deform(pts)), pts, atol=1e-12)
        np.testing.assert_allclose(d.gradient(pts), _finite_differences(d, pts), atol=1e-8)
    assert dfm.from_dict(turn.to_dict()).matrix == pytest.approx(turn.matrix)


def test_the_sinusoidal_field_and_its_inverse():
    wave = dfm.Sinusoidal(amplitude=(0.5, 0.2), wavelength=(200.0, 10.0), length=256.0)
    pts = np.c_[np.linspace(1, 255, 400), np.full(400, 3.0), np.zeros(400)]
    np.testing.assert_allclose(wave.gradient(pts), _finite_differences(wave, pts), atol=1e-6)
    s = pts[:, 0]
    a, lam = 0.5 - 0.3 * s / 256, 200.0 - 190.0 * s / 256
    np.testing.assert_allclose(wave.displacement(pts)[:, 0], a * np.sin(2 * np.pi * s / lam))
    np.testing.assert_allclose(wave.deform(wave.inverse(pts)), pts, atol=1e-8)


def test_nodal_fields_and_the_elastic_field_of_a_laminate():
    rng = np.random.default_rng(1)
    for periodic in (True, False):
        f = dfm.NodalField(
            rng.normal(0, 0.05, (6, 7, 8, 3)),
            spacing=(1.0, 0.9, 1.1),
            periodic=periodic,
            gradient_mean=np.diag([0.01, 0, 0.02]),
        )
        pts = rng.random((300, 3)) * [6, 6, 8]
        np.testing.assert_allclose(f.gradient(pts), _finite_differences(f, pts), atol=1e-7)
        np.testing.assert_allclose(f.deform(f.inverse(pts)), pts, atol=1e-8)
    # layers along z under a mean strain 0.01 along z: a uniform stress, the strains of
    # the two layers in the ratio of their moduli
    n = 12
    data = np.zeros((3, 3, n), np.uint8)
    data[:, :, n // 2 :] = 1
    image = mg.VoxelImage(data, periodic=True)
    mats = {0: Material(young=1.0, poisson=0.0), 1: Material(young=3.0, poisson=0.0)}
    field = dfm.elastic_field(image, mats, np.diag([0.0, 0.0, 0.01]))
    stress = 0.01 / (0.5 / 1.0 + 0.5 / 3.0)
    z = np.arange(n + 1.0)
    u = field.displacement(np.c_[np.ones_like(z), np.ones_like(z), z])[:, 2]
    exact = np.where(z <= n / 2, stress * z, stress * n / 2 + stress / 3 * (z - n / 2))
    np.testing.assert_allclose(u - u[0], exact, atol=1e-12)


# -- autocorrelation ------------------------------------------------------------------


def test_autocorrelation_of_filtered_white_noise():
    """The autocorrelation of white noise filtered by a kernel is that of the kernel: a
    product of the autocorrelations of its 1D Gaussians, averaged over the same shells."""
    sigma = 1.5
    noise = np.random.default_rng(0).normal(size=(80, 80, 80))
    img = ndimage.gaussian_filter(noise, sigma, mode="wrap")
    curve = ac.autocorrelation(img, normalization="pairs", max_lag=8)
    k = np.exp(-0.5 * (np.arange(-6, 7) / sigma) ** 2)
    one = np.array([np.sum(k[: len(k) - r] * k[r:]) for r in range(9)]) / np.sum(k * k)
    lag = np.arange(-8, 9)
    lx, ly, lz = np.meshgrid(lag, lag, lag, indexing="ij")
    exact = one[np.abs(lx)] * one[np.abs(ly)] * one[np.abs(lz)]
    shell = np.floor(np.sqrt(lx**2 + ly**2 + lz**2) + 1e-9).astype(int)
    expected = [exact[shell == s].mean() for s in range(9)]
    np.testing.assert_allclose(curve.mean, expected, atol=0.02)
    assert curve.mean[0] == 1.0
    assert curve.radii[1] == pytest.approx(np.sqrt(lx**2 + ly**2 + lz**2)[shell == 1].mean())
    # the paper's estimator is not divided by the pairs: a little smaller at long lags
    paper = ac.autocorrelation(img, max_lag=8)
    assert np.all(np.abs(paper.mean[1:]) < np.abs(curve.mean[1:]))
    # lengths: interpolated, or the first lag at or below the threshold
    t = curve.length(1 / math.e)
    i = int(np.ceil(t))
    assert curve.mean[i - 1] > 1 / math.e >= curve.mean[i]
    assert curve.length(1 / math.e, interpolate=False) == i
    assert math.isnan(curve.length(-0.5))


def test_the_settling_of_the_lengths():
    cv, _, first = ac._settled(np.array([3.0, 6.0, 5.0, 5.2, 5.1, 5.0, 5.1, 5.0]), 4, 0.05, 0.0)
    assert first == 2  # the windows ending at 5, 6 and 7 are stable, not the one at 4
    assert cv[3] > 0.05 and np.all(cv[5:] <= 0.05)
    _, _, first = ac._settled(np.array([2.0, 3.0, 2.0, 3.0, 2.0, 3.0]), 4, 0.05, 0.6)
    assert first == 0  # the absolute tolerance: a standard deviation 0.58 below 0.6
    _, _, first = ac._settled(np.array([5.0, 5.0, 5.0, 5.0, 9.0]), 4, 0.05, 0.5)
    assert first is None  # stable, then not: it must stay so


def test_representative_volume_of_a_texture():
    img = ndimage.gaussian_filter(
        np.random.default_rng(3).normal(size=(72, 72, 72)), 1.5, mode="wrap"
    )
    out = ac.texture_rve(img, start=12, step=6)
    assert out.rve["feature"] is not None and out.rve["feature"] <= 48
    assert np.all(np.diff(out.edges) == 6)
    assert ac.subset_size(2.2) == 39 and ac.subset_size(20.0) % 2 == 1


# -- correlation of subsets -----------------------------------------------------------


def test_errors_of_displacements():
    u = np.array([[1.0, 0.0, 0.0], [3.0, 0.0, 2.0]])
    e = registration.displacement_errors(u, [1.0, 0.0, 1.0])
    np.testing.assert_allclose(e.bias, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(e.noise_floor, [1.0, 0.0, 1.0])
    assert e.rms == pytest.approx(math.sqrt(1 + 1 + 1))


def test_rendered_translation_and_stretch_are_measured(bead_image):
    beads, _ = bead_image
    imaging = Imaging(psf=optics.PointSpread(1.2))
    ref = render(beads, imaging=imaging, shape=56)
    shift = np.array([0.3, -0.2, 0.45])
    moved = render(beads, imaging=imaging, shape=56, deformation=dfm.translation(shift))
    pts = registration.grid_points(ref.shape, 21, 12)
    out = registration.register(ref, moved, pts, subset=21)
    assert out.converged.all() and out.zncc.min() > 0.999
    e = registration.displacement_errors(out.displacement, shift)
    assert np.all(np.abs(e.bias) < 2e-3) and e.rms < 5e-3
    centre = beads.domain.center
    stretched = render(
        beads, imaging=imaging, shape=56, deformation=dfm.stretch((1.03, 1.0, 0.98), centre)
    )
    out = registration.register(ref, stretched, pts, subset=21)
    truth = (pts + 0.5 - centre) * [0.03, 0.0, -0.02]
    assert registration.displacement_errors(out.displacement, truth).rms < 5e-3
    np.testing.assert_allclose(out.gradient.mean(axis=0), np.diag([0.03, 0, -0.02]), atol=1e-3)


def test_start_from_the_peak_of_the_cross_correlation(bead_image):
    _, clean = bead_image
    moved = ndimage.shift(clean, (3.0, -2.0, 4.0), order=3, mode="nearest")
    pts = registration.grid_points(clean.shape, 21, 14, margin=6)
    out = registration.register(clean, moved, pts, subset=21, search=5)
    np.testing.assert_allclose(
        out.displacement, np.broadcast_to([3, -2, 4], (len(pts), 3)), atol=0.02
    )
    with pytest.raises(ValueError, match="inside the image"):
        registration.register(clean, moved, [[2, 2, 2]], subset=21)


@pytest.mark.parametrize("noisy_images", [1, 2])
def test_noise_floor_of_the_subsets_in_closed_form(bead_image, noisy_images):
    """A static pair with a white noise of k = 5 % of the full scale (Tong et al. 2026,
    Eq. 3) in one image (the paper's synthetic noise) or both: the noise floor measured
    over the subsets against ``sqrt(n) σ_n sqrt([H^{-1}]_ii)``."""
    _, clean = bead_image
    sd = 0.05 * 255
    pts = registration.grid_points(clean.shape, 15, 8)
    measured = []
    for s in range(6):
        rng = np.random.default_rng(10 + s)
        f = clean + (rng.normal(0, sd, clean.shape) if noisy_images == 2 else 0.0)
        g = clean + rng.normal(0, sd, clean.shape)
        out = registration.register(f, g, pts, subset=15)
        measured.append(registration.displacement_errors(out.displacement).noise_floor)
    predicted = registration.noise_floor(clean, sd, pts, subset=15, noisy_images=noisy_images)
    # about 30 independent subsets in the image: the components and draws pooled, the
    # noise floor is known to about 5 %, and the deviations about the mean of correlated
    # subsets fall a few percent short
    assert np.sqrt(np.mean(np.square(measured))) == pytest.approx(
        np.sqrt(np.mean(predicted**2)), rel=0.12
    )


# -- series ---------------------------------------------------------------------------


def test_cases_of_the_paper():
    grid = mg.Domain.cube(64.0).grid(64)
    shifts = series.challenge_deformations("translation", grid, axis=1)
    assert len(shifts) == 11 and shifts[-1].translation == pytest.approx((0, 1, 0))
    turns = series.challenge_deformations("rotation", grid, axis=2)
    assert len(turns) == 6
    assert np.degrees(np.arccos(turns[-1].matrix[0, 0])) == pytest.approx(25.0)
    stretches = series.challenge_deformations("stretch", grid)
    assert [s.matrix[0, 0] for s in stretches] == pytest.approx(np.arange(1, 1.31, 0.05))
    wave = series.challenge_deformations("sinusoidal", grid)[1]
    assert wave.wavelength == (200.0, 10.0) and wave.amplitude == (0.5, 0.5)
    with pytest.raises(ValueError, match="case"):
        series.challenge_deformations("shear", grid)


def test_a_series_and_its_files(spheres, tmp_path):
    imaging = Imaging(
        levels={0: 0.2, 1: 0.7},
        psf=optics.PointSpread(0.5),
        acquisition=optics.Acquisition(bits=16, noise=0.01),
    )
    turn = dfm.rotation(5.0, (0, 0, 1), spheres.domain.center)
    run = series.synthetic_series(
        spheres, [dfm.translation((0, 0, 0)), turn], imaging=imaging, shape=24, seed=3
    )
    assert run.reference.data.dtype == np.uint16 and len(run.deformed) == 2
    pts = np.array([[3, 4, 5], [20, 10, 12]])
    x = run.positions(pts)
    np.testing.assert_allclose(run.truth(1, pts), (turn.deform(x) - x) / 1.0)
    np.testing.assert_allclose(run.truth(0, pts), 0.0)
    folder = run.write(tmp_path / "set", formats=("mat", "npy"), truth_step=6)
    meta = json.loads((folder / "metadata.json").read_text())
    assert meta["images"] == ["reference", "deformed_01", "deformed_02"]
    assert meta["structure"] == "realization" and meta["noise_seed"] == 3
    truth = np.load(folder / "ground_truth.npz")
    assert truth["displacement_02"].shape == (64, 3)
    np.testing.assert_array_equal(
        np.load(folder / "npy_files" / "deformed_02.npy"), run.deformed[1].data
    )
    from scipy import io as sio

    vol = sio.loadmat(folder / "mat_files" / "reference.mat")["vol"]
    np.testing.assert_array_equal(vol, run.reference.data)
    # two draws of the noise: the static pair differs, its clean intensities do not
    assert np.any(run.reference.data != run.deformed[0].data)
    image = acquire(spheres, imaging=imaging, shape=24, seed=1)
    assert image.metadata["imaging"]["acquisition"]["bits"] == 16


def test_tiff_files_of_a_series(spheres, tmp_path):
    tifffile = pytest.importorskip("tifffile")
    run = series.synthetic_series(spheres, [dfm.translation((0.5, 0, 0))], shape=16, seed=1)
    folder = run.write(tmp_path / "tiffs")
    stack = tifffile.imread(folder / "tiff_files" / "deformed_01.tif")
    np.testing.assert_array_equal(stack, run.deformed[0].data.transpose(2, 1, 0))


def test_the_elastic_field_of_a_microstructure_measured_through_its_images(spheres):
    """The ground truth that follows the microstructure: a packing of stiff spheres in a soft
    matrix stretched by 2 %, its periodic elastic field (the FFT solver), the images
    rendered through it and measured by subsets: the error is that of an affine subset in a
    field that varies within it, a small part of the displacements."""
    mats = {0: Material(young=1.0, poisson=0.45), 1: Material(young=20.0, poisson=0.3)}
    field = dfm.elastic_field(spheres.voxelize(24), mats, np.diag([0.02, -0.005, -0.005]))
    imaging = Imaging(levels={0: 0.25, 1: 0.75}, psf=optics.PointSpread(0.4), supersampling=3)
    run = series.synthetic_series(spheres, [field], imaging=imaging, shape=48, seed=1)
    pts = registration.grid_points(run.grid.shape, 15, 6)
    out = registration.register(run.reference, run.deformed[0], pts, subset=15, search=2)
    truth = run.truth(0, pts)
    assert np.abs(truth).max() > 0.4
    err = registration.displacement_errors(out.displacement, truth)
    assert out.converged.all() and err.rms < 0.05 and np.all(np.abs(err.bias) < 5e-3)


def test_the_page_runs(tmp_path, monkeypatch):
    """The Python snippets of docs/imaging.md run as they are written and print what the
    page says."""
    import contextlib
    import io
    import re
    from pathlib import Path

    page = Path(__file__).resolve().parents[1] / "docs" / "imaging.md"
    if not page.is_file():
        pytest.skip("the documentation is not here")
    monkeypatch.chdir(tmp_path)
    text = page.read_text(encoding="utf-8")
    ns: dict = {"__name__": "imaging_page"}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        for block in re.findall(r"^```python\n(.*?)^```$", text, flags=re.M | re.S):
            exec(compile(block, str(page), "exec"), ns)
    assert out.getvalue().split("\n")[:4] == [
        "2.3 3.7",
        "41",
        "[[0.4 0.  0. ]]",
        "[ 0.02  0.   -0.01]",
    ]
    assert (tmp_path / "beads_translation" / "ground_truth.npz").is_file()
    assert len(ns["points"]) == 8
    np.testing.assert_allclose(ns["measured"], ns["closed"], rtol=0.5)


def test_clipped_noise_moments():
    rng = np.random.default_rng(5)
    for level in (0.0, 4.0, 120.0, 253.0, 255.0):
        draw = np.clip(np.rint(level + rng.normal(0, 12.75, 400_000)), 0, 255)
        assert registration.clipped_variance(level, 12.75, 0, 255) == pytest.approx(
            draw.var(), rel=0.01
        )
        assert registration.clipped_mean(level, 12.75, 0, 255) == pytest.approx(
            draw.mean(), abs=0.05
        )
    # far from the bounds: the noise and the rounding
    assert registration.clipped_variance(128.0, 10.0, 0, 255) == pytest.approx(100 + 1 / 12)


def test_noise_floor_of_the_papers_procedure_clipped():
    """Beads on a black background, the reference in 8 bits and its copy with 5 % of noise,
    clipped at 0 (the paper's procedure): the measured floor against the closed form of
    the clipped noise, which the plain one overestimates."""
    domain = mg.Domain.cube(56.0)
    beads = Beads(bead_centres(domain, density=0.01, min_distance=3.0, seed=2), domain,
                  brightness=0.6)  # fmt: skip
    ref = optics.Acquisition(bits=8).record(
        render(beads, imaging=Imaging(psf=optics.PointSpread(1.2)), shape=56).data
    )
    pts = registration.grid_points(ref.shape, 15, 8)
    measured = []
    for s in range(4):
        second = optics.add_noise(ref, 0.05, seed=s).data
        out = registration.register(ref, second, pts, subset=15)
        measured.append(registration.displacement_errors(out.displacement).noise_floor)
    clipped = registration.noise_floor(ref, 12.75, pts, subset=15, noisy_images=1, clip=(0, 255))
    plain = registration.noise_floor(ref, 12.75, pts, subset=15, noisy_images=1)
    rms = np.sqrt(np.mean(np.square(measured)))
    assert rms == pytest.approx(np.sqrt(np.mean(clipped**2)), rel=0.12)
    assert np.all(clipped < plain)


def test_textureless_subsets_are_left_out():
    image = np.zeros((40, 40, 40))
    image[22:, :, :] = np.random.default_rng(0).random((18, 40, 40)) * 200
    pts = np.array([[10, 20, 20], [30, 20, 20]])
    out = registration.register(image, image, pts, subset=11)
    assert not out.converged[0] and out.converged[1]
    floor = registration.noise_floor(image, 5.0, pts, subset=11)
    assert np.all(np.isfinite(floor))


def test_noise_added_after_stretching_the_range():
    data = np.full((20, 20, 20), 100, np.uint16)
    data[10:] = 900
    out = optics.add_noise(data, 0.0, bits=8, rescale=True).data
    assert out.dtype == np.uint8 and set(np.unique(out)) == {0, 255}
    assert set(np.unique(optics.add_noise(data, 0.0, bits=8).data)) == {0, 4}
