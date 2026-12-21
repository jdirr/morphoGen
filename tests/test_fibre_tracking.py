"""Fibres tracked through volume images (morphology.fibre_tracking): straight fibres of an
array found whole at their exact centres, a section missed and bridged, touching fibres
left as one section shared among them, the frame, wavy long fibres against their exact
centre lines (no fibre lost, none swapped), the parameters of long_fibers identified, the
realization of the measured fibres, the exact centre lines of a realization, and the
watershed of the sections made public."""

from __future__ import annotations

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.analysis.stereology import section_sizes, separate_sections
from morphogen.image import VoxelImage
from morphogen.models.long_fibers import LongFibers
from morphogen.morphology.fibre_tracking import FibreTracks, model_centrelines, track_fibres


def _discs(centres, radius, n=48, depth=20, supersampling=4):
    """Partial volumes of straight fibres along z through the given centres (voxels of 1)."""
    s = supersampling
    g = (np.arange(n * s) + 0.5) / s
    x, y = np.meshgrid(g, g, indexing="ij")
    fine = np.zeros((n * s, n * s))
    for cx, cy in centres:
        fine = np.maximum(fine, (np.hypot(x - cx, y - cy) < radius).astype(float))
    plane = fine.reshape(n, s, n, s).mean(axis=(1, 3))
    return np.repeat(plane[:, :, None], depth, axis=2)


def test_straight_fibres_are_found_whole_at_their_centres():
    centres = [(12.3, 12.7), (24.1, 30.4), (35.6, 14.2), (30.0, 40.0)]
    image = VoxelImage(_discs(centres, 4.0), origin=(1.0, 2.0, 3.0))
    tracks = track_fibres(image, threshold=0.5)
    assert tracks.count == 4 and np.all(tracks.span() == 20) and tracks.gaps.sum() == 0
    assert np.all(tracks.whole())
    for i in range(4):
        line = tracks.centreline(i)
        assert line.shape == (20, 3)
        np.testing.assert_allclose(line[:, 2], 3.0 + np.arange(20) + 0.5)
        found = line[0, :2] - (1.0, 2.0)
        assert min(np.hypot(*(found - c)) for c in centres) < 0.03
    np.testing.assert_allclose(tracks.radii(), 4.0, rtol=0.01)
    assert np.all(tracks.angles() < 1e-9)


def test_a_missed_section_is_bridged():
    data = _discs([(20.0, 20.0)], 4.0)
    data[:, :, 8:10] = 0.0  # two slices without the fibre
    tracks = track_fibres(data, threshold=0.5, max_gap=2)
    assert tracks.count == 1 and tracks.gaps.tolist() == [2]
    assert len(tracks.slices_of(0)) == 18 and len(tracks.centreline(0)) == 20
    broken = track_fibres(data, threshold=0.5, max_gap=1)
    assert broken.count == 2


def test_touching_fibres_left_as_one_section_are_shared():
    """Two fibres drifting into each other: without the watershed their sections merge;
    the predictions of both fall in it, and its pixels are shared between them."""
    n, depth = 48, 30
    x, y = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, indexing="ij")
    data = np.zeros((n, n, depth))
    for k in range(depth):
        gap = max(0.0, 6.0 - 0.4 * k)  # their surfaces close in, then press together
        for side in (-1.0, 1.0):
            cx = 24.0 + side * (4.0 + 0.5 * gap)
            data[:, :, k] = np.maximum(data[:, :, k], np.hypot(x - cx, y - 24.0) < 4.0)
    tracks = track_fibres(data, threshold=0.5, separate=False)
    assert tracks.count == 2 and np.all(tracks.span() == depth)
    last = tracks.centre[tracks.slice == depth - 1]
    assert sorted(np.round(last[:, 0], 0)) == [20.0, 28.0]


def test_sections_cut_by_the_frame():
    data = _discs([(2.0, 24.0), (24.0, 24.0)], 4.0)
    tracks = track_fibres(data, threshold=0.5)
    assert tracks.count == 2 and sorted(tracks.whole().tolist()) == [False, True]
    with pytest.raises(ValueError, match="no section"):
        track_fibres(np.zeros((8, 8, 8)), threshold=0.5)


@pytest.fixture(scope="module")
def wavy():
    model = LongFibers(volume_fraction=0.45, radius=2.5, misalignment=3.0,
                       waviness_length=12.0)  # fmt: skip
    domain = mg.Domain(size=(40.0, 40.0, 80.0), periodic=True)
    micro = model.generate(domain, seed=4)
    return model, micro, micro.voxelize((80, 80, 160), supersampling=4)


def test_wavy_fibres_against_their_exact_centre_lines(wavy):
    _, micro, image = wavy
    tracks = track_fibres(image, threshold=0.5)
    exact = model_centrelines(micro, (np.arange(160) + 0.5) * 0.5)
    box = np.asarray(micro.domain.lengths[:2])
    errors, switches = [], 0
    for i in np.nonzero(tracks.whole())[0]:
        idx = np.nonzero(tracks.fibre == i)[0]
        idx = idx[np.argsort(tracks.slice[idx])]
        owners = []
        for j in idx:
            d = np.linalg.norm(np.mod(exact[:, tracks.slice[j]], box) - tracks.centre[j], axis=1)
            owners.append(int(np.argmin(d)))
            errors.append(d.min())
        switches += int(np.sum(np.diff(owners) != 0))
    assert switches == 0 and np.mean(errors) < 0.1 and np.max(errors) < 0.8
    clear = 2.5 + 1.0  # a radius and two voxels from the frame
    inner = np.all((np.mod(exact, box) > clear) & (np.mod(exact, box) < box - clear), axis=2)
    assert int(np.sum(tracks.whole())) >= int(np.sum(np.all(inner, axis=1)))


def test_the_parameters_identified(wavy):
    _, micro, image = wavy
    found = track_fibres(image, threshold=0.5).identify()
    s = micro.metadata["summary"]
    assert found["volume_fraction"] == pytest.approx(s["volume_fraction"], rel=0.02)
    assert found["radius"] == pytest.approx(2.5, rel=0.01) and found["radius_sd"] < 0.05
    assert found["waviness_length"] == pytest.approx(12.0, rel=0.15)
    assert found["misalignment"] == pytest.approx(3.0, rel=0.15)
    assert found["misalignment_smoothed"] < found["misalignment"]
    lags, along = found["along"]
    assert along[0] == 1.0 and len(lags) == len(along)
    assert found["model"].misalignment == pytest.approx(found["misalignment"])
    raw = track_fibres(image, threshold=0.5).identify(calibrate=False)
    assert raw["misalignment"] == raw["misalignment_smoothed"]


def test_the_measured_fibres_as_a_realization(wavy):
    _, _, image = wavy
    tracks = track_fibres(image, threshold=0.5)
    rebuilt = tracks.structure().voxelize((80, 80, 160))
    original = image.data > 0.5
    both = np.logical_and(rebuilt.data == 1, original).sum()
    dice = 2.0 * both / ((rebuilt.data == 1).sum() + original.sum())
    assert dice > 0.95
    assert rebuilt.data.mean() == pytest.approx(original.mean(), rel=0.03)


def test_the_exact_centre_lines_of_a_realization():
    model = LongFibers(volume_fraction=0.5, radius=2.0, misalignment=3.0, waviness_length=10.0)
    micro = model.generate(mg.Domain(size=(20.0, 20.0, 40.0), periodic=True), seed=1)
    fine = model_centrelines(micro, np.linspace(0.0, 40.0, 4001)[:-1])
    d = np.diff(fine, axis=1)
    rms = math.degrees(math.sqrt(np.mean(np.arctan(np.hypot(d[..., 0], d[..., 1]) / 0.01) ** 2)))
    assert rms == pytest.approx(micro.metadata["summary"]["misalignment_rms"], rel=1e-3)


def test_the_watershed_of_the_sections():
    data = _discs([(18.0, 24.0), (25.5, 24.0)], 4.0, depth=3) > 0.5  # touching
    stack = np.moveaxis(data, 2, 0)
    labels = separate_sections(stack)
    assert all(len(np.unique(labels[k][labels[k] > 0])) == 2 for k in range(3))
    sizes = section_sizes(VoxelImage(data.astype(np.uint8)), 1, 2, separate=True)
    assert len(sizes.radii) == 6
    tracks = FibreTracks(2, np.zeros(2, int), np.array([0, 1]), np.zeros((2, 2)), np.ones(2),
                         (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (4, 4, 2), np.zeros(1, int))  # fmt: skip
    with pytest.raises(ValueError, match="fewer than two"):
        tracks.identify()


def test_the_centre_of_a_disc_cut_by_the_frame():
    from morphogen.morphology.fibre_tracking import _uncut

    r, box = 2.0, np.array([20.0, 20.0])
    for x in (-1.5, -0.4, 0.0, 0.7, 1.9):
        visible = r * r * math.acos(-x / r) + x * math.sqrt(r * r - x * x)
        np.testing.assert_allclose(_uncut(np.array([0.3, 9.0]), visible, r, box), [x, 9.0])
        np.testing.assert_allclose(_uncut(np.array([19.7, 9.0]), visible, r, box), [20 - x, 9.0])
        np.testing.assert_allclose(_uncut(np.array([9.0, 0.2]), visible, r, box), [9.0, x])
    np.testing.assert_allclose(_uncut(np.array([5.0, 5.0]), math.pi * r * r, r, box), [5.0, 5.0])


def test_a_periodic_cell_of_a_periodic_specimen(wavy):
    """The image of a periodic realization, its periodicity forgotten: the cell rebuilds its
    fibres, those seen on both sides of the frame once."""
    _, micro, image = wavy
    flat = VoxelImage(image.data, spacing=image.spacing)
    cell = track_fibres(flat, threshold=0.5).periodic()
    s, truth = cell.metadata["summary"], micro.metadata["summary"]
    assert cell.domain.periodic and s["fibres"] == truth["fibres"] and s["dropped"] == 0
    assert s["volume_fraction"] == pytest.approx(truth["volume_fraction"], rel=0.01)
    assert s["closure_rms"] < 0.3 and s["largest_overlap"] < 1e-6
    exact = model_centrelines(micro, (np.arange(160) + 0.5) * 0.5)
    rebuilt = model_centrelines(cell, (np.arange(160) + 0.5) * 0.5)
    box = np.asarray(micro.domain.lengths[:2])
    gaps = []
    for line in rebuilt:
        d = line[None] - exact
        d -= box * np.round(d / box)
        gaps.append(np.linalg.norm(d, axis=2).mean(axis=1).min())
    assert np.mean(gaps) < 0.15 and np.max(gaps) < 0.3


def test_a_periodic_cell_of_a_cropped_region():
    model = LongFibers(volume_fraction=0.5, radius=2.5, misalignment=3.0, waviness_length=12.0,
                       transverse_correlation=6.0)  # fmt: skip
    big = model.generate(mg.Domain(size=(60.0, 60.0, 80.0), periodic=True), seed=7)
    data = big.voxelize((120, 120, 160), supersampling=2).data[20:100, 30:110, 20:140]
    cell = track_fibres(np.ascontiguousarray(data), threshold=0.5).periodic()
    s = cell.metadata["summary"]
    assert cell.domain.periodic and tuple(cell.domain.lengths) == (80.0, 80.0, 120.0)
    assert s["volume_fraction"] == pytest.approx(float(np.mean(data > 0.5)), abs=0.04)
    assert s["largest_overlap"] < 1e-6 and s["outside"] > 0 and s["closure_rms"] < 3.0
    with pytest.raises(ValueError, match="spans"):
        track_fibres(np.ascontiguousarray(data[:, :, :8]), threshold=0.5, max_gap=0).periodic(
            min_fraction=2.0
        )


def test_a_tilted_specimen_is_measured_about_its_mean_direction(wavy):
    """The exact centre lines of the fibres, tilted by 2 degrees as a whole: the same
    misalignment and lengths as upright, and the tilt found (Emerson et al. 2017 turn their
    scans onto the mean direction)."""
    _, micro, _ = wavy
    heights = (np.arange(160) + 0.5) * 0.5
    exact = model_centrelines(micro, heights)
    n = len(exact)

    def tracks(tilt_deg):
        shift = math.tan(math.radians(tilt_deg)) * heights
        lines = exact + np.stack([shift, 0.5 * shift], axis=1)[None] / math.sqrt(1.25)
        fibre = np.repeat(np.arange(n), 160)
        return FibreTracks(2, fibre, np.tile(np.arange(160), n), lines.reshape(-1, 2) + 20.0,
                           np.full(n * 160, math.pi * 6.25), (0.5, 0.5, 0.5),
                           (0.0, 0.0, 0.0), (200, 200, 160), np.zeros(n, int))  # fmt: skip

    upright = tracks(0.0).identify(calibrate=False)
    tilted = tracks(2.0).identify(calibrate=False)
    assert tilted["mean_tilt"] == pytest.approx(2.0 + upright["mean_tilt"], abs=0.05)
    for key in ("misalignment", "waviness_length", "transverse_correlation"):
        assert tilted[key] == pytest.approx(upright[key], rel=0.01)
