"""Fibres tracked through volume images (morphology.fibre_tracking): straight fibres of an
array found whole at their exact centres, a section missed and bridged, touching fibres
left as one section shared among them, the frame, wavy long fibres against their exact
centre lines (no fibre lost, none swapped), the parameters of long_fibers identified, the
realization of the measured fibres, the exact centre lines of a realization, and the
watershed of the sections made public."""

from __future__ import annotations

import math
from dataclasses import replace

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
    broken = track_fibres(data, threshold=0.5, max_gap=1, stitch=0.0)
    assert broken.count == 2 and broken.stitches == 0
    stitched = track_fibres(data, threshold=0.5, max_gap=1)  # within two diameters
    assert stitched.count == 1 and stitched.stitches == 1 and stitched.gaps.tolist() == [2]
    assert len(stitched.centreline(0)) == 20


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
    """From the centroid of the part of a disc inside a side, whose distance to the side is
    that of a circular segment; a disc clear of the frame is left alone."""
    from morphogen.morphology.fibre_tracking import whole_centres

    r, box = 2.0, np.array([20.0, 20.0])
    for x in (-1.5, -0.4, 0.0, 0.7, 1.9):
        area = r * r * math.acos(-x / r) + x * math.sqrt(r * r - x * x)
        c = x + 2.0 / 3.0 * (r * r - x * x) ** 1.5 / area
        parts = np.array([[c, 9.0], [20.0 - c, 9.0], [9.0, c], [9.0, 20.0 - c]])
        whole = np.array([[x, 9.0], [20.0 - x, 9.0], [9.0, x], [9.0, 20.0 - x]])
        found = whole_centres(parts, r, np.zeros(2), box)
        np.testing.assert_allclose(found, whole, atol=2e-3)
    np.testing.assert_allclose(whole_centres([[5.0, 5.0]], r, np.zeros(2), box), [[5.0, 5.0]])


def test_the_centre_of_a_tilted_section_cut_by_sides_and_corners():
    """Ellipses of any direction, cut by a side or by two at a corner, their parts sampled
    on a fine grid: their centres are found again."""
    from morphogen.morphology.fibre_tracking import whole_centres

    rng = np.random.default_rng(1)
    box = np.array([10.0, 12.0])
    g = (np.arange(1200) + 0.5) / 100.0
    x, y = np.meshgrid(g[:1000], g, indexing="ij")
    n = 24
    angle, tilt = rng.uniform(0.0, 2.0 * np.pi, n), np.tan(np.radians(rng.uniform(0.0, 60.0, n)))
    slope = tilt[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    radius = rng.uniform(1.0, 1.6, n)
    # a third at a corner, the others across the first side
    centre = np.stack([rng.uniform(-0.6, 0.8, n), rng.uniform(4.0, 8.0, n)], axis=1)
    centre[::3, 1] = 12.0 - rng.uniform(-0.6, 0.8, len(centre[::3]))
    parts = np.empty((n, 2))
    for i in range(n):
        dx, dy = x - centre[i, 0], y - centre[i, 1]
        along = (dx * slope[i, 0] + dy * slope[i, 1]) ** 2 / (1.0 + slope[i] @ slope[i])
        inside = dx**2 + dy**2 - along <= radius[i] ** 2
        parts[i] = x[inside].mean(), y[inside].mean()
    assert np.linalg.norm(parts - centre, axis=1).max() > 0.5
    found = whole_centres(parts, radius, slope, box)
    np.testing.assert_allclose(found, centre, atol=0.02)


def test_the_centre_where_the_frame_is_narrower_than_the_section():
    """Along an axis on which the section covers the frame, the centroid is the frame's
    middle wherever the centre is: it is kept. So is one that no section has."""
    from morphogen.morphology.fibre_tracking import whole_centres

    for box in ([2.0, 20.0], [2.0, 2.0]):
        g = np.array([[1.0, 1.0 if box[1] == 2.0 else 9.0]])
        np.testing.assert_allclose(whole_centres(g, 2.5, [0.0, 0.0], box), g, atol=1e-6)
    # frames that sections of any size and direction cover: rounding moves none
    rng = np.random.default_rng(0)
    for _ in range(300):
        box, slope = rng.uniform(1.0, 2.5, 2), rng.uniform(-2.0, 2.0, 2)
        kept = whole_centres(box[None] / 2, rng.uniform(2.6, 6.0), slope, box)
        np.testing.assert_allclose(kept, box[None] / 2, atol=1e-9)
    # a frame of 2 across, a fibre of 5: across it kept, along it found from its part
    found = whole_centres([[1.0, 1.0]], 2.5, [0.0, 0.0], [2.0, 20.0])
    assert found[0, 0] == pytest.approx(1.0, abs=1e-6) and -1.0 < found[0, 1] < 0.0
    outside = np.array([[-0.5, 9.0]])
    np.testing.assert_array_equal(whole_centres(outside, 2.0, [0.0, 0.0], [20.0, 20.0]), outside)


def _ply(tilt, radius=4.0, n=64, depth=48, s=4):
    """Fibres at an angle ``tilt`` (degrees) in rows, two of which the frame cuts all along,
    on voxels with their partial volumes, and the exact centres (fibre, slice, 2)."""
    slope = math.tan(math.radians(tilt))
    g = (np.arange(n * s) + 0.5) / s
    x, y = np.meshgrid(g, g, indexing="ij")
    rows = (1.0, 12.0, 23.0, 34.0, 45.0, 62.0)
    lines = [(row, c) for row in rows for c in np.arange(-88.0, 153.0, 22.0)]
    data, centres = np.zeros((n, n, depth)), np.zeros((len(lines), depth, 2))
    for k in range(depth):
        fine = np.zeros(x.shape, dtype=bool)
        for i, (row, c) in enumerate(lines):
            at = c + slope * (k + 0.5 - depth / 2)
            centres[i, k] = row, at
            fine |= ((y - at) * math.cos(math.radians(tilt))) ** 2 + (x - row) ** 2 < radius**2
        data[:, :, k] = fine.reshape(n, s, n, s).mean(axis=(1, 3))
    return data, centres


@pytest.mark.parametrize("detect", ["sections", "templates"])
@pytest.mark.parametrize("tilt", [0.0, 30.0, 45.0])
def test_fibres_cut_by_the_frame_keep_their_centres_and_directions(tilt, detect):
    """Fibres that leave by the sides, and rows that the frame cuts all along: the centres
    of the sections cut are those of the fibres, where their centroids are off, and the
    directions follow."""
    radius = 4.0
    data, centres = _ply(tilt, radius)
    kwargs = {"threshold": 0.5} if detect == "sections" else {"radius": radius}
    tracks = track_fibres(data, detect=detect, **kwargs)
    long = np.bincount(tracks.fibre)[tracks.fibre] >= 8
    off, was = [], []
    for k in range(data.shape[2]):
        here = np.flatnonzero((tracks.slice == k) & tracks.cut & long)
        for j in here:
            d = np.linalg.norm(centres[:, k] - tracks.centre[j], axis=1)
            off.append(d.min())
            was.append(np.linalg.norm(centres[np.argmin(d), k] - tracks.centroid[j]))
    assert len(off) > 100
    assert np.mean(was) > 0.7 and np.mean(off) < 0.25 * np.mean(was)
    np.testing.assert_array_equal(tracks.centre[~tracks.cut], tracks.centroid[~tracks.cut])
    for i in np.flatnonzero(np.bincount(tracks.fibre) >= 8):
        line = tracks.centreline(int(i))
        z = line[:, 2] - line[:, 2].mean()
        slope = z @ (line[:, :2] - line[:, :2].mean(axis=0)) / (z @ z)
        assert abs(math.degrees(math.atan(np.hypot(*slope))) - tilt) < 2.0
    # the rows cut all along have the radius of the others
    assert np.ptp(tracks.radii()[np.bincount(tracks.fibre) >= 8]) < 0.1 * radius


def _oblique(tilt, radius=3.5, shape=(56, 96, 24), fraction=0.5, s=3, seed=0):
    """Parallel fibres packed closely at an angle ``tilt`` (degrees), a packing of discs
    stretched to their sections, on voxels with their partial volumes; the exact centres."""
    from scipy import spatial

    rng = np.random.default_rng(seed)
    c, slope = math.cos(math.radians(tilt)), math.tan(math.radians(tilt))
    step = math.sqrt(2.0 * math.pi * radius**2 / (math.sqrt(3.0) * fraction))
    reach = shape[1] + slope * shape[2]
    p = np.array([(i * step * math.sqrt(0.75), (j + 0.5 * (i % 2)) * step)
                  for i in range(-2, int(1.2 * shape[0] / step) + 3)
                  for j in range(-2, int(reach * c / step) + 3)])  # fmt: skip
    p += rng.uniform(-0.3, 0.3, p.shape) * step
    for _ in range(300):  # pushed apart until none overlap
        q = spatial.cKDTree(p).query_pairs(2.02 * radius, output_type="ndarray")
        if not len(q):
            break
        d = p[q[:, 1]] - p[q[:, 0]]
        size = np.linalg.norm(d, axis=1, keepdims=True)
        push = 0.5 * (2.03 * radius - size) * d / size
        np.add.at(p, q[:, 1], push)
        np.add.at(p, q[:, 0], -push)
    z = np.arange(shape[2]) + 0.5 - shape[2] / 2
    centres = np.stack([np.repeat(p[:, :1], len(z), axis=1),
                        p[:, 1:] / c - 0.5 * slope * shape[2] + slope * z], axis=2)  # fmt: skip
    x = ((np.arange(shape[0] * s) + 0.5) / s)[:, None]
    y = ((np.arange(shape[1] * s) + 0.5) / s)[None]
    data = np.zeros(shape)
    for k in range(shape[2]):
        fine = np.zeros((len(x), y.size), dtype=bool)
        for a, b in centres[:, k]:
            fine |= ((y - b) * c) ** 2 + (x - a) ** 2 < radius**2
        data[:, :, k] = fine.reshape(shape[0], s, shape[1], s).mean(axis=(1, 3))
    return data, centres


@pytest.mark.parametrize("given", [True, False])
@pytest.mark.parametrize("tilt", [45.0, 60.0, 68.0])
def test_templates_find_an_oblique_fibre_once(tilt, given):
    """The section of an oblique fibre is an ellipse, which a disc matches near each of its
    ends: with templates of its shape every fibre has one centre in each slice, its own, and
    is followed whole, touching neighbours and all."""
    radius = 3.5
    data, centres = _oblique(tilt, radius)
    tracks = track_fibres(data, detect="templates", radius=radius if given else None)
    half = 1.5 * radius * np.array([1.0, 1.0 / math.cos(math.radians(tilt))])
    side = np.array(data.shape[:2])
    owner = np.full(len(tracks.fibre), -1)  # the fibre of each section clear of the sides
    off = []
    for k in range(data.shape[2]):
        here = np.flatnonzero(tracks.slice == k)
        d = np.linalg.norm(tracks.centre[here][:, None] - centres[None, :, k], axis=2)
        inner = np.all((centres[:, k] > half) & (centres[:, k] < side - half), axis=1)
        near = np.argmin(d, axis=1)
        owner[here] = np.where(inner[near], near, -1)
        np.testing.assert_array_equal(np.bincount(near, minlength=len(centres))[inner], 1)
        across = (tracks.centre[here] - centres[near, k]) * [1.0, radius * 1.5 / half[1]]
        off.append(np.linalg.norm(across, axis=1)[inner[near]])
    assert np.concatenate(off).mean() < 0.06 * radius
    assert np.concatenate(off).max() < 0.2 * radius
    for i in np.unique(owner[owner >= 0]):
        assert len(np.unique(tracks.fibre[owner == i])) == 1
    assert np.median(tracks.radii()) == pytest.approx(radius, rel=0.02)


@pytest.mark.parametrize("tilt", [45.0, 60.0])
def test_oblique_fibres_that_the_sides_cut_in_noise(tilt):
    """The centroid of a cut section is taken over the pixels about the centre of the whole
    one: those about the centroid itself hold more of the matrix, whose noise draws it in."""
    radius = 3.5
    data, centres = _oblique(tilt, radius)
    data = data + np.random.default_rng(5).normal(0.0, 0.4, data.shape)
    tracks = track_fibres(data, detect="templates", radius=radius)
    across = [1.0, math.cos(math.radians(tilt))]
    axis = np.array([0.0, math.tan(math.radians(tilt)), 1.0]) * across[1]
    angles, off = [], []
    for i in range(tracks.count):
        rows = np.flatnonzero(tracks.fibre == i)
        if len(rows) < 8 or not 0.0 < tracks.cut[rows].mean() < 0.7:
            continue
        z = tracks.slice[rows] - tracks.slice[rows].mean()
        found = np.append(z @ tracks.centre[rows] / (z @ z), 1.0)
        cosine = found @ axis / np.linalg.norm(found)
        angles.append(math.degrees(math.acos(min(1.0, cosine))))
        for j in rows[tracks.cut[rows]]:
            d = (tracks.centre[j] - centres[:, tracks.slice[j]]) * across
            off.append(np.linalg.norm(d, axis=1).min())
    assert len(angles) >= 15 and len(off) > 80
    assert np.mean(angles) < 0.9
    assert np.mean(off) < 0.1 * radius


def test_plies_of_two_directions_found_by_templates():
    """Plies across each other, at 0 and 60 degrees: each fibre once in every slice."""
    radius = 3.5
    oblique, a = _oblique(60.0, radius)
    upright, b = _oblique(0.0, radius, seed=1)
    data = np.concatenate([oblique, upright])
    tracks = track_fibres(data, detect="templates", radius=radius)
    seen = 0
    for ply, centres in enumerate((a, b)):
        width = radius * np.array([1.0, [2.0, 1.0][ply]])
        for k in range(data.shape[2]):
            here = tracks.centre[tracks.slice == k] - [ply * len(oblique), 0.0]
            c = centres[:, k]
            near = np.linalg.norm((here[:, None] - c[None]) / width, axis=2) < 0.6
            inner = np.all((c > 1.5 * width) & (c < oblique.shape[:2] - 1.5 * width), axis=1)
            np.testing.assert_array_equal(near.sum(axis=0)[inner], 1)
            seen += np.sum(inner)
    assert seen > 1000


def test_the_directions_that_templates_take():
    """Read from the shifts of the slices: none for upright fibres, noisy or not, that of
    oblique ones within a few degrees, and one of the two that lean opposite ways, whose
    sections are the same."""
    from morphogen.morphology.fibre_tracking import _directions

    noise = np.random.default_rng(3).normal(0.0, 0.3, (56, 96, 24))
    for tilt in (0.0, 20.0):
        data = np.moveaxis(_oblique(tilt)[0] + noise, 2, 0)
        np.testing.assert_array_equal(_directions(data, 3.5, "contrast", None, 0.1, 1.0), [[0, 0]])
    for tilt in (45.0, 60.0, 68.0):
        data = np.moveaxis(_oblique(tilt)[0] + noise, 2, 0)
        found = _directions(data, 3.5, "contrast", None, 0.1, 1.0)
        assert len(found) == 1
        assert np.degrees(np.arctan(found[0, 1])) == pytest.approx(tilt, abs=4.0)
        assert abs(found[0, 0]) < 0.1
    # slices half as far apart: half the shift from one to the next
    data = np.moveaxis(_oblique(math.degrees(math.atan(1.0)))[0], 2, 0)
    found = _directions(data, 3.5, "contrast", None, 0.1, 2.0)
    assert np.degrees(np.arctan(found[0, 1])) == pytest.approx(math.degrees(math.atan(2)), abs=4.0)
    both = np.concatenate([data, data[:, :, ::-1]], axis=1)
    assert len(_directions(both, 3.5, "contrast", None, 0.1, 1.0)) == 1


def test_the_realization_of_fibres_cut_by_the_frame():
    """The solid of the measured fibres has the fraction of the image, up to its sides; with
    the centroids of the parts in the image it is too large beside them."""
    data, _ = _ply(30.0)
    tracks = track_fibres(data, threshold=0.5)
    shape, side = data.shape, np.zeros(data.shape, dtype=bool)
    side[:5] = side[-5:] = True
    solid = tracks.structure(smoothing=0.0).voxelize(shape, supersampling=2).data
    parts = replace(tracks, centre=tracks.centroid)
    before = parts.structure(smoothing=0.0).voxelize(shape, supersampling=2).data
    true = float(data[side].mean())
    assert abs(float(solid[side].mean()) - true) < 0.35 * abs(float(before[side].mean()) - true)


def test_a_fibre_seen_too_little_for_a_direction_is_taken_upright():
    """Two sections cut by the frame that noise put far apart: the shift between them is no
    direction, and their centres stay within a radius of their centroids. Another fibre,
    clear of the frame, gives the radius."""
    centroid = np.array([[1.0, 10.0], [1.2, 16.0], [10.0, 20.0], [10.0, 20.0]])
    tracks = FibreTracks(2, np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]), centroid,
                         np.array([6.0, 6.0, 4.0 * np.pi, 4.0 * np.pi]), (1.0, 1.0, 1.0),
                         (0.0, 0.0, 0.0), (20, 30, 2), np.zeros(2, int),
                         cut=np.array([True, True, False, False]))  # fmt: skip
    np.testing.assert_allclose(tracks.radii(), 2.0)
    whole = tracks.uncut()
    np.testing.assert_allclose(whole.centre[:2, 1], centroid[:2, 1], atol=1e-6)
    assert np.all(whole.centre[:2, 0] < centroid[:2, 0] - 0.1)
    assert np.all(whole.centre[:2, 0] > centroid[:2, 0] - 2.0)
    np.testing.assert_array_equal(whole.centre[2:], centroid[2:])
    np.testing.assert_array_equal(tracks.centre, centroid)  # the tracks given are not changed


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


def test_broken_tracks_are_stitched(wavy):
    """Wavy fibres of which three lose their sections over six slices (0.6 of a diameter,
    more than ``max_gap``): without stitching each is two tracks; stitched, each spans the
    image again, joined to its own continuation."""
    _, micro, image = wavy
    data = np.array(image.data, dtype=float)
    h = image.spacing[0]
    heights = (np.arange(data.shape[2]) + 0.5) * h
    exact = model_centrelines(micro, heights)
    x = (np.arange(data.shape[0]) + 0.5) * h
    gx, gy = np.meshgrid(x, x, indexing="ij")
    lo = data.shape[1] * h
    r = 2.5  # the model's radius
    wrapped = exact % lo
    clear = np.all((wrapped > 2 * r) & (wrapped < lo - 2 * r), axis=(1, 2))
    inner = np.nonzero(clear)[0].tolist()
    chosen = inner[:3]
    for f in chosen:
        for k in range(50, 56):
            cx, cy = exact[f, k] % lo
            data[:, :, k][np.hypot(gx - cx, gy - cy) < r + 0.6 * h] = 0.0
    img = VoxelImage(data, spacing=image.spacing)
    broken = track_fibres(img, threshold=0.5, stitch=0.0)
    joined = track_fibres(img, threshold=0.5)
    assert joined.stitches >= 3 and joined.count == broken.count - joined.stitches
    n = data.shape[2]
    for f in chosen:
        start = exact[f, 0] % lo
        i = int(np.argmin(np.linalg.norm(joined.centre[joined.slice == 0] - start, axis=1)))
        fid = joined.fibre[joined.slice == 0][i]
        assert joined.span()[fid] == n and joined.gaps[fid] >= 6
        line = joined.centreline(int(fid))[:, :2]
        np.testing.assert_allclose(line[-1], exact[f, -1] % lo, atol=0.5 * r)


def _recall(tracks, exact, box, r):
    """The share of the exact centres (fibres clear of the frame) with a centre found
    within half a radius in their slice, and the mean distance of those found."""
    found = total = 0
    dist = []
    for k in range(exact.shape[1]):
        t = np.mod(exact[:, k], box)
        inner = np.all((t > r) & (t < box - r), axis=1)
        c = tracks.centre[tracks.slice == k]
        total += int(inner.sum())
        if not len(c) or not inner.any():
            continue
        d = np.linalg.norm(t[inner][:, None] - c[None], axis=2).min(axis=1)
        found += int(np.sum(d < 0.5 * r))
        dist.append(d[d < 0.5 * r])
    return found / total, float(np.concatenate(dist).mean())


def test_templates_find_fibres_too_coarse_for_the_sections(wavy):
    """Four pixels across a fibre (voxels of 1.25 for radii of 2.5), blurred and noisy: the
    watershed of the threshold's sections loses touching fibres, the templates of a disc
    minus its surround find them, closer to their centres, of the right size."""
    from scipy import ndimage

    _, micro, _ = wavy
    clean = np.asarray(micro.voxelize((32, 32, 64), supersampling=4).data, float)
    noisy = ndimage.gaussian_filter(clean, (0.5, 0.5, 0.0))
    noisy += np.random.default_rng(1).normal(0.0, 0.1, clean.shape)
    image = VoxelImage(noisy, spacing=(1.25, 1.25, 1.25))
    exact = model_centrelines(micro, (np.arange(64) + 0.5) * 1.25)
    box = np.asarray(micro.domain.lengths[:2])
    sections = track_fibres(image)
    templates = track_fibres(image, detect="templates")
    given = track_fibres(image, detect="templates", radius=2.5)
    rs, es = _recall(sections, exact, box, 2.5)
    rt, et = _recall(templates, exact, box, 2.5)
    assert rt > 0.97 and rt > rs + 0.03 and et < 0.7 * es and et < 0.25  # 0.98 against 0.94
    assert _recall(given, exact, box, 2.5)[0] > 0.985
    whole = templates.radii()[templates.whole() & (templates.span() >= 60)]
    np.testing.assert_allclose(np.median(whole), 2.5, rtol=0.08)
    assert not templates.merged.any()


def test_the_radius_of_the_templates_is_found(wavy):
    from morphogen.morphology.fibre_tracking import _template_radius

    _, micro, image = wavy
    fill = np.moveaxis(np.asarray(image.data, float), 2, 0)
    assert _template_radius(fill)[0] * 0.5 == pytest.approx(2.5, rel=0.06)
    coarse = np.moveaxis(np.asarray(micro.voxelize((40, 40, 80), supersampling=4).data, float),
                         2, 0)  # fmt: skip
    assert _template_radius(coarse)[0] * 1.0 == pytest.approx(2.5, rel=0.06)


def test_the_likelihood_of_the_templates():
    """Creveling et al.'s score: two Gaussians fitted to the grey levels, the log ratio of
    the posterior of a fibre to its prior summed over the disc; its natural threshold 0.
    Separated fibres in noise are all found."""
    from morphogen.morphology.fibre_tracking import _two_gaussians

    rng = np.random.default_rng(0)
    labels = rng.random(200_000) < 0.35
    x = np.where(labels, rng.normal(30.0, 3.0, labels.size), rng.normal(10.0, 2.0, labels.size))
    w, mu, var = _two_gaussians(x)
    np.testing.assert_allclose(mu, [10.0, 30.0], atol=0.05)
    np.testing.assert_allclose(np.sqrt(var), [2.0, 3.0], rtol=0.02)
    assert w[1] == pytest.approx(0.35, abs=0.005)
    centres = [(12.3, 12.7), (24.1, 30.4), (35.6, 14.2), (30.0, 40.0)]
    clean = _discs(centres, 4.0)
    noisy = 10.0 + 20.0 * clean + rng.normal(0.0, 2.0, clean.shape)
    tracks = track_fibres(noisy, detect="templates", score="likelihood", radius=4.0)
    assert tracks.count == 4 and np.all(tracks.span() == 20)
    for i in range(4):
        c = tracks.centreline(i)[:, :2].mean(axis=0)
        assert min(np.hypot(*(c - p)) for p in centres) < 0.1
    with pytest.raises(ValueError, match="detect"):
        track_fibres(noisy, detect="peaks")
    with pytest.raises(ValueError, match="score"):
        track_fibres(noisy, detect="templates", score="correlation")


def test_templates_on_a_phase_image_and_at_the_frame():
    """A phase image; a fibre cut in half by the frame is found, flagged cut, and put back
    whole by the periodic cell's rule (its visible area)."""
    data = _discs([(20.0, 20.0), (0.3, 30.0)], 4.0).astype(np.int8)
    tracks = track_fibres(data, phase=1, detect="templates", radius=4.0)
    assert tracks.count == 2
    lines = [tracks.centreline(i)[0, :2] for i in range(2)]
    edge = int(np.argmin([c[0] for c in lines]))
    assert np.all(tracks.cut[tracks.fibre == edge]) and not np.any(tracks.cut[tracks.fibre != edge])
    visible = data[:, :, 0][:8].sum()  # the pixels of the cut fibre
    assert np.all(tracks.area[tracks.fibre == edge] == visible)
    assert np.all(tracks.area[tracks.fibre != edge] == data[:, :, 0][8:].sum())


def test_the_assignment_of_clusters_is_the_best():
    """Each cluster of competing links solved alone: the most links, of least cost, as a
    search of every set finds them."""
    import itertools

    from morphogen.morphology.fibre_tracking import _assign

    rng = np.random.default_rng(3)
    for _ in range(150):
        nf, ns = int(rng.integers(1, 6)), int(rng.integers(1, 6))
        pairs = [(float(rng.random()), i, j) for i in range(nf) for j in range(ns)
                 if rng.random() < 0.4]  # fmt: skip
        if not pairs:
            continue
        got = _assign(pairs, "optimal")
        cost = {(i, j): c for c, i, j in pairs}
        best = None
        for k in range(min(nf, ns), 0, -1):
            for sub in itertools.combinations(pairs, k):
                if len({i for _, i, _ in sub}) == k and len({j for _, _, j in sub}) == k:
                    c = sum(x[0] for x in sub)
                    best = c if best is None or c < best else best
            if best is not None:
                assert len(got) == k
                break
        assert sum(cost[p] for p in got) == pytest.approx(best)


@pytest.mark.parametrize("angle", [30.0, 45.0])
def test_oblique_fibres_are_followed_by_default(angle):
    """Fibres in two crossed layers at +/- an angle to the slices, their exact sections: a
    fibre seen once may move by a radius to the next slice, which at 45 degrees is one voxel
    of shift a slice for fibres of 5 voxels across."""
    radius, n, depth = 2.5, 64, 40
    slope = math.tan(math.radians(angle))
    s = 4
    g = (np.arange(n * s) + 0.5) / s
    x, y = np.meshgrid(g, g, indexing="ij")
    lines = [(c, 16.0 + 32.0 * k, 1 - 2 * k) for k in (0, 1) for c in np.arange(-32.0, 97.0, 8.0)]
    data = np.zeros((n, n, depth))
    centres = np.zeros((len(lines), depth, 2))
    for k in range(depth):
        fine = np.zeros((n * s, n * s))
        for i, (c, row, sign) in enumerate(lines):
            y0 = c + sign * slope * (k + 0.5 - depth / 2)
            centres[i, k] = row, y0
            across = ((y - y0) * math.cos(math.radians(angle))) ** 2 + (x - row) ** 2
            fine = np.maximum(fine, (across < radius**2).astype(float))
        data[:, :, k] = fine.reshape(n, s, n, s).mean(axis=(1, 3))
    tracks = track_fibres(data, threshold=0.5)
    inside = (centres[..., 1] > 2 * radius) & (centres[..., 1] < n - 2 * radius)
    seen = 0
    for i in np.flatnonzero(inside.sum(axis=1) >= 10):
        ids = []
        for k in np.flatnonzero(inside[i]):
            here = np.flatnonzero(tracks.slice == k)
            d = np.linalg.norm(tracks.centre[here] - centres[i, k], axis=1)
            assert d.min() < 0.3
            ids.append(int(tracks.fibre[here[np.argmin(d)]]))
        assert len(set(ids)) == 1  # one track from end to end
        seen += 1
    assert seen > 8


def test_the_first_shift_of_a_fibre():
    """A fibre that moves by 0.7 of its radius a slice is lost at its first link when that is
    held to half a radius, and followed by default."""
    radius, depth = 4.0, 12
    planes = [_discs([(24.0, 12.0 + 0.7 * radius * k)], radius, n=64, depth=1)
              for k in range(depth)]  # fmt: skip
    data = np.concatenate(planes, axis=2)
    assert track_fibres(data, threshold=0.5).count == 1
    short = track_fibres(data, threshold=0.5, first_shift=0.5 * radius)
    assert short.count > 1
