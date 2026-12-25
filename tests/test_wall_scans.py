"""Walls straightened out of scans (morphogen.analysis.wall_scans): a path laid on a wall
turned, shifted, mirrored and leaning in its volume; the faces of a wall whose relief is
known found again under blur, a bright skin and a bright haze inside; the sheet of its
middle; and the arguments refused."""

import math

import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial import cKDTree

from morphogen.analysis.wall_scans import (
    background,
    register_path,
    register_wall,
    smooth_face,
    straighten_wall,
)

H = 0.1  # mm


def loop(n=720) -> np.ndarray:
    """A closed path without any symmetry, about 8 mm across the middle, turning left."""
    t = 2 * np.pi * np.arange(n) / n
    r = 7.0 + 1.2 * np.cos(t) + 0.7 * np.sin(2 * t) + 0.4 * np.cos(3 * t)
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def scan(path, *, angle=0.0, shift=(0.0, 0.0), mirror=False, tilt=(0.0, 0.0), nz=60, relief=0.0,
         haze=0.0, skin=0.0, blur=0.0):  # fmt: skip
    """The volume of a wall from 0.9 mm inside of its path to 1.1 mm outside, the outer face
    waving by ``relief`` along the height: the path where it lies at mid-height, the volume
    and the depth of the outer face at each height. ``haze``: the level inside of the loop;
    ``skin``: how much brighter the outer face is."""
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    r = np.array([[c, -s], [s, c]]) @ np.diag([-1.0 if mirror else 1.0, 1.0])
    laid = path @ r.T
    laid = laid - laid.min(axis=0) + 2.0 + np.asarray(shift)
    n = np.ceil((laid.max(axis=0) + 2.0) / H).astype(int)
    fine = np.concatenate(
        [laid + f * (np.roll(laid, -1, axis=0) - laid) for f in (0, 0.25, 0.5, 0.75)]
    )
    grid = np.stack(np.meshgrid(*(H * np.arange(k) for k in n), indexing="ij"), axis=-1)
    z = H * np.arange(nz)
    outer = 1.1 + relief * np.sin(2 * np.pi * z / 2.0)
    volume = np.empty((*n, nz), dtype=np.float32)
    d = cKDTree(fine).query(grid.reshape(-1, 2))[0].reshape(n)
    inside = ndimage.binary_fill_holes(d < 0.15)
    distance = np.where(inside, -d, d)  # positive outside of the loop
    for k in range(nz):
        lean = np.asarray(tilt) * (z[k] - z.mean())
        signed = ndimage.shift(distance, lean / H, order=1, mode="nearest")
        out = np.clip((outer[k] - signed) / H + 0.5, 0, 1)
        within = np.clip((signed + 0.9) / H + 0.5, 0, 1)
        metal = 1.0 + skin * np.exp(-np.clip(outer[k] - signed, 0, None) / 0.3)
        volume[:, :, k] = out * (within * metal + (1 - within) * haze)
    if blur:
        volume = ndimage.gaussian_filter(volume, blur)
    return laid, volume, outer


@pytest.mark.parametrize(("angle", "mirror"), [(20.0, False), (200.0, True)])
def test_path_laid_on_a_wall(angle, mirror):
    """The path of a wall turned, shifted and mirrored in its volume, and leaning by 40 µm
    per mm: laid within 30 µm of the middle of the wall (its path moved outwards by
    0.1 mm), the lean within 2 µm per mm."""
    path = loop()
    laid, volume, _ = scan(path, angle=angle, shift=(0.7, 0.2), mirror=mirror, tilt=(0.03, -0.02),
                           nz=50, haze=0.45, blur=1.0)  # fmt: skip
    fit = register_wall(volume, path, spacing=H, half_width=1.8, slices=6)
    assert fit.mirrored is mirror
    np.testing.assert_allclose(fit.tilt, (0.03, -0.02), atol=0.002)
    # the wall stands 0.1 mm outside of the path all around: no move of the path follows it
    np.testing.assert_allclose(fit.points, laid, atol=0.08)
    assert np.hypot(*(fit.points - laid).mean(axis=0)) < 0.03
    np.testing.assert_allclose(fit.apply(path), fit.points)
    assert fit.rms == pytest.approx(0.1, abs=0.03)
    # a section alone, as points or as an image
    section = volume[:, :, 25] > 0.7
    one = register_path(section, path, spacing=H)
    assert one.mirrored is mirror and one.rms < 0.75
    points = register_path(laid, path)
    np.testing.assert_allclose(points.points, laid, atol=0.02)


@pytest.mark.parametrize("skin", [0.0, 0.5])
def test_faces_under_blur_haze_and_skin(skin):
    """The two faces of a wall, one waving by 80 µm every 2 mm, found within a fifth of a
    voxel (rms) of where they are, though the air inside is at half of the level of the
    metal: the wave, its amplitude, the thickness; a skin half as bright again moves the
    faces by less than half a voxel."""
    laid, volume, outer = scan(loop(), relief=0.08, haze=0.5, skin=skin, blur=1.0, nz=61)
    wall = straighten_wall(volume, laid, spacing=H, half_width=1.9)
    assert wall.closed and wall.grey.shape[2] == 61
    ring = np.vstack([laid, laid[:1]])
    assert wall.length == pytest.approx(np.hypot(*np.diff(ring, axis=0).T).sum(), rel=1e-9)
    # the path turns left: its right is the outside
    right, left = wall.faces(smooth=0.3)
    assert np.isfinite(right).all() and np.isfinite(left).all()
    inner = slice(3, -3)  # away from the ends of the volume
    error = -right[:, inner] - outer[inner]
    assert abs(error.mean()) < (0.05 if skin else 0.015)
    assert error.std() < 0.02
    assert left[:, inner].mean() == pytest.approx(0.9, abs=0.03) and left[:, inner].std() < 0.025
    wave = -right[:, inner].mean(axis=0)
    z = wall.up[inner]
    waves = np.column_stack([np.sin(np.pi * z), np.cos(np.pi * z), np.ones(len(z))])
    assert np.linalg.lstsq(waves, wave, rcond=None)[0] == pytest.approx([0.08, 0, 1.1], abs=0.05)
    assert math.hypot(*np.linalg.lstsq(waves, wave, rcond=None)[0][:2]) == pytest.approx(
        0.08, abs=0.008
    )
    assert wall.thickness(smooth=0.3).mean() == pytest.approx(2.0, abs=0.05)
    assert wall.middle(smooth=0.3).mean() == pytest.approx(-0.1, abs=0.03)


def test_sheet_of_the_middle():
    """The sheet of a wall whose metal brightens slowly along it: 1 once divided by its mean,
    at the level of the metal before; the same between two depths or over a band; a hole
    drilled through shows at its place; nothing above the top of the wall."""
    laid, volume, _ = scan(loop(), nz=50)
    volume[:, :, 40:] = 0.0  # the top of the wall
    hole = laid[180]
    x, y = np.meshgrid(*(H * np.arange(n) for n in volume.shape[:2]), indexing="ij")
    volume[np.hypot(x - hole[0], y - hole[1]) < 0.3, 18:23] *= 0.5
    volume *= (1 + 0.01 * x)[:, :, None]
    wall = straighten_wall(volume, laid, spacing=H, half_width=1.7)
    for options in ({"depths": (0.3, 0.7)}, {"band": (-0.5, 0.3)}):
        sheet = wall.sheet(flatten=1.0, **options)
        assert np.isfinite(sheet[:, 3:35]).all() and np.isnan(sheet[:, 46:]).all()
        clear = np.abs(wall.along - wall.along[np.argmin(sheet[:, 20])]) > 3
        assert np.abs(sheet[clear, 3:15] - 1).max() < 0.02
        i, j = np.unravel_index(np.nanargmin(sheet[:, :30]), (len(sheet), 30))
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(laid, axis=0).T))])[180]
        assert wall.along[i] == pytest.approx(s, abs=0.35) and 18 <= j < 23
    level = wall.sheet(band=(-0.3, 0.3))[:, 5:15].mean()
    assert level == pytest.approx((1 + 0.01 * laid[:, 0]).mean(), abs=0.01)


def test_open_wall():
    """An open path, a flat plate 1.4 mm thick: its length between the ends of the path, its
    faces flat."""
    volume = np.zeros((80, 40, 12), dtype=np.uint16)
    volume[:, 12:26] = 1000
    wall = straighten_wall(volume, [[1.0, 1.85], [7.0, 1.85]], spacing=H, half_width=1.5,
                           closed=False)  # fmt: skip
    assert wall.length == pytest.approx(6.0) and len(wall.along) == 61
    right, left = wall.faces()
    np.testing.assert_allclose(right, -0.7, atol=0.051)
    np.testing.assert_allclose(left, 0.7, atol=0.051)


def test_smoothed_face_and_background():
    """A gap of 0.3 mm in a face closed at its level, a gap of 3 mm kept open; the mean of
    an image over a Gaussian not drawn down by what it lacks."""
    face = np.full((100, 60), 1.3)
    face[20:23] = np.nan
    face[23, 10:30] = 0.4
    face[60:90, 10:40] = np.nan
    out = smooth_face(face, (H, H), width=1.0)
    np.testing.assert_allclose(out[:55], 1.3)
    assert np.isnan(out[70:80, 20:30]).all()
    np.testing.assert_allclose(background(face[:20], 0.5, (H, H)), 1.3)
    assert np.isnan(smooth_face(np.full((5, 5), np.nan), (H, H))).all()


def test_arguments_refused():
    volume = np.zeros((20, 20, 5))
    line = [[0.5, 0.5], [1.5, 0.5]]
    with pytest.raises(ValueError, match="three axes"):
        straighten_wall(volume[0], line, half_width=1)
    with pytest.raises(ValueError, match="half_width"):
        straighten_wall(volume, line, half_width=0)
    with pytest.raises(ValueError, match="two different points"):
        straighten_wall(volume, [[1, 1], [1, 1]], half_width=1)
    with pytest.raises(ValueError, match="fewer than three"):
        register_path(np.zeros((4, 4), dtype=bool), line)
    wall = straighten_wall(volume, line, spacing=H, half_width=0.5, closed=False)
    with pytest.raises(ValueError, match="depths"):
        wall.sheet((0.5, 1.5))
    with pytest.raises(ValueError, match="band"):
        wall.sheet(band=(-2, 2))
    with pytest.raises(ValueError, match="core"):
        wall.faces(core=0.45)
