"""The readers and measures of the public fibre scans (``validation.fibre_scans``), on files
and volumes made here: the scans themselves (GB) are compared in ``examples/fibre_scans.py``."""

import hashlib
import inspect
import io
import math
import struct
import sys
import types
import zipfile

import numpy as np
import pytest

from morphogen.validation import fibre_scans as fs


def _streamed_zip(entries: dict[str, bytes]) -> bytes:
    """A zip written to a stream that cannot seek (its entries with data descriptors), its
    directory then cut off, as the scans' archive of Emerson et al. ends."""

    class Stream(io.RawIOBase):
        def __init__(self):
            self.buf = bytearray()

        def writable(self):
            return True

        def write(self, b):
            self.buf += b
            return len(b)

        def seekable(self):
            return False

    out = Stream()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in entries.items():
            z.writestr(name, data)
    data = bytes(out.buf)
    return data[: data.rfind(b"PK\x01\x02") if b"PK\x01\x02" in data else len(data)]


def test_the_entries_of_a_streamed_archive_without_its_directory(tmp_path):
    rng = np.random.default_rng(0)
    entries = {f"CFRP/Tiff{i:04d}.tif": rng.bytes(5000) for i in range(3)}
    entries["GFRP/tiff0000.tif"] = b"glass" * 100
    raw = _streamed_zip(entries)
    with pytest.raises(zipfile.BadZipFile):
        zipfile.ZipFile(io.BytesIO(raw))
    path = tmp_path / "scans.zip"
    path.write_bytes(raw)
    got = dict(fs.streamed_members(path, ("CFRP/",)))
    assert got == {k: v for k, v in entries.items() if k.startswith("CFRP/")}
    assert dict(fs.streamed_members(path)) == entries
    # an entry cut short by the end of the archive is left out
    cut = raw[: raw.rfind(b"PK\x03\x04") + 60]
    path.write_bytes(cut)
    assert set(dict(fs.streamed_members(path))) == set(list(entries)[:3])


class _FakeOle:
    """A TXM file as olefile shows it: its streams by name."""

    def __init__(self, images: np.ndarray, pixel: float):
        n, h, w = images.shape
        self.streams = {
            "ImageInfo/ImageWidth": struct.pack("<I", w),
            "ImageInfo/ImageHeight": struct.pack("<I", h),
            "ImageInfo/NoOfImages": struct.pack("<I", n),
            "ImageInfo/DataType": struct.pack("<I", 5),
            "ImageInfo/PixelSize": struct.pack("<f", pixel),
        }
        for i in range(n):
            self.streams[f"ImageData{i // 100 + 1}/Image{i + 1}"] = (
                images[i].astype("<u2").tobytes()
            )

    def openstream(self, key):
        return io.BytesIO(self.streams[key])

    def close(self):
        pass


def test_a_txm_file_read(monkeypatch):
    images = np.arange(205 * 6 * 5, dtype=np.uint16).reshape(205, 6, 5)
    fake = types.ModuleType("olefile")
    fake.OleFileIO = lambda path: _FakeOle(images, 2.8659)
    monkeypatch.setitem(sys.modules, "olefile", fake)
    data, pixel = fs.read_txm("scan.txm")
    assert pixel == pytest.approx(2.8659, rel=1e-6) and np.array_equal(data, images)
    part, _ = fs.read_txm("scan.txm", images=(98, 203), rows=(1, 4), columns=slice(2, 5))
    assert np.array_equal(part, images[98:203, 1:4, 2:5])


def test_the_mask_of_their_notebooks():
    """Otsu's threshold on 1024 bins, the faces and the voxels near the unreconstructed
    corner left out."""
    rng = np.random.default_rng(1)
    volume = np.where(rng.random((80, 70, 60)) < 0.6, 30000, 20000).astype(np.uint16)
    volume += rng.integers(0, 500, volume.shape).astype(np.uint16)
    volume[:, :20, :20] = 0  # outside the reconstruction
    mask, threshold = fs.jeppesen_mask(volume)
    assert 20000 < threshold < 30000  # Otsu's between the two levels
    m = fs.JEPPESEN_MARGIN
    assert not mask[:m].any() and not mask[-m:].any() and not mask[:, :, -m:].any()
    reach = fs.JEPPESEN_REACH  # eroded by the cross of scipy's default, as their notebooks
    assert not mask[:, : 20 + reach, :20].any() and not mask[:, :20, : 20 + reach].any()
    assert mask[m:-m, 20 + reach + 1 :, m:-m].any()
    inner = (volume > threshold)[m:-m, 30:-m, 30:-m]
    assert np.array_equal(mask[m:-m, 30:-m, 30:-m], inner)
    assert inner.mean() == pytest.approx(0.6, abs=0.01)


def test_the_angles_of_jeppesen_et_al_on_tilted_fibres():
    """Straight fibres along X tilted by 2 degrees towards Y: theta, Theta_XY of 2 degrees
    and Theta_XZ of 0, with no spread; eta_o = cos^4 2."""
    n = 64
    x, y, z = np.meshgrid(np.arange(n) + 0.5, np.arange(48) + 0.5, np.arange(48) + 0.5,
                          indexing="ij")  # fmt: skip
    t = math.tan(math.radians(2.0))
    yy = y - t * x  # the fibre coordinates across
    volume = np.zeros(x.shape)
    for cy in np.arange(-4.0, 60.0, 6.0):
        for cz in np.arange(3.0, 48.0, 6.0):
            volume = np.maximum(volume, (np.hypot(yy - cy, z - cz) < 2.2).astype(float))
    volume = (1000.0 + 1000.0 * volume).astype(np.uint16)
    mask = volume > 1500
    mask[:12], mask[-12:], mask[:, :12], mask[:, -12:], mask[:, :, :12], mask[:, :, -12:] = (
        False, False, False, False, False, False)  # fmt: skip
    found = fs.jeppesen_orientation(volume, mask, "pultruded", block=24)
    assert found["voxels"] == int(mask.sum())
    assert found["median_theta"] == pytest.approx(2.0, abs=0.15)
    assert found["mean_xy"] == pytest.approx(2.0, abs=0.15) and abs(found["mean_xz"]) < 0.15
    assert found["sd_xy"] < 0.3 and found["sd_xz"] < 0.3
    assert found["efficiency"] == pytest.approx(math.cos(math.radians(2.0)) ** 4, abs=1e-3)
    assert found["paper"]["median_theta"] == 1.3
    with pytest.raises(ValueError, match="no voxel"):
        fs.jeppesen_orientation(volume, np.zeros_like(mask), "pultruded")


def test_the_angles_of_emerson_et_al():
    """Their Table 2 from lines: straight lines of known slopes give their angles; the same
    lines as tracks, tilted as a whole, are turned back onto the axis first."""
    from morphogen.morphology.fibre_tracking import FibreTracks

    rng = np.random.default_rng(2)
    n, depth = 40, 120
    slopes = rng.normal(0.0, 0.02, (n, 2))
    k = np.arange(depth, dtype=float)
    rows = [np.column_stack([10 + 7 * (i % 7) + s[0] * k, 10 + 7 * (i // 7) + s[1] * k, k,
                             np.full(depth, i)]) for i, s in enumerate(slopes)]  # fmt: skip
    lines = np.concatenate(rows)
    got = fs.emerson_orientation(lines, processed=True)
    expect = np.degrees(np.arctan(np.hypot(slopes[:, 0], slopes[:, 1]))).mean()
    assert got["theta"] == pytest.approx(expect, rel=1e-9) and got["fibres"] == n
    assert got["theta_x"] == pytest.approx(np.degrees(np.arctan(np.abs(slopes[:, 0]))).mean())
    # as tracks, the specimen tilted by (0.03, 0.01) per slice
    tilt = np.array([0.03, 0.01])
    centre = np.concatenate([np.column_stack([r[:, 0], r[:, 1]]) + np.outer(k, tilt)
                             for r in rows])  # fmt: skip
    tracks = FibreTracks(2, np.repeat(np.arange(n), depth), np.tile(np.arange(depth), n),
                         (centre + 0.5) * 0.964, np.full(n * depth, 38.0), (0.964,) * 3,
                         (0.0, 0.0, 0.0), (80, 80, depth), np.zeros(n, int))  # fmt: skip
    turned = fs.emerson_orientation(tracks)
    assert turned["theta_mf"] == pytest.approx(math.degrees(math.atan(np.hypot(*tilt)
                                               + 0.0)), abs=0.05)  # fmt: skip
    assert turned["whole"] == n
    # the spread about the mean is kept (smoothing straight lines changes nothing)
    assert turned["theta"] == pytest.approx(
        np.degrees(np.arctan(np.hypot(*(slopes - slopes.mean(0)).T))).mean(), rel=0.03
    )


def test_the_rate_of_detection():
    marks = np.array([[10.0, 10.0], [20.0, 20.0], [30.0, 30.0], [1.0, 1.0]])
    found = np.array([[10.5, 10.0], [21.5, 20.0], [40.0, 40.0]])
    got = fs.detection_rate(found, marks, tolerance=1.0, margin=5.0, shape=(50, 50))
    assert got["marks"] == 3 and got["rate"] == pytest.approx(1 / 3)
    assert got["found"] == 3 and got["false"] == 2 and got["distance"] == pytest.approx(0.5)


def test_the_scans_fetched_checked_and_kept(tmp_path, monkeypatch):
    payload = b"scan bytes" * 100
    md5 = hashlib.md5(payload).hexdigest()
    sha = hashlib.sha256(payload).hexdigest()
    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(fs.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(fs, "JEPPESEN_FILES", {"pultruded": ("a scan.txm", len(payload), md5)})
    monkeypatch.setattr(fs, "EMERSON_FILES", {"scans": ("Scans.zip", len(payload), sha)})
    paths = fs.fetch_jeppesen(tmp_path, ("pultruded",))
    assert paths["pultruded"].read_bytes() == payload and "a%20scan.txm" in calls[0]
    fs.fetch_jeppesen(tmp_path, ("pultruded",))
    assert len(calls) == 1  # kept
    assert fs.fetch_emerson(tmp_path)["scans"].read_bytes() == payload
    monkeypatch.setattr(fs, "EMERSON_FILES", {"scans": ("Other.zip", len(payload), "0" * 64)})
    with pytest.raises(OSError, match="sum"):
        fs.fetch_emerson(tmp_path)
    assert not (tmp_path / "Other.zip").exists() and not (tmp_path / "Other.zip.part").exists()


def test_a_stack_of_creveling_et_al(tmp_path):
    """The archive of Creveling et al. in small: pages in their order, a table of fibre, slice,
    row, column and radius counted from 1."""
    tifffile = pytest.importorskip("tifffile")
    pages = [np.full((6, 9), 10 * k, dtype=np.uint8) for k in range(1, 4)]
    table = [
        (1, 1, 3.5, 4.5, 2.0),
        (2, 1, 1.0, 8.0, 2.1),
        (1, 2, 3.6, 4.5, 2.0),
        (1, 3, 3.7, 4.5, 2),
    ]
    path = tmp_path / "SyntheticData.zip"
    with zipfile.ZipFile(path, "w") as z:
        for k in (2, 0, 1):  # not in order
            out = io.BytesIO()
            tifffile.imwrite(out, pages[k])
            z.writestr(f"SyntheticData/Images/4.1_pixelsDavg_0/img{k + 1:04d}.tif", out.getvalue())
        rows = "\n".join(" ".join(str(v) for v in row) for row in table)
        z.writestr("SyntheticData/Locations/4.1_pixelsDavg_0.txt", rows)
    image, truth = fs.creveling_stack(path, "4.1_pixelsDavg_0")
    assert image.data.shape == (6, 9, 3) and image.data[0, 0].tolist() == [10, 20, 30]
    assert truth["fibre"].tolist() == [0, 1, 0, 0] and truth["slice"].tolist() == [0, 0, 1, 2]
    np.testing.assert_allclose(truth["centre"][0], (3.0, 4.0))
    assert truth["radius"][1] == 2.1
    image, truth = fs.creveling_stack(path, "4.1_pixelsDavg_0", slices=2)
    assert image.data.shape[2] == 2 and truth["slice"].max() == 1
    with pytest.raises(ValueError, match="one of"):
        fs.creveling_stack(path, "5_pixels")
    assert len(fs.CREVELING) == 12 and fs.CREVELING["8.8_pixelsDavg_+45-60"] == (8.8, 60.0)


def _tracks(rows, shape, radius):
    """Tracks from rows of fibre, slice and centre, with sections of ``radius``."""
    from morphogen.morphology.fibre_tracking import FibreTracks

    of, at, centre = (np.array(v) for v in zip(*rows, strict=True))
    known = {"fibre": of, "slice": at, "centre": centre.astype(float), "shape": shape,
             "spacing": (1.0, 1.0, 1.0), "origin": (0.0, 0.0, 0.0), "axis": 2,
             "area": np.full(len(of), math.pi * radius**2)}  # fmt: skip
    for name, parameter in inspect.signature(FibreTracks).parameters.items():
        if name not in known and parameter.default is inspect.Parameter.empty:
            known[name] = np.zeros(len(of), dtype=bool)
    return FibreTracks(**known)


def test_tracks_against_their_truth():
    """Four fibres of 20 slices known exactly, and tracks with known faults: one shifted by a
    constant, one missing five sections, one broken in two, one absent, and a false one."""
    centres = np.array([[20.0, 20.0], [20.0, 50.0], [50.0, 20.0], [50.0, 50.0]])
    depth, radius = 20, 4.0
    fibre, level = np.repeat(np.arange(4), depth), np.tile(np.arange(depth), 4)
    truth = {"fibre": fibre, "slice": level, "centre": centres[fibre],
             "radius": np.full(4 * depth, radius)}  # fmt: skip
    rows = [(0, k, (20.5, 20.0)) for k in range(depth)]
    rows += [(1, k, (20.0, 50.0)) for k in range(depth) if not 5 <= k < 10]
    rows += [(2 + (k >= 10), k, (50.0, 20.0)) for k in range(depth)]
    rows += [(4, k, (35.0, 35.0)) for k in range(depth)]
    tracks = _tracks(rows, (70, 70, depth), 0.9 * radius)
    got = fs.compare_tracks(tracks, truth)
    assert got["sections"] == 80 and got["rate"] == pytest.approx(55 / 80)
    assert got["false"] == pytest.approx(20 / 75) and got["fibres"] == 4
    assert got["whole"] == 0.25 and got["mixed"] == 0.0 and got["tracks"] == 5
    assert got["distance"] == pytest.approx(0.5 * 20 / 55)
    assert got["offset"] == pytest.approx((0.5 * 20 / 55, 0.0))
    assert got["radius"] == pytest.approx(0.9) and got["radius_error"] == pytest.approx(0.1)
    # the measures of Creveling et al. on the same tracks
    got = fs.track_errors(tracks, truth, shortest=5)
    assert got["fibres"] == 4 and got["found"] == 75.0
    assert got["extra"] == 25.0 and got["false"] == 25.0
    assert got["position"] == pytest.approx(100.0 * 0.5 / (2 * radius) * 20 / 55)
    assert got["offset"] == pytest.approx((0.5 * 20 / 55, 0.0))
    # the longest piece of the broken fibre is 9 slices long from end to end, for 19
    assert got["length"] == pytest.approx(100.0 * (1 - 9 / 19) / 3)
    assert got["area"] == pytest.approx(19.0) and got["area_sd"] == pytest.approx(0.0, abs=1e-9)
    assert got["angle"] == pytest.approx(0.0, abs=1e-9)
    # no piece of the broken fibre is longer than 10 slices
    assert fs.track_errors(tracks, truth, shortest=11)["found"] == 50.0


def test_the_error_of_an_inclined_track():
    """A fibre at 45 degrees followed by a track at 50, through its middle, and the constant
    shift of a stack taken off."""
    depth, radius = 21, 10.0
    z = np.arange(depth) - (depth - 1) / 2
    truth = {"fibre": np.zeros(depth, dtype=int), "slice": np.arange(depth),
             "centre": np.column_stack([60 + z, np.full(depth, 30.0)]),
             "radius": np.full(depth, radius)}  # fmt: skip
    slope = math.tan(math.radians(50))
    rows = [(0, k, (60 + slope * z[k], 30.0)) for k in range(depth)]
    got = fs.track_errors(_tracks(rows, (120, 60, depth), radius), truth)
    assert got["angle"] == pytest.approx(5.0)
    exact = math.cos(math.radians(45)) / math.cos(math.radians(50)) - 1
    assert got["length"] == pytest.approx(100.0 * exact)
    rows = [(0, k, (60 + z[k] + 0.6, 30.0 - 0.8)) for k in range(depth)]
    got = fs.track_errors(_tracks(rows, (120, 60, depth), radius), truth)
    assert got["position"] == pytest.approx(5.0)
    assert got["centred"] == pytest.approx(0.0, abs=1e-9)
    assert got["length"] == pytest.approx(0.0, abs=1e-9)
    # a section that the frame cuts pulls the centre away: seen in ``centred``, not in ``clear``
    rows[-1] = (0, depth - 1, (60 + z[-1] + 3.6, 30.0 - 0.8))
    tracks = _tracks(rows, (120, 60, depth), radius)
    tracks.cut[-1] = True
    got = fs.track_errors(tracks, truth)
    assert got["offset"] == pytest.approx((0.6, -0.8))
    assert got["clear"] == pytest.approx(0.0, abs=1e-9)
    assert got["centred"] == pytest.approx(100.0 * 3.0 / 20.0 / depth)
    far = [(0, k, (10.0, 10.0)) for k in range(depth)]
    with pytest.raises(ValueError, match="no section"):
        fs.track_errors(_tracks(far, (120, 60, depth), radius), truth)


def test_a_fibre_that_leaves_the_image_is_judged_as_long_as_its_centre_is_in_it():
    """The truth stops where the centre leaves the image; a track that goes on to the last
    section seen, its centres right, has no error, and one never in the image is no fibre's."""
    depth, radius = 21, 10.0
    centre = np.column_stack([np.arange(depth) + 95.0, np.full(depth, 30.0)])
    inside = centre[:, 0] <= 105.0
    truth = {"fibre": np.zeros(inside.sum(), dtype=int), "slice": np.flatnonzero(inside),
             "centre": centre[inside], "radius": np.full(inside.sum(), radius)}  # fmt: skip
    rows = [(0, k, tuple(centre[k])) for k in range(depth)]
    rows += [(1, k, (-2.0, 12.0)) for k in range(depth)]
    got = fs.track_errors(_tracks(rows, (105, 60, depth), radius), truth)
    assert got["found"] == 100.0 and got["extra"] == got["false"] == 0.0
    for key in ("position", "length", "angle"):
        assert got[key] == pytest.approx(0.0, abs=1e-6)


def test_the_published_values():
    assert fs.JEPPESEN["pultruded"]["sd_xy"] == 1.75 and fs.JEPPESEN["prepreg"]["sd_xz"] == 2.75
    assert fs.EMERSON["theta"] == 1.61 and fs.EMERSON["marks"] == 1184
    assert set(fs.JEPPESEN_FILES) == {"pultruded", "prepreg"}
    assert all(len(v) == len(fs.CREVELING) for v in fs.CREVELING_RESULTS.values())
