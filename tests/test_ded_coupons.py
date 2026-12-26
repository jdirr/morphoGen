"""The thirteen coupons of 316L of Gonzalez-Val et al. (2021) (morphogen.validation.ded_coupons):
the tables shipped hold together; the members of the archive read out of it by range requests
from a stand-in of the server; a log written in the form of the record, read and reduced; a
coupon made up, its wall straightened out of a volume and its cracks found where they were cut,
with their depths. With ``MORPHOGEN_DED_COUPONS`` (the folder of the data), the coupons that are
there are measured again and compared with what is shipped."""

from __future__ import annotations

import hashlib
import io
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pytest

from morphogen.validation import alsi_foam
from morphogen.validation import ded_coupons as dc


def test_tables_hold_together():
    """Thirteen coupons; a sound one and a cracked one of the same settings in each pair of
    twins; the cracks inside of the windows and the walls, the cracked walls five times as
    cracked as the others at least."""
    assert list(dc.COUPONS) == list(range(1, 14)) == list(dc.MEASURED)
    for a, b in dc.TWINS:
        first, second = dc.COUPONS[a], dc.COUPONS[b]
        assert not first.cracked and second.cracked
        for name in ("power", "speed", "layers"):
            assert getattr(first, name) == getattr(second, name)
    density = {}
    for n, c in dc.COUPONS.items():
        cracks, (limits, thickness) = dc.crack_map(n), dc.crack_depths(n)
        density[n] = cracks.density
        assert len(limits) == len(cracks) and 2.5 < thickness < 3.2
        low, size = np.array(cracks.origin), np.array(cracks.size)
        assert np.all(cracks.ends > low - 0.5) and np.all(cracks.ends < low + size + 0.5)
        assert np.all(np.diff(limits, axis=1) > 0) and np.abs(limits).max() <= thickness / 2 + 0.01
        assert c.layers * c.layer == pytest.approx(50.4, abs=0.3)
    sound = max(density[n] for n, c in dc.COUPONS.items() if not c.cracked)
    assert min(density[n] for n, c in dc.COUPONS.items() if c.cracked) > 5 * sound
    joined = dc.crack_map(7, joined=True)  # the band of the starts cut out
    assert joined.size[0] == pytest.approx(dc.crack_map(7).size[0] - 12.0)
    assert np.all(joined.ends[:, :, 0] < joined.origin[0] + joined.size[0] + 0.2)
    assert dc.crack_map(10, joined=True).size == dc.crack_map(10).size  # scattered starts
    with pytest.raises(ValueError, match="one of 1 to 13"):
        dc.crack_map(14)


def test_first_layers_and_plate_temperatures():
    """The laser on the loop of its toolpath during the first layers, at the speed of the
    coupon; the plate that heats up and then cools as the wall grows."""
    for n in dc.LOGS:
        c, first = dc.COUPONS[n], dc.first_layers(n)
        t, x, y, on = first["path"].T
        assert first["rises"].shape == (len(dc.THERMOCOUPLES[n]), len(t))
        assert x.min() > -42 and x.max() < 42 and y.min() > -42 and y.max() < 1
        lit = (on[1:] == 1) & (on[:-1] == 1)
        speed = np.hypot(np.diff(x), np.diff(y))[lit] / np.diff(t)[lit]
        assert np.median(speed) == pytest.approx(c.speed, rel=0.02)
        ends, plate = dc.plate_temperatures(n)
        assert len(ends) == c.layers + 1 and ends[0] == 0
        assert np.diff(ends) == pytest.approx(dc.period(n), abs=0.02)
        mean = np.nanmean(plate, axis=0)
        assert 25 < mean[0] < 45 and mean.max() > 150 and mean[-1] < mean.max() - 25
    with pytest.raises(ValueError, match="logs with thermocouples"):
        dc.first_layers(7)


class _Reply(io.BytesIO):
    def __init__(self, data: bytes, status: int, headers: dict):
        super().__init__(data)
        self.status, self.headers = status, headers


def test_members_read_out_of_the_archive(monkeypatch, tmp_path):
    """The toolpath, the tomography and the log of a coupon read by ranges out of an archive
    that also holds others, never asked whole; kept while they are right; a member whose sum is
    not that of the record refused, and a server that ignores the ranges."""
    c = dc.COUPONS[10]
    small = {**c.__dict__, "voxels": (7, 5, 11)}
    grey = np.random.default_rng(0).integers(0, 9, 385).astype("<u2").tobytes()
    members = {"Path planning/Cc_10.aml": b"<xml/>" * 9, "Testing/Cc_10.raw": grey,
               "Process data/Cc_coupon_10.hdf5": b"a log" * 1000}  # fmt: skip
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zipped:
        zipped.writestr("Raw/other.bin", np.random.default_rng(1).bytes(6 << 20))
        for name, data in members.items():
            zipped.writestr(f"Raw/CC-Coupons-AIMEN/{name}", data)
    whole, asked, ranges = out.getvalue(), [], [True]

    def urlopen(request, timeout):
        assert request.full_url == dc.URL.format(dc.ARCHIVE)
        assert "morphoGen" in request.get_header("User-agent")
        span = request.get_header("Range")
        if span is None or not ranges[0]:
            return _Reply(whole, 200, {})
        start, stop = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", span).groups())
        stop = min(stop, len(whole) - 1)
        asked.append(stop - start + 1)
        span = {"Content-Range": f"bytes {start}-{stop}/{len(whole)}"}
        return _Reply(whole[start : stop + 1], 206, span)

    sums = [hashlib.sha256(data).hexdigest() for data in members.values()]
    monkeypatch.setattr(alsi_foam.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr("time.sleep", lambda _: None)
    monkeypatch.setattr(dc, "ARCHIVE_SIZE", len(whole))
    monkeypatch.setitem(dc.COUPONS, 10, dc.Coupon(**{**small, "path_sum": sums[0],
                                                     "scan_sum": sums[1]}))  # fmt: skip
    monkeypatch.setitem(dc.LOGS, 10, sums[2])
    paths = dc.fetch(tmp_path, 10, logs=True)[10]
    assert [paths[k].read_bytes() for k in ("path", "scan", "log")] == list(members.values())
    assert sum(asked) < 0.5 * len(whole)
    view, voxel = dc.scan(tmp_path, 10)
    assert view.shape == (7, 5, 11) and voxel == 0.1
    assert view[3, 2, 6] == np.frombuffer(grey, "<u2")[6 * 35 + 2 * 7 + 3]
    count = len(asked)
    assert set(dc.fetch(tmp_path, [10], scans=False)[10]) == {"path"} and len(asked) == count
    paths["log"].write_bytes(b"changed")
    monkeypatch.setitem(dc.LOGS, 10, "0" * 64)
    with pytest.raises(OSError, match="SHA-256"):
        dc.fetch(tmp_path, 10, logs=True)
    ranges[0] = False
    with pytest.raises(alsi_foam.RangesRefused):
        dc.fetch(tmp_path, 10, logs=True)


def test_a_log_read_and_reduced(tmp_path):
    """A log of the form of the record: its times counted from the first instant of the laser,
    a thermocouple that loses contact, the medians over the steps and over the layers."""
    h5py = pytest.importorskip("h5py")
    names = ["process_status", "laser_power", "x", "y", "z", "timestamp"]
    names += [f"thermocouple{k}" for k in range(1, 5)]
    t = np.arange(-30.0, 80.0, 0.05)
    q = np.zeros(len(t), dtype=[(n, "f8") for n in names])
    q["timestamp"], q["process_status"], q["laser_power"] = 1e9 + t, t >= -1e-9, 850.0
    q["x"], q["y"] = 6.0 * t, -t
    for k in range(1, 5):
        q[f"thermocouple{k}"] = 30.0 + k + np.where(t > 0, k * t, 0.0)
    q["thermocouple1"][t > 39.0] = -10272.0
    q["thermocouple2"][::40] += 500.0  # flashes
    with h5py.File(tmp_path / "Cc_coupon_10.hdf5", "w") as f:
        f["data0"] = q
    log = dc.read_log(tmp_path, 10)
    assert log["time"][np.flatnonzero(log["on"])[0]] == 0.0 and log["on"].dtype == bool
    assert np.isnan(log["temperature"][0]).sum() == np.sum(t > 39.0)
    first, whole = dc._digest_log(log, 10, 2)
    assert first.shape == (160, 8) and whole.shape == (73, 5)
    np.testing.assert_allclose(first[20, :4], [10.0, 60.0, -10.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(first[20, 4:], [10.0, 20.0, 30.0, 40.0], atol=0.3)
    assert np.isnan(first[-1, 4]) and np.isfinite(first[-1, 5:]).all()
    np.testing.assert_allclose(whole[0, 1:], [31, 32, 33, 34], atol=0.01)
    np.testing.assert_allclose(whole[1, 1:], 30 + np.arange(1, 5) * 20.8, atol=1.5)
    assert np.isnan(whole[3:]).any(axis=1).all()  # after the end of the log
    with pytest.raises(ValueError, match="logs with"):
        dc.read_log(tmp_path, 1)


def _made_up(tmp_path, monkeypatch):
    """A coupon made up: the D of the record, a wall 2.8 mm thick in a volume tilted against the
    path, with a few flat cracks across the wall on its arc, some through a part of it only."""
    voxel, n = 0.2, 10
    turn = np.linspace(0, np.pi, 260)
    arc = 41.0 * np.column_stack([np.cos(turn), np.sin(turn)])
    line = np.column_stack([np.linspace(-41, 41, 170)[1:-1], np.zeros(168)])
    ring = np.vstack([arc, line])
    monkeypatch.setattr(dc, "loop", lambda directory, coupon: ring)
    shape = (440, 240, 110)
    g = [voxel * (np.arange(s) + 0.5) for s in shape]
    x, y = np.meshgrid(g[0] - 44.0, g[1] - 3.0, indexing="ij")
    angle = 0.02
    px, py = np.cos(angle) * x + np.sin(angle) * y, -np.sin(angle) * x + np.cos(angle) * y
    from scipy.spatial import cKDTree

    fine = np.vstack([a + np.linspace(0, 1, 9)[:-1, None] * (b - a)
                      for a, b in zip(ring, np.roll(ring, -1, axis=0), strict=True)])  # fmt: skip
    away, _ = cKDTree(fine).query(np.column_stack([px.ravel(), py.ravel()]), workers=2)
    away = away.reshape(px.shape)
    solid = np.clip((1.4 - away) / voxel + 0.5, 0, 1)
    volume = np.repeat(solid[:, :, None], shape[2], axis=2)
    # cracks across the wall at places of the arc: (s, z, half height, radii from, to)
    cut = [(20.0, 9.0, 2.0, 39.0, 43.0), (35.0, 12.0, 1.5, 40.6, 43.0),
           (52.0, 8.0, 2.0, 40.3, 41.7),
           (80.0, 13.0, 2.0, 39.0, 41.4), (100.0, 9.0, 1.5, 39.0, 43.0)]  # fmt: skip
    along, radius = 41.0 * np.arctan2(py, px), np.hypot(px, py)

    def within(distance):  # the share of a voxel at a distance inside of a face
        return np.clip(distance / voxel + 0.5, 0, 1)

    for s, z, half, low, high in cut:
        inside = within(0.1 - np.abs(along - s)) * within(radius - low) * within(high - radius)
        k = np.flatnonzero(np.abs(g[2] - z) < half)
        volume[:, :, k] *= 1.0 - 0.9 * inside[:, :, None]
    volume[:, :, :5] = volume[:, :, -5:] = 0.0  # air under and above
    rng = np.random.default_rng(2)
    grey = np.clip(8000 + 24000 * volume + rng.normal(0, 400, shape), 0, 65535).astype("<u2")
    c = dc.COUPONS[n]
    monkeypatch.setitem(dc.COUPONS, n, dc.Coupon(**{**c.__dict__, "voxels": shape, "voxel": voxel}))
    grey.transpose(2, 1, 0).tofile(tmp_path / f"Cc_{n}.raw")
    return n, cut


def test_a_coupon_made_up_measured(tmp_path, monkeypatch):
    """The five cracks cut in a coupon made up, found where they are and as long, with the part
    of the thickness that each goes through, and next to nothing else."""
    n, cut = _made_up(tmp_path, monkeypatch)
    straight, fit = dc.wall(tmp_path, n)
    assert fit.rms < 0.1
    assert np.nanmedian(straight.thickness(core=0.8)) == pytest.approx(2.8, abs=0.06)
    found, false = dc.cracks(straight, n)
    assert len(found) <= 6 and len(false) <= 1
    limits, thickness = dc.depths(straight, n, found)
    assert thickness == pytest.approx(2.8, abs=0.06)
    for s, z, half, low, high in cut:
        k = int(np.argmin(np.hypot(*(found.centres - [s, z]).T)))
        assert np.hypot(*(found.centres[k] - [s, z])) < 0.5
        assert found.lengths[k] == pytest.approx(2 * half, abs=0.8)
        deep = min(high, 42.4) - max(low, 39.6)
        assert np.diff(limits[k])[0] == pytest.approx(deep, abs=0.4), s


@pytest.mark.skipif("MORPHOGEN_DED_COUPONS" not in os.environ, reason="the scans are not here")
@pytest.mark.parametrize("n", sorted(dc.COUPONS))
def test_a_coupon_measured_again(n):
    """The cracks of a coupon found again in its tomography: those shipped, to 0.02 mm."""
    folder = Path(os.environ["MORPHOGEN_DED_COUPONS"])
    if not (folder / f"Cc_{n}.raw").is_file():
        pytest.skip(f"coupon {n} is not here")
    straight, _ = dc.wall(folder, n)
    found, false = dc.cracks(straight, n)
    np.testing.assert_allclose(found.ends, dc.crack_map(n).ends, atol=0.02)
    assert len(false) == dc.MEASURED[n]["false"]
    limits, thickness = dc.depths(straight, n, found)
    np.testing.assert_allclose(limits, dc.crack_depths(n)[0], atol=0.02)
    assert thickness == pytest.approx(dc.MEASURED[n]["thickness"], abs=0.02)
