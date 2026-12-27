"""Toolpaths as point-by-point commands (morphogen.io.xypt): the power on along the paths only,
at constant speed and for the time that their lengths ask; the beam within its acceleration and
its speed when the power is off; the commands read back to the same paths; the layouts of the
files of NIST."""

from __future__ import annotations

import math
import zipfile

import numpy as np
import pytest

from morphogen.io import read_xypt, write_xypt, xypt_toolpath
from morphogen.printing import Toolpath, ToolpathLayer

SQUARE = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
PROFILES = {
    "contour": {"laserpower": 100.0, "laserspeed": 900.0, "jumpspeed": 3000.0},
    "hatch": {"laserpower": 195.0, "laserspeed": 800.0, "jumpspeed": 3000.0},
}


def hatches(n=9, vertical=False):
    y = np.linspace(0.1, 0.9, n)
    lines = np.array([[[0.1, v], [1.9, v]] if i % 2 == 0 else [[1.9, v], [0.1, v]]
                      for i, v in enumerate(y)])  # fmt: skip
    return lines[:, :, ::-1] * [0.5, 2.0] if vertical else lines


def part(layers=2, **profiles):
    out = [
        ToolpathLayer(ztop=0.02 * (i + 1), contours=[SQUARE], hatches=hatches(vertical=i % 2 == 1))
        for i in range(layers)
    ]
    return Toolpath("mm", 0.02, out, {**PROFILES, **profiles})


def lit_runs(rows):
    on = np.r_[False, rows[:, 2] > 0, False]
    edges = np.nonzero(np.diff(on.astype(int)))[0]
    return [rows[a:b] for a, b in edges.reshape(-1, 2)]


def test_power_along_the_paths_only_at_constant_speed(tmp_path):
    (path,) = write_xypt(tmp_path / "part.csv", part(1))
    rows = np.loadtxt(path, delimiter=",")
    runs = lit_runs(rows)
    assert len(runs) == 4 + 9  # the four sides of the outline, whose corners are cut
    for k, run in enumerate(runs):
        steps = np.linalg.norm(np.diff(run[:, :2], axis=0), axis=1) * 1e5
        speed, power = (900.0, 100.0) if k < 4 else (800.0, 195.0)
        np.testing.assert_allclose(steps, speed, rtol=5e-3)
        assert np.ptp(steps) < 0.25 and np.all(run[:, 2] == power)  # rounded to 10⁻⁶ mm
    for k, run in enumerate(runs[:4]):  # each side from corner to corner
        np.testing.assert_allclose(run[[0, -1], :2], SQUARE[[k, (k + 1) % 4]], atol=1e-6)
    # the energy: that of the lengths, but for the rounding of the durations to a period
    given = 100.0 * 6.0 / 900.0 + 195.0 * 9 * 1.8 / 800.0
    spent = sum(run[0, 2] * (len(run) - 1) * 1e-5 for run in runs)
    assert spent == pytest.approx(given, rel=1e-3)


@pytest.mark.parametrize("acceleration", [1e6, 2.5e5])
def test_beam_within_its_acceleration_and_speed(tmp_path, acceleration):
    tp = part(2)
    tp.layers[0].hatches = np.concatenate([tp.layers[0].hatches, [[[0.5, 0.5], [0.511, 0.5]]]])
    written = write_xypt(tmp_path / "part.csv", tp, acceleration=acceleration)
    assert [p.name for p in written] == ["part_L0001.csv", "part_L0002.csv"]
    for path in written:
        rows = np.loadtxt(path, delimiter=",")
        v = np.diff(rows[:, :2], axis=0) * 1e5
        assert np.linalg.norm(v, axis=1).max() <= 3000.0 * (1 + 1e-3)
        # 10⁻⁶ mm of rounding: up to 2·10⁴ mm/s² in a second difference
        assert np.linalg.norm(np.diff(v, axis=0), axis=1).max() * 1e5 <= acceleration + 3e4
        # at rest at both ends of the layer
        assert np.linalg.norm(v[[0, -1]], axis=1).max() <= acceleration * 1e-5


def test_a_round_outline_is_passed_at_speed(tmp_path):
    t = np.linspace(0.0, 2 * math.pi, 200, endpoint=False)
    circle = np.column_stack([np.cos(t), np.sin(t)])
    tp = Toolpath("mm", 0.02, [ToolpathLayer(0.02, contours=[circle])], PROFILES)
    (path,) = write_xypt(tmp_path / "round.csv", tp)
    (run,) = lit_runs(np.loadtxt(path, delimiter=","))
    length = np.linalg.norm(np.roll(circle, -1, axis=0) - circle, axis=1).sum()
    assert len(run) - 1 == round(length / 900.0 * 1e5)
    np.testing.assert_allclose(run[0], run[-1], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(run[:, :2], axis=1), 1.0, atol=2e-4)
    # read back as one closed contour
    back = xypt_toolpath(read_xypt(path, tolerance=1e-4), 0.02)
    (loop,) = back.layers[0].contours
    assert abs(np.linalg.norm(np.roll(loop, -1, axis=0) - loop, axis=1).sum() - length) < 2e-3
    # nothing is cut with corner=180, not even a square; its rows then cut the corners
    (path,) = write_xypt(tmp_path / "square.csv", part(1), corner=180.0)
    assert len(lit_runs(np.loadtxt(path, delimiter=","))) == 1 + 9
    # an outline that starts on a side goes from corner to corner all the same
    tp.layers[0].contours = [np.vstack([[1.0, 0.0], SQUARE[1:], SQUARE[:1]])]
    (path,) = write_xypt(tmp_path / "side.csv", tp)
    assert len(lit_runs(np.loadtxt(path, delimiter=","))) == 4


@pytest.mark.parametrize("suffix", [".csv", ".h5", ".zip"])
def test_written_and_read_back(tmp_path, suffix):
    if suffix == ".h5":
        pytest.importorskip("h5py")
    tp = part(3)
    if suffix == ".h5":
        (path,) = write_xypt(tmp_path / "part.h5", tp, title="a part", metadata={"plate": 4})
    else:
        write_xypt(tmp_path / "files" / "part.csv", tp)
        path = tmp_path / "files"
        if suffix == ".zip":
            path = tmp_path / "commands.zip"
            with zipfile.ZipFile(path, "w") as archive:
                for file in (tmp_path / "files").iterdir():
                    archive.write(file, f"XYPT Commands/{file.name}")
    read = read_xypt(path, commands=True)
    assert read["rate"] == 1e5 and [lay["number"] for lay in read["layers"]] == [1, 2, 3]
    back = xypt_toolpath(read, None if suffix == ".h5" else 0.02)
    assert back.kind == "laser" and back.layer == pytest.approx(0.02)
    for name in ("contour", "hatch"):
        for key in ("laserpower", "laserspeed"):
            assert back.profiles[name][key] == pytest.approx(PROFILES[name][key], rel=5e-3)
    for a, b, lay in zip(tp.layers, back.layers, read["layers"], strict=True):
        assert b.ztop == pytest.approx(a.ztop)
        np.testing.assert_allclose(b.contours[0], a.contours[0], atol=1e-5)
        np.testing.assert_allclose(b.hatches, a.hatches, atol=1e-5)
        rows = lay["commands"]
        assert lay["duration"] == pytest.approx(len(rows) * 1e-5)
        filling = np.linalg.norm(a.hatches[:, 1] - a.hatches[:, 0], axis=1).sum()
        assert lay["lit"] == pytest.approx(6.0 / 900.0 + filling / 800.0, rel=1e-3)
        assert lay["starts"][0] == pytest.approx(np.argmax(rows[:, 2] > 0) * 1e-5)
    assert [lay.angle for lay in back.layers] == pytest.approx([0.0, 90.0, 0.0], abs=1e-6)
    some = read_xypt(path, layers=[2])
    assert [lay["number"] for lay in some["layers"]] == [2]
    assert "commands" not in some["layers"][0]
    with pytest.raises(ValueError, match="none of the layers"):
        read_xypt(path, layers=[7])


def test_layout_of_the_record_of_nist(tmp_path):
    """The groups, the names and the shapes of the pads of AMB2022-03: vectors (1, n), names
    without a number, no rate; a path of the length of a track."""
    h5py = pytest.importorskip("h5py")
    (path,) = write_xypt(tmp_path / "part.h5", part(1), trigger=4)
    with h5py.File(path) as f:
        assert set(f["XYPT/1"]) == set("XYPT") and f["XYPT/1/T"].dtype == np.uint8
        assert f["XYPT"].attrs["digital_rate"] == 1e5 and f.attrs["layerthickness"] == 0.02
        columns = {k: f[f"XYPT/1/{k}"][()] for k in "XYPT"}
    with h5py.File(tmp_path / "pad.h5", "w") as f:
        for k, v in columns.items():
            f[f"XYPT/Xpad/{k}"] = v[None, :].astype("f4" if k != "T" else "u1")
    pad = read_xypt(tmp_path / "pad.h5")
    assert pad["thickness"] is None
    (layer,) = pad["layers"]
    assert layer["name"] == "Xpad" and layer["number"] is None and len(layer["paths"]) == 13
    assert layer["powers"][-1] == 195.0
    assert layer["speeds"][-1] == pytest.approx(800.0, rel=2e-3)
    with pytest.raises(ValueError, match="thickness"):
        xypt_toolpath(pad)
    assert len(xypt_toolpath(pad, 0.04).layers[0].hatches) == 9
    with h5py.File(tmp_path / "other.h5", "w") as f:
        f["data"] = 1.0
    with pytest.raises(ValueError, match="no group XYPT"):
        read_xypt(tmp_path / "other.h5")


def test_a_path_that_starts_from_rest(tmp_path):
    """As the outlines of some layers of NIST: its speed is the one it reaches."""
    s = np.cumsum(np.r_[0.0, np.minimum(np.arange(299) + 0.5, 90.0) * 1e-4])
    rows = np.column_stack([s, 0 * s, 0 * s + 100.0, 0 * s])
    np.savetxt(tmp_path / "a_L0004.csv", np.vstack([0 * rows[:3], rows, 0 * rows[:2]]),
               delimiter=", ")  # fmt: skip
    (layer,) = read_xypt(tmp_path / "a_L0004.csv")["layers"]
    assert layer["speeds"] == [pytest.approx(900.0)] and layer["starts"] == [3e-5]
    assert layer["number"] == 4


def test_triggers(tmp_path):
    (path,) = write_xypt(tmp_path / "a.csv", part(1), trigger=4)
    rows = np.loadtxt(path, delimiter=",")
    fired = np.nonzero(rows[:, 3])[0]
    assert len(fired) == 13 and set(rows[fired, 3]) == {4.0}
    assert np.all(rows[fired, 2] > 0) and np.all(rows[fired - 1, 2] == 0)
    (path,) = write_xypt(tmp_path / "b.csv", part(1), trigger=2, trigger_rate=1e4)
    rows = np.loadtxt(path, delimiter=",")
    for run in lit_runs(rows):
        assert np.array_equal(np.nonzero(run[:, 3])[0], np.arange(0, len(run), 10))
    assert np.all(rows[rows[:, 2] == 0, 3] == 0)


def test_toolpath_writes_its_commands(tmp_path):
    tp = part(2)
    first = tp.write(tmp_path / "part.csv", speed={"hatch": 400.0}, power=50.0)
    assert first.name == "part_L0001.csv"
    (layer,) = read_xypt(first)["layers"]
    assert set(layer["powers"]) == {50.0}
    assert layer["speeds"][-1] == pytest.approx(400.0, rel=1e-3)
    assert layer["speeds"][0] == pytest.approx(900.0, rel=5e-3)
    micro = Toolpath("µm", 20.0, [ToolpathLayer(20.0, contours=[1e3 * SQUARE])], PROFILES)
    (layer,) = read_xypt(micro.write(tmp_path / "micro.csv"))["layers"]
    assert max(p.max() for p in layer["paths"]) == pytest.approx(2.0)


def test_errors(tmp_path):
    tp = part(1)
    bare = Toolpath("mm", 0.02, tp.layers, {})
    beads = Toolpath("mm", 0.02, tp.layers, PROFILES, kind="extrusion")
    for match, args, kw in (
        ("no speed", (bare,), {"power": 100.0}),
        ("no power", (bare,), {"speed": 100.0}),
        ("commands of a laser", (beads,), {}),
        ("acceleration", (tp,), {"acceleration": 0.0}),
        ("trigger is", (tp,), {"trigger": 300}),
        ("trigger_rate", (tp,), {"trigger": 1, "trigger_rate": 1e7}),
        ("only numbers", (tp,), {"title": "a part"}),
    ):
        with pytest.raises(ValueError, match=match):
            write_xypt(tmp_path / "a.csv", *args, **kw)
    with pytest.raises(ValueError, match="written to"):
        write_xypt(tmp_path / "a.txt", tp)
    with pytest.raises(ValueError, match="mesh"):
        tp.write(tmp_path / "a.csv", mesh=object())
    (tmp_path / "three.csv").write_text("0, 0, 0\n1, 1, 1\n")
    with pytest.raises(ValueError, match="not of 4"):
        read_xypt(tmp_path / "three.csv")
    with pytest.raises(ValueError, match="read from"):
        read_xypt(tmp_path / "a.gcode")
    with pytest.raises(ValueError, match="tolerance"):
        read_xypt(tmp_path / "three.csv", tolerance=0.0)
