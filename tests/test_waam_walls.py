"""The welded walls of the open repository (validation.waam_walls): the data shipped, the heat
of a wall calibrated on another, its hardness, and the raw logs read again."""

import io
import json
import zipfile

import numpy as np
import pytest

from morphogen.laser.deposition import CARBON_STEEL, DepositionResult
from morphogen.validation import alsi_foam, waam_walls

#: The efficiency and the support that :func:`calibrate` finds on the wall M1_60 (the case study)
CALIBRATED = (0.7244, 23.05)


@pytest.fixture(scope="module")
def walls():
    return waam_walls.waam_walls()


def test_the_data(walls):
    assert list(walls) == list(waam_walls.LAYER_HEIGHTS)
    for name, wall in walls.items():
        assert len(wall.starts) == waam_walls.LAYERS[wall.steel]
        # the pauses are the dwell and the 4 to 6 s of the torch's way back
        pauses = np.diff(wall.starts) - wall.durations[:-1]
        assert wall.dwell + 3.0 < np.median(pauses) < wall.dwell + 8.0
        assert np.abs(waam_walls.LENGTH / wall.durations - 10.0).max() < 0.5
        assert 1700.0 < wall.powers.mean() < 2100.0
        assert (wall.directions[1:] == -wall.directions[:-1]).all()
        # the log of the temperatures and that of the layers agree at the start of the wall
        np.testing.assert_allclose(wall.temperatures[0], wall.interpass[0], atol=0.2)
        assert (len(wall.hardness) > 0) == (wall.steel == "M1"), name
    assert walls["M1_60"].used == [1, 2] and walls["M1_30"].used == [0, 1, 2]
    # the foot is hard, the body soft (HV0.3)
    for name in ("M1_0", "M1_30", "M1_60", "M1_90", "M1_120", "M1_240"):
        z, hardness = walls[name].heights, walls[name].hardness
        assert 249 <= hardness.max() <= 296 and z[hardness.argmax()] < 4.0
        assert 160 < np.median(hardness[(z > 12) & (z < 35)]) < 190


@pytest.mark.parametrize("name, limit", [("M1_120", 5.0), ("M2_60", 6.0), ("M1_30", 12.0)])
def test_the_heat_of_the_other_walls(walls, name, limit):
    """Calibrated on the wall M1_60, the temperatures between the layers of the others."""
    wall = walls[name]
    result = wall.compute(*CALIBRATED)
    errors = waam_walls.thermal_errors(wall, result)
    assert errors["interpass"] < limit
    assert abs(errors["bias"]) <= errors["interpass"]
    assert abs(result.energy["error"]) < 1e-3 * result.energy["input"]


def test_the_shapes(walls):
    """The measures of the scans: the metal of the wire found, walls thicker the hotter they
    were welded, bounds in order."""
    shapes = waam_walls.wall_shapes()
    assert list(shapes) == list(walls)
    for name, s in shapes.items():
        wall = walls[name]
        metal = s["volume"] / (s["height"] - 3.0) / s["length"] * wall.layer_height
        assert metal == pytest.approx(waam_walls.SECTION, rel=0.11), name
        assert s["height"] == pytest.approx(wall.height, rel=0.05)
        assert waam_walls.LENGTH < s["length"] < waam_walls.LENGTH + 8.0
        for loading in ("tension", "bending"):
            low, high = s[f"{loading}_low"], s[f"{loading}_high"]
            assert low <= high and low == pytest.approx(s["thickness"], rel=0.05), name
            assert high == pytest.approx(s["thickness"], rel=0.05), name
        assert 0.53 < s["share"] < 0.69 and s["coverage"] > 0.94
        heights, widths = waam_walls.wall_widths(name)
        assert (np.diff(heights) == 2.0).all()
        assert widths.mean() == pytest.approx(s["thickness"], rel=0.02)
    for steel in ("M1", "M2"):
        chosen = [n for n in walls if n.startswith(steel)]
        hot = [walls[n].interpass[-1, walls[n].used].mean() for n in chosen]
        thickness = [shapes[n]["thickness"] for n in chosen]
        assert np.corrcoef(hot, thickness)[0, 1] > 0.9
    with pytest.raises(ValueError, match="M3_0"):
        waam_walls.wall_widths("M3_0")


def test_a_scan_is_measured(tmp_path):
    """A wall of 5 mm on a plate, written as an STL file and read again."""
    from morphogen.io import write_stl
    from morphogen.mesh.surface import SurfaceMesh

    def patch(u, v, place):
        a, b = np.meshgrid(u, v, indexing="ij")
        p = np.stack(place(a, b), axis=2)
        a, b, c, d = p[:-1, :-1], p[1:, :-1], p[1:, 1:], p[:-1, 1:]
        return np.concatenate([np.stack(t, axis=2).reshape(-1, 3, 3)
                               for t in ((a, b, c), (a, c, d))])  # fmt: skip

    x, z = np.linspace(-90, 90, 451), np.linspace(0, 40, 101)
    faces = [patch(x, z, lambda a, b: (a, 0 * a - 2.5, b)),
             patch(z, x, lambda a, b: (b, 0 * a + 2.5, a)),
             patch(x[::25], np.linspace(-70, 70, 9), lambda a, b: (a, b, 0 * a))]  # fmt: skip
    points = np.concatenate(faces).reshape(-1, 3)
    path = tmp_path / "M9_0.stl"
    write_stl(path, SurfaceMesh(points, np.arange(len(points)).reshape(-1, 3)))
    measures, profile = waam_walls.measure_scan(path)
    assert measures["thickness"] == pytest.approx(5.0, abs=1e-4)
    np.testing.assert_allclose(profile[:, 1], 5.0, atol=1e-4)
    np.testing.assert_allclose(profile[:3, 0], [4.0, 6.0, 8.0], atol=1e-9)


def test_calibration_finds_what_made_the_data(walls):
    """On temperatures computed with known values, the calibration finds them; a log that
    stops with the last layer is refused."""
    wall = walls["M1_30"]
    made = wall.compute(0.8, 30.0, cell=12.0)
    fields = {k: getattr(wall, k) for k in wall.__dataclass_fields__}
    copy = waam_walls.Wall(**{**fields, "temperatures": made.at(wall.times)})
    assert waam_walls.calibrate(copy, cell=12.0) == pytest.approx((0.8, 30.0), rel=0.01)
    with pytest.raises(ValueError, match="before the plate cools"):
        waam_walls.calibrate(walls["M2_30"])


def test_the_continuous_wall_is_beyond_its_power(walls):
    """Without a dwell, two layers warm the plate of M2 more than all the logged power
    could, without any loss."""
    wall = walls["M2_0"]
    metal = CARBON_STEEL.with_(emissivity=0.0)
    most = wall.compute(1.0, 0.0, convection=0.0, properties=metal).interpass[2]
    assert (wall.interpass[2] > most + 10.0).all()


@pytest.mark.slow
def test_the_hardness_of_a_wall(walls):
    """The published laws alone are far off on the body of the wall; with the grains fitted on
    another wall they are closer than a constant, and the copy of the indents of that wall
    closer still."""
    wall = walls["M1_90"]
    history = waam_walls.section_history(wall, *CALIBRATED)
    error = {}
    for grain in (None, 10.0):
        heights, hardness, phases = waam_walls.hardness_profile(wall, history, grain=grain)
        np.testing.assert_allclose(sum(phases.values()), 1.0, atol=1e-6)
        error[grain] = waam_walls.hardness_error(wall, heights, hardness)[0]
    mean = wall.hardness[wall.heights > 0].mean()
    constant = waam_walls.hardness_error(wall, [0.0, 60.0], [mean, mean])[0]
    copy = waam_walls.hardness_error(wall, *waam_walls.transferred_profile(walls["M1_60"]))[0]
    assert copy < error[10.0] < constant < error[None]
    assert error[10.0] < 20.0 and error[None] > 50.0


def test_errors_of_known_profiles(walls):
    wall = walls["M1_60"]
    up = wall.heights > 0
    mean = wall.hardness[up].mean()
    rms, bias = waam_walls.hardness_error(wall, [0.0, 60.0], [mean + 5.0, mean + 5.0])
    assert bias == pytest.approx(5.0)
    assert rms == pytest.approx(np.hypot(wall.hardness[up].std(), 5.0))
    shifted = DepositionResult(
        wall.times, wall.temperatures + 3.0, np.zeros((3, 3)),
        np.zeros(32, dtype=int), np.zeros(32, dtype=int), np.zeros(1), np.zeros(1),
    )  # fmt: skip
    errors = waam_walls.thermal_errors(wall, shifted)
    assert errors["history"] == pytest.approx(3.0) and errors["rms"] == pytest.approx(3.0)
    # over one layer, a line keeps its values and a wave of one layer is evened out
    z = np.linspace(0.0, 48.0, 481)
    swing = 200.0 + z + 30.0 * np.sin(2.0 * np.pi * z / wall.layer_height)
    even = waam_walls.layer_mean(wall, z, swing)[1]
    inside = (z > wall.layer_height) & (z < 48.0 - wall.layer_height)
    np.testing.assert_allclose(even[inside], 200.0 + z[inside], atol=0.3)
    with pytest.raises(ValueError, match="not measured"):
        waam_walls.transferred_profile(walls["M2_60"])


# -- the raw files, made up ------------------------------------------------------------------


def _log(path):
    """A log of two passes of 185 mm at 10 mm/s, 6 s apart, as the binary legacy files of the
    record, and its times and temperatures."""
    t = np.arange(0.0, 60.0, 0.05)
    y = np.interp(t, [5.0, 23.5, 29.5, 48.0], [-92.5, 92.5, 92.5, -92.5])
    on = ((t >= 5.0) & (t <= 23.5)) | ((t >= 29.5) & (t <= 48.0))
    n = len(t)
    points = np.column_stack([np.zeros(n), y, np.zeros(n)])
    arrays = {"Welding_Voltage": 14.0 * on, "Welding_Current": 130.0 * on,
              **{f"Thermocouple{k}": 20.0 + k * t for k in (1, 2, 3)}}  # fmt: skip
    out = io.BytesIO()
    out.write(b"# vtk DataFile Version 5.1\nvtk output\nBINARY\nDATASET POLYDATA\n")
    out.write(f"POINTS {n} double\n".encode() + points.astype(">f8").tobytes() + b"\n")
    out.write(f"VERTICES {n + 1} {n}\nOFFSETS vtktypeint64\n".encode())
    out.write(np.arange(n + 1).astype(">i8").tobytes() + b"\nCONNECTIVITY vtktypeint64\n")
    out.write(np.arange(n).astype(">i8").tobytes() + f"\nPOINT_DATA {n}\n".encode())
    out.write(b"SCALARS timestamp* double\nLOOKUP_TABLE default\n")
    out.write((1.7e9 + t).astype(">f8").tobytes())
    out.write(f"\nFIELD FieldData {len(arrays) + 1}\nState 1 {n} string\n".encode())
    out.write(b"\xc2ok" * n + b"\n")
    for name, values in arrays.items():
        out.write(f"{name} 1 {n} double\n".encode() + values.astype(">f8").tobytes() + b"\n")
    path.write_bytes(out.getvalue())


def test_read_log(tmp_path):
    _log(tmp_path / "log.vtk")
    log = waam_walls.read_log(tmp_path / "log.vtk")
    assert len(log["layers"]) == 2
    time, y = log["time"], log["position"]
    for (a, b), start, sense in zip(log["layers"], (5.0, 29.5), (1.0, -1.0), strict=True):
        assert time[a] == pytest.approx(start, abs=0.3)
        assert time[b] - time[a] == pytest.approx(18.5, abs=0.5)
        assert np.sign(y[b] - y[a]) == sense
        assert log["power"][a + 5 : b - 5].mean() == pytest.approx(1820.0, rel=1e-3)
    np.testing.assert_allclose(log["temperatures"][:, 1], 20.0 + 2.0 * time, atol=1e-6)
    (tmp_path / "text.vtk").write_text("# vtk DataFile Version 3.0\nx\nASCII\n")
    with pytest.raises(ValueError, match="binary legacy"):
        waam_walls.read_log(tmp_path / "text.vtk")


def test_read_hardness(tmp_path):
    def row(*cells):
        return "<w:tr>" + "".join(f"<w:tc><w:t>{c}</w:t></w:tc>" for c in cells) + "</w:tr>"

    rows = [row("Points", "", "", 1, 2), row("M1-0", 1, "Inf", 210, 249),
            row("", "", "Sup", 180, "-"),
            row("", 2, "Inf", 213, 236)]  # fmt: skip
    space = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    text = f'<w:document xmlns:w="{space}"><w:tbl>{"".join(rows)}</w:tbl></w:document>'
    with zipfile.ZipFile(tmp_path / "report.docx", "w") as report:
        report.writestr("word/document.xml", text)
    assert waam_walls.read_hardness(tmp_path / "report.docx") == {
        ("M1_0", 1, "Inf"): [210.0, 249.0],
        ("M1_0", 1, "Sup"): [180.0],
        ("M1_0", 2, "Inf"): [213.0, 236.0],
    }


def test_fetch(tmp_path, monkeypatch):
    """A member read out of its archive by ranges, kept if its sum is right, refused if not."""
    data = b"a log" * 1000
    archive, member, _ = waam_walls.FILES["M1_0.vtk"]
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as zipped:
        zipped.writestr(f"{archive.removesuffix('.zip')}/{member}", data)
    packed, calls = packed.getvalue(), []

    class Reply(io.BytesIO):
        status, headers = 206, {}

    def urlopen(request, timeout=None):
        calls.append(request.full_url)
        if not request.full_url.endswith("/content"):
            return Reply(json.dumps({"files": [{"key": archive, "size": len(packed)}]}).encode())
        start, stop = (int(v) for v in request.get_header("Range")[6:].split("-"))
        reply = Reply(packed[start : stop + 1])
        reply.headers = {"Content-Range": f"bytes {start}-{stop}/{len(packed)}"}
        return reply

    monkeypatch.setattr(waam_walls.urllib.request, "urlopen", urlopen)
    with pytest.raises(OSError, match="SHA-256"):
        waam_walls.fetch(tmp_path, "M1_0.vtk")
    monkeypatch.setitem(
        waam_walls.FILES, "M1_0.vtk", (archive, member, alsi_foam._digest(data))
    )  # fmt: skip
    assert waam_walls.fetch(tmp_path, "M1_0.vtk")["M1_0.vtk"].read_bytes() == data
    before = len(calls)
    waam_walls.fetch(tmp_path, ["M1_0.vtk"])  # there already
    assert len(calls) == before
    with pytest.raises(ValueError, match="not one of"):
        waam_walls.fetch(tmp_path, "M3_0.vtk")
