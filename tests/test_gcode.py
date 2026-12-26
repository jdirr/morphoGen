"""Toolpaths written as G-code and read back (morphogen.io.gcode): the paths of a beam and
of beads read back to the decimals written, the filament pushed equal to the volume of the
beads, the lengths of other units in millimetres, relative and absolute lengths of
filament, the commands that switch the source, arcs cut into chords within their
tolerance, the units and modes of files of other programs, the turns of continuous
spirals, and the arguments refused."""

import math
from itertools import pairwise

import numpy as np
import pytest

from morphogen.io import read_gcode, write_gcode
from morphogen.io.gcode import SUFFIXES, spiral_turns
from morphogen.printing.toolpaths import Toolpath, ToolpathLayer, toolpath
from test_toolpaths import FFF, LASER, area, solid, tube

#: The cross-section of a filament of 1.75 mm, mm²
FILAMENT = math.pi * 1.75**2 / 4


def expected(layer) -> list[np.ndarray]:
    """The paths of a layer in the order written: its contours closed, its hatches, its
    polylines."""
    paths = [np.vstack([c, c[:1]]) for c in layer.contours]
    return paths + list(layer.hatches) + [np.asarray(p) for p in layer.polylines]


def lines(path) -> list[str]:
    """The lines of a file without their comments."""
    out = [line.split(";")[0].strip() for line in path.read_text().splitlines()]
    return [line for line in out if line]


def length(points) -> float:
    return float(np.hypot(*np.diff(points, axis=0).T).sum())


def test_beam_round_trip(tmp_path):
    """The contours and hatches of a tube read back within half the last decimal written
    (4 decimals of mm for layers of 50 µm), their speeds, powers, travels and dwells."""
    profiles = {"contour": {"laserpower": 150, "laserspeed": 800, "jumpspeed": 3000},
                "hatch": {"laserpower": 200, "laserspeed": 1000}}  # fmt: skip
    tp = toolpath(tube((4.0, 4.0, 0.2), 1.5, 0.8), LASER, profiles=profiles)
    path = tp.write(tmp_path / "tube.gcode", dwell=2.5, title="a tube")
    data = read_gcode(path)
    half = 0.5e-4 + 1e-12
    assert data["unit"] == "mm" and len(data["layers"]) == len(tp.layers) == 4
    starts = []
    for lay, back in zip(tp.layers, data["layers"], strict=True):
        assert back["z"] == pytest.approx(lay.ztop, abs=half)
        paths = expected(lay)
        assert len(back["paths"]) == len(paths) == 2 + len(lay.hatches)
        for a, b in zip(paths, back["paths"], strict=True):
            np.testing.assert_allclose(b, a, atol=half)
        n = len(lay.contours)
        assert back["speeds"] == [800.0] * n + [1000.0] * len(lay.hatches)
        assert back["powers"] == [150.0] * n + [200.0] * len(lay.hatches)
        assert back["extruded"] == [0.0] * len(paths)
        starts += [[*p[0], lay.ztop] for p in back["paths"]]
    # a travel to each layer (along z) and to the start of each path (nothing printed)
    travels = data["travels"]
    to_paths = travels[np.any(travels[:, 0, :2] != travels[:, 1, :2], axis=1)]
    np.testing.assert_allclose(to_paths[:, 1], starts, atol=half)
    assert data["dwells"] == [2.5, 2.5, 2.5]
    # the file: the settings, the source switched around each path, the same file again
    text = lines(path)
    assert text[:2] == ["G21", "G90"] and "M83" not in text and "G4 P2500" in text
    count = sum(len(b["paths"]) for b in data["layers"])
    assert sum(t.startswith("M3 S") for t in text) == sum(t == "M5" for t in text) == count
    assert all(" E" not in t for t in text)
    assert "; title: a tube" in path.read_text()
    assert [t for t in text if t.startswith("G0 Z")] == ["G0 Z0.05", "G0 Z0.1", "G0 Z0.15",
                                                         "G0 Z0.2"]  # fmt: skip
    first = text.index("M3 S150")
    assert text[first - 1].endswith("F180000") and text[first + 1].endswith("F48000")
    again = tp.write(tmp_path / "again.gcode", dwell=2.5, title="a tube")
    assert again.read_bytes() == path.read_bytes()


@pytest.mark.parametrize("order", [None, "ranks", "free"])
def test_travels_read_back(tmp_path, order):
    """The travels of the file, but the first one from the origin, add up to the travel of
    the toolpath."""
    tp = toolpath(tube((4.0, 4.0, 0.2), 1.5, 0.8), LASER, contours=2, order=order)
    travels = read_gcode(tp.write(tmp_path / "tube.gcode", speed=1000, power=200))["travels"]
    moves = np.hypot(*(travels[:, 1, :2] - travels[:, 0, :2]).T)
    count = sum(len(lay.contours) + len(lay.hatches) for lay in tp.layers)
    first = np.hypot(*tp.layers[0].contours[0][0])
    # each end of a move is rounded to 4 decimals
    assert moves.sum() - first == pytest.approx(tp.travel(), abs=2 * count * 0.5e-4 * 2**0.5)


def test_extruded_volume_and_modes_of_e(tmp_path):
    """The filament pushed along each path is the volume of its bead, w h L, over the
    cross-section of the filament, within 10⁻⁵ mm; relative (M83) and absolute (M82)
    lengths give the same paths and the same filament; the retractions push none."""
    tp = toolpath(solid((10.0, 8.0, 0.4)), FFF, infill=0.5)
    bead = 0.45 * 0.2  # the bead of the profiles, mm²
    relative = tp.write(tmp_path / "relative.gcode", speed=40, retract=0.8)
    absolute = tp.write(tmp_path / "absolute.gcode", speed=40, retract=0.8, extrusion="absolute")
    a, b = read_gcode(relative), read_gcode(absolute)
    assert len(a["layers"]) == len(b["layers"]) == 2
    total, read_length = 0.0, 0.0
    for lay, la, lb in zip(tp.layers, a["layers"], b["layers"], strict=True):
        paths = expected(lay)
        assert len(la["paths"]) == len(lb["paths"]) == len(paths)
        for p, q, r in zip(paths, la["paths"], lb["paths"], strict=True):
            np.testing.assert_allclose(q, p, atol=0.5e-3 + 1e-12)  # 3 decimals: layers of 0.2 mm
            np.testing.assert_array_equal(q, r)
        for q, e in zip(la["paths"], la["extruded"], strict=True):
            assert e == pytest.approx(bead * length(q) / FILAMENT, abs=1e-5)
            read_length += length(q)
        np.testing.assert_allclose(la["extruded"], lb["extruded"], atol=1e-9)
        assert la["speeds"] == [40.0] * len(paths) and set(la["powers"]) == {None}
        total += sum(la["extruded"])
    # the sum of the lengths written within 10⁻⁵ mm of the exact sum
    assert total * FILAMENT == pytest.approx(bead * read_length, abs=0.5e-5 * FILAMENT + 1e-9)
    assert total * FILAMENT == pytest.approx(bead * tp.length(), rel=1e-4)
    # the files: M83 and M82 from E = 0, the retractions of 0.8 mm on each travel
    ra, rb = lines(relative), lines(absolute)
    assert ra[:3] == ["G21", "G90", "M83"] and rb[:4] == ["G21", "G90", "M82", "G92 E0"]
    count = sum(len(lay["paths"]) for lay in a["layers"])
    assert sum(t.startswith("G1 E-0.8 ") for t in ra) == count
    assert sum(t.startswith("G1 E0.8 ") for t in ra) == count - 1
    es = [float(t.split(" E")[1].split()[0]) for t in rb if " E" in t]
    drawn = np.diff(es)
    assert np.sum(drawn < 0) == count and np.allclose(drawn[drawn < 0], -0.8)
    assert es[-1] == pytest.approx(total - 0.8, abs=1e-9)  # drawn back at the end
    assert not any(t.startswith(("M3", "M5")) for t in ra)


def hand_made(unit: str, scale: float) -> Toolpath:
    """A layer of 50 µm of a square of 2 mm and two hatches, in ``unit`` (``scale``: units
    per millimetre)."""
    square = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]) * scale
    hatches = np.array([[[0.5, 0.25], [1.5, 0.25]], [[1.5, 0.75], [0.5, 0.75]]]) * scale
    lay = ToolpathLayer(ztop=0.05 * scale, contours=[square], hatches=hatches)
    profiles = {"contour": {"laserspeed": 500.0}, "hatch": {"laserspeed": 900.0}}
    return Toolpath(unit=unit, layer=0.05 * scale, layers=[lay], profiles=profiles)


def test_lengths_written_in_millimetres(tmp_path):
    """A toolpath in micrometres, in metres and in millimetres: the same moves in
    millimetres, read back as the toolpath in millimetres."""
    files = {}
    for unit, scale in (("mm", 1.0), ("um", 1e3), ("m", 1e-3)):
        path = write_gcode(tmp_path / f"{unit}.gcode", hand_made(unit, scale), power=0.5)
        files[unit] = lines(path)
        assert f"the toolpath in {unit}, written in mm" in path.read_text()
        (layer,) = read_gcode(path)["layers"]
        assert layer["z"] == pytest.approx(0.05)
        square, *hatches = layer["paths"]
        np.testing.assert_allclose(square, [[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]], atol=1e-12)
        np.testing.assert_allclose(hatches, [[[0.5, 0.25], [1.5, 0.25]],
                                             [[1.5, 0.75], [0.5, 0.75]]], atol=1e-12)  # fmt: skip
        assert layer["speeds"] == [500.0, 900.0, 900.0]
        assert layer["powers"] == [0.5, 0.5, 0.5]
    assert files["um"] == files["mm"] == files["m"]
    assert "G1 X2 Y0 F30000" in files["mm"] and "G0 X0.5 Y0.25" in files["mm"]


def test_commands_of_the_source(tmp_path):
    """The source switched by commands of one's own, the power replacing ``{power}`` as
    given; the file read with the same commands, and with others that it does not hold."""
    tp = hand_made("mm", 1.0)
    path = write_gcode(tmp_path / "fan.gcode", tp, on="M106 S{power}", off="M107",
                       power={"contour": 100, "hatch": 255})  # fmt: skip
    text = lines(path)
    assert text.count("M106 S100") == 1 and text.count("M106 S255") == 2
    assert text.count("M107") == 3 and not any(t.startswith(("M3", "M5")) for t in text)
    (layer,) = read_gcode(path, on="M106 S{power}", off="M107")["layers"]
    assert layer["powers"] == [100.0, 255.0, 255.0] and len(layer["paths"]) == 3
    # read with M3 and M5, nothing printed: every move a travel
    other = read_gcode(path)
    assert other["layers"] == [] and len(other["travels"]) == 1 + 4 + 2 * 2
    # the power of the profiles (W) by default, on and off of one command
    tp.profiles["contour"]["laserpower"] = 187.5
    tp.profiles["hatch"]["laserpower"] = 200
    path = write_gcode(tmp_path / "same.gcode", tp, on="M106 S{power}", off="M106 S0")
    assert lines(path).count("M106 S187.5") == 1 and lines(path).count("M106 S0") == 3
    (layer,) = read_gcode(path, on="M106 S{power}", off="M106 S0")["layers"]
    assert layer["powers"] == [187.5, 200.0, 200.0]
    # a source without power, the speeds given, the travels at their own speed
    path = write_gcode(tmp_path / "plain.gcode", tp, on="M3", speed={"hatch": 50.0},
                       travel_speed=100.0)  # fmt: skip
    text = lines(path)
    assert text.count("M3") == 3 and "G0 Z0.05 F6000" in text
    assert "G1 X2 Y0 F30000" in text and "G1 X1.5 Y0.25 F3000" in text
    (layer,) = read_gcode(path, on="M3")["layers"]
    assert layer["powers"] == [None] * 3 and layer["speeds"] == [500.0, 50.0, 50.0]
    # beads whose source is switched too (directed energy deposition of wire)
    beads = toolpath(solid((10.0, 8.0, 0.2)), FFF, profiles={"perimeter": {"laserpower": 900}})
    path = beads.write(tmp_path / "ded.gcode", speed=10.0, source=True, power={"infill": 1000})
    (layer,) = read_gcode(path)["layers"]
    assert set(layer["powers"]) == {900.0, 1000.0} and min(layer["extruded"]) > 0


def test_arcs_within_their_tolerance(tmp_path):
    """Arcs by their centre (I, J) and by their radius (R), clockwise and
    counter-clockwise: their points on the circle, their chords within the tolerance of
    it and as few as that allows."""
    path = tmp_path / "arcs.gcode"
    path.write_text(
        "G21\nG90\nM83\n"
        "G0 X10 Y0 Z0.2\n"
        "G3 X10 Y0 I-10 J0 E5 F1200 ; a whole circle of radius 10, counter-clockwise\n"
        "G0 X5 Y0\n"
        "G2 X0 Y-5 I-5 J0 E1 (a quarter of radius 5, clockwise)\n"
        "G0 X0 Y3\n"
        "G3 X-3 Y0 R3 E1\n"
        "G0 X0 Y3\n"
        "G2 X-3 Y0 R-3 E1 ; three quarters of radius 3, clockwise: the larger arc\n"
    )
    tol = 0.01
    (layer,) = read_gcode(path, tolerance=tol)["layers"]
    circle, quarter, by_radius, three_quarters = layer["paths"]
    arcs = ((circle, 10.0, 2 * np.pi), (quarter, 5.0, np.pi / 2), (by_radius, 3.0, np.pi / 2),
            (three_quarters, 3.0, 3 * np.pi / 2))  # fmt: skip
    for points, radius, sweep in arcs:  # all about the origin
        np.testing.assert_allclose(np.hypot(*points.T), radius, atol=1e-9)
        mid = 0.5 * (points[1:] + points[:-1])
        sagitta = radius - np.hypot(*mid.T)
        assert sagitta.max() <= tol and sagitta.max() > tol / 2
        n = math.ceil(sweep / (2 * math.acos(1 - tol / radius)))
        assert len(points) == n + 1
    assert area(circle[:-1]) > 0  # counter-clockwise
    assert np.all(quarter[:, 0] >= -1e-9) and np.all(quarter[:, 1] <= 1e-9)
    assert np.all(by_radius[:, 0] <= 1e-9) and np.all(by_radius[:, 1] >= -1e-9)
    # clockwise from the top round by the right and the bottom: none in the second quadrant
    x, y = three_quarters.T
    assert not np.any((x < -1e-9) & (y > 1e-9))
    assert x.max() == pytest.approx(3.0, abs=tol) and y.min() == pytest.approx(-3.0, abs=tol)


def test_units_modes_and_other_commands(tmp_path):
    """Inches, relative coordinates, positions set by G92, absolute filament, dwells,
    line numbers, checksums and comments; the commands of other kinds skipped."""
    path = tmp_path / "other.gcode"
    path.write_text(
        "; a file of another program\n"
        "M104 S210\nG28\nT0\n"
        "G20 G91\n"  # inches, relative
        "G0 X1 Y1 Z0.01\n"
        "M83\n"
        "G1 X1 E0.1 F60 (1 inch/s)\n"
        "Y1 E0.1\n"  # the motion of the line before
        "G4 P250\nG4 S1\n"
        "G21 G90\nM82\nG92 E0\n"
        "N10 G1 X60 Y50.8 E2*71\n"  # a line number, a checksum
        "G1 E1.5\n"  # a retraction: the path goes on
        "G1 X70 Y50.8 E2.5\n"
        "G0 X0 Y0\n"
        "G1 X10 Y0 E2.5\n"  # no filament pushed: a travel
    )
    data = read_gcode(path)
    (layer,) = data["layers"]
    assert layer["z"] == pytest.approx(0.254)
    (points,) = layer["paths"]
    np.testing.assert_allclose(points, [[25.4, 25.4], [50.8, 25.4], [50.8, 50.8],
                                        [60.0, 50.8], [70.0, 50.8]])  # fmt: skip
    assert layer["extruded"] == [pytest.approx(2 * 2.54 + 2.0 + 1.0)]
    assert layer["speeds"] == [pytest.approx(25.4)]
    assert data["dwells"] == [0.25, 1.0]
    np.testing.assert_allclose(data["travels"], [[[0, 0, 0], [25.4, 25.4, 0.254]],
                                                 [[70, 50.8, 0.254], [0, 0, 0.254]],
                                                 [[0, 0, 0.254], [10, 0, 0.254]]])  # fmt: skip
    bad = tmp_path / "bad.gcode"
    bad.write_text("G0 X0 Y0\nG2 X1 Y1 E1\n")
    with pytest.raises(ValueError, match="without I, J or R"):
        read_gcode(bad)
    bad.write_text("G0 X0 Y0\nG2 X4 Y0 R1 E1\n")
    with pytest.raises(ValueError, match="radius"):
        read_gcode(bad)


def spiral(section, turns: float, pitch: float, shrink: float = 0.0):
    """The points and heights of a spiral over a closed polygon ``section``, climbing by
    ``pitch`` a turn in proportion to the length traced, its section scaled by
    ``1 - shrink`` from one turn to the next."""
    ring = np.vstack([section, section[:1]])
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ring, axis=0).T))]) / length(ring)
    n = len(section)
    k = np.arange(round(turns * n) + 1)
    part = k // n + arc[k % n]
    return ring[k % n] * (1.0 - shrink * part)[:, None], pitch * part


def write_spiral(path, points, heights, *, decimals: int = 6):
    """A spiral as the G-code of a wall printed in one go, its filament the length of the
    path in the plane."""
    e = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    rows = [f"G1 X{x:.{decimals}f} Y{y:.{decimals}f} Z{z:.{decimals}f} E{f:.9f}"
            for (x, y), z, f in zip(points[1:], heights[1:], e[1:], strict=True)]  # fmt: skip
    x, y = points[0]
    start = f"G0 X{x:.{decimals}f} Y{y:.{decimals}f} Z{heights[0]:.{decimals}f}"
    path.write_text("\n".join(["G21", "G90", "M82", "G92 E0", start, "F600", *rows]))
    return path


def test_spirals_read_as_turns(tmp_path):
    """A wall printed in one continuous spiral (each move higher than the last): its turns
    are its layers, one pitch apart, each as long as the section and with its filament,
    around a convex section and around one with a deep notch whose walls face each other;
    the turn left at the end is a last layer."""
    t = 2 * np.pi * (np.arange(90) + 0.5) / 90
    circle = 20.0 * np.column_stack([np.cos(t), np.sin(t)])
    notch = np.array([[0, 0], [30, 0], [30, 20], [18, 20], [18, 4], [12, 4], [12, 20], [0, 20]],
                     dtype=float)  # fmt: skip
    # the notch refined, started in the middle of a side
    ring = np.vstack([notch, notch[:1]])
    fine = np.concatenate([a + np.linspace(0, 1, 7)[:-1, None] * (b - a)
                           for a, b in pairwise(ring)])  # fmt: skip
    for section in (circle, np.roll(fine, -3, axis=0), np.roll(fine, -16, axis=0)):
        points, heights = spiral(section, 5.4, 0.5)
        data = read_gcode(write_spiral(tmp_path / "spiral.gcode", points, heights))
        layers = data["layers"]
        assert len(layers) == 6 and all(len(layer["paths"]) == 1 for layer in layers)
        whole = length(np.vstack([section, section[:1]]))
        for k, layer in enumerate(layers[:5], start=1):
            assert layer["z"] == pytest.approx(0.5 * k, abs=2e-6)
            assert length(layer["paths"][0]) == pytest.approx(whole, abs=1e-4)
            assert layer["extruded"][0] == pytest.approx(whole, abs=1e-4)
            np.testing.assert_allclose(layer["paths"][0][0], section[0], atol=2e-6)
            assert np.all(np.diff(layer["heights"][0]) >= 0)
            assert layer["speeds"] == [10.0]
        assert layers[5]["z"] == pytest.approx(heights[-1], abs=2e-6)
        assert sum(layer["extruded"][0] for layer in layers) == pytest.approx(length(points))


def test_spirals_that_narrow(tmp_path):
    """A spiral whose section shrinks by 1 % a turn still has its turns, each cut where
    the path passes the start of the one before; a ramp that never comes back is one
    layer."""
    t = 2 * np.pi * np.arange(120) / 120
    circle = 20.0 * np.column_stack([np.cos(t), np.sin(t)])
    points, heights = spiral(circle, 8.5, 0.3, shrink=0.01)
    data = read_gcode(write_spiral(tmp_path / "cone.gcode", points, heights))
    z = [layer["z"] for layer in data["layers"]]
    np.testing.assert_allclose(z[:8], 0.3 * np.arange(1, 9), atol=5e-3)
    assert len(z) == 9 and z[-1] == pytest.approx(heights[-1], abs=2e-6)
    ramp = write_spiral(tmp_path / "ramp.gcode", np.column_stack([np.arange(6.0), np.zeros(6)]),
                        0.1 * np.arange(6))  # fmt: skip
    (layer,) = read_gcode(ramp)["layers"]
    assert layer["z"] == pytest.approx(0.5) and len(layer["paths"][0]) == 6
    np.testing.assert_allclose(layer["heights"][0], 0.1 * np.arange(6))


def test_a_climb_between_layers_is_no_spiral(tmp_path):
    """Two square layers traced without a stop, the first move of the second climbing: two
    layers at their heights, as printed; the heights of the points kept."""
    path = tmp_path / "climb.gcode"
    path.write_text(
        "G21 G90\nM83\nG0 X0 Y0 Z0.2\n"
        "G1 X10 Y0 E1\nG1 X10 Y10 E1\nG1 X0 Y10 E1\nG1 X0 Y0 E1\n"
        "G1 X10 Y0 Z0.4 E1\nG1 X10 Y10 E1\nG1 X0 Y10 E1\nG1 X0 Y0 E1\n"
    )
    low, high = read_gcode(path)["layers"]
    assert (low["z"], high["z"]) == (0.2, 0.4)
    assert low["extruded"] == high["extruded"] == [4.0]
    np.testing.assert_allclose(low["heights"][0], [0.2] * 5)
    np.testing.assert_allclose(high["heights"][0], [0.2, 0.4, 0.4, 0.4, 0.4])
    np.testing.assert_allclose(high["paths"][0], low["paths"][0])


def test_spiral_turns_arguments():
    """The returns of a path to the start of its turns, exact on a circle of three turns
    (nothing starts where the path ends); the arguments refused, and the paths without a
    move."""
    t = 2 * np.pi * np.arange(0, 25) / 8
    points = np.column_stack([np.cos(t), np.sin(t)])
    cuts = spiral_turns(points, t)
    assert [i + s for i, s in cuts] == pytest.approx([8.0, 16.0])
    assert spiral_turns(points[:6], t[:6]) == []
    assert spiral_turns(np.zeros((3, 2)), np.arange(3)) == []
    with pytest.raises(ValueError, match="a height for each point"):
        spiral_turns(points, t[:-1])
    with pytest.raises(ValueError, match="reach"):
        spiral_turns(points, t, reach=0)


def test_arguments_refused(tmp_path):
    tp = hand_made("mm", 1.0)
    beads = toolpath(solid((4.0, 4.0, 0.2)), FFF)
    out = tmp_path / "out.gcode"
    for options, message in (({"speed": -5.0}, "speed must be positive"),
                             ({"speed": {"hatch": 0.0}}, "speed must be positive"),
                             ({"travel_speed": -1.0}, "travel_speed must be positive"),
                             ({"power": -1.0}, "power must be at least 0"),
                             ({"dwell": -1.0}, "dwell"),
                             ({"retract": 1.0}, "retract"),
                             ({"decimals": 2.5}, "decimals"),
                             ({"on": "M3 S{power}\nG28"}, "one line"),
                             ({"on": "G1 S{power}"}, "M code"),
                             ({"off": "M5 S{power}"}, "off has no power"),
                             ({"off": "M3"}, "words of its own"),
                             ({"source": False}, "nothing tells")):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            write_gcode(out, tp, **{"power": 1.0, **options})
    with pytest.raises(ValueError, match="no power"):
        write_gcode(out, tp)
    for options, message in (({"filament": 0.0}, "filament must be positive"),
                             ({"extrusion": "both"}, "extrusion"),
                             ({"retract": -0.5}, "retract must be at least 0"),
                             ({"retract_speed": -1.0}, "retract_speed")):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            write_gcode(out, beads, speed=20.0, **options)
    with pytest.raises(ValueError, match="no speed"):
        write_gcode(out, beads)
    beads.profiles["infill"]["beadwidth"] = -0.45
    with pytest.raises(ValueError, match="beadwidth of the profile 'infill' must be positive"):
        write_gcode(out, beads, speed=20.0)
    beads.profiles["infill"]["beadwidth"] = 0.45
    tp.profiles["hatch"]["laserspeed"] = -900.0
    with pytest.raises(ValueError, match="laserspeed of the profile 'hatch' must be positive"):
        write_gcode(out, tp, power=1.0)
    # the suffixes
    assert set(SUFFIXES) == {".gcode", ".gco", ".nc"}
    with pytest.raises(ValueError, match=r"\.gcode"):
        write_gcode(tmp_path / "out.txt", beads, speed=20.0)
    with pytest.raises(ValueError, match=r"\.3mf or G-code"):
        beads.write(tmp_path / "out.stl", speed=20.0)
    with pytest.raises(ValueError, match="options of G-code"):
        beads.write(tmp_path / "out.3mf", speed=20.0)
    with pytest.raises(ValueError, match="mesh"):
        beads.write(tmp_path / "out.gcode", mesh=object(), speed=20.0)
    assert beads.write(tmp_path / "out.NC", speed=20.0).exists()
    with pytest.raises(ValueError, match="tolerance"):
        read_gcode(tmp_path / "out.NC", tolerance=0.0)
