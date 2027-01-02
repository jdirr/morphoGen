"""The time of a print from its moves (theory notes, §499): closed forms of one move and of a
corner, the largest speeds against a direct computation of their envelope, the limits that a
file sets, and the time of a toolpath."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.printing.times import MotionLimits, print_time

A = 1000.0


def machine(**changes) -> MotionLimits:
    """A machine of one acceleration, whose axes do not limit the moves."""
    given = {"speed": (1e4,) * 4, "acceleration": (1e7,) * 4, "printing": A, "travel": A,
             "retraction": A, "jerk": (0.0,) * 4}  # fmt: skip
    return MotionLimits(**(given | changes))


def timed(tmp_path, text: str, limits: MotionLimits | None = None, **options):
    file = tmp_path / "moves.gcode"
    file.write_text(text, encoding="ascii")
    return print_time(file, limits or machine(), **options)


@pytest.mark.parametrize("length", [0.5, 3.6, 3.61, 40.0])
def test_one_move_from_rest_to_rest(tmp_path, length):
    v = 60.0  # reached over v² / 2a = 1.8 mm
    found = timed(tmp_path, f"M83\nG1 X{length} E1 F{60 * v}\n")
    exact = length / v + v / A if length >= v**2 / A else 2.0 * math.sqrt(length / A)
    assert found.total == pytest.approx(exact, rel=1e-12)
    assert found.printing == found.total and found.steady == pytest.approx(length / v)


def test_a_line_cut_in_pieces_is_one_move(tmp_path):
    whole = timed(tmp_path, "M83\nG1 X30 Y40 E5 F3000\n")
    cuts = "\n".join(f"G1 X{0.3 * k:.4f} Y{0.4 * k:.4f} E.05" for k in range(1, 101))
    for limits in (machine(), machine(deviation=0.01)):
        pieces = timed(tmp_path, f"M83\nG1 F3000\n{cuts}\n", limits)
        assert pieces.total == pytest.approx(whole.total, rel=1e-9)
        assert pieces.length == pytest.approx(50.0)


def corner_time(length, v, through):
    """The time of two equal moves from rest to rest that pass their corner at a speed."""
    ramps = (2 * v**2 - through**2) / (2 * A)
    return 2 * ((2 * v - through) / A + (length - ramps) / v)


@pytest.mark.parametrize(
    ("second", "jerk", "through"),
    [
        ("X20 Y20", (8.0, 8.0, 1.0, 1.0), 8.0),  # a right angle: X stops, Y starts
        ("X20 Y20", (8.0, 5.0, 1.0, 1.0), 5.0),
        ("X0 Y0", (8.0, 8.0, 1.0, 1.0), 8.0),  # straight back: to zero, then away
        ("X32 Y16", (8.0, 8.0, 1.0, 1.0), 10.0),  # 4:3, the jump of Y is 0.8
    ],
)
def test_speed_through_a_corner_by_the_jerk(tmp_path, second, jerk, through):
    text = f"G0 X20 F3000\nG0 {second}\n"
    if second.startswith("X32"):
        text = "G0 X20 F3000\nG0 X32 Y16\n"
    found = timed(tmp_path, text, machine(jerk=jerk))
    # the machine starts and ends at rest: only the corner is passed at a speed
    assert found.total == pytest.approx(corner_time(20.0, 50.0, through), rel=1e-12)


def test_speed_through_a_corner_by_the_deviation(tmp_path):
    s = math.sqrt(0.5)
    for deviation in (0.013, 0.05):
        through = math.sqrt(A * deviation * s / (1 - s))
        found = timed(tmp_path, "G0 X20 F3000\nG0 Y20\n", machine(deviation=deviation))
        assert found.total == pytest.approx(corner_time(20.0, 50.0, through), rel=1e-12)
    # the documentation of Marlin: 0.013 mm at 3000 mm/s² is about 10 mm/s at a right angle
    assert math.sqrt(3000 * 0.013 * s / (1 - s)) == pytest.approx(10.0, rel=0.05)
    # a straight return stops
    back = timed(tmp_path, "G0 X20 F3000\nG0 X0\n", machine(deviation=0.05))
    assert back.total == pytest.approx(corner_time(20.0, 50.0, 0.0), rel=1e-12)


def test_largest_speeds_against_their_envelope(tmp_path):
    """With one acceleration the square of the speed at ``s`` is the smallest of ``c + 2 a
    d(s)`` over the limits ``c`` of the moves and of the corners, at the distances ``d``."""
    rng = np.random.default_rng(3)
    jerk, n = 12.0, 60
    angles = np.cumsum(rng.normal(scale=0.9, size=n))
    lengths = rng.choice([0.05, 0.4, 2.0, 9.0], size=n)
    speeds = rng.choice([20.0, 45.0, 120.0], size=n)
    steps = np.column_stack([np.cos(angles), np.sin(angles)])
    points = np.cumsum(steps * lengths[:, None], axis=0)
    text = "\n".join(
        f"G0 X{x:.12f} Y{y:.12f} F{60 * v}" for (x, y), v in zip(points, speeds, strict=True)
    )
    found = timed(tmp_path, text, machine(jerk=(jerk, jerk, 1.0, 1.0)))

    ends = np.r_[0.0, np.cumsum(lengths)]
    back = steps[:-1] * steps[1:] < 0
    jump = np.where(back, np.maximum(abs(steps[:-1]), abs(steps[1:])), abs(np.diff(steps, axis=0)))
    corners = np.r_[0.0, jerk / jump.max(axis=1), 0.0]
    time = 0.0
    for k in range(n):
        # the speed tends to zero at the two ends only: s = L t² (3 - 2t) makes them smooth
        t = (np.arange(4000) + 0.5) / 4000
        s = ends[k] + lengths[k] * t**2 * (3 - 2 * t)
        weight = lengths[k] * 6 * t * (1 - t) / 4000
        square = np.min(corners**2 + 2 * A * abs(s[:, None] - ends), axis=1)
        outside = np.maximum(np.maximum(ends[:-1] - s[:, None], s[:, None] - ends[1:]), 0.0)
        square = np.minimum(square, np.min(speeds**2 + 2 * A * outside, axis=1))
        time += float(np.sum(weight / np.sqrt(square)))
    assert found.total == pytest.approx(time, rel=1e-5)
    # a path whose corners and ramps count
    assert found.total > 1.2 * found.steady


def test_no_axis_passes_its_own_limits(tmp_path):
    limits = machine(speed=(50.0, 50.0, 5.0, 30.0), acceleration=(600.0, 600.0, 100.0, 10.0))
    plane = timed(tmp_path, "G0 X30 Y40 F60000\n", limits)  # 50 / 0.8 mm/s, 600 / 0.8 mm/s²
    assert plane.total == pytest.approx(50 / 62.5 + 62.5 / 750, rel=1e-12)
    up = timed(tmp_path, "G0 Z10 F60000\n", limits)
    assert up.total == pytest.approx(10 / 5 + 5 / 100, rel=1e-12)
    # the filament alone: its speed is limited, its acceleration is that of the retractions
    back = timed(tmp_path, "M83\nG1 E-3 F60000\n", limits)
    assert back.total == pytest.approx(3 / 30 + 30 / A, rel=1e-12)
    assert (back.filament, back.printing, back.pushed) == (back.total, 0.0, 0.0)
    # with a move of another axis the acceleration of the filament counts: 10 / 0.5
    both = timed(tmp_path, "M83\nG1 X4 E2 F600\n", limits)
    assert both.total == pytest.approx(2 * math.sqrt(4 / 20), rel=1e-12)


def test_limits_set_by_the_file(tmp_path):
    text = (
        "M201 X5000 Y4000 Z200 E2500\nM203 X300 Y200 Z40 E100\nM204 P900 R2500 T4000\n"
        "M205 X8 Y7 Z2 E9\nM205 S0 T0\nG0 X10 F6000\n"
    )
    found = timed(tmp_path, text)
    assert found.limits == MotionLimits(
        speed=(300, 200, 40, 100), acceleration=(5000, 4000, 200, 2500),
        printing=900, travel=4000, retraction=2500, jerk=(8, 7, 2, 9))  # fmt: skip
    assert found.total == pytest.approx(10 / 100 + 100 / 4000, rel=1e-12)
    later = timed(tmp_path, text + "M205 J0.02\nM204 S500\nG0 X0\n")
    assert (later.limits.deviation, later.limits.printing, later.limits.travel) == (
        0.02, 500, 500)  # fmt: skip
    assert later.total - found.total == pytest.approx(2 * math.sqrt(10 / 500), rel=1e-12)
    # the speeds scaled, and inches
    slow = timed(tmp_path, "M220 S50\nG0 X100 F6000\n")
    assert slow.total == pytest.approx(100 / 50 + 50 / A, rel=1e-12)
    inches = timed(tmp_path, "G20\nG0 X1 F60\n")
    assert inches.total == pytest.approx(1 + 25.4 / A, rel=1e-12)


def test_kinds_layers_and_pauses(tmp_path):
    text = """
    G28
    M109 S210 ; heated
    M83
    G0 Z0.2 F600
    G1 X10 E1 F1800
    G1 E-0.8 F2100
    G0 Y10 F7200
    G1 E0.8 F2100
    G1 X0 E1 F1800
    G4 P1500
    G0 Z0.4 F600
    G1 X10 E1 F1800
    M117 G1 X500 is a text
    G4 S2
    """
    found = timed(tmp_path, text)
    ramp = lambda length, v: length / v + v / A  # noqa: E731
    assert found.heights.tolist() == [0.2, 0.4]
    # without jerk the nozzle stops at each corner
    assert found.printing == pytest.approx(3 * ramp(10, 30), rel=1e-12)
    assert found.travel == pytest.approx(2 * ramp(0.2, 10)
                                         + 2 * math.sqrt(10 / A), rel=1e-12)  # fmt: skip
    assert found.filament == pytest.approx(4 * math.sqrt(0.8 / A), rel=1e-12)
    assert (found.dwell, found.length, found.pushed) == (3.5, 30.0, 3.0)
    assert found.travelled == pytest.approx(10.4)
    assert found.layers.sum() == pytest.approx(found.total, rel=1e-12)
    # the pause between two layers and the travel to the second are of the first
    assert found.layers[1] == pytest.approx(ramp(10, 30) + 2, rel=1e-12)
    assert found.uncounted == {"G28": 1, "M109": 1}
    assert str(found) == "0 min 5 s (22% printing), 2 layers; without the time of G28 (1), M109 (1)"
    assert found.values()["time"] == found.total


def test_a_spiral_is_one_layer(tmp_path):
    turns = np.linspace(0, 6 * np.pi, 91)[1:]
    wall = "\n".join(
        f"G1 X{5 * math.cos(a):.5f} Y{5 * math.sin(a):.5f} Z{0.2 + 0.1 * a / np.pi:.5f} E.05"
        for a in turns
    )
    text = f"M83\nG0 X0 Y0 Z0.2 F3000\nG1 X5 E.2 F1800\n{wall}\n"
    found = timed(tmp_path, text + "G1 X0 E.2\n")
    assert found.heights == pytest.approx([0.2, 0.8])
    assert found.layers.sum() == pytest.approx(found.total)


def test_arcs_follow_their_length(tmp_path):
    quarter = timed(tmp_path, "M83\nG1 F600\nG3 X0 Y20 J10 E5\n",
                    machine(jerk=(5.0,) * 4))  # fmt: skip
    assert quarter.length == pytest.approx(math.pi * 10, rel=1e-4)
    assert quarter.total == pytest.approx(math.pi + 10 / A, rel=1e-3)
    radius = timed(tmp_path, "M83\nG1 F600\nG3 X0 Y20 R10 E5\n", machine(jerk=(5.0,) * 4))
    assert radius.total == pytest.approx(quarter.total, rel=1e-9)
    with pytest.raises(ValueError, match="line 2: an arc without"):
        timed(tmp_path, "G1 F600\nG2 X5 Y5 E1\n")
    with pytest.raises(ValueError, match="line 1: the radius"):
        timed(tmp_path, "G2 X50 R5 F600\n")


def test_a_source_that_prints_without_filament(tmp_path):
    found = timed(tmp_path, "G0 X5 F6000\nM3 S200\nG1 X15 F600\nM5\nG1 X20\n")
    assert (found.length, found.travelled) == (10.0, 10.0)


def test_time_of_a_toolpath(tmp_path):
    image = mg.VoxelImage(np.ones((60, 40, 5), dtype=np.uint8), spacing=(0.2, 0.2, 0.2))
    path = mg.printing.toolpath(image, "mex", unit="mm")
    options = {"speed": 35.0, "travel_speed": 120.0, "retract": 0.8, "retract_speed": 35.0,
               "dwell": 2.0}  # fmt: skip
    found = print_time(path, **options)
    file = path.write(tmp_path / "box.gcode", **options)
    assert found.total == print_time(file).total
    assert found.length == pytest.approx(path.length(), rel=1e-3)
    # the travels of the G-code: those of the toolpath, the way to it and the layers climbed
    first = float(np.linalg.norm(path.layers[0].contours[0][0]))
    assert found.travelled == pytest.approx(path.travel() + first + 1.0, rel=1e-3)
    assert len(found.layers) == 5 and found.dwell == 8.0
    assert found.total > found.steady > path.length() / 35.0
    # a part twice as slow to print; a stronger machine prints faster
    assert print_time(path, **(options | {"speed": 17.5})).printing > 1.7 * found.printing
    strong = MotionLimits(
        acceleration=(2e4, 2e4, 2e4, 2e4), printing=2e4, travel=2e4, retraction=2e4
    )
    assert print_time(path, strong, **options).total < found.total


def test_errors(tmp_path):
    with pytest.raises(ValueError, match="no move"):
        timed(tmp_path, "G21\nM104 S200\n")
    with pytest.raises(TypeError, match="options of a toolpath"):
        timed(tmp_path, "G0 X1\n", speed=3.0)
    with pytest.raises(ValueError, match="tolerance"):
        timed(tmp_path, "G0 X1\n", tolerance=0.0)
    with pytest.raises(TypeError, match="MotionLimits"):
        print_time(tmp_path / "moves.gcode", {"printing": 3.0})
    with pytest.raises(ValueError, match="four values"):
        MotionLimits(speed=(1.0, 2.0))
    with pytest.raises(ValueError, match="positive"):
        MotionLimits(printing=0.0)
    with pytest.raises(ValueError, match="at least 0"):
        MotionLimits(deviation=-1.0)
