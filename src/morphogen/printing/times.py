"""The time that a printer takes to follow a toolpath or a file of G-code: its moves at the
speeds asked for, and the accelerations, the corners, the travels and the retractions that
keep it from them (theory notes, §499).

*Why not the length over the speed.* A nozzle starts and stops: it reaches a speed ``v``
over ``v² / 2a`` and slows down before each corner. On a part of thin walls, whose paths
are short and turn often, the length over the speed is a small part of the time, and the
time sets the electricity of a print and the age of a layer under the next.

*The moves.* :func:`print_time` reads the moves in their order, each a straight line of
the axes X, Y, Z and E (the filament). Its speed is the one asked for, cut so that no axis
passes its own (``M203``); its acceleration that of the printing moves, of the travels or
of the filament alone (``M204 P``, ``T`` and ``R``), cut so that no axis passes its own
(``M201``; that of E only where another axis moves).

*The corners.* Between two moves of directions ``u₁`` and ``u₂`` the machine keeps a speed
at which either

* no axis jumps by more than its *jerk* ``J_i`` (``M205 X Y Z E``), a jump of speed despite
  its name: ``v = min_i J_i / j_i``, ``j_i = |u₁ᵢ - u₂ᵢ|``, or the larger of ``|u₁ᵢ|`` and
  ``|u₂ᵢ|`` for an axis that turns back (it may stop between the two);
* or an arc that leaves the corner by the *deviation* ``d`` (``M205 J``) is followed at the
  acceleration ``a``: ``v² = a d s / (1 - s)``, ``s`` the sine of half the angle between the
  two moves (1 for a straight line).

*The time.* The speeds at the corners are the largest ones that the accelerations allow,
by a pass from the last move to the first and one back: the profile of each move is then a
trapezoid, or a triangle where it is too short to reach its speed.

*Limits.* Firmware looks ahead over some tens of moves only, which costs it time on curves
of very short ones; the heating, the homing and the probing of the bed are not counted, and
:attr:`PrintTime.uncounted` names the commands met that take a time of their own. The
mirrors of a laser scanner follow other laws (:mod:`morphogen.io.xypt`). And the time is that
of the paths given: :func:`~morphogen.printing.toolpaths.toolpath` traces nothing in a wall
thinner than its beads, which a slicer may print with a thinner one."""

from __future__ import annotations

import math
import tempfile
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from morphogen.io.gcode import CHORD, SUFFIXES, _arc, _centre, _words

__all__ = ["MotionLimits", "PrintTime", "print_time"]

#: The commands that wait for the moves before them to end, so that the nozzle stops; those
#: of :data:`UNCOUNTED` do too
WAITS = ("G4", "M0", "M1", "M400")
#: The commands that take a time of their own, which the file does not tell: homing, probing,
#: heating, a pause, a change of filament
UNCOUNTED = ("G28", "G29", "G30", "G34", "M0", "M1", "M109", "M190", "M191", "M600")
#: The kinds of moves whose time is told apart
KINDS = ("printing", "travel", "filament")
#: The axes of a machine
AXES = "XYZE"


@dataclass(frozen=True)
class MotionLimits:
    """The limits of the moves of a printer, in millimetres and seconds: the largest
    ``speed`` and ``acceleration`` of its axes X, Y, Z and E (the filament); the
    acceleration of its ``printing`` moves, of its ``travel`` and of the filament alone
    (``retraction``); at the corners, the largest jump of speed of each axis (``jerk``) or,
    if it is given, the ``deviation`` (mm) of an arc that rounds them.

    The default values are those that the Marlin firmware is delivered with: each printer has
    its own, which its files of G-code usually give (:func:`print_time` reads them there)."""

    speed: tuple[float, float, float, float] = (300.0, 300.0, 5.0, 25.0)
    acceleration: tuple[float, float, float, float] = (3000.0, 3000.0, 100.0, 10000.0)
    printing: float = 3000.0
    travel: float = 3000.0
    retraction: float = 3000.0
    jerk: tuple[float, float, float, float] = (10.0, 10.0, 0.3, 5.0)
    deviation: float | None = None

    def __post_init__(self) -> None:
        for name in ("speed", "acceleration", "jerk"):
            values = tuple(float(v) for v in getattr(self, name))
            if len(values) != 4:
                raise ValueError(f"motion limits: {name}: four values, of the axes X, Y, Z and E")
            object.__setattr__(self, name, values)
        for name in ("printing", "travel", "retraction"):
            object.__setattr__(self, name, float(getattr(self, name)))
        if self.deviation is not None:
            object.__setattr__(self, "deviation", float(self.deviation))
        limits = (*self.speed, *self.acceleration, self.printing, self.travel, self.retraction)
        if not all(math.isfinite(v) and v > 0 for v in limits):
            raise ValueError("motion limits: positive speeds and accelerations")
        corners = self.jerk if self.deviation is None else (self.deviation,)
        if not all(math.isfinite(v) and v >= 0 for v in corners):
            raise ValueError("motion limits: a jerk or a deviation at least 0")


@dataclass(frozen=True)
class PrintTime:
    """The time of a print (:func:`print_time`), in seconds: that of its moves by kind,
    ``printing``, ``travel`` and ``filament`` (the retractions, the filament pushed without
    a move), and its ``dwell``, the pauses written in the file.

    ``steady``: the time of the same moves at the speeds asked for, without accelerations
    nor corners. ``heights`` and ``layers``: the height of each layer (mm) and its time, from
    its first printing move to that of the next layer; what comes before the first one is in
    the first, so that their sum is the ``total``, and a wall that climbs without a stop, a
    spiral, in the one it starts from. ``length`` and ``travelled``: the lengths
    printed and travelled (mm), ``pushed`` that of the filament that the printing moves push.
    ``limits``: those of the machine at the end of the file. ``uncounted``: the commands met
    that take a time of their own which is not known, with their number."""

    printing: float
    travel: float
    filament: float
    dwell: float
    steady: float
    heights: np.ndarray = field(repr=False)
    layers: np.ndarray = field(repr=False)
    length: float
    travelled: float
    pushed: float
    limits: MotionLimits = field(repr=False)
    uncounted: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> float:
        """The time of the print: its moves and its pauses."""
        return self.printing + self.travel + self.filament + self.dwell

    def values(self) -> dict:
        """The times (s) and the lengths (mm) by name, for a table or a file."""
        return {
            "time": self.total,
            "time printing": self.printing,
            "time travelling": self.travel,
            "time of the filament alone": self.filament,
            "time of the pauses": self.dwell,
            "time at the speeds asked for": self.steady,
            "longest layer": float(self.layers.max()) if self.layers.size else 0.0,
            "shortest layer": float(self.layers.min()) if self.layers.size else 0.0,
            "length printed": self.length,
            "length travelled": self.travelled,
            "filament pushed": self.pushed,
        }

    def __str__(self) -> str:
        minutes, seconds = divmod(round(self.total), 60)
        hours, minutes = divmod(minutes, 60)
        text = (f"{hours} h " if hours else "") + f"{minutes} min {seconds} s"
        share = self.printing / self.total if self.total > 0 else 0.0
        out = f"{text} ({share:.0%} printing), {len(self.layers)} layers"
        if self.uncounted:
            names = ", ".join(f"{name} ({n})" for name, n in self.uncounted.items())
            out += f"; without the time of {names}"
        return out


def print_time(source, limits: MotionLimits | None = None, *, tolerance: float = CHORD,
               **options) -> PrintTime:  # fmt: skip
    """The time that a printer takes to follow ``source``: a file of G-code, or a
    :class:`~morphogen.printing.toolpaths.Toolpath`, whose time is that of the G-code that it
    writes with the ``options`` of :func:`~morphogen.io.gcode.write_gcode` (``speed``,
    ``travel_speed``, ``retract``, ``retract_speed``, ``dwell``, the lines ``start``...).

    ``limits``: those of the machine at the start; the commands ``M201``, ``M203``, ``M204`` and
    ``M205`` of the file replace them as it goes, and ``M220 S`` scales the speeds. A move
    written without any speed goes at the largest one of its axes. ``tolerance``: the largest
    distance between an arc and its chords, mm.

    ::

        path = mg.printing.toolpath(part, "mex", order="free")
        time = mg.printing.print_time(path, speed=35.0, travel_speed=120.0,
                                      retract=0.8, retract_speed=35.0)
        print(time)                 # 37 min 20 s (71% printing), 40 layers
        energy = 80.0 * time.total  # J, of a printer that draws 80 W
    """
    limits = MotionLimits() if limits is None else limits
    if not isinstance(limits, MotionLimits):
        raise TypeError("print time: the limits of the machine as MotionLimits")
    if not (math.isfinite(tolerance) and tolerance > 0):
        raise ValueError(f"print time: a positive tolerance, got {tolerance!r}")
    if hasattr(source, "layers") and hasattr(source, "profiles"):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / f"toolpath{SUFFIXES[0]}"
            source.write(file, **options)
            text = file.read_text(encoding="ascii")
    else:
        if options:
            raise TypeError(
                f"print time: {', '.join(sorted(options))}: options of a toolpath, not of a file"
            )
        text = Path(source).read_text(encoding="utf-8", errors="replace")
    moves = _read(text, limits, float(tolerance))
    if not len(moves.length):
        raise ValueError("print time: no move in the G-code")
    return _timed(moves)


# -- the moves ---------------------------------------------------------------------------------


@dataclass
class _Moves:
    """The moves of a file in their order: their ``length`` (that of the filament for one of
    the filament alone), their directions ``unit`` ``(n, 4)`` per unit of this length, their
    ``speed`` and ``acceleration`` within the limits, the speed at the ``corner`` before each
    (0 where the machine stops), the filament ``pushed``, the index of their ``kind`` and of
    their ``layer`` (-1 before the first); the ``heights`` of the layers, their pauses
    ``dwells`` ``(layer, s)``, the ``uncounted`` commands and the last ``limits``."""

    length: np.ndarray
    unit: np.ndarray
    speed: np.ndarray
    acceleration: np.ndarray
    corner: np.ndarray
    pushed: np.ndarray
    kind: np.ndarray
    layer: np.ndarray
    heights: list[float]
    dwells: list[tuple[int, float]]
    uncounted: dict[str, int]
    limits: MotionLimits


def _updated(limits: MotionLimits, code: str, params: dict[str, float],
             scale: float) -> MotionLimits:  # fmt: skip
    """The limits after a command that sets some of them."""
    given = {k: v * scale for k, v in params.items()}
    if code in ("M201", "M203"):
        name = "acceleration" if code == "M201" else "speed"
        old = getattr(limits, name)
        new = tuple(given.get(a, v) for a, v in zip(AXES, old, strict=True))
        return replace(limits, **{name: new})
    if code == "M204":
        both = {} if "S" not in given else {"printing": given["S"], "travel": given["S"]}
        names = {"P": "printing", "T": "travel", "R": "retraction"}
        return replace(limits, **both, **{names[k]: given[k] for k in names if k in given})
    if "J" in given:
        return replace(limits, deviation=given["J"])
    if any(a in given for a in AXES):
        jerk = tuple(given.get(a, v) for a, v in zip(AXES, limits.jerk, strict=True))
        return replace(limits, jerk=jerk, deviation=None)
    return limits


def _read(text: str, limits: MotionLimits, tolerance: float) -> _Moves:
    """The moves of a G-code text (:class:`_Moves`)."""
    pos = np.zeros(4)
    inch, absolute, absolute_e, lit = False, True, True, False
    motion, feed, factor = None, None, 1.0
    layer, heights = -1, []
    steps, feeds, kinds, layers, owners, stops = [], [], [], [], [], []
    used = [limits]  # the limits met, in their order
    dwells, uncounted = [], Counter()
    stop = True  # the machine is at rest

    for number, line in enumerate(text.splitlines(), start=1):
        words = _words(line)
        codes = [(c, v) for c, v in words if c in "GM"]
        # the letters that follow a command M may be its text: only the first one is read
        if words and words[0][0] == "M":
            codes = codes[:1]
        names = [f"{c}{v:g}" for c, v in codes]
        params = {c: v for c, v in words if c not in "GMN"}
        for name in names:
            if name in ("G20", "G21"):
                inch = name == "G20"
            elif name in ("G90", "G91"):
                absolute = absolute_e = name == "G90"
            elif name in ("M82", "M83"):
                absolute_e = name == "M82"
            elif name in ("M3", "M4", "M5"):
                lit = name != "M5" and params.get("S", 1.0) > 0
        scale = 25.4 if inch else 1.0
        first = names[0] if names else ""
        if first in ("M201", "M203", "M204", "M205"):
            limits = _updated(limits, first, params, scale)
            if limits != used[-1]:
                used.append(limits)
            continue
        if first == "M220" and params.get("S", 0.0) > 0:
            factor = params["S"] / 100.0
        if first in UNCOUNTED or first in WAITS:
            stop = True
            if first in UNCOUNTED:
                uncounted[first] += 1
            if first == "G4":
                dwells.append((layer, params.get("S", 0.0) + params.get("P", 0.0) / 1000.0))
            continue
        if codes and words[0][0] == "M":
            continue
        if "F" in params and params["F"] > 0:
            feed = params["F"] * scale / 60.0
        if "G92" in names:
            for i, axis in enumerate(AXES):
                if axis in params:
                    pos[i] = params[axis] * scale
            continue
        moves = [name for name in names if name in ("G0", "G1", "G2", "G3")]
        if moves:
            motion = int(moves[-1][1:])
        elif names or motion is None or not any(a in params for a in AXES):
            continue
        target = pos.copy()
        for i, axis in enumerate(AXES):
            if axis in params:
                v = params[axis] * scale
                target[i] = v if (absolute if i < 3 else absolute_e) else pos[i] + v
        if motion in (2, 3):
            try:
                points = _round(pos, target, params, motion == 2, scale, tolerance)
            except ValueError as error:
                raise ValueError(f"print time: line {number}: {error}") from None
        else:
            points = target[None]
        pushed = target[3] - pos[3]
        in_plane = motion in (2, 3) or bool(np.any(target[:2] != pos[:2]))
        prints = motion != 0 and in_plane and (lit or pushed > 0)
        # a wall that climbs as it is printed, a spiral, stays in the layer it starts from
        level = target[2] == pos[2] and layer >= 0 and abs(heights[layer] - target[2]) > 1e-9
        if prints and (layer < 0 or level):
            layer += 1
            heights.append(float(target[2]))
        moving = bool(np.any(points[:, :3] != pos[:3]))
        kind = 0 if prints else 1 if moving else 2
        for point in points:
            step = point - pos
            if np.any(step):
                steps.append(step)
                feeds.append(math.inf if feed is None else feed * factor)
                kinds.append(kind)
                layers.append(layer)
                owners.append(len(used) - 1)
                stops.append(stop)
                stop = False
            pos = point
    return _planned(np.array(steps, dtype=float).reshape(-1, 4), np.array(feeds, dtype=float),
                    np.array(kinds, dtype=int), np.array(layers, dtype=int),
                    np.array(owners, dtype=int), np.array(stops, dtype=bool),
                    used, heights, dwells, dict(uncounted))  # fmt: skip


def _round(pos, target, params, clockwise: bool, scale: float, tolerance: float) -> np.ndarray:
    """The ends of the chords of an arc of the plane XY, the other axes shared between them by
    their lengths."""
    centre = _centre(pos[:2], target[:2], params, clockwise, scale)
    points = np.asarray(_arc(pos[:2], target[:2], centre, clockwise, tolerance), dtype=float)
    legs = np.hypot(*np.diff(np.vstack([pos[:2], points]), axis=0).T)
    share = np.cumsum(legs) / legs.sum()
    return np.column_stack([points, pos[2:] + share[:, None] * (target[2:] - pos[2:])])


def _planned(steps, feeds, kinds, layers, owners, stops, used, heights, dwells,
             uncounted) -> _Moves:  # fmt: skip
    """The speeds, the accelerations and the corners of the moves within the limits."""
    speeds = np.array([m.speed for m in used])[owners]
    axes = np.array([m.acceleration for m in used])[owners]
    main = np.array([(m.printing, m.travel, m.retraction) for m in used])
    jerks = np.array([m.jerk for m in used])[owners]
    deviations = np.array([-1.0 if m.deviation is None else m.deviation for m in used])[owners]

    filament = kinds == 2
    length = np.where(filament, np.abs(steps[:, 3]), np.linalg.norm(steps[:, :3], axis=1))
    unit = steps / length[:, None] if len(steps) else steps
    along = np.abs(unit)
    # the moves that push filament as they travel (a wipe, a prime) are printing ones here
    role = np.where(filament, 2, np.where((kinds == 0) | (steps[:, 3] != 0), 0, 1))
    with np.errstate(divide="ignore"):
        speed = np.minimum(feeds, (speeds / along).min(axis=1, initial=np.inf))
        room = axes / along
        room[filament, 3] = np.inf
        acceleration = np.minimum(main[owners, role], room.min(axis=1, initial=np.inf))

    corner = np.zeros(len(steps))
    if len(steps) > 1:
        a, b = unit[:-1], unit[1:]
        back = a * b < 0
        jump = np.where(back, np.maximum(np.abs(a), np.abs(b)), np.abs(a - b))
        with np.errstate(divide="ignore", invalid="ignore"):
            jerk = np.where(jump > 1e-12, jerks[1:] / jump, np.inf).min(axis=1)
            sine = np.sqrt(np.clip(0.5 * (1.0 + np.sum(a[:, :3] * b[:, :3], axis=1)), 0.0, 1.0))
            arc = np.where(
                sine < 1.0 - 1e-12,
                np.sqrt(acceleration[1:] * np.maximum(deviations[1:], 0.0) * sine / (1.0 - sine)),
                np.inf,
            )
        free = np.where(deviations[1:] >= 0, arc, jerk)
        corner[1:] = np.minimum(free, np.minimum(speed[:-1], speed[1:]))
    corner[stops] = 0.0
    return _Moves(length, unit, speed, acceleration, corner, np.maximum(steps[:, 3], 0.0), kinds,
                  layers, heights, dwells, uncounted, used[-1])  # fmt: skip


# -- the time ----------------------------------------------------------------------------------


def _speeds(length, acceleration, corner) -> np.ndarray:
    """The largest speeds at the starts of the moves, and at the end of the last one (0),
    within those of the corners and the accelerations: a move of length ``L`` changes the
    square of the speed by ``2 a L`` at most."""
    room = (2.0 * acceleration * length).tolist()
    squares = [*(corner**2).tolist(), 0.0]
    for i in range(len(room) - 1, -1, -1):
        squares[i] = min(squares[i], squares[i + 1] + room[i])
    for i in range(len(room)):
        squares[i + 1] = min(squares[i + 1], squares[i] + room[i])
    return np.sqrt(squares)


def _timed(moves: _Moves) -> PrintTime:
    """The time of the moves, each a trapezoid of speed between those of its ends."""
    length, a = moves.length, moves.acceleration
    ends = _speeds(length, a, moves.corner)
    v0, v1 = ends[:-1], ends[1:]
    top = np.minimum(moves.speed, np.sqrt(a * length + 0.5 * (v0**2 + v1**2)))
    ramps = (2.0 * top**2 - v0**2 - v1**2) / (2.0 * a)
    times = (2.0 * top - v0 - v1) / a + np.maximum(length - ramps, 0.0) / top
    count = len(moves.heights)
    of_layer = np.maximum(moves.layer, 0)
    layers = np.bincount(of_layer, weights=times, minlength=count)
    dwell = 0.0
    for layer, seconds in moves.dwells:
        dwell += seconds
        layers[max(layer, 0)] += seconds
    by_kind = np.bincount(moves.kind, weights=times, minlength=3)
    lengths = np.bincount(moves.kind, weights=length, minlength=3)
    return PrintTime(
        printing=float(by_kind[0]),
        travel=float(by_kind[1]),
        filament=float(by_kind[2]),
        dwell=float(dwell),
        steady=float(np.sum(length / moves.speed)) + float(dwell),
        heights=np.array(moves.heights),
        layers=layers[:count] if count else np.empty(0),
        length=float(lengths[0]),
        travelled=float(lengths[1]),
        pushed=float(moves.pushed[moves.kind == 0].sum()),
        limits=moves.limits,
        uncounted=moves.uncounted,
    )
