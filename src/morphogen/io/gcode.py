"""Toolpaths written as G-code, and G-code read back: the moves of a beam or of a nozzle in
the plain G-code of the RepRap and Marlin firmware, which many machines and programs of
additive manufacturing read.

:func:`write_gcode` writes a toolpath (:class:`~morphogen.printing.toolpaths.Toolpath`) in
millimetres (``G21``) and absolute coordinates (``G90``), whatever its unit, after a header
of comments (the version of morphoGen, the kind of the toolpath, its unit, its layers and
the settings written):

* the layers from the bottom up, each reached by a move to its top (``G0 Z``), then its
  contours (closed: back to their first point), its hatches and its polylines, in their
  order; each path reached by a travel (``G0``, nothing printed) and traced by printing
  moves (``G1``), the first at the feed rate ``F`` of its speed (mm/min); a dwell between
  two layers (``G4 P``, in milliseconds) when a time between them is given;
* a beam (powder bed fusion, vat photopolymerization): the source switched on before each
  path and off after it by commands of one's own, ``M3 S{power}`` and ``M5`` by default
  (the laser mode of Marlin), ``{power}`` replaced by the power of the path as it is given:
  in the units that the machine reads, with no conversion;
* beads (material extrusion, directed energy deposition): the axis ``E`` of the filament,
  relative (``M83``, the default) or absolute (``M82``, from ``G92 E0``), the length of
  filament pushed along a move of length ``L`` being ``w h L / A``, the volume of its bead
  (``w`` and ``h`` the width and height of the bead of its profile, ``A`` the cross-section
  of a filament of diameter ``filament``); the filament retracted after each path and
  pushed back before the next when ``retract`` is given. A directed energy deposition of
  wire also switches its source (``source=True``), one of powder has no axis ``E``
  (``extrude=False``).

Numbers are written with a fixed number of decimals, their trailing zeros dropped and
without exponent: the lengths to the power of ten at most a micrometre and a hundredth of
the layer (as the toolpaths of 3MF: 3 decimals for layers of 0.1 mm and more, 4 for 30
µm, 6 for 0.5 µm), the lengths of filament to 10⁻⁵ mm (each the difference of the rounded
sums, so that their sum stays within 10⁻⁵ mm of the exact one), the feed rates to 10⁻³
mm/min. The same toolpath and arguments give the same file. No start or end sequence of a
machine is written (heating, homing): ``start`` and ``end`` add those of one's own.

:func:`read_gcode` reads such files back, and the G-code of other programs: the moves
``G0``, ``G1`` and the arcs ``G2`` and ``G3`` of the plane XY (their centre by ``I`` and
``J`` from their start, or their radius ``R``) cut into chords within a tolerance, the
dwells ``G4``, the units ``G20`` and ``G21``, the modes ``G90`` and ``G91`` (of all the
axes, ``E`` included, as the firmware do) and ``M82`` and ``M83`` (of ``E`` alone), the
positions set by ``G92``, and the commands that switch the source on and off. A move
prints when it moves in the plane and the source is on or the filament is pushed; the
other moves are travels. The printed moves that follow one another make a path, and the
paths at one height a layer. The other commands are skipped (homing among them: the
positions go on from the last ones known).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np

#: The suffixes of G-code files.
SUFFIXES = (".gcode", ".gco", ".nc")
#: The commands that switch a beam on and off by default; ``{power}`` stands for the power
#: of the path.
ON = "M3 S{power}"
OFF = "M5"
#: The diameter of the filament by default, mm.
FILAMENT = 1.75
#: The modes of the axis E and their commands.
EXTRUSION = {"relative": "M83", "absolute": "M82"}
#: The decimals of the lengths of filament (mm), of the feed rates (mm/min) and of the
#: powers.
E_DECIMALS = 5
F_DECIMALS = 3
POWER_DECIMALS = 3
#: The largest distance between an arc and its chords when arcs are read, mm.
CHORD = 1e-3
#: The parameter of the profiles that gives the speed of the paths, by kind of toolpath
#: (mm/s); ``jumpspeed`` gives that of the travels.
SPEEDS = {"laser": "laserspeed", "extrusion": "depositionspeed"}

_WORD = re.compile(r"([A-Z])\s*([-+]?(?:\d+\.?\d*|\.\d+))")
_PAREN = re.compile(r"\([^)]*\)")


# -- writing -------------------------------------------------------------------------------


def _fmt(x, decimals: int) -> str:
    """A number of G-code: ``decimals`` decimals, the trailing zeros dropped, no exponent."""
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"G-code: non-finite number {x!r}")
    text = f"{x:.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _comment(text) -> str:
    """Text of a comment: one line of ASCII."""
    text = " ".join(str(text).split()).replace("µ", "u").replace("μ", "u")
    return text.encode("ascii", "replace").decode("ascii")


def _decimals(layer_mm: float) -> int:
    """The decimals of the lengths in millimetres: those of the power of ten at most a
    micrometre and a hundredth of the layer."""
    step = min(1e-3, layer_mm / 100.0)
    return max(0, -math.floor(math.log10(step) + 1e-9))


def _checked(value, what: str, *, positive: bool):
    """A value given as a number, or as a mapping of the profiles to numbers (speeds,
    powers), checked: positive, or at least zero."""
    if value is None:
        return None
    items = value.items() if isinstance(value, Mapping) else [(None, value)]
    out = {}
    for name, v in items:
        if isinstance(v, bool):
            raise ValueError(f"G-code: {what} must be a number, got {v!r}")
        try:
            number = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"G-code: {what} must be a number, got {v!r}") from None
        if not math.isfinite(number) or number < 0 or (positive and number == 0):
            kind = "positive" if positive else "at least 0"
            raise ValueError(f"G-code: {what} must be {kind}, got {v!r}")
        out[name] = number
    return out if isinstance(value, Mapping) else out[None]


def _template(text, name: str) -> tuple[tuple[str, float], str | None, tuple]:
    """The command of a template of the source (an M code), the letter of its power (None
    when it has none) and its other words."""
    if not isinstance(text, str) or "\n" in text or "\r" in text or ";" in text:
        raise ValueError(f"G-code: {name} must be one command on one line, got {text!r}")
    tokens = text.upper().split()
    head = _WORD.fullmatch(tokens[0]) if tokens else None
    if head is None or head.group(1) != "M":
        raise ValueError(f"G-code: {name} must start with an M code (M3, M106...), got {text!r}")
    letter, words = None, []
    for token in tokens[1:]:
        if token.endswith("{POWER}") and len(token) == 8 and token[0].isalpha():
            letter = token[0]
            continue
        word = _WORD.fullmatch(token)
        if word is None:
            raise ValueError(f"G-code: {name}: a word {token!r} that is not a letter and a number")
        words.append((word.group(1), float(word.group(2))))
    return ("M", float(head.group(2))), letter, tuple(sorted(words))


def _value(
    given, profile: str, profiles: Mapping, parameter: str, what: str, positive: bool = True
) -> float | None:
    """The value of a path of ``profile``: the one given (a number, or a mapping of the
    profiles), else the parameter of its profile; an error when neither gives it, None for
    a travel speed."""
    if isinstance(given, Mapping):
        given = given.get(profile)
    if given is None:
        given = (profiles.get(profile) or {}).get(parameter)
        if given is not None:
            given = _checked(given, f"{parameter} of the profile {profile!r}", positive=positive)
    if given is None and what != "travel_speed":
        raise ValueError(
            f"G-code: no {what} for the paths of profile {profile!r}: give {what}, or "
            f"{parameter} in the profiles of the toolpath"
        )
    return given


def _paths(layer, factor: float, decimals: int) -> list[tuple[str, np.ndarray]]:
    """The paths of a layer in their order, in millimetres rounded to ``decimals``: the
    contours closed, the hatches, the polylines; the repeated points dropped and the paths
    of less than two points left out."""
    jobs = [(layer.contour_profile, np.vstack([c, c[:1]]))
            for c in (np.asarray(c, dtype=float).reshape(-1, 2) for c in layer.contours)
            if len(c)]  # fmt: skip
    jobs += [
        (layer.hatch_profile, h) for h in np.asarray(layer.hatches, dtype=float).reshape(-1, 2, 2)
    ]
    jobs += [(layer.polyline_profile, np.asarray(p, dtype=float).reshape(-1, 2))
             for p in layer.polylines]  # fmt: skip
    out = []
    for profile, points in jobs:
        points = np.round(points * factor, decimals) + 0.0
        if not np.all(np.isfinite(points)):
            raise ValueError("G-code: non-finite coordinates in the toolpath")
        keep = np.r_[True, np.any(points[1:] != points[:-1], axis=1)]
        points = points[keep]
        if len(points) >= 2:
            out.append((str(profile), points))
    return out


def write_gcode(
    path,
    toolpath,
    *,
    speed=None,
    travel_speed=None,
    power=None,
    on: str = ON,
    off: str = OFF,
    source: bool | None = None,
    extrude: bool | None = None,
    filament: float = FILAMENT,
    extrusion: str = "relative",
    retract: float = 0.0,
    retract_speed: float | None = None,
    dwell: float | None = None,
    decimals: int | None = None,
    start: str | None = None,
    end: str | None = None,
    title: str | None = None,
    metadata: Mapping | None = None,
) -> Path:
    """A toolpath written as G-code (``.gcode``, ``.gco`` or ``.nc``), in millimetres.

    Parameters
    ----------
    speed
        The speed of the printing moves, mm/s (written as ``F`` in mm/min): a number for
        all the paths, or a mapping of the names of the profiles to numbers; by default
        the ``laserspeed`` (a beam) or the ``depositionspeed`` (beads) of the profile of
        each path. An error when neither gives it.
    travel_speed
        The speed of the travels, mm/s, likewise; by default the ``jumpspeed`` of the
        profile of the next path, else none: the travels are written without ``F``, at the
        rate that the machine gives them.
    power
        The power of the source of each path, which replaces ``{power}`` in ``on``: a
        number, or a mapping of the profiles to numbers, in the units that the machine
        reads (watts, a share of the largest power, 0 to 255...), written as given with no
        conversion; by default the ``laserpower`` of the profile (W).
    on, off
        The commands that switch the source on before each path and off after it (M codes:
        ``M106 S{power}`` and ``M107``, for a machine that reads those).
    source
        Whether the source is switched around the paths (by default for a beam, not for
        beads).
    extrude
        Whether the moves push filament along the axis ``E`` (by default for beads, not
        for a beam).
    filament
        The diameter of the filament, mm.
    extrusion
        ``"relative"`` (``M83``) or ``"absolute"`` (``M82``) lengths of filament.
    retract, retract_speed
        The length of filament drawn back after each path and pushed back before the next,
        mm (0: none), and its speed, mm/s (by default the speed of the path).
    dwell
        The time between two layers, s, written ``G4 P`` in milliseconds (rounded).
    decimals
        The decimals of the lengths in millimetres (by default those of the power of ten
        at most a micrometre and a hundredth of the layer).
    start, end
        Lines of G-code of one's own, written after the settings and at the end (the
        heating, homing and parking of a machine).
    title, metadata
        A title and values written as comments in the header.
    """
    from morphogen._version import __version__
    from morphogen.printing.processes import length_unit

    path = Path(path)
    if path.suffix.lower() not in SUFFIXES:
        raise ValueError(f"G-code: written to {', '.join(SUFFIXES)} files, got {path.name!r}")
    kind = str(getattr(toolpath, "kind", ""))
    if kind not in SPEEDS:
        raise ValueError(f"G-code: a toolpath of kind {', '.join(SPEEDS)}, got {kind!r}")
    source = kind == "laser" if source is None else bool(source)
    extrude = kind == "extrusion" if extrude is None else bool(extrude)
    if not (source or extrude):
        raise ValueError(
            "G-code: with neither the source switched nor filament pushed, nothing tells "
            "the printing moves from the travels"
        )
    speed = _checked(speed, "speed", positive=True)
    travel_speed = _checked(travel_speed, "travel_speed", positive=True)
    power = _checked(power, "power", positive=False)
    filament = _checked(filament, "filament", positive=True)
    retract = _checked(retract, "retract", positive=False)
    retract_speed = _checked(retract_speed, "retract_speed", positive=True)
    dwell = _checked(dwell, "dwell", positive=False)
    if isinstance(retract_speed, Mapping):
        raise ValueError("G-code: retract_speed is one number")
    if extrusion not in EXTRUSION:
        raise ValueError(f"G-code: extrusion is one of {', '.join(EXTRUSION)}, got {extrusion!r}")
    on_key, letter, _ = _template(on, "on")
    off_key, off_letter, off_words = _template(off, "off")
    if off_letter is not None:
        raise ValueError(f"G-code: off has no power, got {off!r}")
    if on_key == off_key and not off_words:
        raise ValueError(
            f"G-code: off of the command of on needs words of its own (M106 S0), got {off!r}"
        )
    if retract and not extrude:
        raise ValueError("G-code: retract draws back filament, without the axis E here")
    factor = length_unit(toolpath.unit) / 1e-3
    layer_mm = float(toolpath.layer) * factor
    if not (math.isfinite(layer_mm) and layer_mm > 0):
        raise ValueError("G-code: the layer thickness must be positive")
    if decimals is None:
        decimals = _decimals(layer_mm)
    elif isinstance(decimals, bool) or int(decimals) != decimals or not 0 <= decimals <= 9:
        raise ValueError(f"G-code: decimals is a whole number from 0 to 9, got {decimals!r}")
    decimals = int(decimals)
    profiles = dict(toolpath.profiles or {})
    area = math.pi * filament**2 / 4.0
    scale_e = 10**E_DECIMALS
    layers = list(toolpath.layers)

    def length(x) -> str:
        return _fmt(x, decimals)

    def feed(v) -> str:
        return _fmt(v * 60.0, F_DECIMALS)

    def e_text(units: int) -> str:
        return _fmt(units / scale_e, E_DECIMALS)

    # the header and the settings
    labels = {"laser": "a beam: contours and hatches",
              "extrusion": "beads: perimeters and infill"}  # fmt: skip
    lines = [f"; G-code of a toolpath, written by morphoGen {__version__}"]
    if title:
        lines.append(f"; title: {_comment(title)}")
    lines += [
        f"; process: {kind} ({labels[kind]})",
        f"; layers: {len(layers)} of {_comment(_fmt(layer_mm, 9))} mm (the toolpath in "
        f"{_comment(toolpath.unit)}, written in mm)",
        "; units: millimetres (G21), absolute coordinates (G90)",
    ]
    if source:
        lines.append(f"; source: on {_comment(on)}, off {_comment(off)}, around each path")
    if extrude:
        lines.append(f"; extrusion: {extrusion} E ({EXTRUSION[extrusion]}), filament of "
                     f"{_fmt(filament, 6)} mm, the beads of the profiles")  # fmt: skip
        if retract:
            lines.append(f"; retraction: {_fmt(retract, E_DECIMALS)} mm")
    if dwell:
        lines.append(f"; dwell between layers: {_fmt(dwell, 6)} s")
    for key, value in dict(metadata or {}).items():
        lines.append(f"; {_comment(key)}: {_comment(value)}")
    lines += ["G21", "G90"]
    if extrude:
        lines.append(EXTRUSION[extrusion])
        if extrusion == "absolute":
            lines.append("G92 E0")
    if start:
        lines += str(start).splitlines()

    retract_units = round(retract * scale_e) if extrude else 0
    exact, units, retracted = 0.0, 0, False  # the filament pushed: exact, written
    jump_known = isinstance(travel_speed, float)
    for k, lay in enumerate(layers):
        z = float(lay.ztop) * factor
        lines.append(f"; layer {k + 1} of {len(layers)}, z = {length(z)}")
        lines.append(f"G0 Z{length(z)}" + (f" F{feed(travel_speed)}" if jump_known else ""))
        for profile, points in _paths(lay, factor, decimals):
            v = _value(speed, profile, profiles, SPEEDS[kind], "speed")
            jump = _value(travel_speed, profile, profiles, "jumpspeed", "travel_speed")
            x, y = points[0]
            lines.append(f"G0 X{length(x)} Y{length(y)}" + (f" F{feed(jump)}" if jump else ""))
            back = retract_speed or v
            if retracted:
                units_back = units if extrusion == "absolute" else retract_units
                lines.append(f"G1 E{e_text(units_back)} F{feed(back)}")
                retracted = False
            if source:
                if letter is None:
                    lines.append(on.strip())
                else:
                    p = _value(power, profile, profiles, "laserpower", "power", positive=False)
                    # the number holds digits, a point and a sign: no escapes of re
                    lines.append(re.sub(r"(?i)\{power\}", _fmt(p, POWER_DECIMALS), on.strip()))
            xs = [length(c) for c in points[1:, 0]]
            ys = [length(c) for c in points[1:, 1]]
            if extrude:
                params = profiles.get(profile) or {}
                if params.get("beadwidth") is None:
                    raise ValueError(
                        f"G-code: the profile {profile!r} gives no beadwidth, which the "
                        "lengths of filament need"
                    )
                width, height = (
                    _checked(params.get(key, layer_mm), f"{key} of the profile {profile!r}",
                             positive=True)
                    for key in ("beadwidth", "beadheight")
                )  # fmt: skip
                bead = width * height / area
                pushed = exact + np.cumsum(np.hypot(*np.diff(points, axis=0).T) * bead)
                totals = np.rint(pushed * scale_e).astype(np.int64)
                exact = float(pushed[-1])
                if extrusion == "absolute":
                    es = [e_text(u) for u in totals]
                else:
                    es = [e_text(u) for u in np.diff(np.r_[units, totals])]
                units = int(totals[-1])
                moves = [f"G1 X{a} Y{b} E{e}" for a, b, e in zip(xs, ys, es, strict=True)]
            else:
                moves = [f"G1 X{a} Y{b}" for a, b in zip(xs, ys, strict=True)]
            moves[0] += f" F{feed(v)}"
            lines += moves
            if source:
                lines.append(off.strip())
            if retract_units:
                drawn = units - retract_units if extrusion == "absolute" else -retract_units
                lines.append(f"G1 E{e_text(drawn)} F{feed(back)}")
                retracted = True
        if dwell and k < len(layers) - 1:
            lines.append(f"G4 P{round(dwell * 1000.0)}")
    if end:
        lines += str(end).splitlines()
    path.write_text("\n".join(lines) + "\n", encoding="ascii", errors="replace", newline="\n")
    return path


# -- reading -------------------------------------------------------------------------------


def _words(line: str) -> list[tuple[str, float]]:
    """The words of a line of G-code (its letter and number), its comments, line number
    and checksum left out."""
    line = _PAREN.sub(" ", line.split(";", 1)[0]).upper()
    line = re.sub(r"^\s*N\s*\d+", " ", line.split("*", 1)[0])
    return [(m.group(1), float(m.group(2))) for m in _WORD.finditer(line)]


def _arc(start, end, centre, clockwise: bool, tolerance: float) -> np.ndarray:
    """The points of an arc of the plane after its start, the last at its end: chords
    within ``tolerance`` of the arc (a spiral when its two radii differ), a whole turn when
    its ends coincide."""
    a, b = start - centre, end - centre
    r0, r1 = math.hypot(*a), math.hypot(*b)
    if max(r0, r1) <= 0:
        return end[None, :]
    t0, t1 = math.atan2(a[1], a[0]), math.atan2(b[1], b[0])
    turn = 2.0 * math.pi
    sweep = -((t0 - t1) % turn) if clockwise else (t1 - t0) % turn
    if sweep == 0.0:
        sweep = -turn if clockwise else turn
    r = max(r0, r1)
    step = 2.0 * math.acos(max(-1.0, 1.0 - tolerance / r))
    n = max(1, math.ceil(abs(sweep) / min(step, 0.5 * math.pi) - 1e-9))
    s = np.arange(1, n + 1) / n
    angle, radius = t0 + sweep * s, r0 + (r1 - r0) * s
    points = centre + radius[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
    points[-1] = end
    return points


def read_gcode(path, *, on: str = ON, off: str = OFF, tolerance: float = CHORD) -> dict:
    """The paths of a G-code file, in millimetres.

    ``on`` and ``off`` are the commands that switch the source on and off (those of
    :func:`write_gcode`, its own by default): a line of the command of ``off`` with its
    words switches it off, another of the command of ``on`` switches it on at the power
    of its word ``{power}`` (off at power 0). ``tolerance`` is the largest distance
    between an arc and its chords, mm.

    Returns a mapping: ``unit`` (``"mm"``); ``layers``, the layers in the order of the
    file, each with its height ``z`` and its ``paths`` (``(k, 2)`` arrays of the points of
    the printed moves that follow one another, the first where the path starts), with the
    length of filament pushed along each path (``extruded``, mm), its speed (``speeds``,
    mm/s, None when no ``F`` was given) and the power of its source (``powers``, None when
    unknown); ``travels``, the moves that print nothing, ``(m, 2, 3)`` (their start and end
    points); ``dwells``, the times of the dwells, s.
    """
    tolerance = float(tolerance)
    if not (math.isfinite(tolerance) and tolerance > 0):
        raise ValueError(f"G-code: tolerance must be positive, got {tolerance!r}")
    on_key, letter, _ = _template(on, "on")
    off_key, _, off_words = _template(off, "off")
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    pos = np.zeros(4)  # x, y, z, e
    inch, absolute, absolute_e = False, True, True
    motion, feed, lit, level = None, None, False, None
    layers, travels, dwells = [], [], []
    current: dict | None = None  # the path being traced

    def finish():
        nonlocal current
        if current is not None:
            layer = layers[-1]
            layer["paths"].append(np.array(current["points"]))
            layer["extruded"].append(current["extruded"])
            layer["speeds"].append(current["speed"])
            layer["powers"].append(current["power"])
            current = None

    for number, line in enumerate(text.splitlines(), start=1):
        words = _words(line)
        if not words:
            continue
        codes = [(c, v) for c, v in words if c in "GM"]
        params = {c: v for c, v in words if c not in "GMNT"}
        gs = [v for c, v in codes if c == "G"]
        ms = [v for c, v in codes if c == "M"]
        for g in gs:
            if g in (20.0, 21.0):
                inch = g == 20.0
            elif g in (90.0, 91.0):
                absolute = absolute_e = g == 90.0
        for m in ms:
            if m in (82.0, 83.0):
                absolute_e = m == 82.0
        scale = 25.4 if inch else 1.0
        if "F" in params:
            feed = params["F"] * scale / 60.0
        if ("M", off_key[1]) in codes and all(params.get(c) == v for c, v in off_words):
            finish()
            lit = False
        elif ("M", on_key[1]) in codes:
            finish()
            level = params.get(letter) if letter else None
            lit = level is None or level > 0
        if 92.0 in gs:
            for i, axis in enumerate("XYZE"):
                if axis in params:
                    pos[i] = params[axis] * scale
            continue
        if 4.0 in gs:
            seconds = params.get("S", 0.0) + params.get("P", 0.0) / 1000.0
            dwells.append(seconds)
            continue
        moves = [g for g in gs if g in (0.0, 1.0, 2.0, 3.0)]
        if moves:
            motion = int(moves[-1])
        elif gs or ms or not any(a in params for a in "XYZE"):
            continue
        if motion is None:
            continue
        target = pos.copy()
        for i, axis in enumerate("XYZ"):
            if axis in params:
                v = params[axis] * scale
                target[i] = v if absolute else pos[i] + v
        if "E" in params:
            v = params["E"] * scale
            target[3] = v if absolute_e else pos[3] + v
        pushed = target[3] - pos[3]
        if motion in (2, 3):
            if "I" in params or "J" in params:
                centre = pos[:2] + scale * np.array([params.get("I", 0.0), params.get("J", 0.0)])
            elif "R" in params:
                chord = target[:2] - pos[:2]
                d = math.hypot(*chord)
                r = params["R"] * scale
                if d == 0 or abs(r) < d / 2 * (1 - 1e-9):
                    raise ValueError(
                        f"{path}: line {number}: the radius {r} of an arc is less than half "
                        "the distance between its ends"
                    )
                h = math.sqrt(max(r * r - d * d / 4, 0.0))
                side = (1.0 if motion == 3 else -1.0) * (1.0 if r > 0 else -1.0)
                centre = (
                    0.5 * (pos[:2] + target[:2]) + side * h * np.array([-chord[1], chord[0]]) / d
                )
            else:
                raise ValueError(f"{path}: line {number}: an arc without I, J or R")
            points = _arc(pos[:2], target[:2], centre, motion == 2, tolerance)
            in_plane = True
        else:
            points = target[None, :2]
            in_plane = bool(np.any(target[:2] != pos[:2]))
        prints = motion != 0 and in_plane and (lit or pushed > 0)
        if prints:
            z = float(target[2])
            if not layers or abs(layers[-1]["z"] - z) > 1e-9:
                finish()
                layers.append({"z": z, "paths": [], "extruded": [], "speeds": [],
                               "powers": []})  # fmt: skip
            if current is None:
                current = {"points": [pos[:2].copy()], "extruded": 0.0, "speed": feed,
                           "power": level if lit else None}  # fmt: skip
            current["points"].extend(np.array(points, dtype=float))
            current["extruded"] += float(pushed)
        else:
            moved = bool(np.any(target[:3] != pos[:3])) or motion in (2, 3)
            if motion == 0 or moved:
                finish()
            if moved:
                travels.append([pos[:3].copy(), target[:3].copy()])
        pos = target
    finish()
    return {"unit": "mm", "layers": layers,
            "travels": np.array(travels, dtype=float).reshape(-1, 2, 3),
            "dwells": dwells}  # fmt: skip
