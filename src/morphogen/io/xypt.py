"""Toolpaths of a laser written as the point-by-point commands of an open machine (``X, Y, P,
T``: the position of the beam, its power and the triggers of the instruments at each period of
the clock), and such commands read back.

It is the format in which NIST publishes the scans of its Additive Manufacturing Metrology
Testbed (the builds and the tracks of AM-Bench, "Overhang Part X4"): no path, no speed, only
where the beam is every 10 µs (100 kHz) and how much power it has there. The path, the speed
and every turn are in it, which is what a simulation of the heat or a camera set beside the
machine needs.

:func:`write_xypt` writes the layers of a :class:`~morphogen.printing.toolpaths.Toolpath`:

* each path at constant speed, one row at its start and one at its end, the power on from the
  first to the last (as NIST writes it); the speed adjusted so that a whole number of periods
  fits in the path (by less than half a period in its duration);
* the beam at full speed over the whole path: it accelerates before its start and brakes
  beyond its end with the power off, and crosses to the next path from rest to rest, within
  ``acceleration`` and ``jump_speed``;
* a corner sharper than ``corner`` degrees is not passed at speed: the path is cut there, the
  beam goes past it, turns with the power off and starts again along the next side, as NIST
  scans the outlines of its parts. Blunter ones are passed, the rows placed at equal lengths
  along the path (a corner between two rows is cut by less than half a step).

``.csv``: rows of four numbers, millimetres and watts, a file per layer
(``name_L0001.csv``...). ``.h5`` or ``.hdf5``: one file, a group ``/XYPT/N`` per layer with
its vectors ``X``, ``Y``, ``P`` and ``T``, the rate and the units as attributes, the layout of
the record of the builds of AM-Bench 2022 (h5py).

:func:`read_xypt` reads both, and a zip archive of the first as NIST distributes them: the
paths (their corners found again within a tolerance), their speeds, their powers and their
times. :func:`xypt_toolpath` makes them a toolpath again: the sides that follow one another
joined, the loops as contours, the straight lines as hatches.
"""

from __future__ import annotations

import io
import itertools
import math
import re
import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from morphogen.io.gcode import SPEEDS, _checked, _paths, _value

#: The suffixes of the files of commands: text, one per layer, and HDF5.
SUFFIXES = (".csv", ".h5", ".hdf5")
#: The rate of the clock of the commands, Hz: a row each 10 µs.
RATE = 1e5
#: The acceleration of the beam, mm/s²: that of the turns in the commands of NIST.
ACCELERATION = 1e6
#: The speed of the beam between two paths, mm/s, when no profile gives a ``jumpspeed``.
JUMP_SPEED = 2000.0
#: The turn above which a path is cut and its corner passed with the power off (degrees).
CORNER = 30.0
#: The decimals of the lengths (mm) and of the powers (W) in the text files.
DECIMALS = 6


def _h5py():
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - depends on the installation
        raise ImportError(
            "XYPT commands in HDF5 need h5py (python -m pip install h5py); or use .csv files"
        ) from exc
    return h5py


# -- writing -------------------------------------------------------------------------------


def _sides(points: np.ndarray, corner: float) -> list[np.ndarray]:
    """A path cut at its corners sharper than ``corner`` degrees; the start of a closed one
    moved to such a corner when it has one."""
    d = np.diff(points, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    limit = math.cos(math.radians(corner)) - 1e-12
    sharp = np.nonzero(np.sum(d[1:] * d[:-1], axis=1) < limit)[0] + 1
    if len(sharp) and np.array_equal(points[0], points[-1]) and d[0] @ d[-1] >= limit:
        points = np.vstack([points[sharp[0] : -1], points[: sharp[0] + 1]])
        sharp = sharp[1:] - sharp[0]
    cuts = [0, *(int(i) for i in sharp), len(points) - 1]
    return [points[a : b + 1] for a, b in itertools.pairwise(cuts)]


def _along(points: np.ndarray, step: float) -> np.ndarray:
    """Points at equal lengths of about ``step`` along a path, its ends among them."""
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    n = max(1, round(s[-1] / step))
    at = np.linspace(0.0, s[-1], n + 1)
    return np.column_stack([np.interp(at, s, points[:, k]) for k in (0, 1)])


def _rest_to_rest(a: np.ndarray, b: np.ndarray, speed: float, acceleration: float, dt: float):
    """The rows of a straight move from rest at ``a`` to rest at ``b`` (excluded and included),
    within a speed and an acceleration, over a whole number of periods."""
    length = float(np.linalg.norm(b - a))
    if length == 0.0:
        return np.empty((0, 2))
    ramp = min(speed, math.sqrt(length * acceleration)) / acceleration
    top = ramp * acceleration
    total = length / top + ramp
    n = math.ceil(total / dt - 1e-9)
    t = np.arange(1, n + 1) * (total / n)
    s = np.where(
        t < ramp,
        0.5 * acceleration * t**2,
        np.where(t <= total - ramp, top * (t - 0.5 * ramp),
                 length - 0.5 * acceleration * np.clip(total - t, 0.0, None) ** 2),
    )  # fmt: skip
    return a + (s / length)[:, None] * (b - a)


def _commands(jobs, dt: float, acceleration: float, corner: float) -> np.ndarray:
    """The rows ``(x, y, power)`` of a layer: ``jobs`` its paths with their speed, their power
    and the speed of the move that reaches them."""
    blocks = []
    rest = None  # where the beam stands
    for points, speed, power, jump in jobs:
        for side in _sides(points, corner):
            lit = _along(side, speed * dt)
            first, last = lit[1] - lit[0], lit[-1] - lit[-2]  # the steps at both ends
            # the run-up from rest and the run-out to rest, over a whole number of periods
            n, m = (max(1, math.ceil(float(np.hypot(*d)) / (acceleration * dt**2) - 1e-6))
                    for d in (first, last))  # fmt: skip
            k = np.arange(n)[:, None]
            before = lit[0] - first * (0.5 * n - 0.5 * k**2 / n)
            k = np.arange(1, m + 1)[:, None]
            after = lit[-1] + last * (k - 0.5 * k**2 / m)
            if rest is not None:
                move = _rest_to_rest(rest, before[0], jump, acceleration, dt)
                blocks.append(np.column_stack([move, np.zeros(len(move))])[:-1])
            blocks.append(np.column_stack([before, np.zeros(n)]))
            blocks.append(np.column_stack([lit, np.full(len(lit), power)]))
            blocks.append(np.column_stack([after, np.zeros(m)]))
            rest = after[-1]
    return np.concatenate(blocks) if blocks else np.empty((0, 3))


def write_xypt(
    path,
    toolpath,
    *,
    speed=None,
    power=None,
    jump_speed=None,
    acceleration: float = ACCELERATION,
    rate: float = RATE,
    corner: float = CORNER,
    trigger: int = 0,
    trigger_rate: float | None = None,
    title: str | None = None,
    metadata: Mapping | None = None,
) -> list[Path]:
    """The commands of a laser toolpath (see the module), in millimetres and watts.

    Parameters
    ----------
    path
        A ``.csv`` file (one per layer, ``_L0001`` and so on added to its name when there are
        several layers) or a ``.h5`` or ``.hdf5`` file for all the layers.
    speed, power, jump_speed
        The speed of the paths (mm/s), their power (W) and the speed of the moves between them:
        a number, or a mapping of the names of the profiles to numbers; by default the
        ``laserspeed``, the ``laserpower`` and the ``jumpspeed`` of the profile of each path
        (:data:`JUMP_SPEED` where it gives none).
    acceleration
        The largest acceleration of the beam, power off (mm/s²).
    rate
        The number of rows per second (Hz).
    corner
        The turn above which a path is cut and its corner passed with the power off (degrees;
        180: no path is cut).
    trigger, trigger_rate
        The integer sent to the instruments (a bit for each) at the start of each path, and
        then along it at this rate (Hz; None: at its start only).
    title, metadata
        A title and values kept as attributes of the HDF5 file (text files hold only numbers).

    Returns
    -------
    list[pathlib.Path]
        The files written.
    """
    from morphogen._version import __version__
    from morphogen.printing.processes import length_unit

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUFFIXES:
        raise ValueError(f"XYPT: written to {', '.join(SUFFIXES)} files, got {path.name!r}")
    if getattr(toolpath, "kind", "") != "laser":
        raise ValueError("XYPT: the commands of a laser; beads are written as G-code")
    speed = _checked(speed, "speed", positive=True)
    power = _checked(power, "power", positive=True)
    jump_speed = _checked(jump_speed, "travel_speed", positive=True)
    for name, value in (("acceleration", acceleration), ("rate", rate), ("corner", corner)):
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"XYPT: {name} must be positive, got {value!r}")
    if trigger != int(trigger) or not 0 <= int(trigger) <= 255:
        raise ValueError(f"XYPT: trigger is an integer from 0 to 255, got {trigger!r}")
    every = 0
    if trigger_rate is not None:
        every = round(rate / float(trigger_rate))
        if every < 1:
            raise ValueError("XYPT: trigger_rate above the rate of the commands")
    factor, dt = length_unit(toolpath.unit) / 1e-3, 1.0 / float(rate)
    if (title or metadata) and suffix == ".csv":
        raise ValueError("XYPT: text files hold only numbers; title and metadata go in .h5")

    layers = []
    for lay in toolpath.layers:
        jobs = []
        for profile, points in _paths(lay, factor, DECIMALS):
            v = _value(speed, profile, toolpath.profiles, SPEEDS["laser"], "speed")
            p = _value(power, profile, toolpath.profiles, "laserpower", "power")
            j = _value(jump_speed, profile, toolpath.profiles, "jumpspeed", "travel_speed")
            jobs.append((points, v, p, j or JUMP_SPEED))
        rows = _commands(jobs, dt, float(acceleration), float(corner))
        fired = np.zeros(len(rows))
        if trigger and len(rows):
            on = rows[:, 2] > 0
            since = np.arange(len(rows))
            starts = on & ~np.r_[False, on[:-1]]
            since = since - np.maximum.accumulate(np.where(starts, since, 0))
            fired[on & ((since % every == 0) if every else starts)] = int(trigger)
        layers.append(np.column_stack([rows, fired]))

    path.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".csv":
        written = []
        for i, rows in enumerate(layers, start=1):
            name = path if len(layers) == 1 else path.with_name(f"{path.stem}_L{i:04d}.csv")
            np.savetxt(name, rows + 0.0, fmt=f"%.{DECIMALS}f", delimiter=", ")
            written.append(name)
        return written
    h5py = _h5py()
    with h5py.File(path, "w") as f:
        f.attrs["Notes"] = str(title or "scan commands")
        f.attrs["software"] = f"morphoGen {__version__}"
        for key, value in (metadata or {}).items():
            f.attrs[str(key)] = str(value)
        f.attrs["layerthickness"] = float(toolpath.layer) * factor
        f.attrs["layerthickness_units"] = "mm"
        units = f.create_group("Calibration")
        units.attrs.update({"X_units": "mm", "Y_units": "mm", "P_units": "W"})
        top = f.create_group("XYPT")
        top.attrs.update({"digital_rate": float(rate), "digital_rate_units": "Hz"})
        for i, rows in enumerate(layers, start=1):
            group = top.create_group(str(i))
            for k, name in enumerate("XYP"):
                group.create_dataset(name, data=rows[:, k], compression="gzip", shuffle=True)
            group.create_dataset(
                "T", data=rows[:, 3].astype(np.uint8), compression="gzip", shuffle=True
            )
    return [path]


# -- reading -------------------------------------------------------------------------------


def _number(name: str) -> int | None:
    """The number at the end of the name of a file or of a group: that of its layer."""
    found = re.search(r"(\d+)$", name)
    return int(found.group(1)) if found else None


def _tables(path: Path, wanted, rate: float | None):
    """The layers of a file, of a folder or of an archive: their name, their number, their rows
    and the rate of their clock."""

    def text(name: str, handle):
        rows = np.loadtxt(handle, delimiter=",", ndmin=2)
        if rows.shape[1] != 4:
            raise ValueError(f"XYPT: {name}: rows of {rows.shape[1]} numbers, not of 4")
        return rows

    if path.is_dir() or path.suffix.lower() == ".zip":
        archive = None if path.is_dir() else zipfile.ZipFile(path)
        try:
            names = [str(p) for p in path.iterdir()] if archive is None else archive.namelist()
            names = sorted(n for n in names if n.lower().endswith(".csv"))
            for name in names:
                stem = Path(name).stem
                if not wanted(stem, _number(stem)):
                    continue
                if archive is None:
                    yield stem, _number(stem), text(name, name), rate or RATE
                else:
                    with archive.open(name) as handle:
                        data = io.StringIO(handle.read().decode("ascii"))
                    yield stem, _number(stem), text(name, data), rate or RATE
        finally:
            if archive is not None:
                archive.close()
        return
    if path.suffix.lower() == ".csv":
        number = _number(path.stem)
        if wanted(path.stem, number):
            yield path.stem, number, text(path.name, path), rate or RATE
        return
    if path.suffix.lower() not in SUFFIXES:
        raise ValueError(f"XYPT: read from {', '.join(SUFFIXES)}, .zip or a folder, got {path}")
    with _h5py().File(path, "r") as f:
        if "XYPT" not in f:
            raise ValueError(f"XYPT: {path.name}: no group XYPT")
        top = f["XYPT"]
        clock = rate or float(np.ravel(top.attrs.get("digital_rate", RATE))[0])
        names = sorted(top, key=lambda n: (_number(n) is None, _number(n) or 0, n))
        for name in names:
            if wanted(name, _number(name)):
                columns = [np.ravel(top[name][k][()]).astype(float) for k in "XYPT"]
                yield name, _number(name), np.column_stack(columns), clock


def _vertices(points: np.ndarray, tolerance: float) -> np.ndarray:
    """The corners of a sampled path: the fewest of its points whose chords stay within
    ``tolerance`` of all the others (Douglas and Peucker)."""
    keep = np.zeros(len(points), dtype=bool)
    keep[[0, -1]] = True
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        chord, d = points[b] - points[a], points[a + 1 : b] - points[a]
        length = float(np.hypot(*chord))
        if length > 0:
            s = np.clip(d @ chord / length**2, 0.0, 1.0)
            d = d - s[:, None] * chord
        away = np.hypot(d[:, 0], d[:, 1])
        i = int(np.argmax(away))
        if away[i] > tolerance:
            keep[a + 1 + i] = True
            stack += [(a, a + 1 + i), (a + 1 + i, b)]
    return points[keep]


def read_xypt(
    path,
    *,
    layers=None,
    rate: float | None = None,
    tolerance: float = 1e-3,
    commands: bool = False,
) -> dict:
    """The paths of a file of commands (``.csv``, ``.h5``), of a folder of ``.csv`` files or of
    a zip archive of them, in millimetres, watts and seconds.

    ``layers``: the layers to read, by their numbers (those at the end of the names of their
    files or groups) or by these names; all by default. ``rate``: the rows per second (that of
    the file, else :data:`RATE`). ``tolerance``: the largest distance (mm) between the rows and
    the corners kept of a path. ``commands``: the rows themselves kept too.

    Returns a mapping: ``unit`` (``"mm"``), ``rate``, ``thickness`` (that of the layers, when
    the file gives it, else None) and ``layers``, each with its ``name``, its ``number``, its
    ``paths`` (``(k, 2)`` arrays: the rows that follow one another at one power, their corners),
    their ``speeds`` (mm/s: those they reach, the 90th percentile of their steps; NIST starts
    some outlines from rest), ``powers`` (W) and ``starts`` (s), the
    ``duration`` of the layer (s), the time with the power on (``lit``, s) and, when asked for,
    its ``commands``, ``(n, 4)``.
    """
    path = Path(path)
    if not (math.isfinite(tolerance) and tolerance > 0):
        raise ValueError(f"XYPT: tolerance must be positive, got {tolerance!r}")
    if rate is not None and not rate > 0:
        raise ValueError(f"XYPT: rate must be positive, got {rate!r}")
    chosen = None
    if layers is not None:
        chosen = {layers} if isinstance(layers, (int, str)) else set(layers)

    def wanted(name, number) -> bool:
        return chosen is None or name in chosen or number in chosen

    out = {"unit": "mm", "rate": rate or RATE, "thickness": None, "layers": []}
    if path.suffix.lower() in (".h5", ".hdf5"):
        with _h5py().File(path, "r") as f:
            for item in (f, *(f[k] for k in f)):
                if "layerthickness" in item.attrs:
                    unit = item.attrs.get("layerthickness_units", "mm")
                    unit = unit.decode() if isinstance(unit, bytes) else str(unit)
                    from morphogen.printing.processes import length_unit

                    value = float(np.ravel(item.attrs["layerthickness"])[0])
                    out["thickness"] = value * length_unit(unit) / 1e-3
    for name, number, rows, clock in _tables(path, wanted, rate):
        out["rate"] = clock
        power = rows[:, 2]
        edges = np.nonzero(np.diff(power))[0] + 1
        layer = {"name": name, "number": number, "paths": [], "speeds": [], "powers": [],
                 "starts": [], "duration": len(rows) / clock,
                 "lit": 0.0}  # fmt: skip
        for a, b in itertools.pairwise([0, *edges.tolist(), len(rows)]):
            if power[a] <= 0 or b - a < 2:
                continue
            points = rows[a:b, :2]
            steps = np.hypot(*np.diff(points, axis=0).T)
            layer["paths"].append(_vertices(points, float(tolerance)))
            layer["speeds"].append(float(np.percentile(steps, 90)) * clock)
            layer["powers"].append(float(power[a]))
            layer["starts"].append(a / clock)
            layer["lit"] += (b - a - 1) / clock
        if commands:
            layer["commands"] = rows
        out["layers"].append(layer)
    if chosen is not None and not out["layers"]:
        raise ValueError(f"XYPT: {path.name}: none of the layers {sorted(map(str, chosen))}")
    return out


def xypt_toolpath(commands: Mapping, layer: float | None = None, *, join: float = 0.01):
    """The toolpath (:class:`~morphogen.printing.toolpaths.Toolpath`, mm) of the commands read
    by :func:`read_xypt`: ``layer`` the thickness of the layers (mm; that of the file by
    default), a layer of number ``N`` having its top at ``N`` times it.

    A path that starts where the previous one ended, within ``join`` (mm), at the same power
    and speed (within 2 %), goes on from it. The closed paths are the contours (in the
    direction in which they are scanned, whichever side of them the solid lies), the straight
    ones that nothing continues the hatches, the others polylines; the profiles ``contour``,
    ``hatch`` and ``polyline`` get the medians of the powers and of the speeds of their
    paths."""
    from morphogen.printing.toolpaths import Toolpath, ToolpathLayer

    thickness = layer if layer is not None else commands.get("thickness")
    if thickness is None or not float(thickness) > 0:
        raise ValueError("XYPT: give the thickness of the layers")
    thickness = float(thickness)
    used: dict[str, list] = {"contour": [], "hatch": [], "polyline": []}
    layers = []
    for i, lay in enumerate(commands["layers"], start=1):
        chains: list[list] = []  # points, speed, power
        for points, speed, power in zip(lay["paths"], lay["speeds"], lay["powers"], strict=True):
            if chains:
                last, v, p = chains[-1]
                follows = float(np.hypot(*(points[0] - last[-1]))) <= join
                closed = len(last) > 3 and float(np.hypot(*(last[-1] - last[0]))) <= join
                if follows and not closed and p == power and abs(v / speed - 1.0) <= 0.02:
                    chains[-1][0] = np.vstack([last, points[1:]])
                    continue
            chains.append([points, speed, power])
        contours, hatches, polylines = [], [], []
        for points, speed, power in chains:
            if len(points) > 3 and float(np.hypot(*(points[-1] - points[0]))) <= join:
                contours.append(points[:-1])
                used["contour"].append((power, speed))
            elif len(points) == 2:
                hatches.append(points)
                used["hatch"].append((power, speed))
            else:
                polylines.append(points)
                used["polyline"].append((power, speed))
        lines = np.array(hatches).reshape(-1, 2, 2)
        d = lines[:, 1] - lines[:, 0]
        z = np.sum((d[:, 0] + 1j * d[:, 1]) ** 2) if len(d) else 0.0  # the mean direction
        number = lay["number"] if lay["number"] is not None else i
        layers.append(
            ToolpathLayer(
                ztop=number * thickness,
                contours=contours,
                hatches=lines,
                polylines=polylines,
                angle=math.degrees(0.5 * float(np.angle(z))) % 180.0 if len(d) else 0.0,
                polyline_profile="polyline",
            )
        )
    profiles = {}
    for name, values in used.items():
        if values:
            p, v = np.median(values, axis=0)
            profiles[name] = {"laserpower": float(p), "laserspeed": float(v)}
    return Toolpath("mm", thickness, layers, profiles, kind="laser")
