"""Toolpaths of metal deposition in AutomationML, the plant engineering format of IEC 62714,
as the planners of directed energy deposition write them.

AutomationML stores a hierarchy of elements in the XML of CAEX (IEC 62424). The files read
here hold one element per layer, its tracks and the points of each track, whatever stands
above them::

    InternalElement "Layer1"                      (LayerSystemUnitClass)
        InternalElement "Layer Process Parameters"
            Attribute "Dwell Time", "Travel Velocity", "Powder Feed Rate"...
        InternalElement "Tracks"
            InternalElement "Track1"              (TrackSystemUnitClass)
                InternalElement "Track Process Parameters"
                    Attribute "Laser Power", "Velocity"...
                InternalElement "Geometry"
                    InternalElement "Point1"      (PointSystemUnitClass)
                        Attribute "X", "Y", "Z", "Rx", "Ry", "Rz"

An element is a layer, a track or a point by its class (``RefBaseSystemUnitPath``) or, where
it has none, by its name followed by a number. Programs write the names of the parameters
each in their way ("Travel Velocity", "Travel velocity"): they are read in lower case. A
parameter keeps the unit written beside it; the lengths, speeds, powers and times that
:func:`read_automationml` returns apart are converted to mm, mm/s, W and s.

The files say what the planner wrote, not what the machine did: some programs leave
placeholders (a speed of 800 mm/s for an arc that runs at 7) or zeros, which are returned
as they stand.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

#: The factors to mm, mm/s, W and s of the units met beside the parameters, in lower case;
#: a parameter with no unit is taken in these.
LENGTHS = {"mm": 1.0, "cm": 10.0, "m": 1e3, "µm": 1e-3, "um": 1e-3, "in": 25.4, "inch": 25.4}
SPEEDS = {"mm/s": 1.0, "mm/min": 1 / 60, "cm/min": 1 / 6, "m/min": 1e3 / 60, "m/s": 1e3}
POWERS = {"w": 1.0, "kw": 1e3}
TIMES = {"s": 1.0, "ms": 1e-3, "min": 60.0}


def _local(tag: str) -> str:
    """The name of an XML tag without its namespace."""
    return tag.rsplit("}", 1)[-1]


def _kind(element) -> str | None:
    """``"layer"``, ``"track"`` or ``"point"``, or None."""
    name = str(element.get("RefBaseSystemUnitPath") or "").rsplit("/", 1)[-1].lower()
    for kind in ("layer", "track", "point"):
        if name == f"{kind}systemunitclass":
            return kind
    if not name:
        match = re.fullmatch(r"(layer|track|point)\s*\d+", str(element.get("Name") or "").lower())
        if match:
            return match.group(1)
    return None


def _value(text: str | None):
    """A value as a number when it is one, otherwise its text (None when empty)."""
    text = (text or "").strip()
    try:
        return float(text)
    except ValueError:
        return text or None


def _attributes(element) -> dict[str, tuple[object, str | None]]:
    """The attributes of an element, ``{name in lower case: (value, unit)}``."""
    out = {}
    for child in element:
        if _local(child.tag) == "Attribute":
            text = next((c.text for c in child if _local(c.tag) == "Value"), None)
            out[str(child.get("Name") or "").strip().lower()] = (_value(text), child.get("Unit"))
    return out


def _elements(element) -> list:
    return [c for c in element if _local(c.tag) in ("InternalElement", "InstanceHierarchy")]


def _parameters(element) -> dict[str, tuple[object, str | None]]:
    """The parameters of a layer, a track or a file: the attributes of the elements below
    it that are not themselves in a layer, a track or a point."""
    out = {}
    for child in _elements(element):
        if _kind(child) is None:
            out.update(_attributes(child))
            out.update(_parameters(child))
    return out


def _below(element, kind: str) -> list:
    """The elements of one kind below an element, in the order of the file, those inside
    another of the same kind left out."""
    out = []
    for child in _elements(element):
        if _kind(child) == kind:
            out.append(child)
        else:
            out.extend(_below(child, kind))
    return out


def _number(parameters: dict, names, units: dict[str, float]) -> float | None:
    """The first of the parameters of these names that is a number, converted."""
    for name in names:
        value, unit = parameters.get(name, (None, None))
        if isinstance(value, float) and math.isfinite(value):
            key = (unit or "").strip().lower()
            if key and key not in units:
                raise ValueError(f"AutomationML: the unit {unit!r} of {name!r} is not one of "
                                 f"{', '.join(units)}")  # fmt: skip
            return value * units.get(key, 1.0)
    return None


def _point(element, path) -> list[float]:
    values = _attributes(element)
    out = []
    for axis in ("x", "y", "z"):
        value = _number(values, [axis], LENGTHS)
        if value is None:
            raise ValueError(
                f"{path}: the point {element.get('Name')!r} has no number {axis.upper()}"
            )
        out.append(value)
    for axis in ("rx", "ry", "rz"):
        value = values.get(axis, (0.0, None))[0]
        out.append(value if isinstance(value, float) else 0.0)
    return out


def read_automationml(path) -> dict:
    """The toolpath of an AutomationML file (``.aml``), in millimetres.

    Returns a mapping laid out as that of :func:`~morphogen.io.gcode.read_gcode`: ``unit``
    (``"mm"``); ``layers``, in the order of the file, each with the height ``z`` of its
    highest point and its ``paths``, one per track (``(k, 2)`` arrays of its points), the
    ``heights`` of their points (``(k,)`` arrays), the ``orientations`` of the tool at them
    (``(k, 3)`` arrays of ``Rx, Ry, Rz``, degrees), their ``speeds`` (mm/s) and ``powers``
    (W; None when the file gives none), the ``parameters`` of each track and
    ``layer_parameters``, those of the layer; ``dwells``, the dwell of each layer (s; None
    when the file gives none); ``parameters``, those of the whole file. The parameters are
    mappings of their names, in lower case, to their value (a number, a text or None) and
    their unit as written.
    """
    data = Path(path).read_bytes()
    if b"<!DOCTYPE" in data:
        raise ValueError(f"{path}: a document type is not accepted in AutomationML")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise ValueError(f"{path}: not well-formed XML: {exc}") from exc
    if _local(root.tag) != "CAEXFile":
        raise ValueError(f"{path}: not an AutomationML file (its root is {_local(root.tag)!r})")
    layers, dwells = [], []
    for element in _below(root, "layer"):
        shared = _parameters(element)
        layer: dict = {"z": math.nan, "paths": [], "heights": [], "orientations": [],
                       "speeds": [], "powers": [], "parameters": [],
                       "layer_parameters": shared}  # fmt: skip
        for track in _below(element, "track"):
            points = [_point(p, path) for p in _below(track, "point")]
            if not points:
                continue
            rows = np.array(points, dtype=float)
            own = _parameters(track)
            layer["paths"].append(rows[:, :2])
            layer["heights"].append(rows[:, 2])
            layer["orientations"].append(rows[:, 3:])
            layer["speeds"].append(_number(own, ["velocity", "speed"], SPEEDS))
            layer["powers"].append(_number(own, ["laser power", "power"], POWERS))
            layer["parameters"].append(own)
        if layer["paths"]:
            layer["z"] = float(max(h.max() for h in layer["heights"]))
            layers.append(layer)
            dwells.append(_number(shared, ["dwell time"], TIMES))
    if not layers:
        raise ValueError(f"{path}: no layer with a track of points")
    return {"unit": "mm", "layers": layers, "dwells": dwells, "parameters": _parameters(root)}
