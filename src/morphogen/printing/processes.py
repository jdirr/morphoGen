"""The additive manufacturing processes and their limits: what each can build.

Each process of ``data/processes.yaml`` gives, with the references it comes from (the keys
of the file's ``sources``), its category in ISO/ASTM 52900 (``PBF-LB/M``...) and its
limits, in SI units in the file (each value written with its unit):

==================  ===================================================================
``layer``           the thickness of its layers
``min_wall``        the thinnest wall it builds
``min_strut``       the thinnest strut (pillar, beam of a lattice) it builds
``min_hole``        the narrowest hole or channel that stays open
``drain``           the narrowest opening through which the powder or the resin left in
                    a cavity is removed
``overhang``        the self-supporting angle, in degrees from the build plate: the
                    downward surfaces more horizontal than it need supports (none: the
                    process needs no supports, or supports every overhang)
``strut_overhang``  the self-supporting angle of struts, when it differs from that of
                    surfaces: thin struts lose less heat downward and rest on the node
                    below (30° against 45° in laser powder bed fusion of metals)
``bridge``          the longest horizontal span built without support between two
                    supports
``gap``             the narrowest gap between two parts that stay apart
``spot``            the diameter of its beam, nozzle or pixel
``hatch``           the distance between its scan or extrusion lines (toolpaths)
``slenderness``     the largest slenderness (length over diameter) of a free strut
``build_volume``    the build volume of a common machine
==================  ===================================================================

and ``supports`` (whether overhangs need supports), ``trapped`` (what fills a closed
cavity: powder, resin, support material) and ``carrier`` (what carries the overhangs of a
process that needs no supports). The values are typical of the process; a machine, a
material and parameters of one's own replace them: ``get_process(name, min_wall="0.3
mm")``, or a file of processes of one's own (:func:`load_processes`).
"""

from __future__ import annotations

import dataclasses
import functools
import math
from dataclasses import dataclass
from pathlib import Path

import yaml

from morphogen.library.units import quantity

#: The file of the processes of morphoGen, ``data/processes.yaml`` beside this module.
#:
#: :meta hide-value:
DATA = Path(__file__).with_name("data") / "processes.yaml"
#: The limits that are lengths (metres in a process, the unit of a part in reports).
LENGTHS = ("layer", "min_wall", "min_strut", "min_hole", "drain", "bridge", "gap", "spot",
           "hatch")  # fmt: skip
#: Metres per unit of length, the names of 3MF among them.
UNITS = {
    "m": 1.0, "meter": 1.0, "metre": 1.0,
    "cm": 1e-2, "centimeter": 1e-2, "centimetre": 1e-2,
    "mm": 1e-3, "millimeter": 1e-3, "millimetre": 1e-3,
    "um": 1e-6, "µm": 1e-6, "μm": 1e-6, "micron": 1e-6, "micrometer": 1e-6,
    "micrometre": 1e-6,
    "nm": 1e-9, "in": 0.0254, "inch": 0.0254, "ft": 0.3048, "foot": 0.3048,
}  # fmt: skip


def length_unit(unit: str) -> float:
    """Metres per ``unit`` (m, cm, mm, um or µm, nm, in, ft and the names of 3MF)."""
    key = str(unit).strip()
    value = UNITS.get(key, UNITS.get(key.lower()))
    if value is None:
        raise ValueError(f"unit: one of {', '.join(UNITS)}, got {unit!r}")
    return value


@dataclass(frozen=True)
class Process:
    """An additive manufacturing process and its limits (lengths in metres, angles in
    degrees; None where the limit does not apply or is unknown)."""

    name: str
    title: str
    category: str
    layer: float | None = None
    min_wall: float | None = None
    min_strut: float | None = None
    min_hole: float | None = None
    drain: float | None = None
    overhang: float | None = None
    strut_overhang: float | None = None
    bridge: float | None = None
    gap: float | None = None
    spot: float | None = None
    hatch: float | None = None
    slenderness: float | None = None
    build_volume: tuple[float, float, float] | None = None
    supports: bool = True
    trapped: str | None = None
    carrier: str | None = None
    aliases: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    note: str = ""

    @property
    def strut_angle(self) -> float | None:
        """The self-supporting angle of struts: ``strut_overhang``, at most ``overhang``
        (what builds surfaces builds struts), else ``overhang``."""
        if self.strut_overhang is None:
            return self.overhang
        if self.overhang is None:
            return self.strut_overhang
        return min(self.strut_overhang, self.overhang)

    def lengths(self, unit: str = "m") -> dict[str, float | None]:
        """The limits that are lengths, in ``unit``."""
        s = length_unit(unit)
        return {k: (None if getattr(self, k) is None else getattr(self, k) / s) for k in LENGTHS}

    def replace(self, unit: str = "m", **changes) -> Process:
        """The process with other values: lengths with their units (``"0.3 mm"``), or
        numbers in ``unit``; the overhang in degrees; the build volume, three lengths."""
        values = {}
        for key, value in changes.items():
            if key not in {f.name for f in dataclasses.fields(self)}:
                raise ValueError(f"process: unknown limit {key!r}")
            values[key] = _value(key, value, length_unit(unit))
        return dataclasses.replace(self, **values)

    def to_dict(self, unit: str = "m") -> dict:
        """The process as a mapping, its lengths in ``unit``."""
        out = dataclasses.asdict(self)
        out.update(self.lengths(unit))
        if self.build_volume is not None:
            s = length_unit(unit)
            out["build_volume"] = [v / s for v in self.build_volume]
        out["unit"] = unit
        out["aliases"], out["sources"] = list(self.aliases), list(self.sources)
        return out


def _numbers(value):
    """The number, or the list of the numbers, of a text that holds nothing else (``"2e-1"``,
    ``"200 200 200"``); any other value as it is."""
    if not isinstance(value, str):
        return value
    try:
        found = [quantity(v, "length") for v in value.replace(",", " ").split()]
    except ValueError:  # a unit, or no number
        return value
    return found[0] if len(found) == 1 else found or value


def _value(key: str, value, scale: float = 1.0):
    """A value of a process from a file or from ``replace``: numbers, given as such or as a
    text without a unit, are in units of ``scale`` metres for the lengths."""
    if value is None:
        return None
    if key in LENGTHS or key == "build_volume":
        value = _numbers(value)
    if key in LENGTHS:
        if isinstance(value, str):
            out = float(quantity(value, "length"))
        else:
            out = float(value) * scale
        if not (math.isfinite(out) and out > 0):
            raise ValueError(f"process: {key} must be a positive length, got {value!r}")
        return out
    if key == "build_volume":
        if isinstance(value, str):
            out = quantity(value, "length")
        else:
            out = tuple(float(v) * scale for v in value)
        if len(out) != 3 or min(out) <= 0:
            raise ValueError("process: build_volume must be three positive lengths")
        return tuple(float(v) for v in out)
    if key in ("overhang", "strut_overhang"):
        out = float(str(value).replace("°", "").replace("deg", "").strip())
        if not 0 < out < 90:
            raise ValueError(f"process: {key} between 0 and 90 degrees, got {value!r}")
        return out
    if key == "slenderness":
        return float(value)
    if key == "supports":
        if not isinstance(value, bool):
            raise ValueError("process: supports is true or false")
        return value
    if key in ("aliases", "sources"):
        return tuple(str(v) for v in value)
    return str(value)


def _process(name: str, entry: dict) -> Process:
    known = {f.name for f in dataclasses.fields(Process)}
    unknown = sorted(set(entry) - known)
    if unknown:
        raise ValueError(f"process {name}: unknown keys {unknown}")
    values = {k: _value(k, v) for k, v in entry.items()}
    return Process(name=name, **values)


def load_processes(path=None) -> tuple[dict[str, Process], dict[str, str]]:
    """The processes of a file (YAML or JSON: ``processes``, a mapping of names to their
    values; ``sources``, of keys to references) and its references; without ``path``, those
    of morphoGen (``DATA``)."""
    data = yaml.safe_load(Path(DATA if path is None else path).read_text(encoding="utf-8")) or {}
    processes = {name: _process(name, dict(entry)) for name, entry in
                 (data.get("processes") or {}).items()}  # fmt: skip
    return processes, dict(data.get("sources") or {})


@functools.cache
def _default() -> tuple[dict[str, Process], dict[str, str]]:
    return load_processes(DATA)


def list_processes() -> list[str]:
    """The names of the processes of morphoGen."""
    return list(_default()[0])


def sources() -> dict[str, str]:
    """The references of the processes, by their keys."""
    return dict(_default()[1])


def get_process(name: str, unit: str = "m", **changes) -> Process:
    """A process of morphoGen by its name or one of its aliases (``lpbf``, ``sla``,
    ``fff``...), with ``changes`` to its values (:meth:`Process.replace`)."""
    processes = _default()[0]
    key = str(name).strip().lower()
    found = processes.get(key)
    if found is None:
        for p in processes.values():
            if key in (a.lower() for a in p.aliases) or key == p.category.lower():
                found = p
                break
    if found is None:
        raise ValueError(f"process: one of {', '.join(processes)}, got {name!r}")
    return found.replace(unit, **changes) if changes else found


def resolve_process(process, unit: str = "m", **limits) -> Process:
    """A process given by its name or as a :class:`Process`, with ``limits`` in place of
    some of its values (lengths with their units, or numbers in ``unit``)."""
    if isinstance(process, Process):
        return process.replace(unit, **limits) if limits else process
    return get_process(process, unit, **limits)
