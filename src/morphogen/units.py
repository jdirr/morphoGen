"""The units of length: their names, their metres, and the unit of a realization.

morphoGen imposes no unit: the lengths of a study are in the unit of its domain
(``domain.unit``), whatever it is. What names a unit needs its metres: the files of parts,
the limits of a process, the laws written in SI units. The tables of these units, one per
format, program or option, are made from :data:`UNITS`, so that a unit has the same names
everywhere.
"""

from __future__ import annotations

_TABLE = (
    ("m", 1.0, "meter", "metre"),
    ("dm", 1e-1, "decimeter", "decimetre"),
    ("cm", 1e-2, "centimeter", "centimetre"),
    ("mm", 1e-3, "millimeter", "millimetre"),
    ("um", 1e-6, "µm", "μm", "micron", "micrometer", "micrometre"),
    ("nm", 1e-9, "nanometer", "nanometre"),
    ("in", 0.0254, "inch", "inches"),
    ("ft", 0.3048, "foot", "feet"),
)
#: Metres per unit of length, by its symbol and by its other names (those of 3MF among them).
UNITS = {name: metres for symbol, metres, *names in _TABLE for name in (symbol, *names)}
#: The symbols of the units.
SYMBOLS = tuple(symbol for symbol, *_ in _TABLE)


def _metres(unit) -> float | None:
    key = str(unit).strip()
    return UNITS.get(key, UNITS.get(key.lower()))


def length_unit(unit: str, default: float | None = None) -> float:
    """Metres per ``unit``, a name of :data:`UNITS` (m, mm, um or µm, in, micron...);
    ``default``, when it is given, for any other."""
    metres = _metres(unit)
    if metres is None:
        metres = default
    if metres is None:
        raise ValueError(f"unit: one of {', '.join(UNITS)}, got {unit!r}")
    return metres


def known_unit(unit: str, names=SYMBOLS) -> str | None:
    """The name of ``unit`` among ``names``, those of a format or of a program (by default
    its symbol: ``um`` for ``micron``); None when it is none of them."""
    metres = _metres(unit)
    return next((name for name in names if UNITS[name] == metres), None)


def unit_of(obj) -> str:
    """The unit of the lengths of a realization, or of an image or a voxel mesh made from one
    (in their metadata): that of its domain; empty when it names none, and for the objects
    that do not keep their domain (surfaces, conforming meshes)."""
    unit = getattr(getattr(obj, "domain", None), "unit", None)
    if unit is None:
        metadata = getattr(obj, "metadata", None)
        domain = metadata.get("domain") if isinstance(metadata, dict) else None
        unit = domain.get("unit") if isinstance(domain, dict) else None
    return str(unit or "")
