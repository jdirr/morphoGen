"""The units of the library of materials: the values of its files written with their
units, and the units in which it gives them to the computations.

morphoGen imposes no units: the computations take the values of the materials in one
system that the study chooses (the moduli in GPa or in MPa, the lengths of the
morphology in mm or in µm...). The library keeps its values in SI units and gives them
in the units of a study (:class:`Units`). A unit is chosen for each **kind** of quantity
(:data:`KINDS`); the kinds not chosen stay in SI units, and those that are products of
others follow them (:data:`DERIVED`): with the stresses in MPa and the lengths in mm,
the toughnesses are in MPa mm^1/2 and the fracture energies in MPa mm (N/mm), as the
phase field of fracture takes them. The relative permittivity and permeability (the
dielectric and magnetic problems and the photonic bands take them relative, 1 for the
vacuum) are given relative unless a study asks for the absolute ones (``F/m``, ``H/m``:
the coupled piezoelectric problems in SI units).

The files of the library write a value as a number in SI units, or as a string: the
number (or the numbers of a tensor or of a crystal) and its unit, ``"68.9 GPa"``,
``"2.70 g/cm^3"``, ``"12 -0.7 ppm/K"``, ``"43 %IACS"``, ``"582 °C"`` (:func:`quantity`).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal

import numpy as np

from morphogen.units import SYMBOLS, UNITS, known_unit

#: The permittivity and the permeability of the vacuum (F/m, H/m; CODATA 2018)
VACUUM_PERMITTIVITY = 8.8541878128e-12
VACUUM_PERMEABILITY = 1.25663706212e-6
#: The conductivity of the International Annealed Copper Standard (S/m): 100 %IACS
IACS = 5.8001e7

#: The kinds of quantities of the library, with their SI unit and the units in which a
#: value may be written or given, by the SI value of each (the temperatures in degrees
#: Celsius are shifted, see :func:`quantity`; ``ratio`` holds the numbers without
#: dimension)
KINDS: dict[str, tuple[str, dict[str, float]]] = {
    "stress": (
        "Pa",
        {
            "Pa": 1.0,
            "kPa": 1e3,
            "MPa": 1e6,
            "GPa": 1e9,
            "TPa": 1e12,
            "N/mm^2": 1e6,
            "psi": 6894.757293168,
            "ksi": 6894757.293168,
        },
    ),
    "length": ("m", {symbol: UNITS[symbol] for symbol in SYMBOLS}),
    "time": ("s", {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9, "min": 60.0, "h": 3600.0}),
    "density": (
        "kg/m^3",
        {
            "kg/m^3": 1.0,
            "g/cm^3": 1e3,
            "g/cc": 1e3,
            "kg/mm^3": 1e9,
            "g/mm^3": 1e6,
            "Mg/mm^3": 1e12,
            "t/mm^3": 1e12,
            "Mg/m^3": 1e3,
        },
    ),
    "conductivity": (
        "W/(m K)",
        {
            "W/(m K)": 1.0,
            "W/m/K": 1.0,
            "mW/(m K)": 1e-3,
            "W/(cm K)": 1e2,
            "W/(mm K)": 1e3,
            "mW/(mm K)": 1.0,
        },
    ),
    "expansion": ("1/K", {"1/K": 1.0, "/K": 1.0, "ppm/K": 1e-6, "1e-6/K": 1e-6, "um/(m K)": 1e-6}),
    "specific_heat": (
        "J/(kg K)",
        {"J/(kg K)": 1.0, "J/kg/K": 1.0, "kJ/(kg K)": 1e3, "J/(g K)": 1e3, "mJ/(Mg K)": 1e-6},
    ),
    "heat_capacity": (
        "J/(m^3 K)",
        {"J/(m^3 K)": 1.0, "MJ/(m^3 K)": 1e6, "J/(mm^3 K)": 1e9, "mJ/(mm^3 K)": 1e6},
    ),
    "electrical_conductivity": (
        "S/m",
        {"S/m": 1.0, "kS/m": 1e3, "MS/m": 1e6, "S/mm": 1e3, "S/cm": 1e2, "%IACS": IACS / 100.0},
    ),
    "permittivity": ("F/m", {"relative": VACUUM_PERMITTIVITY, "F/m": 1.0, "pF/m": 1e-12}),
    "permeability": ("H/m", {"relative": VACUUM_PERMEABILITY, "H/m": 1.0, "uH/m": 1e-6}),
    "toughness": (
        "Pa m^1/2",
        {"Pa m^1/2": 1.0, "kPa m^1/2": 1e3, "MPa m^1/2": 1e6, "MPa mm^1/2": 1e6 * math.sqrt(1e-3)},
    ),
    "fracture_energy": (
        "J/m^2",
        {"J/m^2": 1.0, "kJ/m^2": 1e3, "N/m": 1.0, "N/mm": 1e3, "mJ/mm^2": 1e3},
    ),
    "viscosity": ("Pa s", {"Pa s": 1.0, "mPa s": 1e-3, "cP": 1e-3}),
    "speed": ("m/s", {"m/s": 1.0, "km/s": 1e3, "mm/s": 1e-3}),
    "diffusivity": ("m^2/s", {"m^2/s": 1.0, "cm^2/s": 1e-4, "mm^2/s": 1e-6}),
    "temperature": ("K", {"K": 1.0, "°C": 1.0, "C": 1.0}),
    "ratio": ("", {"": 1.0, "%": 1e-2}),
}
#: The kinds that are products of others, ``{kind: {kind: power}}``: their unit is that of
#: the product of the units chosen for those (unless the kind itself is chosen)
DERIVED: dict[str, dict[str, float]] = {
    "toughness": {"stress": 1.0, "length": 0.5},
    "fracture_energy": {"stress": 1.0, "length": 1.0},
    "viscosity": {"stress": 1.0, "time": 1.0},
    "speed": {"length": 1.0, "time": -1.0},
    "diffusivity": {"length": 2.0, "time": -1.0},
    "heat_capacity": {"density": 1.0, "specific_heat": 1.0},
}
#: The kinds given relative by default (to the vacuum)
RELATIVE = ("permittivity", "permeability")
#: The temperatures written in degrees Celsius
_CELSIUS = ("°C", "C")
#: The shorthands of systems of units: the units of their kinds
SYSTEMS = {"SI": {}}
#: The kinds whose units a string of units names (``"MPa mm"``)
_WORDS = ("stress", "length", "time", "density")


def _canonical(unit: str) -> str:
    """A unit written without its spaces, products and parentheses (``W/(m K)``,
    ``W/(m·K)`` and ``W/mK`` alike; ``MPa√m``, ``MPa m^0.5``, ``MPa sqrt(m)`` as
    ``MPa m^1/2``), for the lookups."""
    u = unit.strip()
    for old, new in (("µ", "u"), ("μ", "u"), ("²", "^2"), ("³", "^3"), ("½", "^1/2"),
                     ("√m", "m^1/2"), ("sqrt(m)", "m^1/2"), ("sqrt(mm)", "mm^1/2"),
                     ("^0.5", "^1/2"), ("ºC", "°C"), ("deg C", "°C"), ("degC", "°C")):  # fmt: skip
        u = u.replace(old, new)
    return re.sub(r"[\s·*()^]", "", u)


#: The units of each kind by their canonical form
_LOOKUP = {kind: {_canonical(name): (name, value) for name, value in units.items()}
           for kind, (_, units) in KINDS.items()}  # fmt: skip
_LOOKUP["density"].update({_canonical("kg/m3"): ("kg/m^3", 1.0),
                           _canonical("g/cm3"): ("g/cm^3", 1e3)})  # fmt: skip
_LOOKUP["length"].update({_canonical(name): (known_unit(name), metres)
                          for name, metres in UNITS.items()})  # fmt: skip


def unit_value(unit: str, kind: str) -> float:
    """The SI value of ``unit``, a unit of ``kind`` (:data:`KINDS`)."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind of quantity {kind!r}; known: {', '.join(KINDS)}")
    found = _LOOKUP[kind].get(_canonical(str(unit)))
    if found is None:
        names = ", ".join(n for n in KINDS[kind][1] if n)
        raise ValueError(f"{unit!r} is not a unit of {kind.replace('_', ' ')} ({names})")
    return found[1]


_NUMBER = re.compile(r"^[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?$")


def quantity(value, kind: str):
    """A value of the files of the library in SI units (the permittivity and the
    permeability relative to the vacuum): a number (in those units already), a list of
    them, or a string of one or several numbers and their unit (``"68.9 GPa"``, ``"12 -0.7
    ppm/K"``, ``"582 °C"``: 855.15 K; ``"3.7e-11 F/m"``: a relative permittivity of 4.18);
    a list may mix numbers and such strings. One number gives a float, several a tuple."""
    if isinstance(value, bool):
        raise ValueError(f"a number or a quantity with its unit, got {value!r}")
    if isinstance(value, (int, float, np.integer, np.floating)):
        out = float(value)
        if not math.isfinite(out):
            raise ValueError(f"a finite value, got {value!r}")
        return out
    if isinstance(value, (list, tuple)):
        items = [quantity(v, kind) for v in value]
        flat = []
        for v in items:
            flat.extend(v if isinstance(v, tuple) else [v])
        return tuple(flat)
    if not isinstance(value, str):
        raise ValueError(f"a number or a quantity with its unit, got {value!r}")
    tokens = value.replace(",", " ").split()
    numbers = []
    while tokens and _NUMBER.match(tokens[0]):
        numbers.append(Decimal(tokens.pop(0)))
    if not numbers:
        raise ValueError(f"{value!r}: the number(s) first, then the unit")
    unit = " ".join(tokens)
    if kind == "ratio" and unit in ("", "%"):
        scale, shift = (1e-2 if unit == "%" else 1.0), 0.0
    elif kind in RELATIVE:  # kept relative: a number alone, or an absolute value
        scale = unit_value(unit, kind) / KINDS[kind][1]["relative"] if unit else 1.0
        shift = 0.0
    else:
        scale = unit_value(unit, kind) if unit else 1.0
        shift = 273.15 if kind == "temperature" and _canonical(unit) in _CELSIUS else 0.0
    # in decimal arithmetic: 220 ppm/K is 2.2e-4, not 2.1999999999999998e-4
    out = tuple(float(v * Decimal(repr(scale)) + Decimal(repr(shift))) for v in numbers)
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"{value!r}: finite values")
    return out[0] if len(out) == 1 else out


@dataclass(frozen=True)
class Units:
    """The units in which the library gives its values to a study: for each kind of
    quantity (:data:`KINDS`) chosen, its name and its SI value; the others in SI units,
    those of :data:`DERIVED` the products of the units of their factors, the relative
    permittivity and permeability relative unless their absolute units are chosen.

    :meth:`parse` reads them from a configuration: ``"SI"`` (the default), the unit of
    the stresses alone (``"GPa"``: the moduli in GPa, the rest in SI units, as the
    templates of morphoGen write them), several units of different kinds separated by
    spaces (``"MPa mm"``: the stresses in MPa and the lengths in mm), or a mapping of
    kinds to units (``{stress: MPa, length: mm, density: g/cm^3, permittivity: F/m}``; a
    unit may also be the positive SI value of the unit, ``{conductivity: 1.0e3}``: W/(mm K))."""

    chosen: tuple[tuple[str, str, float], ...] = ()

    def __post_init__(self) -> None:
        kinds = [k for k, _, _ in self.chosen]
        if len(set(kinds)) != len(kinds):
            raise ValueError(f"units: one unit per kind, got {', '.join(kinds)}")
        for kind, _, value in self.chosen:
            if kind not in KINDS:
                raise ValueError(f"units: unknown kind {kind!r}; known: {', '.join(KINDS)}")
            if kind in ("temperature", "ratio"):
                raise ValueError(f"units: the {kind}s are given in {KINDS[kind][0] or 'one'}")
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"units: a positive SI value of the unit of {kind}")
        order = list(KINDS)
        # the SI units of the kinds that are not products of others are the default ones
        chosen = [c for c in self.chosen if c[2] != 1.0 or c[0] in DERIVED or c[0] in RELATIVE]
        object.__setattr__(self, "chosen", tuple(sorted(chosen, key=lambda c: order.index(c[0]))))

    @classmethod
    def parse(cls, value=None) -> Units:
        """The units of a configuration (see the class): ``None`` or ``"SI"``, a string of
        units of different kinds, a mapping ``{kind: unit}``, or units already."""
        if isinstance(value, Units):
            return value
        if value is None:
            return cls()
        if isinstance(value, str):
            text = value.strip()
            if text in SYSTEMS:
                return cls.parse(SYSTEMS[text])
            chosen = {}
            for token in text.split():
                kinds = [k for k in _WORDS if _canonical(token) in _LOOKUP[k]]
                if len(kinds) != 1:
                    raise ValueError(
                        f"units {value!r}: {token!r} is not a unit of the stresses, lengths, "
                        "times or densities (or give a mapping {kind: unit})"
                    )
                if kinds[0] in chosen:
                    raise ValueError(f"units {value!r}: two units of {kinds[0]}")
                chosen[kinds[0]] = token
            return cls.parse(chosen)
        if not isinstance(value, dict):
            raise ValueError(
                "units: SI, the unit of the stresses (GPa), units separated by spaces "
                f"(MPa mm) or a mapping {{kind: unit}}, got {value!r}"
            )
        chosen = []
        for kind, unit in value.items():
            kind = str(kind)
            if kind not in KINDS:
                raise ValueError(f"units: unknown kind {kind!r}; known: {', '.join(KINDS)}")
            if isinstance(unit, bool):
                raise ValueError(f"units.{kind}: a unit or the positive SI value of one")
            if isinstance(unit, (int, float)):  # named when a unit of the kind has that value
                value = float(unit)
                names = [n for n, v in KINDS[kind][1].items() if n and math.isclose(v, value)]
                name = names[0] if names and kind not in RELATIVE else f"{value:g} {KINDS[kind][0]}"
                chosen.append((kind, name, value))
                continue
            name = _LOOKUP.get(kind, {}).get(_canonical(str(unit)))
            if name is None:
                names = ", ".join(n for n in KINDS[kind][1] if n)
                raise ValueError(f"units.{kind}: one of {names}, or the SI value of the unit")
            if kind in RELATIVE and name[0] == "relative":
                continue  # the default
            chosen.append((kind, name[0], name[1]))
        return cls(tuple(chosen))

    def _chosen(self, kind: str) -> tuple[str, float] | None:
        for k, name, value in self.chosen:
            if k == kind:
                return name, value
        return None

    def factor(self, kind: str) -> float:
        """The SI value of the unit of ``kind`` in these units."""
        if kind not in KINDS:
            raise ValueError(f"unknown kind of quantity {kind!r}; known: {', '.join(KINDS)}")
        own = self._chosen(kind)
        if own is not None:
            return own[1]
        if kind in RELATIVE:
            return KINDS[kind][1]["relative"]
        if kind in DERIVED:
            return math.prod(self.factor(k) ** p for k, p in DERIVED[kind].items())
        return 1.0

    def name(self, kind: str) -> str:
        """The name of the unit of ``kind`` in these units (``"GPa"``, ``"MPa mm^1/2"``;
        ``"relative"``; empty for the ratios)."""
        own = self._chosen(kind)
        if own is not None:
            return own[0]
        if kind in RELATIVE:
            return "relative"
        if kind in DERIVED and any(self._chosen(k) for k in DERIVED[kind]):
            parts = []
            for k, p in DERIVED[kind].items():
                unit = self.name(k)
                power = {1.0: "", 0.5: "^1/2", 2.0: "^2", -1.0: "^-1"}.get(p, f"^{p:g}")
                if unit:
                    parts.append(f"{unit}{power}" if "/" not in unit or not power
                                 else f"({unit}){power}")  # fmt: skip
            return " ".join(parts)
        return KINDS[kind][0]

    def convert(self, value, kind: str):
        """A value of the library (a number, an array or nested tuples; in SI units, the
        permittivity and the permeability relative to the vacuum) in these units."""
        if kind == "ratio":
            return value
        factor = self.factor(kind)
        if kind in RELATIVE:  # kept relative: the SI value is that of the vacuum times it
            factor = factor / KINDS[kind][1]["relative"]
        if isinstance(value, tuple):
            return tuple(self.convert(v, kind) for v in value)
        if np.ndim(value):
            return np.asarray(value, dtype=float) / factor
        return float(value) / factor

    @property
    def si(self) -> bool:
        """Whether these are the SI units (the relative permittivity and permeability)."""
        return not self.chosen

    def describe(self) -> str:
        """The units in words: those chosen, then 'the rest in SI units'."""
        if not self.chosen:
            return "SI units (relative permittivity and permeability)"
        parts = [f"{kind.replace('_', ' ')} in {name}" for kind, name, _ in self.chosen]
        return ", ".join(parts) + ", the rest in SI units"

    def to_config(self):
        """The units as a configuration writes them: ``"SI"``, the units of the stresses,
        lengths, times and densities separated by spaces (``"MPa mm"``), or a mapping."""
        if not self.chosen:
            return "SI"
        if all(kind in _WORDS and name in KINDS[kind][1] for kind, name, _ in self.chosen):
            return " ".join(name for _, name, _ in self.chosen)
        return {kind: name if name in KINDS[kind][1] else value
                for kind, name, value in self.chosen}  # fmt: skip
