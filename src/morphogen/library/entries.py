"""The entries of the library of materials (:class:`Entry`), the library that holds them
(:class:`Library`) and the library of morphoGen with the files of its users
(:func:`default_library`).

An entry is read from a mapping of a file (YAML or JSON) of the library: its ``title``,
``category`` and ``sources`` (the keys of the references of the file's ``sources``), its
elastic constants (``young`` and ``poisson``, ``bulk`` and ``shear``, ``cubic``,
``hexagonal``, ``transversely_isotropic`` or ``stiffness``), its other properties
(:data:`PROPERTIES`) and its behaviours (:data:`BEHAVIOURS`), each value a number in SI
units or a string of the number and its unit (:func:`~morphogen.library.units.quantity`).
The elastic constants of a crystal are those of its symmetry in its axes
(:data:`CRYSTAL_CONSTANTS`: cubic, hexagonal, trigonal, orthorhombic), those of a material
with axes of its own its engineering constants (``transversely_isotropic`` about its axis 3,
:data:`TRANSVERSE`; ``orthotropic`` in its axes 1, 2, 3, :data:`ORTHOTROPIC`).
"""

from __future__ import annotations

import difflib
import functools
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphogen.library.units import Units, quantity

log = logging.getLogger("morphogen")

#: The folder of the files of the library of morphoGen, ``data`` beside this module
#:
#: :meta hide-value:
DATA = Path(__file__).with_name("data")
#: The environment variable of the files and folders of the users' libraries (separated
#: as the paths of the system are, ``:`` or ``;``), read after those of morphoGen
ENVIRONMENT = "MORPHOGEN_LIBRARY"

#: The properties of an entry besides its elastic constants: the kind of quantity of each
#: (:data:`~morphogen.library.units.KINDS`) and what it is
PROPERTIES: dict[str, tuple[str, str]] = {
    "density": ("density", "density"),
    "conductivity": ("conductivity", "thermal conductivity"),
    "expansion": ("expansion", "coefficient of linear thermal expansion"),
    "specific_heat": ("specific_heat", "specific heat at constant pressure"),
    "electrical_conductivity": ("electrical_conductivity", "electrical conductivity"),
    "permittivity": ("permittivity", "permittivity (relative to the vacuum)"),
    "permeability": ("permeability", "magnetic permeability (relative to the vacuum)"),
    "refractive_index": ("ratio", "refractive index n, or (n, k)"),
    "yield_strength": ("stress", "yield strength (0.2 % proof stress)"),
    "tensile_strength": ("stress", "tensile strength"),
    "compressive_strength": ("stress", "compressive strength"),
    "flexural_strength": ("stress", "flexural strength"),
    "elongation": ("ratio", "elongation at break"),
    "toughness": ("toughness", "fracture toughness K_IC"),
    "fracture_energy": ("fracture_energy", "critical energy release rate G_c"),
    "melting_point": ("temperature", "melting point (the solidus of alloys)"),
    "glass_transition": ("temperature", "glass transition temperature"),
    "viscosity": ("viscosity", "dynamic viscosity"),
    "sound_speed": ("speed", "speed of sound"),
    "heat_ratio": ("ratio", "ratio of the specific heats"),
    "prandtl": ("ratio", "Prandtl number"),
    "pressure": ("stress", "pressure of the state"),
}
#: The values that an entry derives from its own (:meth:`Entry.value`)
DERIVED: dict[str, tuple[str, str]] = {
    "young": ("stress", "Young's modulus"),
    "poisson": ("ratio", "Poisson's ratio"),
    "bulk": ("stress", "bulk modulus"),
    "shear": ("stress", "shear modulus"),
    "heat_capacity": ("heat_capacity", "volumetric heat capacity (density times specific heat)"),
    "thermal_diffusivity": ("diffusivity", "thermal diffusivity k / (rho c_p)"),
}
#: The tensors of transport and expansion that may be anisotropic: one value, two
#: (the transverse plane and the axis of a transversely isotropic or hexagonal material)
#: or three principal values along the axes of the material
TENSORS = ("conductivity", "expansion", "electrical_conductivity", "permittivity",
           "permeability")  # fmt: skip
#: The properties of an entry that its :class:`~morphogen.homogenization.materials.
#: Material` holds (the others are given by :meth:`Entry.value`)
MATERIAL = ("density", *TENSORS, "refractive_index")
#: The forms of the elastic constants of an entry
ELASTIC = ("young", "poisson", "bulk", "shear", "cubic", "hexagonal", "trigonal", "orthorhombic",
           "transversely_isotropic", "orthotropic", "stiffness")  # fmt: skip
#: The elastic constants of a crystal of each symmetry in its axes (Voigt's order 11, 22,
#: 33, 23, 31, 12): cubic; hexagonal, its axis c along the axis 3 (C66 = (C11 - C12) / 2);
#: trigonal of the classes 32, 3m and -3m, its axis c along the axis 3 and its axis 1
#: along a diad (C24 = -C14, C56 = C14, C66 = (C11 - C12) / 2); orthorhombic in the axes
#: of its three diads
CRYSTAL_CONSTANTS: dict[str, tuple[str, ...]] = {
    "cubic": ("C11", "C12", "C44"),
    "hexagonal": ("C11", "C12", "C13", "C33", "C44"),
    "trigonal": ("C11", "C12", "C13", "C14", "C33", "C44"),
    "orthorhombic": ("C11", "C12", "C13", "C22", "C23", "C33", "C44", "C55", "C66"),
}
#: The engineering constants of a material transversely isotropic about its axis 3 (the
#: fibres): its axial and transverse Young's moduli, the axial Poisson's ratio (the
#: transverse contraction of an axial tension), the axial shear modulus (planes that hold
#: the axis), and the transverse shear modulus or Poisson's ratio
TRANSVERSE = ("axial_young", "transverse_young", "axial_poisson", "axial_shear",
              "transverse_shear", "transverse_poisson")  # fmt: skip
#: The engineering constants of a material orthotropic in its axes 1, 2, 3: its Young's
#: moduli, its shear moduli (of the planes 23, 13 and 12), and one Poisson's ratio of each
#: pair, ``poisson_ij`` the contraction along j of a tension along i (``nu_ji = nu_ij E_j /
#: E_i``): the wood of a tree (its radial, tangential and longitudinal axes), a bone
ORTHOTROPIC = ("young_1", "young_2", "young_3", "shear_23", "shear_13", "shear_12",
               "poisson_12", "poisson_21", "poisson_13", "poisson_31", "poisson_23",
               "poisson_32")  # fmt: skip
#: The behaviours an entry may give its material on request (in the form of the
#: configurations: :meth:`~morphogen.homogenization.laws.Hyperelasticity.from_config`,
#: :meth:`~morphogen.homogenization.behaviours.Plasticity.from_config`), and their
#: parameters that are stresses, converted with the units (the others have no dimension):
#: of the terms ``(mu_p, alpha_p)``, ``(Q, b)`` or ``(C, D)``, the first
BEHAVIOURS: dict[str, dict] = {
    "hyperelasticity": {"mu": "stress", "bulk": "stress", "k1": "stress",
                        "terms": ("mu", "alpha"), "mullins": "mullins", "c*": "stress"},
    "plasticity": {"yield": "stress", "R0": "stress", "hardening": "stress", "H": "stress",
                   "isotropic": ("Q", "b"), "kinematic": ("C", "D")},
}  # fmt: skip
#: The keys that describe an entry
DESCRIPTIVE = ("title", "category", "description", "aliases", "temperature", "sources", "note")
_IDENTIFIER = re.compile(r"^[a-z0-9]+(_[a-z0-9]+)*$")


def key_of(name: str) -> str:
    """The key under which a name is looked up: lower case, words joined by ``_``, the
    American aluminum as aluminium (``"Aluminum 6061-T6"``: ``aluminium_6061_t6``)."""
    key = re.sub(r"[\s\-./]+", "_", str(name).strip().lower())
    key = re.sub(r"_+", "_", key.replace("aluminum", "aluminium")).strip("_")
    return key


def unit_name(name: str, units=None) -> str:
    """The name of the unit of the value ``name`` (:data:`PROPERTIES`, :data:`DERIVED`)
    in ``units``."""
    kind = (PROPERTIES.get(name) or DERIVED.get(name) or ("ratio",))[0]
    return Units.parse(units).name(kind)


def _positive(name: str, value, *, zero: bool = False) -> None:
    values = value if isinstance(value, tuple) else (value,)
    if not all(math.isfinite(v) and (v >= 0.0 if zero else v > 0.0) for v in values):
        raise ValueError(f"{name}: {'non-negative' if zero else 'positive'} values")


def _transverse_stiffness(c: dict) -> tuple[float, ...]:
    """The constants ``(c11, c12, c13, c33, c44)`` of a material transversely isotropic
    about its axis 3 from its engineering constants (:data:`TRANSVERSE`)."""
    el, et, nu_lt, g_lt = (c["axial_young"], c["transverse_young"], c["axial_poisson"],
                           c["axial_shear"])  # fmt: skip
    nu_tt = c["transverse_poisson"]
    s = np.zeros((6, 6))
    s[0, 0] = s[1, 1] = 1.0 / et
    s[2, 2] = 1.0 / el
    s[0, 1] = s[1, 0] = -nu_tt / et
    s[0, 2] = s[2, 0] = s[1, 2] = s[2, 1] = -nu_lt / el
    s[3, 3] = s[4, 4] = 1.0 / g_lt
    s[5, 5] = 2.0 * (1.0 + nu_tt) / et
    if np.linalg.eigvalsh(s).min() <= 0.0:
        raise ValueError("transversely_isotropic: the constants of a stable material")
    d = np.linalg.inv(s)
    return tuple(float(d[i, j]) for i, j in ((0, 0), (0, 1), (0, 2), (2, 2), (3, 3)))


def crystal_stiffness(kind: str, values) -> np.ndarray:
    """The stiffness (6 x 6, Voigt's order 11, 22, 33, 23, 31, 12) of a crystal of the
    symmetry ``kind`` from its constants in its axes (:data:`CRYSTAL_CONSTANTS`)."""
    c = dict(zip(CRYSTAL_CONSTANTS[kind], values, strict=True))
    d = np.zeros((6, 6))
    if kind == "orthorhombic":
        for name, value in c.items():
            i, j = int(name[1]) - 1, int(name[2]) - 1
            d[i, j] = d[j, i] = value
        return d
    d[0, 0] = d[1, 1] = c["C11"]
    d[0, 1] = d[1, 0] = c["C12"]
    d[3, 3] = d[4, 4] = c["C44"]
    if kind == "cubic":
        d[2, 2], d[5, 5] = c["C11"], c["C44"]
        d[0, 2] = d[2, 0] = d[1, 2] = d[2, 1] = c["C12"]
        return d
    d[2, 2] = c["C33"]
    d[0, 2] = d[2, 0] = d[1, 2] = d[2, 1] = c["C13"]
    d[5, 5] = 0.5 * (c["C11"] - c["C12"])
    if kind == "trigonal":
        d[0, 3] = d[3, 0] = d[4, 5] = d[5, 4] = c["C14"]
        d[1, 3] = d[3, 1] = -c["C14"]
    return d


def orthotropic_stiffness(constants: dict) -> np.ndarray:
    """The stiffness (6 x 6) of an orthotropic material in its axes from its engineering
    constants (:data:`ORTHOTROPIC`): the inverse of its compliance, ``S_ii = 1 / E_i``,
    ``S_ij = -nu_ij / E_i``, ``S_44 = 1 / G_23``, ``S_55 = 1 / G_13``, ``S_66 = 1 /
    G_12``."""
    young = [constants[f"young_{i}"] for i in (1, 2, 3)]
    s = np.zeros((6, 6))
    s[[0, 1, 2], [0, 1, 2]] = [1.0 / e for e in young]
    for i, j in ((1, 2), (1, 3), (2, 3)):
        nu = constants.get(f"poisson_{i}{j}")
        if nu is None:  # given the other of the pair
            nu = constants[f"poisson_{j}{i}"] * young[i - 1] / young[j - 1]
        s[i - 1, j - 1] = s[j - 1, i - 1] = -nu / young[i - 1]
    for k, plane in enumerate(("23", "13", "12")):
        s[3 + k, 3 + k] = 1.0 / constants[f"shear_{plane}"]
    if np.linalg.eigvalsh(s).min() <= 0.0:
        raise ValueError("orthotropic: the constants of a stable material")
    return np.linalg.inv(s)


def _orthotropic(raw) -> dict:
    """The engineering constants of an orthotropic material in SI units, checked."""
    needed = ("young_1", "young_2", "young_3", "shear_23", "shear_13", "shear_12")
    pairs = [{f"poisson_{i}{j}", f"poisson_{j}{i}"} for i, j in ("12", "13", "23")]
    if (not isinstance(raw, dict) or set(raw) - set(ORTHOTROPIC) or not set(needed) <= set(raw)
            or any(len(p & set(raw)) != 1 for p in pairs)):  # fmt: skip
        raise ValueError(
            "orthotropic: young_1, young_2, young_3, shear_23, shear_13, shear_12, and "
            "poisson_12 or poisson_21, poisson_13 or poisson_31, poisson_23 or poisson_32"
        )
    c = {k: quantity(raw[k], "ratio" if k.startswith("poisson") else "stress")
         for k in ORTHOTROPIC if k in raw}  # fmt: skip
    _positive("orthotropic", tuple(c[k] for k in needed))
    orthotropic_stiffness(c)
    return c


def _elasticity(data: dict) -> tuple | None:
    """The elastic constants of an entry, in SI units: ``("isotropic", (E, nu))``,
    ``("cubic", (c11, c12, c44))``, ``("hexagonal", (c11, c12, c13, c33, c44))``, those of
    the other crystals (``trigonal``, ``orthorhombic``: :data:`CRYSTAL_CONSTANTS`),
    ``("transversely_isotropic", {constants})``, ``("orthotropic", {constants})`` or
    ``("stiffness", 6 x 6)``."""
    from morphogen.homogenization.materials import Material, young_poisson

    given = [k for k in ELASTIC if k in data]
    if not given:
        return None
    pairs = ({"young", "poisson"}, {"bulk", "shear"})
    alone = [{k} for k in ELASTIC if k not in ("young", "poisson", "bulk", "shear")]
    if set(given) not in [*pairs, *alone]:
        raise ValueError(
            "the elastic constants: young and poisson, bulk and shear, cubic, hexagonal, "
            "trigonal, orthorhombic, transversely_isotropic, orthotropic or stiffness (one "
            f"of them), got {', '.join(given)}"
        )
    if "young" in given:
        young, poisson = quantity(data["young"], "stress"), quantity(data["poisson"], "ratio")
    elif "bulk" in given:
        bulk, shear = quantity(data["bulk"], "stress"), quantity(data["shear"], "stress")
        _positive("bulk and shear", (bulk, shear))
        young, poisson = young_poisson(bulk, shear)
    if "young" in given or "bulk" in given:
        if not (isinstance(young, float) and young > 0.0 and isinstance(poisson, float)
                and -1.0 < poisson < 0.5):  # fmt: skip
            raise ValueError("young: positive; poisson: in (-1, 0.5)")
        return ("isotropic", (young, poisson))
    kind = given[0]
    if kind == "transversely_isotropic":
        raw = data[kind]
        if not isinstance(raw, dict):
            raise ValueError(f"transversely_isotropic: a mapping of {', '.join(TRANSVERSE)}")
        unknown = sorted(set(raw) - set(TRANSVERSE))
        needed = {"axial_young", "transverse_young", "axial_poisson", "axial_shear"}
        shear = {"transverse_shear", "transverse_poisson"} & set(raw)
        if unknown or not needed <= set(raw) or len(shear) != 1:
            raise ValueError(
                "transversely_isotropic: axial_young, transverse_young, axial_poisson, "
                "axial_shear, and transverse_shear or transverse_poisson"
            )
        c = {k: quantity(v, "ratio" if k.endswith("poisson") else "stress")
             for k, v in raw.items()}  # fmt: skip
        if "transverse_shear" in c:
            c["transverse_poisson"] = c["transverse_young"] / (2.0 * c.pop("transverse_shear")) - 1
        _positive("transversely_isotropic", (c["axial_young"], c["transverse_young"],
                                             c["axial_shear"]))  # fmt: skip
        _transverse_stiffness(c)
        return ("transversely_isotropic", c)
    if kind == "orthotropic":
        return ("orthotropic", _orthotropic(data[kind]))
    values = quantity(data[kind], "stress")
    count = len(CRYSTAL_CONSTANTS[kind]) if kind in CRYSTAL_CONSTANTS else 36
    values = values if isinstance(values, tuple) else (values,)
    if len(values) != count:
        raise ValueError(f"{kind}: {count} constants, got {len(values)}")
    if kind == "cubic":
        Material.cubic(*values)  # positive definite
    elif kind == "hexagonal":
        Material.hexagonal(*values)
    elif kind == "stiffness":
        values = tuple(tuple(values[6 * i : 6 * i + 6]) for i in range(6))
        Material.anisotropic(values)
    else:
        try:
            Material.anisotropic(crystal_stiffness(kind, values))
        except ValueError:
            raise ValueError(f"{kind}: the constants of a stable crystal") from None
    return (kind, values)


def _terms(value, names: tuple[str, str], name: str) -> list:
    """The terms of a behaviour, pairs or mappings of ``names``, as pairs ``[stress,
    number]`` in SI units."""
    items = [value] if isinstance(value, dict) else list(value or [])
    out = []
    for item in items:
        if isinstance(item, dict):
            if set(item) != set(names):
                raise ValueError(f"{name}: each term gives {names[0]} and {names[1]}")
            item = (item[names[0]], item[names[1]])
        if len(item) != 2:
            raise ValueError(f"{name}: each term is a pair ({names[0]}, {names[1]})")
        out.append([quantity(item[0], "stress"), float(item[1])])
    return out


def _behaviour(name: str, spec) -> dict:
    """A behaviour of an entry with its stresses in SI units (see :data:`BEHAVIOURS`)."""
    if not isinstance(spec, dict):
        raise ValueError(f"{name}: a mapping of its parameters")
    stresses = BEHAVIOURS[name]
    out = {}
    for key, value in spec.items():
        rule = stresses.get(key) or (stresses.get("c*") if re.fullmatch(r"c\d\d", key) else None)
        if key == "norton":
            raise ValueError(f"{name}: Norton's viscosity is not given by the library")
        if rule == "stress":
            out[key] = quantity(value, "stress")
        elif isinstance(rule, tuple):
            out[key] = _terms(value, rule, f"{name}.{key}")
        elif rule == "mullins":
            r, m, beta = value
            out[key] = [float(r), quantity(m, "stress"), float(beta)]
        else:
            out[key] = value
    return out


def _convert_behaviour(name: str, spec: dict, units: Units) -> dict:
    """A behaviour of an entry with its stresses in ``units``."""
    factor = units.factor("stress")
    stresses = BEHAVIOURS[name]
    out = {}
    for key, value in spec.items():
        rule = stresses.get(key) or (stresses.get("c*") if re.fullmatch(r"c\d\d", key) else None)
        if rule == "stress":
            out[key] = value / factor
        elif isinstance(rule, tuple):
            out[key] = [[p[0] / factor, p[1]] for p in value]
        elif rule == "mullins":
            out[key] = [value[0], value[1] / factor, value[2]]
        else:
            out[key] = value
    return out


@dataclass(frozen=True)
class Entry:
    """A material of the library: its ``name`` (the key of the library, with its
    ``aliases``), its ``title``, ``category`` and ``description``, the ``temperature``
    of its values (K), its ``sources`` (keys of the references of the library) and a
    ``note``; its elastic constants (``elasticity``, in SI units, see :func:`_elasticity`),
    its other properties (``values``, in SI units; the permittivity and the permeability
    relative to the vacuum) and its ``behaviours`` (given on request: :meth:`material`).
    ``origin``: the file it was read from."""

    name: str
    title: str
    category: str
    sources: tuple[str, ...]
    elasticity: tuple | None = None
    values: dict = field(default_factory=dict)
    behaviours: dict = field(default_factory=dict)
    description: str = ""
    aliases: tuple[str, ...] = ()
    temperature: float | None = None
    note: str = ""
    origin: str = ""

    @classmethod
    def from_mapping(cls, name: str, data, origin: str = "") -> Entry:
        """The entry ``name`` of a file of the library (see the module)."""
        where = f"{origin}: " if origin else ""
        if not _IDENTIFIER.match(str(name)):
            raise ValueError(
                f"{where}{name!r}: the name of a material is in lower case, its words joined "
                "by _ (aluminium_6061_t6)"
            )
        if not isinstance(data, dict):
            raise ValueError(f"{where}{name}: a mapping of its properties")
        allowed = {*DESCRIPTIVE, *PROPERTIES, *ELASTIC, *BEHAVIOURS}
        unknown = sorted(set(data) - allowed)
        if unknown:
            close = {u: difflib.get_close_matches(u, sorted(allowed), n=1) for u in unknown}
            hints = ", ".join(f"{u} ({c[0]}?)" if c else u for u, c in close.items())
            raise ValueError(f"{where}{name}: unknown keys {hints}")
        try:
            for key in ("title", "category"):
                if not isinstance(data.get(key), str) or not data[key].strip():
                    raise ValueError(f"its {key}")
            if not _IDENTIFIER.match(data["category"]):
                raise ValueError("its category: a word in lower case (metal, polymer...)")
            sources = data.get("sources")
            sources = [sources] if isinstance(sources, str) else sources
            if not sources or not all(isinstance(s, str) for s in sources):
                raise ValueError("its sources: the keys of their references")
            aliases = data.get("aliases") or []
            aliases = [aliases] if isinstance(aliases, str) else list(aliases)
            elasticity = _elasticity(data)
            values = {}
            for key, (kind, _) in PROPERTIES.items():
                if key in data:
                    values[key] = quantity(data[key], kind)
            _check_values(values, elasticity)
            behaviours = {k: _behaviour(k, data[k]) for k in BEHAVIOURS if k in data}
            if behaviours and (elasticity is None or elasticity[0] != "isotropic"):
                raise ValueError("its behaviours: a material of isotropic elasticity")
            temperature = data.get("temperature")
            if temperature is not None:
                temperature = quantity(temperature, "temperature")
                _positive("temperature", temperature)
        except ValueError as exc:
            raise ValueError(f"{where}{name}: {exc}") from None
        return cls(
            name=name,
            title=data["title"].strip(),
            category=data["category"],
            sources=tuple(sources),
            elasticity=elasticity,
            values=values,
            behaviours=behaviours,
            description=str(data.get("description", "")).strip(),
            aliases=tuple(key_of(a) for a in aliases),
            temperature=temperature,
            note=str(data.get("note", "")).strip(),
            origin=str(origin),
        )

    # -- what it is ----------------------------------------------------------------------

    @property
    def elastic(self) -> bool:
        """Whether the entry has elastic constants."""
        return self.elasticity is not None

    @property
    def isotropic(self) -> bool:
        """Whether its elasticity is isotropic (or it has none: a fluid)."""
        return self.elasticity is None or self.elasticity[0] == "isotropic"

    @property
    def symmetry(self) -> str:
        """The symmetry of its elasticity: ``isotropic``, ``cubic``, ``hexagonal``,
        ``trigonal``, ``orthorhombic``, ``transversely_isotropic``, ``orthotropic`` or
        ``anisotropic`` (``none`` for a fluid)."""
        if self.elasticity is None:
            return "none"
        return {"stiffness": "anisotropic"}.get(self.elasticity[0], self.elasticity[0])

    def has(self, name: str) -> bool:
        """Whether the entry gives the value ``name`` (a property or a derived value)."""
        try:
            self.value(name)
        except ValueError:
            return False
        return True

    # -- its values ----------------------------------------------------------------------

    def _material_si(self):
        from morphogen.homogenization.materials import Material

        return Material.from_config(self._elastic_config(Units()))

    def moduli(self, average: str = "hill") -> tuple[float, float]:
        """The bulk and shear moduli (SI units): exact for an isotropic material; for a
        crystal or an anisotropic one, the ``"voigt"``, ``"reuss"`` or ``"hill"`` average
        over uniform orientations (a polycrystal without texture)."""
        from morphogen.homogenization.materials import bulk_shear

        if self.elasticity is None:
            raise ValueError(f"{self.name}: no elastic constants (a fluid)")
        if self.elasticity[0] == "isotropic":
            return bulk_shear(*self.elasticity[1])
        return self._material_si().moduli(average)

    def value(self, name: str, units=None, *, average: str = "hill"):
        """The value ``name`` in ``units`` (:class:`~morphogen.library.units.Units`, or what
        :meth:`~morphogen.library.units.Units.parse` reads; SI by default): a property of
        :data:`PROPERTIES`, or one derived from them (:data:`DERIVED`: the isotropic
        elastic constants, of the ``average`` of a crystal over its orientations, and of
        a transversely isotropic fibre its Young's modulus and Poisson's ratio along its
        axis; the volumetric heat capacity, the thermal diffusivity; the fracture energy
        from the toughness, ``K_IC^2 (1 - nu^2) / E`` in plane strain). A tensor of two
        values is (the transverse plane, the axis), of three its principal values."""
        from morphogen.homogenization.materials import young_poisson

        units = Units.parse(units)
        if name in self.values:
            return units.convert(self.values[name], PROPERTIES[name][0])
        given = ("isotropic", "transversely_isotropic")
        if name in ("young", "poisson") and self.symmetry in given:
            c = self.elasticity[1]  # the constants given; those along the fibres
            if self.symmetry == "isotropic":
                value = c[0] if name == "young" else c[1]
            else:
                value = c["axial_young"] if name == "young" else c["axial_poisson"]
            return units.convert(value, DERIVED[name][0])
        if name in ("young", "poisson", "bulk", "shear") and self.elasticity is not None:
            bulk, shear = self.moduli(average)
            young, poisson = young_poisson(bulk, shear)
            value = {"young": young, "poisson": poisson, "bulk": bulk, "shear": shear}[name]
            return units.convert(value, DERIVED[name][0])
        v = self.values
        if name == "heat_capacity" and {"density", "specific_heat"} <= set(v):
            return units.convert(v["density"] * v["specific_heat"], "heat_capacity")
        if name == "thermal_diffusivity" and {"density", "specific_heat", "conductivity"} <= set(v):
            k = np.mean(v["conductivity"]) if isinstance(v["conductivity"], tuple) else \
                v["conductivity"]  # fmt: skip
            return units.convert(float(k) / (v["density"] * v["specific_heat"]), "diffusivity")
        if name == "fracture_energy" and "toughness" in v and self.elasticity is not None:
            young, poisson = young_poisson(*self.moduli(average))
            energy = v["toughness"] ** 2 * (1.0 - poisson**2) / young
            return units.convert(energy, "fracture_energy")
        known = name in PROPERTIES or name in DERIVED
        raise ValueError(
            f"{self.name}: no {name}" if known else
            f"unknown property {name!r}; known: {', '.join([*PROPERTIES, *DERIVED])}"
        )  # fmt: skip

    def unit(self, name: str, units=None) -> str:
        """The name of the unit of the value ``name`` in ``units``."""
        return unit_name(name, units)

    # -- its material --------------------------------------------------------------------

    def _elastic_config(self, units: Units, isotropic: bool = False) -> dict:
        """The elastic constants of the material in ``units`` (a mapping of
        :meth:`~morphogen.homogenization.materials.Material.from_config`)."""
        if self.elasticity is None:
            return {}
        stress = units.factor("stress")
        kind, values = self.elasticity
        if kind == "isotropic" or isotropic:
            from morphogen.homogenization.materials import young_poisson

            young, poisson = values if kind == "isotropic" else young_poisson(*self.moduli())
            return {"young": young / stress, "poisson": poisson}
        if kind == "transversely_isotropic":
            return {"hexagonal": [v / stress for v in _transverse_stiffness(values)]}
        if kind == "orthotropic":
            return {"stiffness": (orthotropic_stiffness(values) / stress).tolist()}
        if kind in ("trigonal", "orthorhombic"):
            return {"stiffness": (crystal_stiffness(kind, values) / stress).tolist()}
        if kind == "stiffness":
            return {"stiffness": [[v / stress for v in row] for row in values]}
        return {kind: [v / stress for v in values]}

    def config(self, units=None, *, behaviour: str | None = None, isotropic: bool = False) -> dict:
        """The material of the entry as a mapping of the configurations
        (:meth:`~morphogen.homogenization.materials.Material.from_config`), its values in
        ``units``: its elastic constants (those of a crystal in its axes, those of a
        transversely isotropic material as hexagonal ones about the axis 3, those of a
        trigonal or orthorhombic crystal and of an orthotropic material as their stiffness
        in their axes), its density,
        its conductivities, expansion, electrical conductivity, permittivity, permeability
        and refractive index; with ``behaviour``, that one of its behaviours. ``isotropic``:
        a crystal or an anisotropic material as the polycrystal of its Hill average
        (its tensors as their means), for the forms that take isotropic materials."""
        units = Units.parse(units)
        out = self._elastic_config(units, isotropic)
        anisotropic = not (self.isotropic or isotropic)
        for key in MATERIAL:
            if key not in self.values:
                continue
            value = self.value(key, units)
            if key in TENSORS and isinstance(value, tuple):
                if not anisotropic:
                    value = float(np.mean(value))
                elif len(value) == 2:
                    value = [value[0], value[0], value[1]]
                else:
                    value = list(value)
            elif key == "refractive_index" and isinstance(value, tuple):
                value = list(value)
            out[key] = value
        if behaviour is not None:
            if behaviour not in self.behaviours:
                given = ", ".join(self.behaviours) or "none"
                raise ValueError(
                    f"{self.name}: no behaviour {behaviour!r} (its behaviours: {given})"
                )
            out[behaviour] = _convert_behaviour(behaviour, self.behaviours[behaviour], units)
        if not out:
            raise ValueError(f"{self.name}: no property that a material of morphoGen holds")
        return out

    def material(self, units=None, *, behaviour: str | None = None, isotropic: bool = False,
                 **changes):  # fmt: skip
        """The :class:`~morphogen.homogenization.materials.Material` of the entry in
        ``units`` (see :meth:`config`), with ``changes``: values that replace its own or
        add to them, in the same units (``young=3.2``; ``young`` and ``poisson``, or
        ``bulk`` and ``shear``, in place of the constants of a crystal; ``plasticity``...)."""
        from morphogen.homogenization.materials import Material

        spec = self.config(units, behaviour=behaviour, isotropic=isotropic)
        if changes:
            spec = _changed(spec, changes, self.name)
        return Material.from_config(spec)

    def fluid(self):
        """The fluid of the entry for the acoustics of porous media
        (:class:`~morphogen.homogenization.acoustics.Fluid`, SI units): a gas with its
        density, viscosity, ratio of specific heats, Prandtl number and pressure."""
        from morphogen.homogenization.acoustics import Fluid

        needed = ("density", "viscosity", "heat_ratio", "prandtl", "pressure")
        missing = [k for k in needed if k not in self.values]
        if missing:
            raise ValueError(f"{self.name}: not a gas of the acoustics (no {', '.join(missing)})")
        return Fluid(**{k: float(self.values[k]) for k in needed})

    def rows(self, units=None) -> list[dict]:
        """The values of the entry, one row per value: its name, value, unit and what it is
        (the elastic constants first, those derived from a crystal said so)."""
        units = Units.parse(units)
        rows = []
        if self.elasticity is not None:
            kind, values = self.elasticity
            stress = units.factor("stress")
            axes = "the axes of the crystal"
            if kind in ("transversely_isotropic", "orthotropic"):
                for key in TRANSVERSE if kind == "transversely_isotropic" else ORTHOTROPIC:
                    if key in values:
                        modulus = "poisson" not in key
                        rows.append(_row(key, values[key] / (stress if modulus else 1.0),
                                         units.name("stress") if modulus else "",
                                         _ENGINEERING_NAMES[key]))  # fmt: skip
            if kind == "transversely_isotropic":
                kind, values = "hexagonal", _transverse_stiffness(values)
                axes = "the axes of the fibre, its axis 3 along it"
            if kind in CRYSTAL_CONSTANTS:
                for n, v in zip(CRYSTAL_CONSTANTS[kind], values, strict=True):
                    rows.append(_row(n, v / stress, units.name("stress"),
                                     f"elastic constant in {axes}"))  # fmt: skip
            note = "" if self.isotropic else " (Hill's average over the orientations)"
            for key in () if self.symmetry == "transversely_isotropic" else (
                    "young", "poisson", "bulk", "shear"):  # fmt: skip
                rows.append(_row(key, self.value(key, units), self.unit(key, units),
                                 DERIVED[key][1] + note))  # fmt: skip
        for key, (_, what) in PROPERTIES.items():
            if key in self.values:
                rows.append(_row(key, self.value(key, units), self.unit(key, units), what))
        for key in ("heat_capacity", "thermal_diffusivity", "fracture_energy"):
            if key not in self.values and self.has(key):
                what = DERIVED.get(key, PROPERTIES.get(key))[1]
                if key == "fracture_energy":
                    what = "critical energy release rate from the toughness (plane strain)"
                rows.append(_row(key, self.value(key, units), self.unit(key, units), what))
        return rows


#: What the engineering constants of a transversely isotropic or orthotropic material are
_ENGINEERING_NAMES = {
    "axial_young": "Young's modulus along the axis",
    "transverse_young": "Young's modulus across the axis",
    "axial_poisson": "Poisson's ratio of a tension along the axis",
    "axial_shear": "shear modulus of the planes that hold the axis",
    "transverse_poisson": "Poisson's ratio of the transverse plane",
    **{f"young_{i}": f"Young's modulus along the axis {i}" for i in "123"},
    **{f"shear_{p}": f"shear modulus of the plane {p}" for p in ("23", "13", "12")},
    **{
        f"poisson_{i}{j}": f"Poisson's ratio: the contraction along {j} of a tension along {i}"
        for i in "123"
        for j in "123"
        if i != j
    },
}


def _row(name: str, value, unit: str, what: str) -> dict:
    return {"property": name, "value": value, "unit": unit, "description": what}


#: The groups of keys of a material that a change replaces together
_CRYSTAL = ("cubic", "hexagonal", "stiffness")


def _changed(spec: dict, changes: dict, name: str) -> dict:
    """The mapping of an entry's material with ``changes`` (see :meth:`Entry.material`)."""
    out = dict(spec)
    keys = set(changes)
    if keys & {"unidirectional", "zmat", "library"}:
        raise ValueError(f"{name}: unidirectional, zmat and library are not changes of a material")
    if keys & {*_CRYSTAL, "bulk", "shear"}:
        for k in ("young", "poisson", *_CRYSTAL):
            out.pop(k, None)
    elif keys & {"young", "poisson"}:
        if any(k in out for k in _CRYSTAL):
            if not {"young", "poisson"} <= keys:
                raise ValueError(
                    f"{name}: a crystal; give young and poisson both to make it isotropic"
                )
            for k in _CRYSTAL:
                out.pop(k, None)
    out.update(changes)
    return out


def _check_values(values: dict, elasticity) -> None:
    """The values of an entry checked: their signs, the tensors against its symmetry."""
    kind = None if elasticity is None else elasticity[0]
    for key, value in values.items():
        if key in TENSORS:
            n = len(value) if isinstance(value, tuple) else 1
            if n == 2 and kind not in ("hexagonal", "trigonal", "transversely_isotropic"):
                raise ValueError(
                    f"{key}: two values (the transverse plane, the axis) for a hexagonal, "
                    "trigonal or transversely isotropic material"
                )
            if n == 3 and kind in (None, "isotropic", "cubic"):
                raise ValueError(f"{key}: three principal values for an anisotropic material")
            if n > 3:
                raise ValueError(f"{key}: one value, two or three principal values")
            if key != "expansion":
                _positive(key, value, zero=key == "electrical_conductivity")
        elif key == "refractive_index":
            n = value if isinstance(value, tuple) else (value,)
            if len(n) > 2 or n[0] <= 0.0 or (len(n) == 2 and n[1] < 0.0):
                raise ValueError("refractive_index: n > 0, or (n, k) with k >= 0")
        elif key == "elongation":
            _positive(key, value, zero=True)
        elif key == "heat_ratio":
            if not value >= 1.0:
                raise ValueError("heat_ratio: at least 1")
        else:
            if isinstance(value, tuple):
                raise ValueError(f"{key}: one value")
            _positive(key, value)


class Library:
    """A library of materials: its entries by name (:class:`Entry`) and the references of
    their sources. ``library[name]`` (a name or an alias, in any case, words separated by
    spaces or hyphens too) gives an entry, :meth:`material` its material;
    :meth:`load` reads files, :meth:`extended` adds those of a user."""

    def __init__(self, entries=(), sources: dict | None = None):
        self._entries: dict[str, Entry] = {}
        self._aliases: dict[str, str] = {}
        self.sources: dict[str, str] = dict(sources or {})
        for e in entries:
            self._add(e)

    def _add(self, entry: Entry, replace: bool = False) -> None:
        if entry.name in self._entries and not replace:
            raise ValueError(
                f"{entry.origin}: {entry.name} is already in the library "
                f"({self._entries[entry.name].origin})"
            )
        if entry.name in self._entries:
            old = self._entries.pop(entry.name)
            log.info("library: %s of %s replaces that of %s", entry.name, entry.origin, old.origin)
            for a in old.aliases:
                self._aliases.pop(a, None)
        for a in entry.aliases:
            owner = self._aliases.get(a) or (a if a in self._entries else None)
            if owner is not None and owner != entry.name:
                if not replace:
                    raise ValueError(f"{entry.origin}: the alias {a} of {entry.name} names {owner}")
                self._aliases.pop(a, None)
        if entry.name in self._aliases and self._aliases[entry.name] != entry.name:
            if not replace:
                raise ValueError(
                    f"{entry.origin}: {entry.name} is an alias of {self._aliases[entry.name]}"
                )
            del self._aliases[entry.name]
        self._entries[entry.name] = entry
        for a in entry.aliases:
            self._aliases[a] = entry.name

    # -- reading -------------------------------------------------------------------------

    @classmethod
    def load(cls, *paths) -> Library:
        """The library of the files ``paths`` (YAML or JSON; a folder: its ``.yaml``,
        ``.yml`` and ``.json`` files in the order of their names), each a mapping of its
        ``materials`` (name: entry) and the ``sources`` they cite (key: reference); an
        entry of a later file replaces the one of the same name."""
        out = cls()
        for path in paths:
            out._read(Path(path), replace=True)
        out._check_sources()
        return out

    def extended(self, *paths) -> Library:
        """This library with the entries and sources of the files ``paths`` (see
        :meth:`load`), which replace its own of the same names."""
        out = Library(self._entries.values(), self.sources)
        for path in paths:
            out._read(Path(path), replace=True)
        out._check_sources()
        return out

    def _read(self, path: Path, replace: bool) -> None:
        if path.is_dir():
            suffixes = (".yaml", ".yml", ".json")
            files = sorted(p for p in path.iterdir() if p.suffix.lower() in suffixes)
            for f in files:
                self._read(f, replace)
            return
        if not path.is_file():
            raise ValueError(f"library: no file {path}")
        text = path.read_text(encoding="utf-8")
        try:
            if path.suffix.lower() == ".json":
                data = json.loads(text)
            else:
                import yaml

                data = yaml.safe_load(text)
        except Exception as exc:
            raise ValueError(f"library: {path} is not a file of YAML or JSON ({exc})") from None
        if not isinstance(data, dict) or not set(data) <= {"materials", "sources"} or not data:
            raise ValueError(f"library: {path} holds a mapping of its materials and sources")
        sources = data.get("sources") or {}
        if not isinstance(sources, dict) or not all(isinstance(v, str) for v in sources.values()):
            raise ValueError(f"library: the sources of {path} are a mapping key: reference")
        self.sources.update({str(k): v.strip() for k, v in sources.items()})
        materials = data.get("materials") or {}
        if not isinstance(materials, dict):
            raise ValueError(f"library: the materials of {path} are a mapping name: entry")
        own = set()
        for name, spec in materials.items():
            if name in own:
                raise ValueError(f"library: {name} twice in {path}")
            own.add(name)
            self._add(Entry.from_mapping(str(name), spec, origin=str(path)), replace=replace)

    def _check_sources(self) -> None:
        for e in self._entries.values():
            missing = [s for s in e.sources if s not in self.sources]
            if missing:
                raise ValueError(
                    f"{e.origin}: {e.name} cites {', '.join(missing)}, not among the sources"
                )

    # -- looking up ----------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self):
        return iter(sorted(self._entries.values(), key=lambda e: (e.category, e.name)))

    def __contains__(self, name) -> bool:
        return self._resolve(name) is not None

    def _resolve(self, name) -> str | None:
        key = key_of(name)
        return key if key in self._entries else self._aliases.get(key)

    def __getitem__(self, name) -> Entry:
        found = self._resolve(name)
        if found is None:
            raise ValueError(self._unknown(name))
        return self._entries[found]

    def get(self, name, default=None):
        found = self._resolve(name)
        return self._entries[found] if found is not None else default

    def _unknown(self, name) -> str:
        key = key_of(name)
        known = sorted([*self._entries, *self._aliases])
        close = difflib.get_close_matches(key, known, n=3, cutoff=0.6)
        close += [k for k in known if key and key in k and k not in close][: 3 - len(close)]
        names = sorted({self._aliases.get(c, c) for c in close})
        hint = f"; did you mean {' or '.join(names)}?" if names else ""
        return (f"unknown material {name!r}{hint} (the library lists its {len(self)} "
                "materials: morphogen materials, or morphogen.library.names())")  # fmt: skip

    def names(self, category: str | None = None) -> list[str]:
        """The names of the entries (of one ``category``), by category and name."""
        return [e.name for e in self if category is None or e.category == category]

    @property
    def categories(self) -> list[str]:
        """The categories of the entries, sorted."""
        return sorted({e.category for e in self._entries.values()})

    def search(self, text: str | None = None, *, category: str | None = None, has=()) -> list:
        """The entries whose name, aliases, title or description hold ``text`` (in any
        case), of one ``category``, that give the values ``has`` (names of
        :data:`PROPERTIES` and :data:`DERIVED`)."""
        words = key_of(text).split("_") if text else []
        has = [has] if isinstance(has, str) else list(has)
        out = []
        for e in self:
            if category is not None and e.category != category:
                continue
            hay = key_of(" ".join([e.name, *e.aliases, e.title, e.description]))
            if not all(w in hay for w in words):
                continue
            if not all(e.has(h) for h in has):
                continue
            out.append(e)
        return out

    def material(self, name, units=None, *, behaviour: str | None = None,
                 isotropic: bool = False, **changes):  # fmt: skip
        """The material of the entry ``name`` in ``units`` (:meth:`Entry.material`)."""
        return self[name].material(units, behaviour=behaviour, isotropic=isotropic, **changes)

    def reference(self, key: str) -> str:
        """The reference of a source."""
        if key not in self.sources:
            raise ValueError(f"no source {key!r} in the library")
        return self.sources[key]

    # -- tables and charts ---------------------------------------------------------------

    def table(self, entries=None, properties=("density", "young", "poisson", "conductivity",
                                               "expansion"), units=None) -> list[dict]:  # fmt: skip
        """One row per entry (all, or those given by name or as entries): its name,
        category, title and the values of ``properties`` in ``units`` (None where it has
        none; a tensor as the mean of its principal values, the elastic constants of a
        crystal as those of its Hill average)."""
        units = Units.parse(units)
        rows = []
        chosen = list(self) if entries is None else [
            e if isinstance(e, Entry) else self[e] for e in entries]  # fmt: skip
        for e in chosen:
            row = {"name": e.name, "category": e.category, "title": e.title}
            for p in properties:
                try:
                    v = e.value(p, units)
                except ValueError:
                    v = None
                if isinstance(v, tuple):
                    v = v[0] if p == "refractive_index" else float(np.mean(v))
                row[p] = v
            rows.append(row)
        return rows

    def ashby(self, path, x: str = "density", y: str = "young", *, units=None,
              categories=None, theme: str = "light", title: str | None = None):  # fmt: skip
        """An Ashby chart of the entries (needs matplotlib): ``y`` against ``x`` (names of
        :data:`PROPERTIES` and :data:`DERIVED`) on logarithmic axes, one family per
        category: those of ``categories`` (all by default) in their order, the first three
        in colour and the others folded, as :func:`morphogen.results.ashby_chart` draws
        them (by default the metals, ceramics and polymers in colour); the file of the
        chart."""
        from morphogen.results import ashby_chart

        units = Units.parse(units)

        def label(p):
            what = (PROPERTIES.get(p) or DERIVED.get(p) or (None, p.replace("_", " ")))[1]
            unit = unit_name(p, units) if p in PROPERTIES or p in DERIVED else ""
            return f"{what} ({unit})" if unit else what

        lx, ly = label(x), label(y)
        records = []
        for row in self.table(properties=(x, y), units=units):
            if categories is not None and row["category"] not in categories:
                continue
            if row[x] is None or row[y] is None:
                continue
            records.append({lx: row[x], ly: row[y], "category": row["category"],
                            "run_name": row["name"]})  # fmt: skip
        if not records:
            raise ValueError(f"no material of the library gives {x} and {y}")
        groups = list(categories) if categories is not None else ["metal", "ceramic", "polymer"]
        return ashby_chart(
            records,
            path,
            lx,
            ly,
            by="category",
            groups=groups,
            theme=theme,
            title=title or "The library of materials",
        )


def _environment_paths() -> tuple[str, ...]:
    raw = os.environ.get(ENVIRONMENT, "")
    return tuple(p for p in raw.split(os.pathsep) if p.strip())


@functools.lru_cache(maxsize=8)
def _cached(paths: tuple[str, ...]) -> Library:
    return Library.load(DATA, *paths)


def default_library() -> Library:
    """The library of morphoGen (the files of its folder ``library/data``) with the files
    and folders of the environment variable ``MORPHOGEN_LIBRARY`` (:data:`ENVIRONMENT`),
    whose entries replace those of the same names; read once for each value of it."""
    return _cached(_environment_paths())


def resolve_library(library=None, paths=()) -> Library:
    """A library given as itself, as files (a path or a list of them, added to the
    default library), or the default library; with more ``paths``."""
    if library is None:
        base = default_library()
    elif isinstance(library, Library):
        base = library
    else:
        files = [library] if isinstance(library, (str, os.PathLike)) else list(library)
        base = default_library().extended(*files)
    return base.extended(*paths) if paths else base
