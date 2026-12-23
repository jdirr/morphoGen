"""The library of materials: the constituents of microstructures by name — metals and
alloys, single crystals and minerals, rocks, ceramics and glasses, polymers and
elastomers, fibres, biological tissues and woods, fluids — with their properties and the
references they come from, for the computations.

The phases of a study take a material of the library by its name, in Python,
in configuration files, on the command line and in the graphical interface; its
properties are then those of every computation (the elastic constants, isotropic or of
a crystal, the density, the thermal conductivity and expansion, the electrical
conductivity, the permittivity and the permeability, the refractive index), and its
other values (specific heat, strengths, toughness, melting point, the properties of
fluids) are given by :meth:`Entry.value` to the modules that need them::

    import morphogen as mg

    epoxy = mg.library.material("epoxy", units="GPa")      # a Material, moduli in GPa
    glass = mg.library.material("e_glass", units="GPa")
    out = mg.homogenization.homogenize(image, {0: epoxy, 1: glass},
                                       properties=["bulk_modulus", "conductivity"])
    mg.library.entry("aluminium_6061_t6").value("yield_strength", "MPa")  # 276.0
    mg.library.names("polymer")                            # the polymers of the library

In a configuration, a phase names a material of the library, or names one with values of
its own that replace some of the library's; ``units`` says in which units the library
gives its values (the moduli in GPa here; SI units by default, see
:class:`~morphogen.library.units.Units`), and ``libraries`` adds files of materials of
one's own:

.. code-block:: yaml

    homogenization:
      materials:
        units: GPa
        0: epoxy                                   # the epoxy of the library
        1: {library: e_glass, young: 72.0}         # E-glass, its modulus replaced (GPa)
        2: void

When the phases mix values of the library with values written by hand, the units must be
given (``units``), since the library cannot know those of the hand-written values.

**Units.** The library keeps its values in SI units (the permittivity and the
permeability relative to the vacuum) and gives them in the units of a study
(:mod:`morphogen.library.units`).

**Entries.** Each material is an :class:`Entry`: its name and aliases, its category, its
values with the temperature they hold at, its sources (the references of
:attr:`Library.sources`) and a note on what the values are (typical values of a grade,
minimum values of a standard, the measures of a paper). The values of a library are
representative values to start a study from: those of a given material, of its grade,
state and temperature, should replace them where they matter.

**The users' libraries.** A file of materials (YAML or JSON) has the form of those of
morphoGen (``morphogen/library/data``): a mapping of its ``materials`` and of the
``sources`` they cite; its entries are added by :meth:`Library.extended`, by the
``libraries`` of a configuration, or for every study by the environment variable
``MORPHOGEN_LIBRARY`` (files and folders separated as the paths of the system are), and
replace those of morphoGen of the same names.
"""

from __future__ import annotations

from pathlib import Path

from morphogen._utils import as_name, as_switch
from morphogen.library.entries import (
    BEHAVIOURS,
    CRYSTAL_CONSTANTS,
    DATA,
    DERIVED,
    ELASTIC,
    ENVIRONMENT,
    ORTHOTROPIC,
    PROPERTIES,
    TRANSVERSE,
    Entry,
    Library,
    default_library,
    key_of,
    resolve_library,
    unit_name,
)
from morphogen.library.units import KINDS, Units, quantity

__all__ = [
    "BEHAVIOURS",
    "CRYSTAL_CONSTANTS",
    "DATA",
    "DERIVED",
    "ELASTIC",
    "ENVIRONMENT",
    "KINDS",
    "ORTHOTROPIC",
    "PROPERTIES",
    "TRANSVERSE",
    "Entry",
    "Library",
    "Units",
    "default_library",
    "entry",
    "key_of",
    "material",
    "materials_record",
    "names",
    "quantity",
    "resolve_library",
    "search",
    "unit_name",
]

#: The names of a void in the configurations (not materials of the library)
VOID_NAMES = ("void", "pore", "pores", "empty")
#: The keys of a mapping of materials that are not phases: the units of the values of the
#: library and the files of the users' libraries
OPTIONS = ("units", "libraries")
#: The keys of a material that hold no dimension (the others need the units of the study
#: when they meet values of the library)
_DIMENSIONLESS = {"poisson", "expansion", "swelling", "refractive_index", "library", "behaviour",
                  "isotropic", "void"}  # fmt: skip


def entry(name, library=None) -> Entry:
    """The entry ``name`` of the library (:func:`default_library` by default)."""
    return resolve_library(library)[name]


def material(name, units=None, *, behaviour: str | None = None, isotropic: bool = False,
             library=None, **changes):  # fmt: skip
    """The :class:`~morphogen.homogenization.materials.Material` of the entry ``name`` in
    ``units`` (SI by default; ``"GPa"``, ``"MPa mm"``, a mapping: see
    :class:`~morphogen.library.units.Units`), with one of its behaviours on request and
    ``changes`` in the same units (:meth:`Entry.material`)."""
    return resolve_library(library)[name].material(
        units, behaviour=behaviour, isotropic=isotropic, **changes
    )


def names(category: str | None = None, library=None) -> list[str]:
    """The names of the materials of the library (of one ``category``)."""
    return resolve_library(library).names(category)


def search(text: str | None = None, *, category: str | None = None, has=(), library=None):
    """The entries of the library that match (:meth:`Library.search`)."""
    return resolve_library(library).search(text, category=category, has=has)


def is_reference(spec) -> bool:
    """Whether the material ``spec`` of a configuration names an entry of the library: a
    name other than that of a void, or a mapping with ``library``."""
    name = as_name(spec)
    if name is not None:
        return name.strip().lower() not in VOID_NAMES
    return isinstance(spec, dict) and "library" in spec


def from_reference(spec, units=None, library=None):
    """The material of a configuration that names an entry of the library: its name, or a
    mapping of ``library`` (the name), ``behaviour`` (one of its behaviours),
    ``isotropic`` (a crystal as its Hill average) and values of its own in ``units``."""
    lib = resolve_library(library)
    name = as_name(spec)
    if name is not None:
        return lib[name].material(units)
    rest = dict(spec)
    given = rest.pop("library")
    name = as_name(given)
    if name is None:
        raise ValueError(f"library: the name of a material of the library, got {given!r}")
    behaviour = rest.pop("behaviour", None)
    isotropic = rest.pop("isotropic", None)  # (a crystal as its Hill average)
    isotropic = isotropic is not None and as_switch(isotropic, "isotropic")
    return lib[name].material(units, behaviour=behaviour, isotropic=isotropic, **rest)


def _uses_library(spec) -> bool:
    if is_reference(spec):
        return True
    if isinstance(spec, dict) and isinstance(spec.get("unidirectional"), dict):
        u = spec["unidirectional"]
        return _uses_library(u.get("fibre")) or _uses_library(u.get("matrix"))
    return False


def _own_values(spec) -> bool:
    """Whether a material of a configuration writes values with a dimension of its own."""
    if isinstance(spec, str) or not isinstance(spec, dict):
        return False
    if "unidirectional" in spec:
        u = spec["unidirectional"] if isinstance(spec["unidirectional"], dict) else {}
        own = _own_values(u.get("fibre")) or _own_values(u.get("matrix"))
        return own or "density" in spec
    return any(v is not False for k, v in spec.items() if k not in _DIMENSIONLESS)


def split_options(spec) -> tuple[dict, dict]:
    """The phases of a mapping of materials and its options (:data:`OPTIONS`)."""
    if not isinstance(spec, dict):
        return spec, {}
    options = {k: spec[k] for k in OPTIONS if k in spec}
    return {k: v for k, v in spec.items() if k not in OPTIONS}, options


def check_units(phases: dict, units_given: bool) -> None:
    """The units required where the phases mix values of the library with values written
    by hand (see the module)."""
    if units_given:
        return
    library = sorted(str(k) for k, v in phases.items() if _uses_library(v))
    own = sorted(str(k) for k, v in phases.items() if _own_values(v))
    if library and own:
        raise ValueError(
            f"materials: phase(s) {', '.join(library)} take values of the library and "
            f"phase(s) {', '.join(own)} write values of their own: give their units "
            "(materials.units: SI, GPa, 'MPa mm' or a mapping), in which the library gives "
            "its values"
        )


def _name(spec) -> str:
    return str(spec["library"] if isinstance(spec, dict) else spec)


def materials_record(spec, units=None, library=None) -> dict:
    """The materials of the library in a mapping of materials, for the record of a run:
    for each phase that takes one (or a tow of fibres and a matrix of the library), its
    name (or those of its fibre and matrix), the units and the values it was given (a
    mapping of the configurations)."""
    from morphogen.homogenization.materials import Material

    phases, options = split_options(spec)
    if not isinstance(phases, dict):
        return {}
    units = Units.parse(units if units is not None else options.get("units"))
    lib = resolve_library(library, _paths(options.get("libraries")))
    out = {}
    for key, value in phases.items():
        if not _uses_library(value):
            continue
        if is_reference(value):
            name = lib[_name(value)].name
        else:  # a tow: the materials of the library of its fibre and matrix
            tow = value["unidirectional"]
            name = {part: lib[_name(tow[part])].name for part in ("fibre", "matrix")
                    if is_reference(tow.get(part))}  # fmt: skip
        material = Material.from_config(value, units=units, library=lib)
        out[str(key)] = {"name": name, "units": units.to_config(),
                         "material": material.to_config()}  # fmt: skip
    return out


def _paths(value) -> tuple:
    """The files of the option ``libraries``: one, or a list of them."""
    if value is None:
        return ()
    files = value if isinstance(value, (list, tuple)) else [value]
    if not all(isinstance(file, Path) or as_name(file) for file in files):
        raise ValueError(f"libraries: a file of materials, or a list of files, got {value!r}")
    return tuple(str(file) for file in files)


def options_library(options: dict, library=None):
    """The library of a mapping of materials: ``library`` (or the default one) with the
    files of its ``libraries``."""
    return resolve_library(library, _paths(options.get("libraries")))
