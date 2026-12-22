"""The tools of the tab Materials of the interface: the library of materials of morphoGen
(:mod:`morphogen.library`) — its materials with their values side by side and on an Ashby
chart, and the values, the sources and the configuration of one of them. The editors of
the materials of the phases, in the other tabs, give a phase a material of the library by
its name: its moduli in GPa, its other values in SI units (:func:`editor_entries`)."""

from __future__ import annotations

from morphogen._utils import write_yaml
from morphogen.gui.tools import Field, matrix_rows, tab, tool

tab(
    "materials",
    "Materials",
    "The library of materials of morphoGen: metals and alloys, single crystals, ceramics "
    "and glasses, polymers and elastomers, fibres and fluids, with their elastic constants, "
    "densities, thermal, electrical and optical properties, strengths and the references "
    "they come from. The editors of the materials of the phases of the other tabs give a "
    "phase one of them by its name.",
    order=35,
)

#: The units of the tables of the library
UNITS = (
    ("GPa", "the moduli in GPa, the rest in SI units"),
    ("MPa", "the moduli in MPa, the rest in SI units"),
    ("SI", "SI units"),
    ("MPa mm", "the stresses in MPa, the lengths in mm"),
)
#: The values of the tables of the library and of the axes of its chart
VALUES = (
    ("density", "density"),
    ("young", "Young's modulus"),
    ("poisson", "Poisson's ratio"),
    ("shear", "shear modulus"),
    ("bulk", "bulk modulus"),
    ("conductivity", "thermal conductivity"),
    ("expansion", "thermal expansion"),
    ("specific_heat", "specific heat"),
    ("electrical_conductivity", "electrical conductivity"),
    ("permittivity", "permittivity (relative)"),
    ("refractive_index", "refractive index"),
    ("yield_strength", "yield strength"),
    ("tensile_strength", "tensile strength"),
    ("toughness", "fracture toughness"),
    ("melting_point", "melting point"),
)


def _library():
    from morphogen.library import default_library

    return default_library()


def editor_entries() -> list[dict]:
    """The materials of the library that the editors of the materials of the phases offer:
    those of isotropic elasticity (not the crystals, whose grains turn them, nor the
    fibres transversely isotropic, which the configurations and Python give), with their
    Young's modulus in GPa and Poisson's ratio."""
    out = []
    for e in _library():
        if not e.elastic or not e.isotropic:
            continue
        out.append({"name": e.name, "title": e.title, "category": e.category,
                    "young": e.value("young", "GPa"), "poisson": e.value("poisson")})  # fmt: skip
    return out


def editor_material(name: str, unit: str = "GPa") -> dict:
    """The mapping of the material of the library ``name`` that an editor of the
    materials of the phases gives: its moduli in ``unit`` (that of the field of the
    editor, GPa by default), its other values in SI units."""
    e = _library()[name]
    if not e.elastic or not e.isotropic:
        raise ValueError(
            f"{e.name}: the editors of the phases take isotropic materials (a crystal or a "
            "fibre from a configuration or from Python)"
        )
    return e.config(unit)


def _categories() -> tuple:
    return (("all", "every category"), *((c, c) for c in _library().categories))


def _names() -> tuple:
    return tuple((e.name, f"{e.title} ({e.category})") for e in _library())


@tool(
    "material_library",
    "materials",
    "Library of materials",
    "The materials of the library of morphoGen side by side: their values in the units "
    "chosen (the crystals by the Hill average of their orientations, the fibres along "
    "their axis), and an Ashby chart of two of them, a family per category.",
    [
        Field("category", "choice", "all", choices=_categories()),
        Field(
            "search",
            "str",
            "",
            label="names that hold",
            doc="the materials whose names, aliases or descriptions hold these words",
        ),
        Field("units", "choice", "GPa", choices=UNITS),
        Field(
            "values",
            "choices",
            ["density", "young", "poisson", "conductivity", "expansion"],
            choices=VALUES,
            label="values of the table",
        ),
        Field("x", "choice", "density", choices=VALUES, label="chart: along x"),
        Field("y", "choice", "young", choices=VALUES, label="chart: along y"),
    ],
    order=1,
    groups=(("Ashby chart", "x"),),
    menu="Library",
)
def material_library(p: dict, ctx) -> dict:
    from morphogen.library import Units, unit_name

    library = _library()
    category = None if p["category"] == "all" else p["category"]
    entries = library.search(p["search"] or None, category=category)
    if not entries:
        raise ValueError("no material of the library matches the category and the words")
    units = Units.parse(p["units"])
    values = list(p["values"] or ["density", "young"])
    rows = library.table(entries, values, units)
    named = [{"name": r["name"], "title": r["title"], "category": r["category"],
              **{f"{v} ({unit_name(v, units)})" if unit_name(v, units) else v: r[v]
                 for v in values}} for r in rows]  # fmt: skip
    ctx.table(named, "library", "the materials of the library", shown=len(named))
    categories = ", ".join(sorted({e.category for e in entries}))
    out = {"materials": len(entries), "categories": categories, "units": units.describe()}
    try:
        chart = library.ashby(ctx.path("ashby.png"), p["x"], p["y"], units=units,
                              categories=None if category is None else [category])  # fmt: skip
        library.ashby(ctx.path("ashby.svg"), p["x"], p["y"], units=units,
                      categories=None if category is None else [category])  # fmt: skip
        ctx.figures.append({"title": f"{p['y']} against {p['x']}", "url": ctx.url(chart.name)})
    except ValueError as exc:  # no material gives both values
        out["chart"] = str(exc)
    except ImportError:  # pragma: no cover - matplotlib
        out["chart"] = "matplotlib is needed"
    return {"values": out, "title": "Library of materials"}


@tool(
    "library_material",
    "materials",
    "A material of the library",
    "The values of a material of the library in the units chosen, with what each is, the "
    "references they come from and its note; the elastic constants of a crystal or of a "
    "fibre with its stiffness in its axes; the material as the block of a configuration "
    "(material.yaml).",
    [
        Field("material", "choice", "epoxy", choices=_names(), required=True),
        Field("units", "choice", "GPa", choices=UNITS),
    ],
    order=2,
    menu="Library",
)
def library_material(p: dict, ctx) -> dict:
    from morphogen.homogenization.materials import Material
    from morphogen.library import Units

    library = _library()
    e = library[p["material"]]
    units = Units.parse(p["units"])
    rows = [{"value": r["property"], "number": r["value"] if not isinstance(r["value"], tuple)
             else " ".join(f"{v:.6g}" for v in r["value"]), "unit": r["unit"],
             "what": r["description"]} for r in e.rows(units)]  # fmt: skip
    ctx.table(rows, "values", f"the values of {e.title}", shown=len(rows))
    ctx.table([{"key": k, "reference": library.reference(k)} for k in e.sources], "sources",
              "its sources")  # fmt: skip
    if not e.isotropic:
        stiffness = Material.from_config(e.config(units)).matrix("elastic")
        ctx.table(
            matrix_rows(stiffness),
            "stiffness",
            f"its stiffness in its axes ({units.name('stress')}; Voigt 11 22 33 23 31 12)",
        )
    config = {"materials": {"units": units.to_config(), 0: e.config(units)}}
    text = write_yaml(config, allow_unicode=True)
    ctx.path("material.yaml").write_text(
        f"# {e.title}, of the library of materials of morphoGen ({e.name})\n{text}",
        encoding="utf-8",
    )
    values = {"name": e.name, "category": e.category, "symmetry": e.symmetry}
    if e.temperature is not None:
        values["temperature (°C)"] = round(e.temperature - 273.15, 2)
    if e.behaviours:
        values["behaviours"] = ", ".join(e.behaviours)
    if e.note:
        values["note"] = e.note
    if e.elastic:
        k, g = e.moduli()
        values["bulk modulus (Hill)" if not e.isotropic else "bulk modulus"] = float(
            units.convert(k, "stress")
        )
        values["shear modulus (Hill)" if not e.isotropic else "shear modulus"] = float(
            units.convert(g, "stress")
        )
    return {"values": values, "title": e.title, "text": text}
