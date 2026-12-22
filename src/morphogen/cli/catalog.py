"""What the program offers: ``models``, ``template`` (configurations), ``materials``."""

from __future__ import annotations

import json
import sys
from importlib import resources
from pathlib import Path

from morphogen._utils import to_jsonable, write_yaml
from morphogen._version import __version__


def read_templates() -> dict[str, str]:
    """The text of each template by its name, in the order of the names on every machine (a folder
    is listed in the order of its disk)."""
    folder = resources.files("morphogen") / "templates"
    return {
        p.name[: -len(".yaml")]: p.read_text(encoding="utf-8")
        for p in sorted(folder.iterdir(), key=lambda p: p.name)
        if p.name.endswith(".yaml")
    }


def models_options(p) -> None:
    p.add_argument("name", nargs="?")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_models)


def cmd_models(args) -> int:
    from morphogen.models.base import get_model, list_models

    if args.name is None:
        for name in list_models():
            doc = (get_model(name).__doc__ or "").strip().splitlines()[0]
            print(f"{name:20s} {doc}")
        return 0
    cls = get_model(args.name)
    params = cls.parameters()
    if args.json:
        print(json.dumps({"name": cls.name, "parameters": params}, indent=2))
        return 0
    print(f"{cls.name}: {(cls.__doc__ or '').strip()}")
    print()
    print("phases: " + ", ".join(f"{k} = {v}" for k, v in cls.phases.items()))
    print("parameters:")
    for p in params:
        default = "required" if p["required"] else f"default {p['default']!r}"
        unit = f" [{p['unit']}]" if p["unit"] else ""
        print(f"  {p['name']} ({p['kind']}{unit}, {default}): {p['doc']}")
    return 0


def _number(value) -> str:
    """A value of the library for a table: four significant digits, a tensor its values."""
    if value is None:
        return "-"
    if isinstance(value, tuple):
        return " ".join(_number(v) for v in value)
    return f"{value:.4g}"


def materials_options(p) -> None:
    p.add_argument("names", nargs="*", help="materials of the library (omit to list them)")
    p.add_argument("--category", help="the materials of one category (metal, polymer...)")
    p.add_argument("--search", help="the materials whose names or descriptions hold this text")
    p.add_argument(
        "--units",
        help="the units of the values (SI by default; GPa: the moduli in GPa; 'MPa mm'...)",
    )
    p.add_argument(
        "--properties",
        nargs="+",
        default=["density", "young", "poisson", "conductivity", "expansion"],
        help="the values of the table (density, young, poisson, conductivity, expansion, "
        "specific_heat, electrical_conductivity, permittivity, refractive_index, "
        "yield_strength, tensile_strength, toughness...)",
    )
    p.add_argument(
        "--config",
        action="store_true",
        help="the materials named as the block 'materials' of a configuration (YAML), their "
        "values in the units",
    )
    p.add_argument("--phases", nargs="+", type=int, help="--config: the phase of each material")
    p.add_argument("--chart", help="an Ashby chart of the library in this file (.png, .svg, .pdf)")
    p.add_argument("--x", default="density", help="--chart: the value along x (density)")
    p.add_argument("--y", default="young", help="--chart: the value along y (young)")
    p.add_argument(
        "--library",
        action="append",
        help="a file (or folder) of materials of one's own added to the library (repeatable)",
    )
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_materials)


def cmd_materials(args) -> int:
    from morphogen import library as lib

    library = lib.resolve_library(args.library or None)
    units = lib.Units.parse(args.units)
    if args.chart:
        path = library.ashby(args.chart, args.x, args.y, units=units,
                             categories=args.category and [args.category])  # fmt: skip
        print(f"chart written to {path}")
        return 0
    if args.names:
        entries = [library[n] for n in args.names]
    else:
        entries = library.search(args.search, category=args.category)
        if not entries:
            raise ValueError("no material of the library matches (morphogen materials lists them)")
    if args.config:
        phases = args.phases or list(range(len(entries)))
        if len(phases) != len(entries):
            raise ValueError("--phases: one phase for each material named")
        block = {"units": units.to_config()}
        for phase, e in zip(phases, entries, strict=True):
            block[int(phase)] = e.config(units)
        text = write_yaml({"materials": block}, allow_unicode=True)
        names = ", ".join(f"{p}: {e.name}" for p, e in zip(phases, entries, strict=True))
        sys.stdout.write(f"# the materials of the library of morphoGen {__version__} ({names})\n")
        sys.stdout.write(text)
        return 0
    if args.json:
        if args.names:
            out = [{"name": e.name, "title": e.title, "category": e.category,
                    "units": units.to_config(), "values": e.rows(units), "sources": [
                        {"key": k, "reference": library.reference(k)} for k in e.sources],
                    "note": e.note, "material": e.config(units)} for e in entries]  # fmt: skip
        else:
            out = library.table(entries, args.properties, units)
        print(json.dumps(to_jsonable(out), indent=2))
        return 0
    if args.names:
        for e in entries:
            at = f", at {e.temperature - 273.15:.4g} °C" if e.temperature else ""
            print(f"{e.name}: {e.title} ({e.category}){at}")
            if e.description:
                print(f"  {e.description}")
            if e.aliases:
                print(f"  also: {', '.join(e.aliases)}")
            rows = e.rows(units)
            width = max(len(r["property"]) for r in rows)
            for r in rows:
                print(f"  {r['property']:<{width}s}  {_number(r['value']):>14s} {r['unit']:<12s} "
                      f"{r['description']}")  # fmt: skip
            if e.behaviours:
                print(f"  behaviours: {', '.join(e.behaviours)} (behaviour: NAME)")
            print("  sources:")
            for k in e.sources:
                print(f"    [{k}] {library.reference(k)}")
            if e.note:
                print(f"  note: {e.note}")
            print()
        print(f"units: {units.describe()}")
        return 0
    rows = library.table(entries, args.properties, units)
    heads = ["name", "category", *args.properties]
    names = {p: f"{p} ({lib.unit_name(p, units)})" if lib.unit_name(p, units) else p
             for p in args.properties}  # fmt: skip
    cells = [[r["name"], r["category"], *(_number(r[p]) for p in args.properties)] for r in rows]
    widths = [max(len(names.get(h, h)), *(len(c[i]) for c in cells)) for i, h in enumerate(heads)]
    print("  ".join(names.get(h, h).ljust(w) for h, w in zip(heads, widths, strict=True)))
    for c in cells:
        print("  ".join(v.ljust(w) for v, w in zip(c, widths, strict=True)))
    print(f"\n{len(rows)} materials; units: {units.describe()} (the crystals by the Hill average "
          "of their orientations, the fibres along their axis; morphogen materials NAME: all "
          "the values of a material and their sources)")  # fmt: skip
    return 0


def template_options(p) -> None:
    p.add_argument("name", nargs="?", help="template name (omit to list them)")
    p.add_argument("-o", "--output", help="write to this file")
    p.set_defaults(func=cmd_template)


def cmd_template(args) -> int:
    templates = read_templates()
    if args.name is None:
        for name in sorted(templates):
            print(name)
        return 0
    if args.name not in templates:
        raise ValueError(
            f"unknown template {args.name!r}; available: {', '.join(sorted(templates))}"
        )
    text = templates[args.name]
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"template written to {args.output}")
    else:
        sys.stdout.write(text)
    return 0
