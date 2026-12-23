"""The tools of the tab Mechanics for the plates periodic in their plane: their stiffness, their
guided waves, their sound, their stability and their strength, of a cell or of a panel
(:mod:`morphogen.homogenization.plates`)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from morphogen.gui.tools import LENGTH_UNITS, Field, given, tool
from morphogen.gui.tools._mechanics import BEHAVIOURS_FIELD, _elastic, _extra
from morphogen.units import length_unit

#: The densities of the phases and the transverse shear of the plate, as the tool of its
#: stiffness asks for them (the other tools of plates give them their own defaults and docs)
_PLATE_DENSITIES = Field(
    "densities",
    "floats",
    label="densities of the phases",
    doc="one per phase (blank: none), in kg/m³: the mass of the plate per unit area and "
    "its rotary inertia, and with them the sound that the plate lets through as a "
    "panel between two rooms (its transmission loss and its weighted sound reduction "
    "index Rw)",
)

_PLATE_SHEAR = Field(
    "shear",
    "bool",
    False,
    label="transverse shear",
    doc="the shear stiffness of Reissner and Mindlin (Q = F gamma) by the theory of the "
    "gradient of the bending moment of Lebée and Sab: the stresses of the moments that "
    "vary along the plate balanced on its cell (six more solutions), and the share of "
    "the warping that the shear forces leave out",
)

#: The fields that the tools of periodic plates share: the morphology, the materials of
#: its phases and their expansions and swellings, and the cell of the plate and its mesh
_PLATE_SOURCE = [
    Field("source", "item", label="morphology", required=True),
    Field(
        "materials",
        "materials",
        of="source",
        doc="isotropic elastic constants of the phases, or voids",
    ),
    Field(
        "expansions",
        "floats",
        label="thermal expansions of the phases",
        doc="one per phase, in the order of the materials (blank: none)",
    ),
    Field(
        "swellings",
        "floats",
        label="swellings of the phases",
        doc="the strains of a unit content of an absorbed species (moisture), one per phase "
        "(blank: none): the curvatures of hygromorphs",
    ),
]

_PLATE_CELL = [
    Field(
        "cell",
        "choice",
        "stacked",
        label="cell of the plate",
        choices=(
            ("stacked", "skins stacked over its section, the core with its phases"),
            ("space", "the morphology meshed in space: the cell of a plate of its height"),
        ),
    ),
    Field(
        "skins",
        "floats",
        [0.05, 0.05],
        label="thicknesses of the skins",
        unit="length",
        when={"cell": "stacked"},
        doc="the lower and the upper skin (0: none)",
    ),
    Field(
        "skin_phase",
        "int",
        label="phase of the skins",
        when={"cell": "stacked"},
        doc="blank: the first phase that is not a void",
    ),
    Field(
        "core",
        "float",
        label="height of the core",
        unit="length",
        when={"cell": "stacked"},
        doc="blank: the height of the domain",
    ),
    Field(
        "divisions",
        "int",
        2,
        label="layers of elements across the core",
        when={"cell": "stacked"},
    ),
    Field(
        "z",
        "float",
        label="height of the section",
        unit="length",
        when={"cell": "stacked"},
        doc="of the plane of the section (blank: the middle of the domain)",
    ),
    Field(
        "element_size",
        "float",
        unit="length",
        doc="largest edge of the elements (blank: 1/16 of the edge of the section, 1/8 of "
        "that of the domain in space)",
    ),
    Field(
        "order",
        "choice",
        "2",
        label="elements",
        choices=(
            ("2", "quadratic: 10-node tetrahedra (exact for layers)"),
            ("1", "linear: 4-node tetrahedra (fast; stiff in bending)"),
        ),
    ),
]

#: The units of the frequencies and of the deflections of the tools of plates
_PLATE_UNITS = [
    Field(
        "modulus_unit",
        "choice",
        "GPa",
        label="unit of the moduli",
        choices=(
            ("GPa", "gigapascal"),
            ("MPa", "megapascal"),
            ("kPa", "kilopascal"),
            ("Pa", "pascal"),
        ),
        doc="for the sound transmission of the panel (SI units)",
    ),
    Field(
        "length_unit",
        "choice",
        "mm",
        label="unit of length of the morphology",
        choices=LENGTH_UNITS,
        doc="for the acoustics of the panel (air at 20 °C, in SI units)",
    ),
]


@tool(
    "plate",
    "mechanics",
    "Plate stiffness",
    "The stiffness of a plate periodic in its plane, of Kirchhoff and Love: its membrane, "
    "coupling and bending matrices A, B and D, and its membrane and bending moduli, from the "
    "finite elements of its cell through its thickness, periodic along its plane, its faces "
    "free — skins stacked over the section of the morphology, the core with the phases of "
    "the section (a sandwich over a honeycomb, rods or fibres along z), or the morphology "
    "meshed in space as the cell of a plate of its height (a lattice cut by the faces of its "
    "plate). With the thermal expansions or the swellings of its phases, the strains and "
    "curvatures of the free plate under a change of temperature or a unit content of an "
    "absorbed species (bimetals, laminates that warp, hygromorphs); its transverse shear "
    "stiffness, by the gradient of the bending moment (thick plates, sandwich panels), and "
    "the plate as the section of the shells of a structure in Abaqus (section.inp); with "
    "their conductivities, its conductance in its plane and across it (thermal vias, "
    "insulating panels) and, with their expansions, its bowing under a difference of "
    "temperature between its faces; with holes through it, its permeance (sieves, filters, "
    "perforated panels).",
    [
        *_PLATE_SOURCE,
        Field(
            "conductivities",
            "floats",
            label="conductivities of the phases",
            doc="one per phase (blank: none): the conductance of the plate in its plane (its "
            "faces insulated) and across it (its faces at given temperatures); with the "
            "thermal expansions, its bowing under a difference of temperature between its "
            "faces",
        ),
        _PLATE_DENSITIES,
        BEHAVIOURS_FIELD,
        *_PLATE_CELL,
        _PLATE_SHEAR,
        *_PLATE_UNITS,
        Field(
            "loss_factor",
            "float",
            0.01,
            label="loss factor of the panel",
            doc="the damping of its bending and of its shear, for its sound transmission",
        ),
        Field(
            "permeance",
            "bool",
            False,
            label="permeance and inertance of the holes",
            when={"cell": "stacked"},
            doc="the flux of a fluid through the holes of the plate (its void phases, through "
            "the core: no skins) for a unit drop of pressure across it and a unit viscosity, "
            "from the flow through the plate between layers of fluid; and the mass of the fluid "
            "that sound drives through them over its density, from their potential flow",
        ),
        Field(
            "cavity",
            "float",
            label="depth of a cavity of air behind",
            unit="length",
            when={"permeance": True},
            doc="the plate a perforated panel over a cavity of air on a rigid wall: its "
            "absorption across the band (blank: none)",
        ),
    ],
    order=7,
    menu="Periodic plates",
    groups=(
        ("Morphology and materials", "source"),
        ("Cell of the plate", "cell"),
        ("Shear, sound and flow", "shear"),
    ),
)
def plate(p: dict, ctx) -> dict:
    from morphogen.homogenization.plates import PlateProblem, plate_entries, plate_stiffness

    cell, materials, values, faces = _plate_setup(p, ctx)
    conductivities, expansions = p.get("conductivities") or [], p.get("expansions") or []
    # the conductivities and expansions of the form, or of the materials of the library
    solid = [m for m in materials.values() if not m.void]
    conducts = bool(conductivities) or (bool(solid) and all(m.thermal for m in solid))
    expands = bool(expansions and any(expansions)) or any(m.expands for m in solid)
    ctx.progress(0.3, "solving")
    solved = PlateProblem(cell, materials)  # (its solutions shared with the bowing)
    result = plate_stiffness(cell, materials, shear=bool(p.get("shear")), problem=solved)
    labels = ("1", "2", "6")
    titles = {"A": "A: the membrane forces of the membrane strains",
              "B": "B: the membrane forces of the curvatures (the moments of the membrane "
                   "strains: its transpose)",
              "D": "D: the bending moments of the curvatures"}  # fmt: skip
    for key, title in titles.items():
        m = np.asarray(result[key], dtype=float)
        rows = [{"": a, **{b: float(m[i, j]) for j, b in enumerate(labels)}}
                for i, a in enumerate(labels)]  # fmt: skip
        ctx.table(rows, key, title)
    rows = [{"": part, **{k: float(v) for k, v in result[part].items()}}
            for part in ("membrane", "bending")]  # fmt: skip
    ctx.table(rows, "moduli", "the moduli of the homogeneous plates of the same compliances")
    if "thermal_strains" in result:
        rows = [{"": name, **{c: float(v) for c, v in zip(labels, result[key], strict=True)}}
                for name, key in (("membrane strains", "thermal_strains"),
                                  ("curvatures", "thermal_curvatures"))]  # fmt: skip
        ctx.table(rows, "free_plate", "the free plate per unit change of temperature "
                  "(engineering shears 6)")  # fmt: skip
    if "swelling_strains" in result:
        rows = [{"": name, **{c: float(v) for c, v in zip(labels, result[key], strict=True)}}
                for name, key in (("membrane strains", "swelling_strains"),
                                  ("curvatures", "swelling_curvatures"))]  # fmt: skip
        ctx.table(rows, "free_plate_swelling", "the free plate per unit content of the absorbed "
                  "species (engineering shears 6)")  # fmt: skip
    values.update(plate_entries(result))
    if "mass" in result:
        values.update(_sound(ctx, result, p.get("length_unit"), p.get("modulus_unit"),
                             float(p.get("loss_factor") or 0.0), faces))  # fmt: skip
    from morphogen.io.shells import write_abaqus_section

    # the plate as the section of the shells of a structure, to download
    write_abaqus_section(ctx.path("section.inp"), result,
                         comment="the plate of the tool Plate stiffness of morphoGen")  # fmt: skip
    if "shear_stiffness" in result:
        from morphogen.homogenization.plates import shear_entries

        shear = np.asarray(result["shear_stiffness"], dtype=float)
        rows = [{"": a, **{b: float(shear[i, j]) for j, b in enumerate(("1", "2"))}}
                for i, a in enumerate(("1", "2"))]  # fmt: skip
        ctx.table(rows, "shear", "F: the shear forces of the shear strains (Reissner and "
                  "Mindlin, Q = F gamma)")  # fmt: skip
        rows = [{**{k: float(v) for k, v in result["shear_moduli"].items()},
                 "warping": float(result["warping"])}]  # fmt: skip
        ctx.table(rows, "shear_moduli", "the shear moduli of the homogeneous plate of the same "
                  "shear stiffness (F = 5/6 G h), and the share of the warping in the "
                  "compliance of the bending gradient")  # fmt: skip
        values.update({f"shear.{k}": v for k, v in shear_entries(result).items()})
    if conducts:
        from morphogen.homogenization.plates import conductance_entries, plate_conductance

        ctx.progress(0.8, "conduction")
        conduction = plate_conductance(cell, materials)
        sheet = np.asarray(conduction["sheet"])
        rows = [{"": a, **{b: float(sheet[i, j]) for j, b in enumerate(("1", "2"))}}
                for i, a in enumerate(("1", "2"))]  # fmt: skip
        ctx.table(rows, "sheet_conductance", "the sheet conductance of the plate in its plane "
                  "(its faces insulated: conductivity times length)")  # fmt: skip
        rows = [{"G: conductance per unit area": float(conduction["across"]),
                 "k33 = G h": float(conduction["conductivity_across"]),
                 "R = 1 / G": float(conduction["resistance"])}]  # fmt: skip
        ctx.table(rows, "conductance_across", "the conductance of the plate across it (its "
                  "faces at given temperatures)")  # fmt: skip
        values.update({f"conduction.{k}": v for k, v in conductance_entries(conduction).items()})
        if expands:
            from morphogen.homogenization.plates import bowing_entries, plate_bowing

            ctx.progress(0.85, "bowing")
            bow = plate_bowing(cell, materials, problem=solved)
            rows = [{"": name, **{c: float(v) for c, v in zip(labels, bow[key], strict=True)}}
                    for name, key in (("membrane strains", "strains"),
                                      ("curvatures", "curvatures"))]  # fmt: skip
            ctx.table(rows, "bowing", "the free plate per unit difference of temperature "
                      "between its faces, their mean unchanged, the upper one the warmer "
                      "(engineering shears 6)")  # fmt: skip
            values.update({f"bowing.{k}": v for k, v in bowing_entries(bow).items()})
    if p.get("permeance") and p["cell"] == "stacked":
        from morphogen.homogenization.plates import permeance_entries, plate_permeance

        ctx.progress(0.9, "flow through the holes")
        flow = plate_permeance(cell, materials)
        rows = [{"P: flux per unit area and drop of pressure": float(flow["permeance"]),
                 "R = 1 / P": float(flow["resistance"]),
                 "open area": float(flow["open_area"])}]  # fmt: skip
        ctx.table(rows, "permeance", "the permeance of the plate (a unit viscosity: divide by "
                  "that of the fluid)")  # fmt: skip
        values.update({f"permeance.{k}": v for k, v in permeance_entries(flow).items()})
        from morphogen.homogenization.plates import inertance_entries, plate_inertance

        ideal = plate_inertance(cell, materials)
        rows = [{"l: length (mass per unit area over density)": float(ideal["length"]),
                 "tortuosity": float(ideal["tortuosity"]),
                 "end correction": float(ideal["end_correction"])}]  # fmt: skip
        ctx.table(rows, "inertance", "the inertance of the holes (their potential flow: the "
                  "mass that sound drives through them)")  # fmt: skip
        values.update({f"inertance.{k}": v for k, v in inertance_entries(ideal).items()})
        if p.get("cavity") is not None:
            values.update(_panel(ctx, flow, ideal, float(p["cavity"]), p.get("length_unit")))
    return {"values": values}


def _plate_setup(p: dict, ctx):
    """The materials of the phases of a plate and the mesh of its cell, from the fields that
    the tools of plates share (:data:`_PLATE_SOURCE`, :data:`_PLATE_CELL`, the
    conductivities and the densities where a tool has them): the cell, its materials, the
    values of its mesh and the bending stiffness of its skins about their own middles
    (thick faces; None without skins)."""
    from morphogen.config import MeshSpec
    from morphogen.homogenization.materials import materials_from_config
    from morphogen.homogenization.plates import plate_cell

    source = p["source"]
    micro = source["micro"]
    elastic = _elastic(source, p.get("materials"))
    expansions, swellings = p.get("expansions") or [], p.get("swellings") or []
    conductivities, densities = p.get("conductivities") or [], p.get("densities") or []
    for name, values in (("thermal expansions", expansions), ("swellings", swellings),
                         ("conductivities", conductivities), ("densities", densities)):  # fmt: skip
        if values and len(values) != len(elastic):
            raise ValueError(f"{name} of the phases: one per phase ({len(elastic)})")
    configs: dict = {}
    for index, (k, m) in enumerate(elastic.items()):
        spec = "void" if m == "void" else dict(m)
        if spec != "void":
            if expansions:
                spec["expansion"] = expansions[index]
            if swellings and swellings[index]:
                spec["swelling"] = swellings[index]
            if conductivities:
                spec["conductivity"] = conductivities[index]
            if densities:
                spec["density"] = densities[index]
        configs[k] = spec
    configs.update(_extra(p))
    materials = materials_from_config(configs)
    order = int(p["order"])
    values: dict = {}
    faces = None  # the bending of the skins about their own middles (thick faces)
    if p["cell"] == "stacked":
        from morphogen.mesh.triangles import plane_mesh
        from morphogen.viz.figures import mesh_figure

        edge = float(np.max(micro.domain.lengths[:2]))
        size = given(p, "element_size", edge / 16)
        if not edge / 400 <= size <= edge:
            raise ValueError(f"element size: between {edge / 400:g} and {edge:g}")
        skins = [float(t) for t in (p.get("skins") or [0.0, 0.0])]
        if len(skins) != 2 or min(skins) < 0.0:
            raise ValueError("thicknesses of the skins: the lower and the upper one, 0 or more")
        phase = p.get("skin_phase")
        if phase is None:
            phase = next((k for k, m in materials.items() if not m.void), None)
        if phase is None or phase not in materials or materials[phase].void:
            raise ValueError("phase of the skins: a phase of the morphology that is not a void")
        skin = materials[phase]
        if skin.young is not None and skin.poisson is not None and max(skins) > 0.0:
            faces = sum(skin.young * t**3 / (12.0 * (1.0 - skin.poisson**2)) for t in skins)
        core = float(given(p, "core", micro.domain.lengths[2]))
        divisions = int(given(p, "divisions", 2))
        if not core > 0.0 or not 1 <= divisions <= 16:
            raise ValueError("the core: a positive height, from 1 to 16 layers of elements")
        options = MeshSpec(size=size, order=order).plane_kwargs(set())  # (the skins cover all)
        if p.get("z") is not None:
            options["z"] = float(p["z"])
        ctx.progress(0.05, "mesh of the section")
        section = plane_mesh(micro, **options)
        title = f"the section, {section.metadata.get('mesher', 'triangles')}"
        ctx.figure(mesh_figure(section, title=title), "section", "the mesh of the section")
        z0 = float(micro.domain.lower[2])
        heights, phases = [z0], []
        if skins[0] > 0.0:
            heights.append(z0 + skins[0])
            phases.append(int(phase))
        base = heights[-1]
        heights += [base + core * (k + 1) / divisions for k in range(divisions)]
        phases += [None] * divisions
        if skins[1] > 0.0:
            heights.append(heights[-1] + skins[1])
            phases.append(int(phase))
        cell = plate_cell(section, heights, phases)
        values["triangles"] = section.n_elements
    else:
        from morphogen.mesh.conforming import conforming_mesh

        edge = float(np.max(micro.domain.lengths))
        size = given(p, "element_size", edge / 8)
        if not edge / 200 <= size <= edge:
            raise ValueError(f"element size: between {edge / 200:g} and {edge:g}")
        voids = {int(k) for k, m in materials.items() if m.void}  # the solid phases are meshed
        ctx.progress(0.05, "conforming mesh")
        cell = conforming_mesh(micro, **MeshSpec(size=size, order=order).kwargs(voids, micro))
    values.update({"elements": cell.n_elements, "nodes": cell.n_nodes})
    return cell, materials, values, faces


@tool(
    "plate_waves",
    "mechanics",
    "Plate waves",
    "The guided waves of a plate periodic in its plane along Γ–X–M–Γ: the Bloch waves of "
    "its cell through its thickness, its faces free (the band gaps of plates with holes, "
    "inclusions or pillars: phononic plates, trampoline metamaterials), with those of the "
    "homogenized plate dotted, in hertz; prestressed by membrane forces, or held in its "
    "plane and heated or swollen, its flexural waves soften under compression. A "
    "factorization of the cell per wave vector: minutes for cells of tens of thousands of "
    "nodes (larger elements for a first look).",
    [
        *_PLATE_SOURCE,
        replace(
            _PLATE_DENSITIES,
            required=True,
            doc="one per phase, in kg/m³: the mass of the plate per unit area and its rotary "
            "inertia (needed)",
        ),
        BEHAVIOURS_FIELD,
        *_PLATE_CELL,
        replace(
            _PLATE_SHEAR,
            default=True,
            doc="the waves of the homogenized plate, dotted, with its transverse shear "
            "(Reissner and Mindlin) or without (Kirchhoff and Love)",
        ),
        *[
            replace(f, doc="for the frequencies of the waves in hertz (SI units)")
            for f in _PLATE_UNITS
        ],
        Field("wave_bands", "int", 8, label="bands"),
        Field(
            "wave_points",
            "int",
            4,
            label="wave vectors per segment",
        ),
        Field(
            "prestress",
            "bool",
            False,
            label="prestressed plate",
            doc="the plate under membrane forces, or held in its plane and heated or swollen: "
            "compressed, its flexural waves soften, to vanish at the load factor of its "
            "buckling (the tool Plate buckling and strength); stretched, they stiffen",
        ),
        Field(
            "prestress_held",
            "choice",
            "free",
            choices=(
                ("free", "free: under the membrane forces below"),
                ("plane", "held in its plane (between edges that do not move)"),
                ("flat", "held flat (its curvatures zero too)"),
            ),
            label="the plate",
            when={"prestress": True},
            doc="held, its membrane strains are zero: its membrane forces are those that the "
            "changes of temperature and of content give it",
        ),
        Field(
            "prestress_forces",
            "floats",
            [-0.1, 0.0, 0.0],
            label="membrane forces N11, N22, N12",
            when={"prestress": True, "prestress_held": "free"},
            doc="per unit length, in the unit of the moduli times that of the lengths (GPa mm: "
            "MN/m), negative in compression",
        ),
        Field(
            "prestress_temperature",
            "float",
            0.0,
            label="change of temperature",
            when={"prestress": True},
            doc="with the thermal expansions of the phases",
        ),
        Field(
            "prestress_content",
            "float",
            0.0,
            label="change of content",
            when={"prestress": True},
            doc="with the swellings of the phases: an absorbed species (moisture, a solvent)",
        ),
    ],
    order=8,
    menu="Periodic plates",
    groups=(
        ("Morphology and materials", "source"),
        ("Cell of the plate", "cell"),
        ("Waves", "shear"),
        ("Prestress", "prestress", True),
    ),
)
def plate_waves(p: dict, ctx) -> dict:
    from morphogen.homogenization.plates import plate_stiffness

    cell, materials, values, _ = _plate_setup(p, ctx)
    ctx.progress(0.3, "the homogenized plate")
    result = plate_stiffness(cell, materials, shear=bool(p.get("shear")))
    if "mass" not in result:
        raise ValueError("Bloch waves of the plate: the densities of its phases")
    prestress = None
    if p.get("prestress"):
        held = p.get("prestress_held") or "free"
        changes = {key: float(p.get(f"prestress_{key}") or 0.0) or None
                   for key in ("temperature", "content")}  # fmt: skip
        if held != "free" and not any(changes.values()):
            raise ValueError("prestressed plate: held in its plane, it is loaded by a change of "
                             "temperature or of content")  # fmt: skip
        forces = [float(f) for f in (p.get("prestress_forces") or [0.0, 0.0, 0.0])]
        prestress = {"resultants": [0.0, 0.0, 0.0] if held != "free" else forces,
                     "held": None if held == "free" else held, **changes}  # fmt: skip
    values.update(_waves(ctx, cell, materials, result, p.get("length_unit"),
                         p.get("modulus_unit"), int(given(p, "wave_bands", 8)),
                         int(given(p, "wave_points", 4)), prestress))  # fmt: skip
    return {"values": values}


@tool(
    "plate_stability",
    "mechanics",
    "Plate buckling and strength",
    "The stability and the strength of a plate periodic in its plane: its local buckling "
    "under membrane forces, or held in its plane and heated or swollen (the Bloch modes of "
    "its cell: the wrinkling and the dimpling of the faces of sandwich panels, the buckling "
    "of walls), its elastic limits (the first yield of its phases under each resultant) and "
    "its collapse (its phases perfectly plastic: its limit loads and its plastic reserve), "
    "and a rectangular panel of its homogenized plate, its edges simply supported, clamped "
    "or free: its buckling, its natural frequencies, its deflection and, with the collapse "
    "of the plate, its collapse by yield lines.",
    [
        *_PLATE_SOURCE,
        replace(
            _PLATE_DENSITIES,
            doc="one per phase (blank: none), in kg/m³: the natural frequencies of the panel",
        ),
        BEHAVIOURS_FIELD,
        *_PLATE_CELL,
        replace(
            _PLATE_SHEAR,
            default=True,
            doc="the global buckling of the homogenized plate and its panel with its "
            "transverse shear (Reissner and Mindlin: the shear crimping of sandwich panels), "
            "or without (Kirchhoff and Love); the elastic limits under the shear forces too",
        ),
        *[
            replace(
                f, doc="for the frequencies of the panel in hertz and its deflection (SI units)"
            )
            for f in _PLATE_UNITS
        ],
        Field(
            "buckling",
            "bool",
            False,
            label="local buckling of the plate",
            doc="its linear buckling under the membrane forces below, or held in its plane "
            "under a change of temperature or of content: the load factors of the Bloch modes "
            "of its cell along Γ–X–M–Γ (the wrinkling and the dimpling of faces, the buckling "
            "of walls), with the global buckling of the homogenized plate dotted (with the "
            "transverse shear: Allen's sandwich); a factorization of the cell per wave vector",
        ),
        Field(
            "buckling_held",
            "choice",
            "free",
            choices=(
                ("free", "free: under the membrane forces below"),
                ("plane", "held in its plane (between edges that do not move)"),
                ("flat", "held flat (its curvatures zero too)"),
            ),
            label="the plate",
            when={"buckling": True},
            doc="held, its membrane strains are zero: its membrane forces are those that the "
            "changes of temperature and of content give it (the thermal buckling of a panel "
            "between fixed edges)",
        ),
        Field(
            "buckling_forces",
            "floats",
            [-1.0, 0.0, 0.0],
            label="membrane forces N11, N22, N12",
            when={"buckling": True, "buckling_held": "free"},
            doc="per unit length, in the unit of the moduli times that of the lengths (GPa mm: "
            "MN/m), negative in compression: the load that the factors multiply",
        ),
        Field(
            "buckling_temperature",
            "float",
            0.0,
            label="change of temperature",
            when={"buckling": True},
            doc="with the thermal expansions of the phases: the load factors multiply it with "
            "the forces (alone, the critical changes of temperature over it); the stresses "
            "of the mismatch of the expansions of the phases load the cell too",
        ),
        Field(
            "buckling_content",
            "float",
            0.0,
            label="change of content",
            when={"buckling": True},
            doc="with the swellings of the phases: an absorbed species (moisture, a solvent)",
        ),
        Field("buckling_modes", "int", 3, label="modes", when={"buckling": True}),
        Field(
            "buckling_points",
            "int",
            4,
            label="wave vectors per segment",
            when={"buckling": True},
        ),
        Field(
            "strength",
            "bool",
            False,
            label="elastic limits of the plate",
            doc="the first yield of the plate under each resultant alone (membrane forces, "
            "moments and, with the transverse shear, shear forces) and its elastic domain in "
            "the planes of two of them, from the stresses of its cell and the yield stresses "
            "of its phases: the faces of a sandwich in bending, the walls of its core in shear",
        ),
        Field(
            "yield_stresses",
            "floats",
            label="yield stresses of the phases",
            when={"strength": True},
            doc="one per phase, in the unit of the moduli (blank for a void phase: any value)",
        ),
        Field(
            "criterion",
            "choice",
            "von_mises",
            choices=(
                ("von_mises", "von Mises"),
                ("tresca", "Tresca"),
                ("rankine", "Rankine (brittle: the largest principal stress)"),
            ),
            when={"strength": True},
        ),
        Field(
            "collapse",
            "bool",
            False,
            label="collapse of the plate",
            when={"strength": True},
            doc="the limit load of each membrane force and moment alone, the phases perfectly "
            "plastic at their yield stresses (von Mises), and the plastic reserve over the "
            "first yield: a loading path of the cell each, its generalized strain doubled "
            "until the resultant no longer rises (the plastic moment of a section, the skins "
            "and the core of a sandwich fully plastic)",
        ),
        Field(
            "collapse_domain",
            "bool",
            False,
            label="domain of the limit loads (N11, M11)",
            when={"collapse": True},
            doc="the boundary of the domain of the limit loads in the plane of N11 and M11, "
            "with the elastic domain within it (twelve more loading paths)",
        ),
        Field(
            "panel",
            "bool",
            False,
            label="panel of the plate",
            doc="a rectangular panel of the homogenized plate (with the transverse shear: "
            "Reissner and Mindlin), its edges simply supported, clamped or free: its buckling "
            "under the loading of the local buckling (without it, a unit compression N11), its "
            "natural frequencies (with the densities) and its deflection under a uniform "
            "pressure",
        ),
        Field(
            "panel_size",
            "floats",
            [100.0, 100.0],
            label="edges a and b of the panel",
            when={"panel": True},
            doc="along x and y, in the unit of the morphology",
        ),
        Field(
            "panel_edges",
            "str",
            "SSSS",
            label="edges x = 0, y = 0, x = a, y = b",
            when={"panel": True},
            doc="S simply supported, C clamped, F free (CFFF: a cantilever along x)",
        ),
        Field(
            "panel_collapse",
            "bool",
            False,
            label="collapse of the panel by yield lines",
            when={"panel": True, "collapse": True},
            doc="its collapse pressure, the least of Johansen's mechanisms (rigid segments "
            "rotating about its supported edges, hinged along the clamped ones), from the "
            "plastic moments of the yield lines of the plate at eight angles (eight more "
            "loading paths of the cell, its curvature across each line alone), with circular "
            "fans of lines at the corners between supported edges (and by Johansen's roof "
            "alone)",
        ),
    ],
    order=9,
    menu="Periodic plates",
    groups=(
        ("Morphology and materials", "source"),
        ("Cell of the plate", "cell"),
        ("Homogenized plate and units", "shear"),
        ("Local buckling", "buckling"),
        ("Strength: elastic limits and collapse", "strength"),
        ("Panel of the plate", "panel"),
    ),
)
def plate_stability(p: dict, ctx) -> dict:
    from morphogen.homogenization.plates import PlateProblem, plate_stiffness

    if not (p.get("buckling") or p.get("strength") or p.get("panel")):
        raise ValueError("plate buckling and strength: tick one at least of the local buckling, "
                         "the elastic limits and the panel of the plate")  # fmt: skip
    cell, materials, values, _ = _plate_setup(p, ctx)
    ctx.progress(0.3, "solving")
    lines = None  # (the yield lines of the plate, with the collapse of its panel)
    solved = PlateProblem(cell, materials)
    result = plate_stiffness(cell, materials, shear=bool(p.get("shear")), problem=solved)
    if p.get("strength"):
        values.update(
            _strength(
                ctx,
                cell,
                materials,
                solved,
                p.get("yield_stresses") or [],
                p.get("criterion") or "von_mises",
                "shear_stiffness" in result,
            )
        )
        if p.get("collapse"):
            found, lines = _collapse(ctx, cell, materials, solved, p.get("yield_stresses") or [],
                                     p.get("criterion") or "von_mises",
                                     bool(p.get("collapse_domain")),
                                     8 if p.get("panel_collapse") else None)  # fmt: skip
            values.update(found)
    if p.get("buckling"):
        held = p.get("buckling_held") or "free"
        forces = p.get("buckling_forces") or [-1.0, 0.0, 0.0]
        values.update(_buckling(ctx, cell, materials, result,
                                [0.0, 0.0, 0.0] if held != "free" else forces,
                                int(given(p, "buckling_modes", 3)),
                                int(given(p, "buckling_points", 4)),
                                temperature=float(p.get("buckling_temperature") or 0.0),
                                content=float(p.get("buckling_content") or 0.0),
                                held=None if held == "free" else held))  # fmt: skip
    if p.get("panel"):
        loading: dict = {"resultants": [-1.0, 0.0, 0.0]}
        if p.get("buckling"):
            held = p.get("buckling_held") or "free"
            if held == "flat":
                raise ValueError("panel of the plate: held in its plane by its edges, not flat")
            loading = {"resultants": [0.0, 0.0, 0.0] if held != "free"
                       else p.get("buckling_forces") or [-1.0, 0.0, 0.0],
                       "temperature": float(p.get("buckling_temperature") or 0.0) or None,
                       "content": float(p.get("buckling_content") or 0.0) or None,
                       "held": None if held == "free" else held}  # fmt: skip
        values.update(_plate_panel(ctx, result, p.get("panel_size") or [100.0, 100.0],
                                   p.get("panel_edges") or "SSSS", loading,
                                   p.get("length_unit"), p.get("modulus_unit"),
                                   lines=lines))  # fmt: skip
    return {"values": values}


#: The pascals of the units of the moduli
PASCALS = {"GPa": 1e9, "MPa": 1e6, "kPa": 1e3, "Pa": 1.0}


def _sound(ctx, result: dict, unit, moduli, loss: float, faces=None) -> dict:
    """The plate as a panel between two rooms (:func:`~morphogen.homogenization.plates.
    transmission_parameters`, :func:`~morphogen.homogenization.acoustics.
    panel_transmission`): the table of its mass, its critical frequencies and its weighted
    sound reduction index (ISO 717-1, its losses in the bands of a third of an octave
    from 100 Hz to 3150 Hz in a diffuse field up to 78°), the figure of its transmission
    loss at normal incidence and in a diffuse field, and their values; ``faces``: the
    bending of its skins about their own middles (in the units of the moduli and lengths),
    in parallel with the rest when its shear is known."""
    from matplotlib.figure import Figure

    from morphogen.homogenization.acoustics import (
        THIRD_OCTAVES,
        band_loss,
        panel_transmission,
        weighted_reduction,
    )
    from morphogen.homogenization.plates import transmission_parameters

    if not loss >= 0.0:
        raise ValueError("loss factor of the panel: zero or positive")
    metres, pascals = length_unit(unit or "mm"), PASCALS[moduli or "GPa"]
    si = transmission_parameters(result, unit=metres, stress_unit=pascals)
    if faces is not None and "shear" in si:
        si["faces"] = float(faces) * pascals * metres**3
    field = {"loss": loss, "incidence": "diffuse", "limit": np.radians(78.0)}
    band = np.geomspace(50.0, 20000.0, 160)
    normal = panel_transmission(band, **si, loss=loss)
    diffuse = panel_transmission(band, **si, **field)
    bands = band_loss(lambda f: panel_transmission(f, **si, **field)["transmission"])
    rw, curve = weighted_reduction(bands)
    critical = float(np.min(diffuse["critical"]))
    ctx.table([{"mass (kg/m²)": si["mass"], "rotary inertia (kg)": si["inertia"],
                "critical frequency (Hz)": critical, "Rw (dB)": rw,
                "shear": ("Mindlin, thick faces" if "faces" in si else "Mindlin")
                if "shear" in si else "Kirchhoff (rigid in shear)"}],
              "sound", "the plate as a panel between two rooms (SI units)")  # fmt: skip
    fig = Figure(figsize=(5.6, 3.4), layout="constrained")
    ax = fig.subplots()
    ax.plot(band, normal["loss"], color="#257de0", lw=1.8, label="normal incidence")
    ax.plot(band, diffuse["loss"], color="#f47230", lw=1.8, ls="--",
            label="diffuse field (to 78°)")  # fmt: skip
    ax.plot(THIRD_OCTAVES, curve, color="#7f7f7f", lw=1.0, drawstyle="steps-mid",
            label=f"ISO 717-1 reference: Rw = {rw:.0f} dB")  # fmt: skip
    ax.axvline(critical, color="#191919", lw=0.8, ls=":")
    ax.annotate("critical", (critical, ax.get_ylim()[0]), xytext=(3, 4),
                textcoords="offset points", color="#191919")  # fmt: skip
    ax.set_xscale("log")
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(xlim=(band[0], band[-1]), xlabel="frequency (Hz)", ylabel="transmission loss (dB)")
    ax.legend(loc="upper left", frameon=False)
    ctx.figure(fig, "sound", "the sound transmission loss of the panel")
    return {"sound.mass": si["mass"], "sound.critical": critical, "sound.Rw": rw}


def _strength(ctx, cell, materials, problem, stresses, criterion: str, shear: bool) -> dict:
    """The elastic limits of the plate (:func:`~morphogen.homogenization.plate_strength.
    plate_strength`, the solutions of ``problem`` shared): the table of the limit of each
    resultant alone with the phase that yields first, the figure of its elastic domain in
    the planes of N11 and N22 and of M11 and Q1 (or M22 without the shear), and their
    values."""
    from matplotlib.figure import Figure

    from morphogen.homogenization.plate_strength import plate_strength

    phases = sorted(materials)
    if len(stresses) < max(phases) + 1:
        raise ValueError(f"yield stresses of the phases: {max(phases) + 1} values, one per phase")
    solid = [k for k in phases if not materials[k].void]
    if any(not float(stresses[k]) > 0.0 for k in solid):
        raise ValueError("yield stresses of the phases: positive for the phases that are not void")
    ctx.progress(0.4, "elastic limits")
    strength = plate_strength(cell, materials, strengths={k: float(stresses[k]) for k in solid},
                              criterion=criterion, shear=shear, problem=problem)  # fmt: skip
    limits = strength.limits()
    rows = []
    for name, value in limits.items():
        loads = {name.lstrip("-"): -1.0 if name.startswith("-") else 1.0}
        rows.append({"resultant": name, "elastic limit": value,
                     "phase yielding first": strength.critical(loads)["phase"]})  # fmt: skip
    ctx.table(rows, "elastic_limits", "the elastic limits of the plate: each resultant alone "
              "(forces: stress x length; moments: stress x length²)")  # fmt: skip
    fig = Figure(figsize=(7.2, 3.6), layout="constrained")
    planes = (("N11", "N22"), ("M11", "Q1" if shear else "M22"))
    for ax, (first, second) in zip(fig.subplots(1, 2), planes, strict=True):
        border = strength.envelope(first, second, points=96)
        closed = np.vstack([border, border[:1]])
        ax.fill(closed[:, 0], closed[:, 1], color="#e8f0fb", lw=0)
        ax.plot(closed[:, 0], closed[:, 1], color="#257de0", lw=1.4)
        ax.axhline(0.0, color="0.75", lw=0.6)
        ax.axvline(0.0, color="0.75", lw=0.6)
        ax.set(xlabel=first, ylabel=second)
    fig.suptitle(f"the elastic domain of the plate ({criterion.replace('_', ' ')})", fontsize=10)
    ctx.figure(fig, "elastic_domain", "the elastic domain of the plate")
    return {f"strength.{name}": float(value) for name, value in limits.items()}


def _collapse(ctx, cell, materials, problem, stresses, criterion: str, domain: bool,
              lines: int | None = None) -> tuple[dict, object]:  # fmt: skip
    """The collapse of the plate (:func:`~morphogen.homogenization.plate_collapse.
    plate_collapse`, at the yield stresses of the elastic limits, von Mises's criterion; the
    elastic solutions of ``problem`` shared on 10-node elements): the table of the limit
    load of each membrane force and moment alone with its elastic limit and its reserve, the
    figure of their paths and, with ``domain``, that of the domain of the limit loads in the
    plane of N11 and M11 around the elastic one, with ``lines`` the plastic moments of its
    yield lines at so many angles (their rows and their polar figure); their values and the
    moments of the yield lines (:class:`~morphogen.homogenization.plate_collapse.
    YieldLineMoments`, or None)."""
    from matplotlib.figure import Figure

    from morphogen.homogenization.plate_collapse import plate_collapse

    if criterion != "von_mises":
        raise ValueError("collapse of the plate: von Mises's criterion (its phases yield)")
    solid = [k for k in sorted(materials) if not materials[k].void]
    ctx.progress(0.45, "collapse of the plate")
    result = plate_collapse(cell, materials, strengths={k: float(stresses[k]) for k in solid},
                            envelope=("N11", "M11") if domain else None, points=12,
                            lines=lines,
                            problem=problem if cell.order == 2 else None)  # fmt: skip
    rows = [{"resultant": name, "limit load": result.limits[name],
             "elastic limit": result.elastic[name], "reserve": result.reserve[name],
             "settled": "yes" if result.settled[name] else "no"}
            for name in result.limits]  # fmt: skip
    hinges = result.yield_lines
    if hinges is not None:
        rows += [{"resultant": f"yield line at {np.degrees(theta):g}°", "limit load": float(m),
                  "elastic limit": float(e), "reserve": float(m / e),
                  "settled": "yes" if done else "no"}
                 for theta, m, e, done in zip(hinges.angles, hinges.moments, hinges.elastic,
                                              hinges.settled, strict=True)]  # fmt: skip
    ctx.table(rows, "collapse", "the collapse of the plate: the limit load of each resultant "
              "alone, its phases perfectly plastic (von Mises), and its reserve over the first "
              "yield (forces: stress x length; moments: stress x length²)"
              + ("; the plastic moments of its yield lines, at the angle of their normal to "
                 "x (its curvature across the line alone)" if hinges is not None
                 else ""))  # fmt: skip
    count = 1 + bool(domain) + (hinges is not None)
    fig = Figure(figsize=(1.2 + 3.4 * count, 3.6), layout="constrained")
    axes = [fig.add_subplot(1, count, k + 1) for k in range(1 + bool(domain))]
    curves = axes[0]
    for k, name in enumerate(result.limits):
        path = result.paths[name]
        first = path["strain"][0] if len(path["strain"]) else 1.0  # (the first yield)
        load = path["resultants"][:, k]
        curves.plot(path["strain"] / first, load / result.elastic[name], lw=1.2, label=name)
    curves.set(xscale="log", xlabel="strain / that of the first yield",
               ylabel="resultant / elastic limit")  # fmt: skip
    curves.legend(fontsize=7, frameon=False)
    if domain:
        ax = axes[1]
        for border, colour, fill in ((result.envelope, "#c0392b", "#fbeaea"),
                                     (result.elastic_envelope, "#257de0", "#e8f0fb")):  # fmt: skip
            closed = np.vstack([border, border[:1]])
            ax.fill(closed[:, 0], closed[:, 1], color=fill, lw=0)
            ax.plot(closed[:, 0], closed[:, 1], color=colour, lw=1.4)
        ax.axhline(0.0, color="0.75", lw=0.6)
        ax.axvline(0.0, color="0.75", lw=0.6)
        ax.set(xlabel="N11", ylabel="M11")
    if hinges is not None:  # the moments of the lines about the angle of their normal
        ax = fig.add_subplot(1, count, count, projection="polar")
        theta = np.linspace(0.0, 2.0 * np.pi, 241)
        ax.plot(theta, hinges(theta), color="#c0392b", lw=1.4, label="limit")
        ax.plot(
            np.concatenate([hinges.angles, hinges.angles + np.pi]),
            np.concatenate([hinges.moments, hinges.moments]),
            "o",
            color="#c0392b",
            ms=3,
        )
        first = replace(hinges, moments=hinges.elastic)  # (interpolated alike)
        ax.plot(theta, first(theta), color="#257de0", lw=1.0, label="first yield")
        ax.set_title("the moments of the yield lines", fontsize=9)
        ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.06),
                  ncols=2)  # fmt: skip
    fig.suptitle("the collapse of the plate (von Mises, perfectly plastic)", fontsize=10)
    ctx.figure(fig, "collapse", "the collapse of the plate")
    out = {f"collapse.{name}": float(value) for name, value in result.limits.items()}
    out.update({f"collapse.reserve_{name}": float(v) for name, v in result.reserve.items()})
    if hinges is not None:
        out["collapse.yield_moment_x"] = hinges(0.0)
        out["collapse.yield_moment_y"] = hinges(0.5 * np.pi)
    return out, hinges


def _buckling(ctx, cell, materials, result: dict, forces, modes: int, points: int, *,
              temperature: float = 0.0, content: float = 0.0, held=None) -> dict:  # fmt: skip
    """The linear buckling of the cell of the plate under the membrane ``forces`` and the
    changes of ``temperature`` and of ``content``, its membrane strains ``held`` (``"plane"``
    or ``"flat"``) or not, along Γ–X–M–Γ (:func:`~morphogen.homogenization.plate_buckling.
    plate_buckling`) and the global buckling of its homogenized plate
    (:func:`~morphogen.homogenization.plate_buckling.homogenized_buckling`): their figure,
    the table of the load factors at the corners of the zone and of the local minima, and
    their values with the membrane forces of the loading."""
    from matplotlib.figure import Figure

    from morphogen.homogenization.bloch import PLATE_PATH, brillouin_path
    from morphogen.homogenization.plate_buckling import (
        SMALL_STRAIN,
        PlateBuckling,
        homogenized_buckling,
        plate_buckling,
    )

    forces = [float(f) for f in forces]
    if len(forces) != 3:
        raise ValueError("membrane forces: N11, N22 and N12")
    solid = [m for m in materials.values() if not m.void]
    if temperature and not any(m.expands for m in solid):
        raise ValueError("change of temperature: the thermal expansions of the phases")
    if content and not any(m.swelling is not None for m in solid):
        raise ValueError("change of content: the swellings of the phases")
    if held and not (temperature or content):
        raise ValueError("local buckling: held in its plane, the plate is loaded by a change "
                         "of temperature or of content")  # fmt: skip
    if (
        not (temperature or content)
        and np.linalg.eigvalsh([[forces[0], forces[2]], [forces[2], forces[1]]]).min() >= 0.0
    ):
        raise ValueError("local buckling: membrane forces with a compression (a negative value)")
    loading = {"temperature": temperature or None, "content": content or None, "held": held}
    if not 1 <= modes <= 12 or not 1 <= points <= 24:
        raise ValueError("local buckling: from 1 to 12 modes, from 1 to 24 wave vectors per "
                         "segment")  # fmt: skip
    size = np.asarray(cell.upper, dtype=float) - np.asarray(cell.lower, dtype=float)
    ks, distance, labels = brillouin_path(size, PLATE_PATH, points)
    factors, sums = [], np.array([*forces, 0.0, 0.0, 0.0])
    for s in range(len(PLATE_PATH) - 1):  # one segment at a time, for the progress
        ctx.progress(0.45 + 0.15 * s / (len(PLATE_PATH) - 1),
                     f"local buckling {PLATE_PATH[s]}–{PLATE_PATH[s + 1]}")  # fmt: skip
        chunk = ks[(0 if s == 0 else 1 + s * points) : 1 + (s + 1) * points]
        part = plate_buckling(cell, materials, forces, chunk, modes=modes, **loading)
        factors.append(part.factors)
        sums = part.resultants
    bands = PlateBuckling(ks, distance, np.vstack(factors), labels, sums, strain=part.strain)
    plate = homogenized_buckling(result, forces, ks, **loading)
    top = float(np.nanmax(bands.factors)) * 1.05
    fig = Figure(figsize=(5.6, 4.4), layout="constrained")
    ax = fig.subplots()
    bands.plot(ax)
    ax.plot(distance, np.where(plate <= top, plate, np.nan), color="#f47230", lw=0.9, ls=":")
    ax.set_ylim(0.0, top)
    ax.set_title("the local buckling of the plate; dotted: its homogenized plate", fontsize=10)
    ctx.figure(fig, "buckling", "the local buckling of the plate")
    rows = [{"wave vector": name, **{f"mode {j + 1}": float(v) for j, v in enumerate(row)}}
            for name, row in bands.corners().items()]  # fmt: skip
    minima = bands.minima()
    rows += [{"wave vector": f"minimum ({k[0]:.3g}, {k[1]:.3g})", "mode 1": value}
             for value, k in minima[:3]]  # fmt: skip
    caption = ("the load factors of the local buckling (times the membrane forces"
               + (" and the changes" if temperature or content else "") + ")")  # fmt: skip
    if not bands.small()[:, 0].all():  # (the lowest modes beyond the small strains)
        caption += (f"; above {SMALL_STRAIN / bands.strain:.4g} the cell strains beyond "
                    f"{SMALL_STRAIN:g}: out of the small strains of the linear buckling, those "
                    "factors bound nothing physical")  # fmt: skip
    ctx.table(rows, "buckling", caption)
    out = {f"buckling.{'G' if name == 'Γ' else name}": float(row[0])
           for name, row in bands.corners().items()}  # fmt: skip
    if minima:
        out["buckling.local"] = minima[0][0]
    out.update({f"buckling.{name}": float(v) for name, v in zip(("N11", "N22", "N12"), sums[:3],
                                                                 strict=True)})  # fmt: skip
    return out


def _plate_panel(ctx, result: dict, size, edges: str, loading: dict, unit, moduli, *,
                 lines=None) -> dict:  # fmt: skip
    """A rectangular panel of the homogenized plate (:mod:`~morphogen.homogenization.
    panels`): its buckling under the ``loading`` (``resultants``, ``temperature``,
    ``content``, ``held``), its natural frequencies in hertz (with the mass of the plate),
    its deflection under a unit pressure (in the unit of the morphology per that of the
    moduli) and, with the plastic moments of the yield ``lines`` of the plate, its collapse
    pressure by yield lines (in the unit of the moduli): the figure of its first modes and
    of its mechanism, the table of its values, and their values."""
    from matplotlib.figure import Figure

    from morphogen.homogenization.panels import (
        panel_buckling,
        panel_collapse,
        panel_deflection,
        panel_frequencies,
    )

    size = [float(v) for v in size]
    if len(size) != 2 or min(size) <= 0.0:
        raise ValueError("edges of the panel: a and b, positive")
    ctx.progress(0.92, "the panel of the plate")
    buckling = panel_buckling(result, size, edges, modes=3, **loading)
    deflection = panel_deflection(result, size, edges, 1.0)
    out = {f"panel.buckling{'' if i == 0 else i + 1}": float(v)
           for i, v in enumerate(buckling.values)}  # fmt: skip
    out["panel.deflection"] = deflection.max
    rows = [{"": "load factors of the buckling",
             **{f"mode {i + 1}": float(v) for i, v in enumerate(buckling.values)}},
            {"": "largest deflection per unit pressure", "mode 1": deflection.max}]  # fmt: skip
    shapes = [(buckling, "the first mode of its buckling")]
    if "mass" in result:
        hertz = float(np.sqrt(PASCALS[moduli or "GPa"]) / length_unit(unit or "mm")) / (2.0 * np.pi)
        vibrations = panel_frequencies(result, size, edges, modes=4)
        out.update({f"panel.f{i + 1}": float(v) * hertz
                    for i, v in enumerate(vibrations.values)})  # fmt: skip
        rows.insert(1, {"": "natural frequencies (Hz)",
                        **{f"mode {i + 1}": float(v) * hertz
                           for i, v in enumerate(vibrations.values)}})  # fmt: skip
        shapes.append((vibrations, "its first mode of vibration"))
    mechanism = None
    if lines is not None:  # (with the fans at its corners, and Johansen's roof alone)
        mechanism = panel_collapse(lines, size, edges)
        roof = panel_collapse(lines, size, edges, corners="roof").pressure
        out["panel.collapse"] = mechanism.pressure
        out["panel.collapse_roof"] = roof
        rows.append({"": "collapse pressure (yield lines)", "mode 1": mechanism.pressure})
        rows.append({"": "collapse pressure (Johansen's roof)", "mode 1": roof})
    count = len(shapes) + (mechanism is not None)
    fig = Figure(figsize=(4.0 * count + 1.0, 3.8), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, count))
    for ax, (modes, title) in zip(axes, shapes, strict=False):
        ax.contourf(modes.x, modes.y, modes.shapes[0], levels=21, cmap="RdBu_r")
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10)
    if mechanism is not None:  # its segments, its lines (dashed: the hinges of its edges)
        ax = axes[-1]
        ax.contourf(mechanism.x, mechanism.y, mechanism.field, levels=21, cmap="Oranges")
        for (p, q), sign in zip(mechanism.lines, mechanism.signs, strict=True):
            ax.plot([p[0], q[0]], [p[1], q[1]], color="#7b241c", lw=1.6 if sign > 0 else 2.4,
                    ls="-" if sign > 0 else "--")  # fmt: skip
        for px, py, radius, start, end in mechanism.fans:  # (a few of the radii of the fans)
            for angle in np.linspace(start, end, 7)[1:-1]:
                ax.plot([px, px + radius * np.cos(angle)], [py, py + radius * np.sin(angle)],
                        color="#7b241c", lw=0.6)  # fmt: skip
        ax.set_aspect("equal")
        ax.set_title(f"its yield lines: collapse at {mechanism.pressure:.4g}", fontsize=10)
    ctx.figure(fig, "panel", f"the panel {size[0]:g} x {size[1]:g} of the plate, {edges}")
    ctx.table(rows, "panel", "the panel of the plate: its buckling (times its loading), its "
              "vibrations and its deflection"
              + (", and its collapse by yield lines (a pressure, in the unit of the moduli)"
                 if mechanism is not None else ""))  # fmt: skip
    return out


#: The units of the frequencies of the figures of waves, from the highest frequency drawn
FREQUENCY_UNITS = ((1e9, "GHz"), (1e6, "MHz"), (1e3, "kHz"), (1.0, "Hz"))


def _waves(ctx, cell, materials, result: dict, unit, moduli, bands: int, points: int,
           prestress: dict | None = None) -> dict:  # fmt: skip
    """The Bloch waves of the cell of the plate along Γ–X–M–Γ (:func:`~morphogen.
    homogenization.bloch.plate_band_structure`) and those of its homogenized plate folded
    into the same zone (:func:`~morphogen.homogenization.plates.plate_waves`), in hertz
    (the moduli in their unit, the densities in kg/m³, the lengths in that of the
    morphology), prestressed by ``prestress`` (``resultants``, ``temperature``,
    ``content``, ``held``) or not: their figure, the table of their band gaps, and the
    values of the widest."""
    from matplotlib.figure import Figure

    from morphogen.homogenization.bloch import plate_band_structure
    from morphogen.homogenization.plates import plate_waves

    if not 1 <= bands <= 40 or not 1 <= points <= 24:
        raise ValueError("Bloch waves: from 1 to 40 bands, from 1 to 24 wave vectors per segment")
    from morphogen.homogenization.bloch import PLATE_PATH, BandStructure, brillouin_path

    size = np.asarray(cell.upper, dtype=float) - np.asarray(cell.lower, dtype=float)
    ks, distance, labels = brillouin_path(size, PLATE_PATH, points)
    frequencies = []
    for s in range(len(PLATE_PATH) - 1):  # one segment at a time, for the progress
        ctx.progress(0.6 + 0.3 * s / (len(PLATE_PATH) - 1),
                     f"Bloch waves of the plate {PLATE_PATH[s]}–{PLATE_PATH[s + 1]}")  # fmt: skip
        chunk = ks[(0 if s == 0 else 1 + s * points) : 1 + (s + 1) * points]
        frequencies.append(plate_band_structure(cell, materials, chunk, bands=bands,
                                                **(prestress or {})).frequencies)  # fmt: skip
    waves = BandStructure(ks, distance, np.vstack(frequencies), labels)
    plate = plate_waves(result, waves.wavevectors, periods=size[:2], bands=bands,
                        **(prestress or {}))  # fmt: skip
    hertz = float(np.sqrt(PASCALS[moduli or "GPa"]) / length_unit(unit or "mm")) / (2.0 * np.pi)
    top = float(waves.frequencies.max()) * hertz
    factor, name = next(((f, n) for f, n in FREQUENCY_UNITS if top >= 2.0 * f), (1.0, "Hz"))
    scale = hertz / factor
    fig = Figure(figsize=(5.6, 4.4), layout="constrained")
    ax = fig.subplots()
    waves.plot(ax, scale=scale, ylabel=f"frequency ({name})")
    ax.plot(waves.distance, np.clip(plate, None, waves.frequencies.max() * 1.05) * scale,
            color="#f47230", lw=0.9, ls=":")  # fmt: skip
    ax.set_ylim(0.0, top / factor * 1.05)
    ax.set_title("the Bloch waves of the plate" + (" prestressed" if prestress else "")
                 + "; dotted: its homogenized plate", fontsize=10)  # fmt: skip
    ctx.figure(fig, "waves", "the Bloch waves of the plate")
    gaps = waves.gaps()
    rows = [{"bands": f"{n} – {n + 1}", f"low ({name})": low * scale,
             f"high ({name})": high * scale, "relative width": 2 * (high - low) / (high + low)}
            for n, low, high in gaps]  # fmt: skip
    if rows:
        ctx.table(rows, "band_gaps", "the band gaps of the plate along Γ–X–M–Γ")
    out = {"waves.bands": bands, "waves.wave_vectors": len(waves.wavevectors),
           "waves.gaps": len(gaps), "waves.highest": top}  # fmt: skip
    if gaps:
        _, low, high = max(gaps, key=lambda g: (g[2] - g[1]) / (g[2] + g[1]))
        out.update({"waves.gap_low": low * hertz, "waves.gap_high": high * hertz,
                    "waves.gap_relative": 2 * (high - low) / (high + low)})  # fmt: skip
    return out


def _panel(ctx, flow: dict, ideal: dict, cavity: float, unit) -> dict:
    """The plate as a perforated panel over a cavity of air ``cavity`` deep, from the flows
    through its holes (:func:`~morphogen.homogenization.plates.panel_parameters`,
    :func:`~morphogen.homogenization.acoustics.perforated_panel`): the table of its
    parameters, the figure of its absorption across the band, at normal incidence and in a
    diffuse field over a partitioned cavity, and the values of their peaks."""
    from matplotlib.figure import Figure

    from morphogen.homogenization.acoustics import AIR, perforated_panel
    from morphogen.homogenization.plates import panel_parameters

    if not cavity > 0.0:
        raise ValueError("depth of the cavity: positive")
    metres = length_unit(unit or "mm")
    params = panel_parameters(flow, ideal, unit=metres)
    band = np.geomspace(50.0, 10000.0, 160)
    panel = perforated_panel(band, cavity=cavity * metres, **params)
    diffuse = perforated_panel(band, cavity=cavity * metres, incidence="diffuse", **params)
    alpha = panel["absorption"]
    peak = int(np.argmax(alpha))
    row = {"porosity": params["porosity"],
           "resistivity (Pa s/m²)": AIR.viscosity / params["permeability"],
           "tortuosity": params["tortuosity"], "viscous length (m)": params["viscous_length"],
           "thickness (m)": params["thickness"]}  # fmt: skip
    ctx.table([row], "panel", "the panel as a layer of the equivalent fluid of its holes (SI "
              "units)")  # fmt: skip
    fig = Figure(figsize=(5.6, 3.4), layout="constrained")
    ax = fig.subplots()
    ax.plot(band, alpha, color="#257de0", lw=1.8, label="normal incidence")
    ax.plot(band, diffuse["absorption"], color="#f47230", lw=1.8, ls="--",
            label="diffuse field (partitioned cavity)")  # fmt: skip
    ax.plot(band[peak], alpha[peak], "o", color="#257de0", ms=6)
    ax.annotate(f"{alpha[peak]:.2f} at {band[peak]:.0f} Hz", (band[peak], alpha[peak]),
                xytext=(8, 6), textcoords="offset points", color="#191919")  # fmt: skip
    ax.set_xscale("log")
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(xlim=(band[0], band[-1]), ylim=(0.0, 1.1), yticks=np.linspace(0.0, 1.0, 6),
           xlabel="frequency (Hz)", ylabel="absorption",
           title=f"over {cavity:g} {unit or 'mm'} of air")  # fmt: skip
    ax.legend(loc="upper left", frameon=False)
    ctx.figure(fig, "absorption", "the absorption of the panel over its cavity")
    return {"panel.peak_absorption": float(alpha[peak]),
            "panel.peak_frequency": float(band[peak]),
            "panel.peak_diffuse": float(diffuse["absorption"].max())}  # fmt: skip
