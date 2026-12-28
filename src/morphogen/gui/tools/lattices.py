"""The tools of the tab Lattices of the interface: lattice structures of struts built cell
by cell (:mod:`morphogen.lattices`), analysed as frames of beams whose joints are
stiffened, their radii optimized, and their cells with rough struts or as solids.

* Lattice structure (:func:`lattice_structure_tool`): a grid of cells of one or several
  families of struts (hybrid cells), their radii graded if asked, under a load case
  (three-point bending, compression, a cantilever, or conditions of one's own): the
  displacements and stresses of its struts (Timoshenko beams, their joints penalized, rigid
  or none), solved whole, by conjugate gradients or cell by cell (the decomposition, its
  cells reduced by a surrogate of their Schur complements if asked); the radii optimized
  for its compliance under a relative density if asked (cell by cell, by family, graded or
  one for all), and the stiffness of its periodic cell. The struts and their results are
  written for ParaView (``*_struts.vtu``) and the structures as JSON.
* Rough struts (:func:`rough_struts_tool`): the stiffness of the periodic cell of a family
  whose struts have self-affine rough surfaces (:mod:`morphogen.lattices.roughness`),
  seed by seed, against its smooth struts.
* Struts as built (:func:`struts_as_built_tool`): struts as powder bed fusion builds them
  at several angles from the build plate (stair steps, dross, stuck particles,
  :mod:`morphogen.lattices.asbuilt`), their diameters as a scan measures them and the
  diameter with which they bear.
* Beams against solid (:func:`beams_against_solid_tool`): the stiffness of the cell of a
  family as beams (each kind of joints) against that of its solid, voxelized and
  homogenized by the FFT solver (:mod:`morphogen.lattices.validation`).
"""

from __future__ import annotations

import json

import numpy as np

from morphogen.gui.tools import Field, elastic_tables, tab, tool

tab(
    "lattices",
    "Lattices",
    "Lattice structures of struts built cell by cell: hybrid cells, graded radii, frames of "
    "Timoshenko beams whose joints are stiffened, solved whole or cell by cell (a surrogate "
    "of the Schur complements of the cells); their radii optimized for their stiffness "
    "under a relative density, their cells with rough struts or against their solids, and "
    "their struts as powder bed fusion builds them.",
    order=54,
)

#: The load cases of a structure: its nodes chosen from the box of its nodes
CASES = (
    ("bending", "three-point bending: pinned under its ends along x, the force on top"),
    ("compression", "compression along z: its bottom clamped, the force on its top"),
    ("cantilever", "cantilever: clamped at x min, the force along -z at x max"),
    ("custom", "conditions of one's own"),
)
JOINTS = (
    ("penalized", "penalized: ends of 1.5 r over r_k / tan(γ/2)"),
    ("rigid", "rigid ends"),
    ("none", "none: the struts from node to node"),
)
SHEARS = (("cowper", "Timoshenko (Cowper)"), ("none", "Euler-Bernoulli"))
SOLVERS = (
    ("direct", "direct, the whole frame"),
    ("cg", "conjugate gradients, the whole frame"),
    ("decomposition", "cell by cell (Schur complements, conjugate gradients)"),
)
PARAMETERIZATIONS = (
    ("cell", "a radius per cell and family"),
    ("family", "a radius per family"),
    ("graded", "graded along axes (Bernstein polynomials)"),
    ("global", "one factor for all"),
)
METHODS = (("mma", "MMA (Svanberg)"), ("slsqp", "SLSQP"))
#: The families of the cells
CELLS = ("bcc", "cubic", "fcc", "octet", "kelvin", "diamond", "pyrochlore", "octahedral",
         "rhombic_dodecahedron", "fluorite", "truncated_cube", "isotruss",
         "weaire_phelan")  # fmt: skip


def _structure_config(p: dict) -> dict:
    """The section ``lattice`` of a configuration from the form."""
    cells = [int(v) for v in p["cells"]]
    if len(cells) != 3 or min(cells) < 1:
        raise ValueError("cells: three counts, at least 1 each")
    size = [float(v) for v in p["cell_size"]]
    if len(size) not in (1, 3) or min(size) <= 0:
        raise ValueError("cell size: one positive size, or three")
    families = p.get("families") or ["bcc"]
    if isinstance(families, str):
        families = [f.strip() for f in families.split(",") if f.strip()]
    radius = [float(v) for v in p["radius"]]
    if len(radius) not in (1, len(families)):
        raise ValueError(f"radius: one, or one per family ({len(families)})")
    lattice = {
        "cells": cells,
        "cell_size": size[0] if len(size) == 1 else size,
        "families": list(families),
        "radius": radius if len(radius) > 1 else radius[0],
    }
    if p.get("gradients"):
        lattice["gradients"] = list(p["gradients"])
    return lattice


def _box(lower, upper) -> list:
    return [[float(v) for v in lower], [float(v) for v in upper]]


def case_conditions(case: str, structure, force: float) -> list[dict]:
    """The conditions of a load ``case`` of :data:`CASES` on ``structure``, from the box
    of its nodes, the ``force`` along -z (``custom``: none)."""
    lo, hi = structure.nodes.min(axis=0), structure.nodes.max(axis=0)
    span = hi - lo
    eps = 1e-6 * float(np.linalg.norm(span))
    if case == "bending":
        a = span[0] / max(int(structure.shape[0]), 1)
        mid = 0.5 * (lo[0] + hi[0])
        left = _box(
            (lo[0] - eps, lo[1] - eps, lo[2] - eps), (lo[0] + eps, hi[1] + eps, lo[2] + eps)
        )
        right = _box(
            (hi[0] - eps, lo[1] - eps, lo[2] - eps), (hi[0] + eps, hi[1] + eps, lo[2] + eps)
        )
        top = _box((mid - 0.5 * a - eps, lo[1] - eps, hi[2] - eps),
                   (mid + 0.5 * a + eps, hi[1] + eps, hi[2] + eps))  # fmt: skip
        return [
            {"type": "pinned", "where": {"box": left}},
            {"type": "fixed", "where": {"box": right}, "components": "yz"},
            {"type": "force", "where": {"box": top}, "value": [0.0, 0.0, -force]},
        ]
    if case == "compression":
        return [
            {"type": "fixed", "where": {"plane": {"z": "min"}}},
            {"type": "force", "where": {"plane": {"z": "max"}}, "value": [0.0, 0.0, -force]},
        ]
    if case == "cantilever":
        return [
            {"type": "fixed", "where": {"plane": {"x": "min"}}},
            {"type": "force", "where": {"plane": {"x": "max"}}, "value": [0.0, 0.0, -force]},
        ]
    return []


@tool(
    "lattice_structure",
    "lattices",
    "Lattice structure",
    "A lattice structure of struts built cell by cell: a grid of cells of one or several "
    "families of struts (hybrid cells, their own radii), shared struts merged, the radii "
    "graded if asked; analysed as a frame of Timoshenko beams whose joints are stiffened "
    "(Cadart et al. 2025: penalized ends of 1.5 r over r_k / tan(γ/2), the largest of their "
    "neighbours; rigid ends; or none), each strut exact from the flexibility of the chain "
    "of its ends and middle. Under a load case, the displacements, forces and stresses of "
    "its struts; solved whole (direct or conjugate gradients) or cell by cell, the inner "
    "struts of each cell condensed on its faces (Schur complements) and the interface "
    "solved by conjugate gradients, the complements of the cells given by a surrogate if "
    "asked (a reduced basis of complements over the radii, interpolated). Its radii "
    "optimized if asked: the compliance at least under a relative density (first order), "
    "with its exact sensitivities, by MMA or SLSQP; and the stiffness of its periodic cell. "
    "The struts written for ParaView (lines with their fields) and the structures as JSON.",
    [
        Field("cells", "ints", [12, 2, 4], label="cells along x, y, z"),
        Field(
            "cell_size",
            "floats",
            [5.0],
            label="cell size",
            unit="mm",
            doc="one size, or three along x, y, z",
        ),
        Field(
            "families",
            "json",
            ["bcc", "cubic"],
            doc="the families of struts of each cell: names among "
            + ", ".join(CELLS)
            + ", or mappings {cell, reinforcement: edges|faces, axis, curvature}",
        ),
        Field(
            "radius",
            "floats",
            [0.4, 0.3],
            label="radii",
            unit="mm",
            doc="one per family, or one for all",
        ),
        Field(
            "gradients",
            "json",
            [],
            doc="optional: [{property: radius (or cell_size, material), along: x, "
            "values: [1.0, 1.4], law: linear}], the factors along an axis",
        ),
        Field("young", "float", 113800.0, label="Young's modulus of the struts", unit="MPa"),
        Field("poisson", "float", 0.342, label="Poisson's ratio of the struts"),
        Field("case", "choice", "bending", label="load case", choices=CASES),
        Field(
            "force",
            "float",
            100.0,
            unit="N",
            when={"case": ["bending", "compression", "cantilever"]},
        ),
        Field(
            "conditions",
            "json",
            [],
            when={"case": ["custom"]},
            doc="[{type: fixed|pinned|displacement|force|moment|gravity, where: {plane: {x: "
            "min}} or {box: [[x0, y0, z0], [x1, y1, z1]]}, value, components}]",
        ),
        Field("joints", "choice", "penalized", choices=JOINTS),
        Field("shear", "choice", "cowper", label="beams", choices=SHEARS),
        Field("solver", "choice", "direct", choices=SOLVERS),
        Field(
            "surrogate",
            "bool",
            False,
            label="the cells by a surrogate",
            when={"solver": ["decomposition"]},
            doc="their Schur complements from a reduced basis trained between half the "
            "smallest and twice the largest relative radius",
        ),
        Field("optimize", "bool", False, label="optimize the radii"),
        Field(
            "parameterization",
            "choice",
            "cell",
            choices=PARAMETERIZATIONS,
            when={"optimize": [True]},
        ),
        Field(
            "axes", "text", "x", label="axes of the grading", when={"parameterization": ["graded"]}
        ),
        Field(
            "degree", "int", 2, label="degree of the grading", when={"parameterization": ["graded"]}
        ),
        Field(
            "density",
            "float",
            None,
            label="largest relative density",
            when={"optimize": [True]},
            doc="blank: that of the structure as given",
        ),
        Field(
            "bounds",
            "floats",
            [],
            label="bounds of the radii",
            unit="mm",
            when={"optimize": [True]},
            doc="blank: half the smallest radius and twice the largest",
        ),
        Field("method", "choice", "mma", choices=METHODS, when={"optimize": [True]}),
        Field("maxiter", "int", 40, label="iterations at most", when={"optimize": [True]}),
        Field("homogenization", "bool", True, label="the stiffness of the periodic cell"),
    ],
    order=1,
    menu="Structures",
    groups=(
        ("Structure", "cells"),
        ("Material", "young"),
        ("Loading", "case"),
        ("Model", "joints", True),
        ("Optimization", "optimize"),
        ("Periodic cell", "homogenization", True),
    ),
)
def lattice_structure_tool(p: dict, ctx) -> dict:
    from morphogen.lattices.run import load_lattice_config, run_lattice, structure_from_config

    ctx.progress(0.02, "the structure")
    lattice = _structure_config(p)
    structure = structure_from_config(lattice)
    if p["case"] == "custom":
        conditions = list(p.get("conditions") or [])
        if not conditions:
            raise ValueError("conditions: give them, or choose a load case")
    else:
        if not float(p["force"]) > 0:
            raise ValueError("force: positive")
        conditions = case_conditions(p["case"], structure, float(p["force"]))
    analysis = {"conditions": conditions, "joints": p["joints"], "shear": p["shear"],
                "solver": p["solver"]}  # fmt: skip
    size = np.atleast_1d(lattice["cell_size"]).astype(float)
    if p["solver"] == "decomposition" and p.get("surrogate"):
        relative = np.asarray(p["radius"], dtype=float) / float(size.min())
        analysis["surrogate"] = {"lower": 0.5 * float(relative.min()),
                                 "upper": 2.0 * float(relative.max()), "samples": 7}  # fmt: skip
    data = {
        "lattice": lattice,
        "material": {"young": float(p["young"]), "poisson": float(p["poisson"])},
        "analysis": analysis,
        "homogenization": bool(p.get("homogenization")),
        "outputs": {"directory": str(ctx.folder)},
    }
    if p.get("optimize"):
        opt = {"parameterization": p["parameterization"], "method": p["method"],
               "maxiter": int(p["maxiter"])}  # fmt: skip
        if p["parameterization"] == "graded":
            opt.update(axes=p.get("axes") or "x", degree=int(p.get("degree") or 2))
        if p.get("density") is not None:
            opt["density"] = float(p["density"])
        bounds = p.get("bounds") or []
        if bounds:
            if len(bounds) != 2 or not 0 < bounds[0] < bounds[1]:
                raise ValueError("bounds of the radii: two, 0 < lower < upper")
            opt["bounds"] = [float(v) for v in bounds]
        data["optimization"] = opt
    cfg = load_lattice_config(data, base_dir=ctx.folder)
    (ctx.folder / "lattice.yaml").write_text(_yaml(data), encoding="utf-8")
    summary, out = run_lattice(cfg, progress=ctx.progress, figure=ctx.figure)
    for name in ("results", "optimized"):  # lines, not a mesh of the 3D view
        vtu = out / f"{name}.vtu"
        if vtu.exists():
            vtu.replace(out / f"{name}_struts.vtu")
    ctx.progress(0.97, "results")
    info = summary["structure"]
    envelope = float(structure.cell_volumes()[structure.present].sum())
    values = {
        "cells": int(info["cells_present"]),
        "nodes": int(info["nodes"]),
        "struts": int(info["struts"]),
        "relative density (first order)": structure.volume_first_order() / envelope,
    }
    analysed = summary.get("analysis") or {}
    for key, label in (("compliance", "compliance"), ("max_displacement", "largest displacement"),
                       ("max_stress", "largest von Mises stress"),
                       ("iterations", "iterations of the solver"),
                       ("seconds", "time of the analysis (s)")):  # fmt: skip
        if analysed.get(key) is not None:
            values[label] = analysed[key]
    supports = analysed.get("supports") or []
    if supports:
        ctx.table(supports, "supports", "the reactions of the supports")
    best = summary.get("optimization")
    if best:
        values.update({
            "optimized compliance": best["objective"],
            "improvement": f"{100.0 * best['improvement']:.1f} %",
            "optimized relative density": best["density"],
            "variables": int(best.get("variables", 0)),
            "iterations of the optimization": int(best["iterations"]),
        })  # fmt: skip
        history = out / "history.csv"
        if history.exists():
            import csv

            with history.open(encoding="utf-8", newline="") as f:
                rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
            ctx.table(rows, "iterations", "the optimization, iteration by iteration")
    cell = summary.get("homogenization") or {}
    if "stiffness" in cell:
        names = ("cell_stiffness", "cell_compliance")
        units = ("MPa", "1/MPa")
        elastic_tables(ctx, cell["stiffness"], "of the periodic cell (beams)", names=names,
                       units=units)  # fmt: skip
        constants = cell["engineering_constants"]
        for key in ("E1", "E2", "E3"):
            if key in constants:
                values[f"{key} of the periodic cell"] = constants[key]
    elif "error" in cell:
        values["periodic cell"] = cell["error"]
    families = ", ".join(str(f) if isinstance(f, str) else json.dumps(f)
                         for f in lattice["families"])  # fmt: skip
    title = f"{' x '.join(map(str, lattice['cells']))} cells of {families}"
    return {"values": values, "title": title}


def _yaml(data: dict) -> str:
    """The configuration of a run, for ``morphogen lattice`` (its outputs beside it)."""
    import yaml

    out = {k: v for k, v in data.items() if k != "outputs"}
    out["outputs"] = {"directory": "."}
    return yaml.safe_dump(out, sort_keys=False)


def _families(p: dict) -> list:
    """The families of the cell of a form."""
    families = p.get("families") or ["bcc"]
    if isinstance(families, str):
        families = [f.strip() for f in families.split(",") if f.strip()]
    return list(families)


@tool(
    "rough_struts",
    "lattices",
    "Rough struts",
    "The periodic cell of a family whose struts have the rough surfaces of printing: "
    "self-affine random fields around their axes (Fourier modes along and around each "
    "strut, of random phases and amplitudes of the power spectrum |q|^-2(1+H), scaled to "
    "the root mean square Sq), the joints filled with spheres; voxelized and homogenized "
    "by the FFT solver (the pores void), seed by seed, against the smooth struts. The "
    "rough struts keep the volume of the smooth ones (their cores of radius √(r² - Sq²): "
    "the effect of the roughness alone) or their radius (the material added).",
    [
        Field(
            "families",
            "json",
            ["bcc"],
            doc="the families of struts of the cell: names "
            "among " + ", ".join(CELLS) + ", or mappings",
        ),
        Field(
            "radius",
            "float",
            0.1,
            label="radius of the struts",
            doc="relative to the edge of the cell",
        ),
        Field(
            "sq",
            "float",
            0.02,
            label="roughness Sq",
            doc="the root mean square of the heights, relative to the edge of the cell",
        ),
        Field("hurst", "float", 0.8, label="Hurst exponent", doc="in (0, 1)"),
        Field("modes", "ints", [12, 8], label="modes along and around the struts"),
        Field(
            "keep",
            "choice",
            "volume",
            choices=(
                ("volume", "the volume of the smooth struts"),
                ("radius", "the radius of the smooth struts"),
            ),
        ),
        Field("seeds", "int", 3, label="realizations"),
        Field("shape", "int", 64, label="voxels along the edge of the cell"),
        Field("young", "float", 113800.0, label="Young's modulus of the struts", unit="MPa"),
        Field("poisson", "float", 0.342, label="Poisson's ratio of the struts"),
    ],
    order=1,
    menu="Cells",
    groups=(("Cell", "families"), ("Roughness", "sq"), ("Resolution", "seeds")),
)
def rough_struts_tool(p: dict, ctx) -> dict:
    from morphogen.lattices.roughness import Roughness, rough_image, rough_stiffness
    from morphogen.lattices.structure import lattice_structure

    if not 16 <= int(p["shape"]) <= 160:
        raise ValueError("voxels along the edge of the cell: from 16 to 160")
    if not 1 <= int(p["seeds"]) <= 20:
        raise ValueError("realizations: from 1 to 20")
    modes = [int(v) for v in p["modes"]]
    if len(modes) != 2:
        raise ValueError("modes: two orders, along and around the struts")
    families = _families(p)
    cell = lattice_structure((1, 1, 1), 1.0, families, float(p["radius"]))
    material = {"young": float(p["young"]), "poisson": float(p["poisson"])}
    rough = Roughness(float(p["sq"]), float(p["hurst"]), tuple(modes), p["keep"])
    smooth = Roughness(0.0, float(p["hurst"]), tuple(modes), p["keep"])
    shape = int(p["shape"])
    ctx.progress(0.05, "the smooth cell")
    rows = [{"cell": "smooth", **_constants(rough_stiffness(cell, material, smooth,
                                                            shape=shape)[0])}]  # fmt: skip
    seeds = int(p["seeds"])
    for k in range(seeds):
        ctx.progress(0.1 + 0.85 * k / seeds, f"realization {k + 1} of {seeds}")
        row = rough_stiffness(cell, material, rough, shape=shape, seeds=(k,))[0]
        rows.append({"cell": f"rough, seed {k}", **_constants(row)})
    ctx.table(rows, "stiffness", "the engineering constants of the cell (MPa), smooth and rough")
    rough_rows = rows[1:]
    mean = {k: float(np.mean([r[k] for r in rough_rows])) for k in ("E1", "G12", "density")}
    image = rough_image(cell, rough, shape=shape, periodic=True, seed=0)
    ctx.figure(_rough_figure(image, rows), "rough", "a section of the rough cell; E1 seed by seed")
    values = {
        "relative density (smooth)": rows[0]["density"],
        "relative density (rough, mean)": mean["density"],
        "E1 smooth": rows[0]["E1"],
        "E1 rough (mean)": mean["E1"],
        "E1 rough / smooth": mean["E1"] / rows[0]["E1"],
        "G12 rough / smooth": mean["G12"] / rows[0]["G12"],
    }
    if len(rough_rows) > 1:
        values["E1 rough, coefficient of variation"] = float(
            np.std([r["E1"] for r in rough_rows], ddof=1) / mean["E1"]
        )
    return {"values": values, "title": f"Rough struts of {', '.join(map(str, families))}"}


@tool(
    "struts_as_built",
    "lattices",
    "Struts as built",
    "Struts as powder bed fusion builds them, at several angles from the build plate: the "
    "melted core sliced in layers (the stair steps), the dross under its downward side "
    "(dense, or beads of fused powder), a residual roughness and the powder particles "
    "stuck to it, the more the more the surface faces down. Each strut is drawn periodic "
    "along its axis and measured as a scan would: its volume, caliper, envelope and "
    "inscribed diameters, the offset of its sections downward and their aspect ratio; and "
    "its mechanical diameter, that of the smooth cylinder of the same axial stiffness (the "
    "FFT solver), with its bending diameters in the vertical plane (that of the strut and "
    "the build direction) and in the horizontal one. The change of the diameter, "
    "mechanical minus nominal, is what the frames of a structure as built take. Lengths "
    "in millimetres.",
    [
        Field("diameter", "float", 0.4, label="nominal diameter", unit="mm"),
        Field(
            "angles",
            "floats",
            [0.0, 35.26, 45.0, 90.0],
            label="angles from the build plate",
            doc="degrees: 0 lying on the plate, 90 upright (35.26 the struts of a bcc cell)",
        ),
        Field("layer", "float", 0.03, label="layer thickness", unit="mm", doc="0: no steps"),
        Field(
            "powder",
            "floats",
            [0.015, 0.03, 0.055],
            label="powder d10, d50, d90",
            unit="mm",
        ),
        Field(
            "coverage",
            "floats",
            [0.15, 0.3, 0.6],
            label="particles: cover up, on the side, down",
            doc="the fractions of the surface that stuck particles cover on upward "
            "horizontal, vertical and downward horizontal surfaces",
        ),
        Field(
            "embedding",
            "float",
            0.1,
            label="depth of the particles",
            doc="the depth to which they sink into the surface, a fraction of their diameter",
        ),
        Field("dross", "float", 0.3, label="dross under a lying strut", unit="mm"),
        Field("dross_exponent", "float", 5.0, label="fall of the dross with the slope"),
        Field(
            "beads",
            "float",
            0.75,
            label="part of the dross in beads",
            doc="0: dense, a thickening of the core; 1: all beads, which add volume and "
            "roughness under the downward surfaces, little stiffness",
        ),
        Field("offset", "float", -0.02, label="change of the radius of the core", unit="mm"),
        Field("sq", "float", 0.004, label="residual roughness Sq", unit="mm", doc="0: none"),
        Field("hurst", "float", 0.8, label="Hurst exponent", doc="in (0, 1)"),
        Field("seeds", "int", 2, label="realizations"),
        Field(
            "voxel",
            "float",
            0.01,
            label="voxel",
            unit="mm",
            doc="a quarter of the d10 of the powder resolves the particles; twice that "
            "gives the mechanical diameter within half a percent",
        ),
        Field("length", "float", 3.0, label="length of the struts, in diameters"),
        Field("poisson", "float", 0.342, label="Poisson's ratio of the struts"),
    ],
    order=2,
    menu="Cells",
    groups=(("Strut", "diameter"), ("Process", "layer"), ("Resolution", "seeds")),
)
def struts_as_built_tool(p: dict, ctx) -> dict:
    from morphogen.lattices.asbuilt import AsBuilt, effective_diameters, strut_image
    from morphogen.lattices.roughness import Roughness

    diameter, voxel = float(p["diameter"]), float(p["voxel"])
    angles = [float(a) for a in p["angles"]]
    if not angles or len(angles) > 12:
        raise ValueError("angles: from 1 to 12 angles")
    if not 1 <= int(p["seeds"]) <= 10:
        raise ValueError("realizations: from 1 to 10")
    if not 0 < voxel <= diameter / 8:
        raise ValueError("voxel: positive, at most an eighth of the diameter")
    if not 1.0 <= float(p["length"]) <= 10.0:
        raise ValueError("length of the struts: from 1 to 10 diameters")
    sq = float(p["sq"])
    surface = AsBuilt(
        layer=float(p["layer"]),
        powder=tuple(float(v) for v in p["powder"]),
        coverage=tuple(float(v) for v in p["coverage"]),
        embedding=float(p["embedding"]),
        dross=float(p["dross"]),
        dross_exponent=float(p["dross_exponent"]),
        beads=float(p["beads"]),
        offset=float(p["offset"]),
        roughness=Roughness(sq, float(p["hurst"])) if sq > 0 else None,
    )
    material = {"young": 1.0, "poisson": float(p["poisson"])}
    seeds = tuple(range(int(p["seeds"])))
    rows = []
    for k, angle in enumerate(angles):
        ctx.progress(0.05 + 0.85 * k / len(angles), f"the strut at {angle:g}°")
        rows += effective_diameters(diameter, [angle], surface, seeds=seeds,
                                    length=float(p["length"]) * diameter, voxel_size=voxel,
                                    material=material)  # fmt: skip
    keys = ("angle", "nominal", "volume", "caliper", "envelope", "inscribed", "mechanical",
            "bending_vertical", "bending_horizontal", "change", "factor", "offset",
            "aspect", "particles", "beads")  # fmt: skip
    ctx.table([{k: r[k] for k in keys} for r in rows], "diameters",
              "the diameters of the struts by their angle from the build plate (mm)")  # fmt: skip
    ctx.progress(0.92, "the sections")
    images = [strut_image(diameter, a, surface, length=float(p["length"]) * diameter,
                          voxel_size=voxel) for a in angles]  # fmt: skip
    caption = "a section of each strut (its downward side left); its diameters by its angle"
    ctx.figure(_as_built_figure(images, rows), "as_built", caption)
    values = {}
    for r in rows:
        values[f"mechanical diameter at {r['angle']:g}°"] = r["mechanical"]
        values[f"mechanical / caliper at {r['angle']:g}°"] = r["mechanical"] / r["caliper"]
        values[f"bending, vertical / horizontal at {r['angle']:g}°"] = (
            r["bending_vertical"] / r["bending_horizontal"]
        )
    return {"values": values, "title": f"Struts of {diameter:g} mm as built"}


def _as_built_figure(images, rows):
    from matplotlib.figure import Figure

    n = len(images)
    fig = Figure(figsize=(2.2 * n + 4.2, 3.6), layout="constrained")
    axes = fig.subplots(1, n + 1, width_ratios=(*([1.0] * n), 2.0))
    t = np.linspace(0.0, 2.0 * np.pi, 181)
    r = 0.5 * rows[0]["nominal"]
    for ax, image, row in zip(axes[:n], images, rows, strict=True):
        data = np.asarray(image.data)
        x0, y0 = image.origin[0], image.origin[1]
        x1 = x0 + data.shape[0] * image.spacing[0]
        y1 = y0 + data.shape[1] * image.spacing[1]
        ax.imshow(data[:, :, data.shape[2] // 2].T, origin="lower", cmap="gray_r",
                  extent=(x0, x1, y0, y1))  # fmt: skip
        ax.plot(r * np.cos(t), r * np.sin(t), color="C3", lw=0.8)
        ax.set_title(f"{row['angle']:g}°", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    right = axes[n]
    angles = [row["angle"] for row in rows]
    for key, style in (("caliper", "o-"), ("volume", "s-"), ("mechanical", "D-"),
                       ("bending_vertical", "v:"), ("bending_horizontal", ">:"),
                       ("inscribed", "^-")):  # fmt: skip
        right.plot(angles, [row[key] for row in rows], style, ms=4, label=key)
    right.axhline(rows[0]["nominal"], color="0.4", lw=0.8, ls="--", label="nominal")
    right.set_xlabel("angle from the build plate (°)")
    right.set_ylabel("diameter (mm)")
    right.legend(fontsize=7)
    right.grid(True, lw=0.4, alpha=0.5)
    return fig


def _constants(row: dict) -> dict:
    return {k: row[k] for k in ("density", "E1", "E2", "E3", "G23", "G31", "G12")}


def _rough_figure(image, rows):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8.6, 3.8), layout="constrained")
    left, right = fig.subplots(1, 2, width_ratios=(1.0, 1.2))
    data = np.asarray(image.data)
    left.imshow(data[:, :, data.shape[2] // 2].T, origin="lower", cmap="gray_r")
    left.set_title("section z = 1/2", fontsize=9)
    left.set_xticks([])
    left.set_yticks([])
    e1 = [r["E1"] for r in rows[1:]]
    right.bar(range(len(e1)), e1, color="C0", label="rough")
    right.axhline(rows[0]["E1"], color="C3", lw=1.2, label="smooth")
    right.set_xlabel("realization")
    right.set_ylabel("E1 of the cell")
    right.legend(fontsize=8)
    right.grid(True, axis="y", lw=0.4, alpha=0.5)
    return fig


@tool(
    "beams_against_solid",
    "lattices",
    "Beams against solid",
    "The stiffness of the periodic cell of a family as a frame of beams, its joints "
    "penalized, rigid or none, against that of its solid: the union of its struts with "
    "round caps, voxelized and homogenized by the FFT solver with periodic conditions (the "
    "pores void). For each radius, the relative difference of the two stiffnesses "
    "(Frobenius norms; Cadart et al. 2026, Table 3) and their Young's moduli: the beams "
    "hold at small radii, the joints matter as the struts thicken. The solid resolves each "
    "strut on 2 r n voxels across: keep it above ten or so.",
    [
        Field(
            "families",
            "json",
            ["bcc"],
            doc="the families of struts of the cell: names "
            "among " + ", ".join(CELLS) + ", or mappings",
        ),
        Field(
            "radii",
            "floats",
            [0.05, 0.1, 0.15],
            label="radii of the struts",
            doc="relative to the edge of the cell",
        ),
        Field("shape", "int", 64, label="voxels along the edge of the cell"),
        Field("young", "float", 113800.0, label="Young's modulus of the struts", unit="MPa"),
        Field("poisson", "float", 0.342, label="Poisson's ratio of the struts"),
    ],
    order=3,
    menu="Cells",
)
def beams_against_solid_tool(p: dict, ctx) -> dict:
    from morphogen.lattices.validation import beam_versus_solid

    if not 16 <= int(p["shape"]) <= 160:
        raise ValueError("voxels along the edge of the cell: from 16 to 160")
    radii = [float(r) for r in p["radii"]]
    if not radii or min(radii) <= 0 or max(radii) >= 0.5:
        raise ValueError("radii: relative to the edge of the cell, in (0, 0.5)")
    families = _families(p)
    material = {"young": float(p["young"]), "poisson": float(p["poisson"])}
    rows = []
    for k, r in enumerate(radii):
        ctx.progress(0.05 + 0.9 * k / len(radii), f"radius {r:g}")
        rows += beam_versus_solid(families, [r], material, shape=int(p["shape"]))
    ctx.table(rows, "beams_against_solid", "relative differences of the stiffnesses "
              "‖C_beams - C_solid‖ / ‖C_solid‖, and Young's moduli E1 (MPa)")  # fmt: skip
    ctx.figure(_validation_figure(rows), "beams_against_solid",
               "the beams against the solid, by radius")  # fmt: skip
    best = {kind: float(np.mean([r[kind] for r in rows])) for kind in ("none", "penalized",
                                                                         "rigid")}  # fmt: skip
    values = {f"mean difference, joints {k}": v for k, v in best.items()}
    values["closest on average"] = min(best, key=best.get)
    return {"values": values, "title": f"Beams against solid: {', '.join(map(str, families))}"}


def _validation_figure(rows):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8.6, 3.6), layout="constrained")
    left, right = fig.subplots(1, 2)
    density = [r["density"] for r in rows]
    for kind, style in (("none", "o-"), ("penalized", "s-"), ("rigid", "^-")):
        left.plot(density, [r[kind] for r in rows], style, ms=4, label=f"joints {kind}")
        right.plot(density, [r[f"E1_{kind}"] for r in rows], style, ms=4, label=f"joints {kind}")
    right.plot(density, [r["E1_solid"] for r in rows], "k*-", ms=6, label="solid (FFT)")
    left.set(xlabel="relative density", ylabel="‖C_beams - C_solid‖ / ‖C_solid‖")
    right.set(xlabel="relative density", ylabel="E1")
    right.set_yscale("log")
    for ax in (left, right):
        ax.grid(True, lw=0.4, alpha=0.5)
        ax.legend(fontsize=8)
    return fig
