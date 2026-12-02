"""The tools of the tab Additive manufacturing: a part designed in one form and its files,
and the printability of a morphology of the workspace.

* Part for printing (:func:`printable_part`): an architecture (a TPMS of the ten surfaces,
  a strut lattice of the cells of morphoGen, a spinodoid) at a volume fraction or graded
  along an axis, filling a box, a cylinder, a tube or a sphere, with a shell, the skins of
  a sandwich and the supports of a beam (:class:`~morphogen.models.part.Part`); its
  morphology joins the workspace, its printability is checked
  (:mod:`morphogen.analysis.printability`), and its bodies are written as STL, 3MF and
  STEP (:mod:`morphogen.io.printing`), with the void as a second body for two materials.
* Printability (:func:`printability_check`): the checks of a morphology of the workspace,
  built along any of the six directions of the axes.
"""

from __future__ import annotations

import zipfile

from morphogen.gui.tools import Field, tab, tool

tab(
    "printing",
    "Additive manufacturing",
    "Parts for additive manufacturing: an architecture (TPMS, strut lattice, spinodoid) "
    "at a volume fraction or graded, filling a box, a cylinder, a tube or a sphere with a "
    "shell, skins and supports, its printability checked (walls, holes, overhangs, islands, "
    "trapped powder) and its bodies written as STL, 3MF (a material per body) and STEP "
    "solids; the printability of any morphology of the workspace.",
    order=76,
    section="create",
)

FAMILIES = (
    ("tpms", "TPMS (triply periodic minimal surfaces)"),
    ("strut_lattice", "strut lattice"),
    ("spinodoid", "spinodoid"),
)
SURFACES = ("gyroid", "schwarz_p", "schwarz_d", "neovius", "schoen_iwp", "schoen_frd",
            "fischer_koch_s", "lidinoid", "split_p", "i2_y")  # fmt: skip
CELLS = ("octet", "bcc", "fcc", "cubic", "kelvin", "diamond", "pyrochlore", "octahedral",
         "rhombic_dodecahedron")  # fmt: skip
SHAPES = ("box", "cylinder", "tube", "sphere")
BUILDS = ("+z", "-z", "+x", "-x", "+y", "-y")
FORMATS = ("stl", "3mf", "step")
AXES = (("0", "x"), ("1", "y"), ("2", "z"))


def _infill(p: dict) -> dict:
    """The configuration of the architecture of the form."""
    family = p["family"]
    graded = bool(p.get("graded"))
    axis = p.get("gradient_axis")
    axis = 2 if axis in (None, "") else int(axis)
    fractions = {"fraction_gradient": [float(p["fraction"]), float(p["fraction_top"])],
                 "gradient_axis": axis} if graded else {
        "volume_fraction": float(p["fraction"])}  # fmt: skip
    if family == "tpms":
        return {"type": "tpms", "surface": p["surface"], "variant": p["variant"],
                "cell_size": float(p["cell_size"]), **fractions}  # fmt: skip
    if family == "spinodoid":
        return {"type": "spinodoid", "wavelength": float(p["cell_size"]),
                "variant": p["variant"], "cone_angles": list(p.get("cones") or (90, 90, 90)),
                **fractions}  # fmt: skip
    if graded:
        raise ValueError("graded strut lattices: give a radius gradient in a configuration")
    return {"type": "strut_lattice", "cell": p["cell"], "cell_size": float(p["cell_size"]),
            "volume_fraction": float(p["fraction"])}  # fmt: skip


def _model(p: dict) -> dict:
    """The configuration of the part (the infill alone when nothing surrounds it)."""
    infill = _infill(p)
    shell = float(p.get("shell") or 0.0)
    skins = [float(t) for t in (p.get("skins") or ())]
    supports = [float(t) for t in (p.get("supports") or ())]
    if p["shape"] == "box" and not shell and not any(skins) and not any(supports):
        return infill
    spec = {"type": "part", "shape": p["shape"], "infill": infill, "shell": shell}
    if any(skins):
        spec["skins"] = skins
    if any(supports):
        spec["supports"] = supports
    if p["shape"] == "tube" and p.get("inner_radius"):
        spec["inner_radius"] = float(p["inner_radius"])
    return spec


@tool(
    "printable_part",
    "printing",
    "Part for printing",
    "An architecture filling a part: its morphology in the workspace, its printability and "
    "its bodies as STL, 3MF and STEP solids.",
    fields=(
        Field("family", "choice", "tpms", "architecture", choices=FAMILIES),
        Field(
            "surface", "choice", "gyroid", "surface", choices=SURFACES, when={"family": ["tpms"]}
        ),
        Field("cell", "choice", "octet", "cell", choices=CELLS, when={"family": ["strut_lattice"]}),
        Field(
            "variant",
            "choice",
            "sheet",
            "solid",
            choices=(
                ("sheet", "sheet"),
                ("network", "network"),
                ("upper_network", "the other network"),
            ),
            when={"family": ["tpms", "spinodoid"]},
        ),
        Field("cell_size", "float", 5.0, "cell size (wavelength)", unit="mm"),
        Field("fraction", "float", 0.2, "volume fraction (at the lower face if graded)"),
        Field(
            "graded", "bool", False, "graded along an axis", when={"family": ["tpms", "spinodoid"]}
        ),
        Field(
            "fraction_top",
            "float",
            0.4,
            "volume fraction at the upper face",
            when={"graded": [True]},
        ),
        Field(
            "gradient_axis",
            "choice",
            "2",
            "axis of the gradient",
            choices=AXES,
            when={"graded": [True]},
        ),
        Field(
            "cones",
            "floats",
            (90.0, 90.0, 90.0),
            "cones of the waves (degrees)",
            doc="Half-angles about x, y and z: 90, 90, 90 isotropic; 15, 0, 0 lamellar",
            when={"family": ["spinodoid"]},
        ),
        Field("shape", "choice", "box", "shape", choices=SHAPES),
        Field("size", "floats", (20.0, 20.0, 20.0), "size of the box", unit="mm"),
        Field(
            "inner_radius",
            "float",
            None,
            "inner radius of the tube",
            unit="mm",
            when={"shape": ["tube"]},
        ),
        Field("shell", "float", 0.0, "shell along the boundary", unit="mm"),
        Field("skins", "floats", (0.0, 0.0), "skins at the lower and upper faces (z)", unit="mm"),
        Field("supports", "floats", (0.0, 0.0), "supports at the ends (x)", unit="mm"),
        Field("voxels", "int", 96, "voxels along the longest edge"),
        Field("build", "choice", "+z", "build direction", choices=BUILDS),
        Field("min_wall", "float", 0.3, "thinnest wall of the process", unit="mm"),
        Field("min_hole", "float", 0.5, "narrowest channel that drains", unit="mm"),
        Field("formats", "choices", ("stl", "3mf"), "files", choices=FORMATS),
        Field("void_body", "bool", False, "the void as a second body (two materials)"),
    ),
    groups=(
        ("Architecture", "family"),
        ("Part", "shape"),
        ("Printing", "voxels"),
        ("Files", "formats"),
    ),
)
def printable_part(p: dict, ctx) -> dict:
    from morphogen.analysis.printability import printability
    from morphogen.domain import Domain
    from morphogen.gui import api
    from morphogen.io.printing import write_3mf, write_step
    from morphogen.mesh.surface import phase_surfaces
    from morphogen.models.base import model_from_config

    size = [float(v) for v in p["size"]]
    if len(size) != 3 or min(size) <= 0:
        raise ValueError("size: three positive lengths")
    spec = _model(p)
    model = model_from_config(spec)
    domain = Domain(size=tuple(size), periodic=False)
    ctx.progress(0.1, "the part")
    micro = model.generate(domain, 1)
    n = int(p["voxels"])
    if not 16 <= n <= 256:
        raise ValueError("voxels: from 16 to 256 along the longest edge")
    ctx.progress(0.3, "the printability")
    report = printability(micro, shape=n, build=p["build"], min_wall=p.get("min_wall"),
                          min_hole=p.get("min_hole"))  # fmt: skip
    ctx.table([{"direction": k, "overhangs": round(v, 4)} for k, v in
               report.orientations.items()], "overhangs",
              "share of the surface overhanging, by build direction")  # fmt: skip
    ctx.progress(0.6, "the bodies")
    grid = domain.grid(n)
    phases = [1, 0] if p.get("void_body") else [1]
    bodies = phase_surfaces(micro, phases, grid)
    names = {1: "solid", 0: "void"}
    pairs = [(names[k], bodies[k]) for k in phases]
    formats = list(p.get("formats") or ())
    for fmt in formats:
        if fmt == "stl":
            from morphogen.io import save_mesh

            for name, body in pairs:
                save_mesh(body, ctx.path(f"part_{name}.stl"))
        elif fmt == "3mf":
            write_3mf(ctx.path("part.3mf"), pairs)
        else:
            write_step(ctx.path("part.step"), pairs)
    ctx.progress(0.85, "the views")
    views = api.morphology_views(micro, 256)
    for s in views["sections"]:
        ctx.figures.append({"title": s["title"], "url": s["png"]})
    ctx.add(
        "morphology",
        f"{spec['type']} for printing",
        micro=micro,
        origin="printing",
        model=model.to_config(),
        domain={"size": size, "periodic": False},
        seed=1,
        phases={"0": "void", "1": "solid"},
        thumbnail=views["thumbnail"],
        fraction=views["fraction"],
        info={"model": spec["type"]},
    )
    files = sorted(q for q in ctx.folder.iterdir() if q.suffix in (".stl", ".3mf", ".step"))
    out = {
        "values": {
            "verdict": "printable" if report.printable else "not printable as it is",
            "supports": "needed" if report.needs_supports else "none",
            "volume fraction": round(report.solid_fraction, 4),
            "thinnest walls": round(report.wall_min, 4),
            "overhangs": round(report.overhang_fraction, 4),
            "best direction": report.best_build,
            "islands": report.islands,
            "trapped voids": report.trapped_voids,
            "warnings": "; ".join(report.warnings) or "none",
        },
        "files": [{"name": q.name, "kind": "data", "url": ctx.url(q.name)} for q in files],
    }
    if files:
        target = ctx.path("part_files.zip")
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
            for q in files:
                archive.write(q, q.name)
        out["archive"] = ctx.url(target.name)
    ctx.progress(1.0, "done")
    return out


@tool(
    "printability_check",
    "printing",
    "Printability",
    "The checks of a morphology of the workspace before printing it: walls and holes "
    "against the process, overhangs by build direction, islands and trapped powder.",
    fields=(
        Field("source", "item", None, "morphology", required=True),
        Field("voxels", "int", 96, "voxels along the longest edge"),
        Field("build", "choice", "+z", "build direction", choices=BUILDS),
        Field("min_wall", "float", 0.3, "thinnest wall of the process"),
        Field("min_hole", "float", 0.5, "narrowest channel that drains"),
        Field("overhang_angle", "float", 45.0, "self-supporting angle", unit="degrees"),
    ),
)
def printability_check(p: dict, ctx) -> dict:
    from morphogen.analysis.printability import printability

    item = p["source"]
    n = int(p["voxels"])
    if not 16 <= n <= 256:
        raise ValueError("voxels: from 16 to 256 along the longest edge")
    report = printability(item["micro"], shape=n, build=p["build"], min_wall=p.get("min_wall"),
                          min_hole=p.get("min_hole"),
                          overhang_angle=float(p["overhang_angle"]))  # fmt: skip
    ctx.table([{"direction": k, "overhangs": round(v, 4)} for k, v in
               report.orientations.items()], "overhangs",
              "share of the surface overhanging, by build direction")  # fmt: skip
    return {
        "values": {
            "verdict": "printable" if report.printable else "not printable as it is",
            "supports": "needed" if report.needs_supports else "none",
            "thinnest walls": round(report.wall_min, 4),
            "median walls": round(report.wall_median, 4),
            "narrowest holes": None if report.hole_min is None else round(report.hole_min, 4),
            "overhangs": round(report.overhang_fraction, 4),
            "best direction": report.best_build,
            "islands": report.islands,
            "trapped voids": report.trapped_voids,
            "warnings": "; ".join(report.warnings) or "none",
        }
    }
