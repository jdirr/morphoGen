"""The map of morphoGen: its layers and packages, the themes of its largest packages and
the stages of a study, with the commands of the command line that serve each stage.

The same map orders ``morphogen --help`` (the commands by stage), prints ``morphogen map``
(the layers, or the modules of a package and what each does) and heads the
[architecture](docs/architecture.md) of the documentation; a test keeps it whole: every
public package of morphoGen is in one layer, every module of a themed package in one
theme, every command in one stage.

A study goes through the stages in order::

    create  -->  characterize  -->  behaviours  -->  simulate  -->  share
    (models,      (measures of       (materials,      (apparent       (files, other
     realizations) the geometry)      their laws)      properties,     programs,
                                                       paths, failure) figures)

and the layers stack from the foundations (boxes, grids, random numbers) to the studies
(configurations, runs, statistics) and their front ends (the command line, the interface).

The layers are those of the imports (:func:`imports`, read from the sources): a module
imports, when it is imported, only packages of its layer and of the layers below; a lower
layer reaches a higher one only from inside a function, when that function is called. The
few imports that break this rule at the top of a module are listed, each with its reason
(:data:`EXCEPTIONS`), and the packages of different layers import each other in no cycle
(:func:`import_cycles`): a test keeps both. :func:`map_svg` draws the layers, their
packages and these imports, the map of the [architecture](docs/architecture.md).

Typical use::

    from morphogen import architecture

    print(architecture.overview())                   # the layers and their packages
    print(architecture.package_overview("homogenization"))   # its modules, by theme
    architecture.layer_of("morphogen.behaviours.calibration").title   # 'Materials and behaviours'
"""

from __future__ import annotations

import ast
import functools
import pkgutil
import re
from dataclasses import dataclass
from pathlib import Path

import morphogen


@dataclass(frozen=True)
class Layer:
    """A layer of the library: its ``key``, ``title``, ``role`` and the ``packages`` and
    modules in it (their names below ``morphogen``)."""

    key: str
    title: str
    role: str
    packages: tuple[str, ...]


#: The layers of the library, from the foundations to the applications
LAYERS: tuple[Layer, ...] = (
    Layer("foundations", "Foundations",
          "boxes, grids and voxel images; the units of length; random numbers, laws of "
          "sizes and directions; symmetries, crystals and their textures; threads, devices "
          "and stops",
          ("domain", "image", "units", "primitives", "seeding", "distributions",
           "orientations", "texture", "variants", "theory", "symmetry", "settings", "stopping",
           "gpu")),
    Layer("generation", "Generation",
          "the models of microstructures and their realizations, the processes that grow "
          "them, their design, and the compiled kernels behind them",
          ("models", "automata", "design", "iga", "kernels")),
    Layer("geometry", "Geometry and files",
          "meshes of the realizations, files of images, meshes and geometries, figures",
          ("mesh", "io", "viz")),
    Layer("measures", "Measures",
          "measures of voxel images and of the exact geometry, segmentation, models "
          "fitted to images, synthetic images for digital volume correlation",
          ("analysis", "morphology", "imaging")),
    Layer("computation", "Computation",
          "apparent properties and the solvers behind them, loading paths, waves, plates, "
          "fracture, contact, beams, generalized continua, couplings, behaviours learned "
          "from data",
          ("homogenization", "fracture", "contact", "beams", "continua", "micromorphic",
           "coupling", "learning")),
    Layer("materials", "Materials and behaviours",
          "the materials of the phases by name, their constitutive behaviours assembled "
          "from bricks and identified on tests, on the material points of the computation",
          ("library", "behaviours")),
    Layer("studies", "Studies",
          "configuration files, runs of realizations (processes, job arrays, MPI), "
          "statistics of volume elements, databases of results, the benchmarks open to "
          "other codes, the exchanges with other programs and libraries, the map of the "
          "program and the programs and packages it finds",
          ("config", "pipeline", "parallel", "rve", "results", "benchmarks", "interop",
           "architecture", "doctor")),
    Layer("applications", "Applications",
          "complete studies of one application: the optimization of cells and parts, parts "
          "from CAD files, lattice structures of struts, additive manufacturing, "
          "laser-treated sheets, kirigami sheets, composite laminates and pressure vessels, "
          "panels and shells of variable stiffness, explicit dynamics, simulations compared "
          "with experiments",
          ("optimization", "structures", "lattices", "printing", "laser", "kirigami",
           "laminates", "shells", "dynamics", "validation")),
    Layer("interfaces", "Front ends",
          "the command line and the interface in the browser, which call the functions "
          "that a script calls",
          ("cli", "gui")),
)  # fmt: skip

#: The themes of the modules of the largest packages (module names below the package)
THEMES: dict[str, dict[str, tuple[str, ...]]] = {
    "homogenization": {
        "problems and their solvers": (
            "core", "apparent", "connections", "fe", "elements", "solvers", "amg", "anderson",
            "fft", "kernels", "voxel_fe", "gpu", "xfem", "plane", "periodic_element",
            "dilatation", "fenicsx"),
        "materials and behaviours of the phases": (
            "materials", "behaviours", "crystal", "porous", "laws", "finite", "flow_stress",
            "mfront", "zmat", "identification", "ntfa", "tensors"),
        "loading paths": ("paths", "nonlinear", "fft_nonlinear"),
        "bounds, mean fields and post-processing": (
            "bounds", "polycrystal", "unidirectional", "postprocess", "directional",
            "guaranteed"),
        "transport, flow and coupled physics": (
            "coupled", "poroelastic", "flow", "mesh_flow", "plane_flow", "packed_beds",
            "tortuosity", "magnetics", "magnetoelastic", "micromagnetics"),
        "waves and vibrations": (
            "harmonic", "attenuation", "bloch", "photonic", "acoustics"),
        "plates, frames and hierarchical structures": (
            "plates", "beam_sections", "panels", "plate_buckling", "plate_collapse",
            "plate_strength", "frames", "networks", "strands", "coextrusion", "hierarchy",
            "hierarchy_buckling"),
        "instabilities, fatigue and failure": (
            "bifurcation", "fatigue", "sn_curves", "strain_life", "critical_distance",
            "beremin", "limit_analysis"),
    },
}  # fmt: skip


@dataclass(frozen=True)
class Stage:
    """A stage of a study: its ``key``, ``title``, what it does (``role``), the commands
    of the command line that serve it and the section of the interface that holds its
    tabs (``gui``, if any)."""

    key: str
    title: str
    role: str
    commands: tuple[str, ...]
    gui: str = ""


#: The sections of the menus of the interface (:mod:`morphogen.gui`), by name: those of the
#: stages of a study
INTERFACE = {
    "create": "Create",
    "characterize": "Characterize",
    "behaviours": "Materials & behaviours",
    "simulate": "Simulate",
    "share": "Export & compare",
}

#: The stages of a study, in order, then the runs and the front ends. A line per command: two
#: branches that each add one keep both lines
STAGES: tuple[Stage, ...] = (
    Stage(
        "create",
        "Create a microstructure",
        "list and describe the models, generate realizations, grow, design and optimize them",
        (
            "models",
            "template",
            "run",
            "view",
            "alloy",
            "fit-rule",
            "optimize",
            "hops",
        ),
        gui="create",
    ),
    Stage(
        "characterize",
        "Characterize it",
        "measure images and realizations, find the model of an image, textures, percolation, "
        "the stiffness of frames",
        (
            "analyze",
            "identify",
            "texture",
            "percolation",
            "frame-stiffness",
        ),
        gui="characterize",
    ),
    Stage(
        "behaviours",
        "Give the materials their behaviours",
        "the library of materials, behaviours of bricks and their identification on tests, "
        "Z-mat and MFront, behaviours learned from data",
        (
            "materials",
            "behaviour",
            "zmat",
            "mfront",
            "learn",
        ),
        gui="behaviours",
    ),
    Stage(
        "simulate",
        "Simulate",
        "apparent properties, the periodic element of cells of any shape, properties in every "
        "direction, waves, compression and indentation, parts from CAD files, lattice "
        "structures of struts, printability, laser-treated sheets, kirigami sheets, dynamics",
        (
            "homogenize",
            "periodic",
            "directional",
            "bands",
            "compress",
            "indent",
            "structure",
            "lattice",
            "printability",
            "laser",
            "kirigami",
            "radioss",
        ),
        gui="simulate",
    ),
    Stage(
        "share",
        "Export and compare",
        "convert images, meshes and geometries, run other programs on them, CAD files, the "
        "benchmarks that compare codes, the analysis of parts checked on published references",
        (
            "export",
            "amitex",
            "calculix",
            "code-aster",
            "opensg",
            "openfoam",
            "cad",
            "benchmark",
            "verify",
        ),
        gui="share",
    ),
    Stage(
        "studies",
        "Run studies and gather their results",
        "split runs and job arrays, their status and merge, RVE scaling laws, databases of "
        "results and Ashby charts",
        (
            "submit",
            "status",
            "merge",
            "fit",
            "db",
            "ashby",
        ),
    ),
    Stage(
        "interfaces",
        "Interfaces and settings",
        "the interface in the browser or in a window, the versions and settings, the programs "
        "and packages found, the map of the program",
        (
            "gui",
            "desktop",
            "info",
            "doctor",
            "map",
        ),
    ),
)


def layer_of(name: str) -> Layer:
    """The layer of a package or module (``"morphogen.homogenization.fft"``, or the name
    below ``morphogen``)."""
    parts = name.removeprefix("morphogen.").split(".")
    for layer in LAYERS:
        if parts[0] in layer.packages:
            return layer
    raise KeyError(f"{name}: not in the map of morphoGen")


def stage_of(command: str) -> Stage:
    """The stage of a command of the command line."""
    for stage in STAGES:
        if command in stage.commands:
            return stage
    raise KeyError(f"{command}: not a command of the map")


def _folder() -> Path:
    return Path(morphogen.__path__[0])


# -- the imports -------------------------------------------------------------------------

#: The imports at the top of a module that go up the layers, each with its reason: the
#: packages (importer, imported) and why the importer cannot defer it
EXCEPTIONS: dict[tuple[str, str], str] = {
    ("models", "kirigami"): (
        "the models kirigami and archimedean_kirigami cut the patterns of the application "
        "(its notation, its Archimedean tilings), which imports no other package"
    ),
}

#: The imports inside functions that go up the layers, by packages (importer, imported), each
#: with what it is for: a function that uses a higher package, loaded when it is called. A new
#: one often tells that some code sits too high: it goes down to the layer that needs it, and
#: joins this list only if it belongs where it is
DEFERRED: dict[tuple[str, str], str] = {
    ("orientations", "models"): "the directions measured on an EBSD map (models.ebsd)",
    ("iga", "optimization"): "the optimizer of the shapes (MMA) and the properties of a tensor",
    ("models", "analysis"): "the measures of realizations: sections, descriptors, power laws",
    ("models", "fracture"): "the force that snaps a bar of chocolate",
    ("models", "homogenization"): "the materials of wood and of tows, the frames of foams, bone",
    ("models", "io"): "the images and the EBSD maps given by their file",
    ("models", "laminates"): "the plies and the laminate of composite_laminate",
    ("models", "mesh"): "the exact cells of the tessellations, the surfaces of parts and particles",
    ("models", "morphology"): "the segmentation of an image, the descriptors of a reconstruction",
    ("models", "optimization"): "the units that a design keeps (models.thinned)",
    ("io", "analysis"): "the clusters of a packing (DEM), the checks of a part to print",
    ("io", "dynamics"): "the model of explicit dynamics that a Radioss deck holds",
    ("io", "homogenization"): "the materials, loadings and results in the files of other solvers",
    ("io", "laminates"): "the laminate of a structure genome of OpenSG",
    ("io", "learning"): "the learned behaviours written for MFront",
    ("viz", "homogenization"): "the figures of loading paths, directional properties and softening",
    ("analysis", "config"): "a family of samples given by a configuration (percolation)",
    ("analysis", "homogenization"): "the effective properties across a percolation threshold",
    ("analysis", "kirigami"): "the names of the Archimedean tilings found in an image",
    ("analysis", "printing"): "the limits of the printing processes (printability)",
    ("imaging", "homogenization"): "the elastic displacements imposed on a synthetic image",
    ("fracture", "optimization"): "the conditional value at risk of a rose of toughness",
    ("fracture", "parallel"): "the processes that share the directions of a rose of toughness",
    ("homogenization", "behaviours"): "the bricks of the behaviours and their analytic laws",
    ("homogenization", "library"): "the materials given by their name",
    ("library", "results"): "the Ashby chart of the materials",
    ("config", "printing"): "the printing process that a configuration names",
    ("doctor", "dynamics"): "the program OpenRadioss, looked for on the machine",
    ("pipeline", "printing"): "the tool paths among the files of a run",
}


def _runs_later(node: ast.AST) -> bool:
    """Whether what a statement holds does not run when its module is imported: a function,
    or a block ``if TYPE_CHECKING:``."""
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or (
        isinstance(node, ast.If)
        and getattr(node.test, "id", getattr(node.test, "attr", None)) == "TYPE_CHECKING"
    )


@functools.cache
def _import_statements(path: Path, changed: int) -> tuple[tuple[str | None, int, tuple, bool], ...]:
    """The imports of a source file (last changed at ``changed``, in ns): for each, the
    module that it names (None for ``import a, b``), its level (the dots of a relative
    import), the names imported and whether it runs later (:func:`_runs_later`). Only
    statements are read, not the expressions in them."""
    found = []
    waiting: list[tuple[ast.AST, bool]] = [(ast.parse(path.read_text(encoding="utf-8")), False)]
    while waiting:
        parent, later = waiting.pop()
        for node in ast.iter_child_nodes(parent):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = tuple(alias.name for alias in node.names)
                module = getattr(node, "module", None)
                found.append((module, getattr(node, "level", -1), names, later))
            elif isinstance(node, (ast.stmt, ast.excepthandler, ast.match_case)):
                waiting.append((node, later or _runs_later(node)))
    return tuple(found)


def _sources(name: str) -> list[Path]:
    """The source files of a package or module of the map."""
    path = _folder() / name
    if path.is_dir():
        return sorted(path.rglob("*.py"))
    return [path.with_suffix(".py")]


def imports(*, deferred: bool = False) -> dict[str, dict[str, tuple[str, ...]]]:
    """The imports between the packages of the map, read from their sources (not
    imported): for each package, the other packages that its modules import and, for
    each, those modules (``"homogenization.fft"``...). The imports at the top of the
    modules, which run when they are imported; with ``deferred``, those inside functions
    and under ``TYPE_CHECKING`` too. Relative imports are resolved."""
    placed = {p for layer in LAYERS for p in layer.packages}
    out: dict[str, dict[str, set[str]]] = {}
    for name in sorted(placed):
        found: dict[str, set[str]] = {}
        for path in _sources(name):
            parts = list(path.relative_to(_folder()).with_suffix("").parts)
            module = ".".join(p for p in parts if p != "__init__")
            package = ["morphogen", *parts[:-1]]  # (that of relative imports)
            try:
                statements = _import_statements(path, path.stat().st_mtime_ns)
            except (OSError, SyntaxError, UnicodeDecodeError):
                continue
            for source, level, names, later in statements:
                if later and not deferred:
                    continue
                if level < 0:  # import a, b
                    targets = names
                else:  # from source import a, b
                    base = source or ""
                    if level:
                        base = ".".join([*package[: len(package) - level + 1]]
                                        + ([source] if source else []))  # fmt: skip
                    targets = (base, *(f"{base}.{n}" for n in names))
                for target in targets:
                    head = target.split(".")
                    if len(head) > 1 and head[0] == "morphogen" and head[1] in placed:
                        if head[1] != name:
                            found.setdefault(head[1], set()).add(module)
        out[name] = found
    return {name: {k: tuple(sorted(v)) for k, v in sorted(found.items())}
            for name, found in out.items()}  # fmt: skip


#: The drawing of the map (:func:`map_svg`): its width, the column of the titles of the
#: layers, the height of a layer and of a package, the width of a character of the names
_MAP = {"width": 1200.0, "titles": 200.0, "band": 66.0, "gap": 10.0, "box": 26.0, "char": 7.3,
        "top": 112.0}  # fmt: skip

#: The style and the behaviour of the map: what a package imports (blue) and what imports
#: it (amber) lit when the pointer or the focus is on it
_MAP_STYLE = """
svg { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
.card { fill: #ffffff; stroke: #e2e8f0; }
.title { font-size: 17px; font-weight: 600; fill: #0f172a; }
.note { font-size: 12px; fill: #475569; }
.band { fill: #f8fafc; stroke: #e2e8f0; }
.layer { font-size: 13px; font-weight: 600; fill: #334155; }
.pkg rect { fill: #ffffff; stroke: #94a3b8; }
.pkg text { font-family: ui-monospace, "SFMono-Regular", Menlo, monospace; font-size: 12px;
            fill: #0f172a; pointer-events: none; }
.pkg { cursor: default; outline: none; }
.edge { fill: none; stroke: #64748b; stroke-opacity: 0.16; stroke-width: 1; }
.edge.exception { stroke: #c2410c; stroke-opacity: 0.85; stroke-dasharray: 5 3;
                  stroke-width: 1.4; }
.lit .edge { stroke-opacity: 0.05; }
.lit .edge.exception { stroke-opacity: 0.3; }
.lit .edge.out { stroke: #2563eb; stroke-opacity: 0.9; stroke-width: 1.6; }
.lit .edge.in { stroke: #d97706; stroke-opacity: 0.9; stroke-width: 1.6; }
.lit .pkg { opacity: 0.35; }
.lit .pkg.on, .lit .pkg.near { opacity: 1; }
.lit .pkg.on rect { stroke: #0f172a; stroke-width: 2; }
.key-out { stroke: #2563eb; stroke-width: 2; }
.key-in { stroke: #d97706; stroke-width: 2; }
.key-ex { stroke: #c2410c; stroke-width: 2; stroke-dasharray: 5 3; }
"""
_MAP_SCRIPT = """
(function () {
  var svg = document.currentScript ? document.currentScript.ownerSVGElement : null;
  svg = svg || document.querySelector("svg");
  var edges = svg.querySelectorAll(".edge"), boxes = svg.querySelectorAll(".pkg");
  function clear() {
    svg.classList.remove("lit");
    edges.forEach(function (e) { e.classList.remove("out", "in"); });
    boxes.forEach(function (b) { b.classList.remove("on", "near"); });
  }
  function show(name) {
    clear();
    var near = {};
    edges.forEach(function (e) {
      if (e.getAttribute("data-from") === name) {
        e.classList.add("out"); near[e.getAttribute("data-to")] = 1;
      } else if (e.getAttribute("data-to") === name) {
        e.classList.add("in"); near[e.getAttribute("data-from")] = 1;
      }
    });
    boxes.forEach(function (b) {
      var n = b.getAttribute("data-name");
      if (n === name) { b.classList.add("on"); } else if (near[n]) { b.classList.add("near"); }
    });
    svg.classList.add("lit");
  }
  boxes.forEach(function (b) {
    var n = b.getAttribute("data-name");
    b.addEventListener("mouseenter", function () { show(n); });
    b.addEventListener("focus", function () { show(n); });
    b.addEventListener("mouseleave", clear);
    b.addEventListener("blur", clear);
  });
})();
"""


def _box_width(name: str) -> float:
    return 18.0 + _MAP["char"] * len(name)


def map_svg() -> str:
    """The map of morphoGen drawn as an SVG image: the layers stacked from the foundations
    (at the bottom) to the front ends, their packages, and the imports at the top of the
    modules between packages (:func:`imports`), faint until the pointer or the focus is on
    a package: then what it imports is blue and what imports it amber. The exceptions of
    the rule of the layers (:data:`EXCEPTIONS`) are dashed. Each package tells, on hover,
    its layer, what it does and its imports. The same sources give the same drawing; the
    documentation holds it (``docs/_static/architecture_map.svg``), which a test keeps in
    step."""
    from html import escape

    graph = imports()
    rank = _rank()
    found = packages()
    width, titles, band, gap = _MAP["width"], _MAP["titles"], _MAP["band"], _MAP["gap"]
    top, box = _MAP["top"], _MAP["box"]
    n = len(LAYERS)
    height = top + n * band + (n - 1) * gap + 24.0
    # the bands from the top: the front ends first, the foundations last
    band_y = {layer.key: top + (n - 1 - i) * (band + gap) for i, layer in enumerate(LAYERS)}
    centre: dict[str, tuple[float, float]] = {}
    for layer in LAYERS:
        widths = [_box_width(p) for p in layer.packages]
        space = (width - titles - 24.0 - sum(widths)) / (len(widths) + 1)
        x = titles + space
        y = band_y[layer.key] + 0.5 * band
        for name, w in zip(layer.packages, widths, strict=True):
            centre[name] = (x + 0.5 * w, y)
            x += w + space
    importers: dict[str, int] = {}
    for targets in graph.values():
        for b in targets:
            importers[b] = importers.get(b, 0) + 1

    def f(v: float) -> str:
        return f"{v:.1f}"

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {f(width)} {f(height)}" '
        f'width="{f(width)}" height="{f(height)}" role="img" '
        'aria-label="The layers of morphoGen, their packages and the imports between them">',
        f"<style>{_MAP_STYLE}</style>",
        f'<rect class="card" x="0.5" y="0.5" width="{f(width - 1)}" height="{f(height - 1)}" '
        'rx="10"/>',
        '<text class="title" x="20" y="32">The layers of morphoGen and the imports between '
        "their packages</text>",
        '<text class="note" x="20" y="54">A package imports, when it is imported, only those '
        "of its layer and of the layers below; a lower layer reaches a higher one only from "
        "inside a function.</text>",
        '<line class="key-out" x1="20" y1="72" x2="44" y2="72"/>'
        '<text class="note" x="50" y="76">what the package under the pointer imports</text>'
        '<line class="key-in" x1="330" y1="72" x2="354" y2="72"/>'
        '<text class="note" x="360" y="76">what imports it</text>'
        '<line class="key-ex" x1="470" y1="72" x2="494" y2="72"/>'
        '<text class="note" x="500" y="76">an exception of the map (EXCEPTIONS)</text>'
        '<text class="note" x="20" y="96">Drawn from the sources by '
        "morphogen.architecture.map_svg(); the imports inside functions are not drawn."
        "</text>",
    ]
    for layer in LAYERS:
        y = band_y[layer.key]
        out.append(f'<rect class="band" x="12" y="{f(y)}" width="{f(width - 24)}" '
                   f'height="{f(band)}" rx="8"/>')  # fmt: skip
        out.append(f'<text class="layer" x="24" y="{f(y + 0.5 * band + 4.5)}">'
                   f"{escape(layer.title)}</text>")  # fmt: skip
    out.append("<g>")
    for a in sorted(graph):
        for b in sorted(graph[a]):
            xa, ya = centre[a]
            xb, yb = centre[b]
            up = rank[b] > rank[a]
            cls = "edge exception" if (a, b) in EXCEPTIONS else "edge"
            if rank[a] == rank[b]:  # an arc above the band, between peers
                lift = 0.5 * band - 3.0
                d = (f"M{f(xa)},{f(ya - 0.5 * box)} C{f(xa)},{f(ya - lift)} "
                     f"{f(xb)},{f(yb - lift)} {f(xb)},{f(yb - 0.5 * box)}")  # fmt: skip
            else:
                sa = -1.0 if up else 1.0  # (from the side of the box that faces the other)
                y0, y1 = ya + sa * 0.5 * box, yb - sa * 0.5 * box
                mid = 0.5 * (y0 + y1)
                d = f"M{f(xa)},{f(y0)} C{f(xa)},{f(mid)} {f(xb)},{f(mid)} {f(xb)},{f(y1)}"
            out.append(f'<path class="{cls}" data-from="{a}" data-to="{b}" d="{d}"/>')
    out.append("</g>")
    for layer in LAYERS:
        for name in layer.packages:
            x, y = centre[name]
            w = _box_width(name)
            what = found.get(name, "")
            told = (f"{name} ({layer.title}): {what} It imports {len(graph.get(name, {}))} "
                    f"packages of morphoGen, and {importers.get(name, 0)} import it.")  # fmt: skip
            out.append(
                f'<g class="pkg" data-name="{name}" tabindex="0">'
                f"<title>{escape(told)}</title>"
                f'<rect x="{f(x - 0.5 * w)}" y="{f(y - 0.5 * box)}" width="{f(w)}" '
                f'height="{f(box)}" rx="5"/>'
                f'<text x="{f(x)}" y="{f(y + 4.2)}" text-anchor="middle">{name}</text></g>'
            )
    out.append(f"<script>//<![CDATA[{_MAP_SCRIPT}//]]></script>")
    out.append("</svg>")
    return "\n".join(out) + "\n"


def exceptions_table() -> str:
    """The exceptions of the rule of the layers (:data:`EXCEPTIONS`) as a table of
    Markdown, for the [architecture](docs/architecture.md): a test keeps the page in step."""
    lines = ["| Importer | Imported | Why |", "|---|---|---|"]
    for (a, b), why in sorted(EXCEPTIONS.items()):
        lines.append(f"| `{a}` ({layer_of(a).title}) | `{b}` ({layer_of(b).title}) | {why} |")
    return "\n".join(lines) + "\n"


def _rank() -> dict[str, int]:
    return {p: i for i, layer in enumerate(LAYERS) for p in layer.packages}


def layer_breaks(graph=None) -> dict[tuple[str, str], tuple[str, ...]]:
    """The imports that go up the layers (``graph``: that of :func:`imports`, those at the
    top of the modules, by default): (importer, imported) -> the importing modules. Those of
    :data:`EXCEPTIONS`, and no other, when the map holds; with the imports inside functions
    (``imports(deferred=True)``), those of :data:`DEFERRED` too."""
    graph = imports() if graph is None else graph
    rank = _rank()
    return {(a, b): modules for a, targets in graph.items()
            for b, modules in targets.items() if rank[b] > rank[a]}  # fmt: skip


def import_cycles(graph=None) -> list[tuple[str, ...]]:
    """The packages that import each other at the top of their modules, directly or not
    (the strongly connected components of :func:`imports` of more than one package,
    found by Tarjan's algorithm), each sorted."""
    graph = imports() if graph is None else graph
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    out: list[tuple[str, ...]] = []

    def visit(v: str) -> None:
        index[v] = low[v] = len(index)
        stack.append(v)
        for w in graph.get(v, {}):
            if w not in index:
                visit(w)
                low[v] = min(low[v], low[w])
            elif w in stack:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            component = []
            while True:
                w = stack.pop()
                component.append(w)
                if w == v:
                    break
            if len(component) > 1:
                out.append(tuple(sorted(component)))

    for v in sorted(graph):
        if v not in index:
            visit(v)
    return sorted(out)


#: The end of a sentence (not that of "et al." or "e.g.")
_SENTENCE = re.compile(r"(?<!\bal)(?<!\be\.g)(?<!\bi\.e)\.\s+(?=[A-Z(])")
#: The roles of the docstrings (``:mod:`~morphogen.mesh``` -> ``mesh``) and literals
_ROLE = re.compile(r":[a-z]+:`~?([^`]*?)`")


def _summary(path: Path, width: int = 150) -> str:
    """The first sentence of the docstring of a module, from its source (not imported),
    shortened to about ``width`` characters."""
    try:
        doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
    except (OSError, SyntaxError, UnicodeDecodeError):
        return ""
    text = " ".join(doc.split("\n\n")[0].split())
    text = _ROLE.sub(lambda m: m.group(1).rsplit(".", 1)[-1] if "~" in m.group(0) else m.group(1),
                     text).replace("``", "")  # fmt: skip
    end = _SENTENCE.search(text)
    text = text[: end.start() + 1] if end else text
    if len(text) > width:
        text = text[: text.rfind(" ", 0, width - 1)].rstrip(",;:") + "…"
    return text


def packages() -> dict[str, str]:
    """The packages and modules directly below ``morphogen`` (public ones), with what each
    does (the first sentence of its docstring)."""
    out = {}
    for info in pkgutil.iter_modules([str(_folder())]):
        if info.name.startswith("_"):
            continue
        path = _folder() / info.name
        path = path / "__init__.py" if info.ispkg else path.with_suffix(".py")
        out[info.name] = _summary(path)
    return dict(sorted(out.items()))


def modules(package: str) -> dict[str, str]:
    """The modules of a package of morphoGen (``"homogenization"``), with what each does."""
    folder = _folder() / package.removeprefix("morphogen.").replace(".", "/")
    if not (folder / "__init__.py").is_file():
        raise KeyError(f"{package}: not a package of morphoGen")
    out = {}
    for info in pkgutil.iter_modules([str(folder)]):
        if info.name.startswith("_"):
            continue
        path = folder / info.name
        out[info.name] = _summary(path / "__init__.py" if info.ispkg else path.with_suffix(".py"))
    return dict(sorted(out.items()))


def overview(*, markdown: bool = False) -> str:
    """The layers of morphoGen and their packages, with what each does: text, or a table
    of Markdown."""
    found = packages()
    if markdown:
        lines = ["| Layer | Package | What it does |", "|---|---|---|"]
        for layer in LAYERS:
            for i, name in enumerate(layer.packages):
                title = f"**{layer.title}**" if i == 0 else ""
                lines.append(f"| {title} | `{name}` | {found.get(name, '')} |")
        return "\n".join(lines) + "\n"
    lines = []
    for layer in LAYERS:
        lines.append(f"{layer.title}: {layer.role}")
        for name in layer.packages:
            lines.append(f"  {name:15s} {found.get(name, '')}")
        lines.append("")
    return "\n".join(lines)


def layers_table() -> str:
    """The table of the layers of the [architecture](docs/architecture.md) (Markdown): a
    test keeps that page in step with :data:`LAYERS`."""
    lines = ["| Layer | Packages and modules | Role |", "|---|---|---|"]
    for layer in LAYERS:
        names = ", ".join(f"`{p}`" for p in layer.packages)
        lines.append(f"| {layer.title} | {names} | {layer.role} |")
    return "\n".join(lines) + "\n"


def package_overview(package: str, *, markdown: bool = False) -> str:
    """The modules of a package and what each does, by theme for the packages that have
    themes (:data:`THEMES`)."""
    package = package.removeprefix("morphogen.")
    found = modules(package)
    themes = THEMES.get(package, {"modules": tuple(found)})
    lines = [f"# morphogen.{package}" if markdown else f"morphogen.{package}"]
    for theme, names in themes.items():
        lines.append("")
        lines.append(f"## {theme.capitalize()}" if markdown else f"{theme}:")
        if markdown:
            lines.append("")
        for name in names:
            text = found.get(name, "")
            lines.append(f"* `{name}`: {text}" if markdown else f"  {name:20s} {text}")
    return "\n".join(lines) + "\n"


def stages_overview(*, markdown: bool = False) -> str:
    """The stages of a study, their commands and the section of the interface that
    serves them."""
    lines = []
    for stage in STAGES:
        where = f"; in the interface, {INTERFACE[stage.gui]}" if stage.gui else ""
        if markdown:
            commands = ", ".join(f"`{c}`" for c in stage.commands)
            where = f"; in the interface, *{INTERFACE[stage.gui]}*" if stage.gui else ""
            lines.append(f"* **{stage.title}** ({stage.role}): {commands}{where}")
        else:
            lines.append(f"{stage.title}: {', '.join(stage.commands)}{where}")
    return "\n".join(lines) + "\n"


__all__ = [
    "EXCEPTIONS",
    "INTERFACE",
    "LAYERS",
    "STAGES",
    "THEMES",
    "Layer",
    "Stage",
    "exceptions_table",
    "import_cycles",
    "imports",
    "layer_breaks",
    "layer_of",
    "layers_table",
    "map_svg",
    "modules",
    "overview",
    "package_overview",
    "packages",
    "stage_of",
    "stages_overview",
]
