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

Typical use::

    from morphogen import architecture

    print(architecture.overview())                   # the layers and their packages
    print(architecture.package_overview("homogenization"))   # its modules, by theme
    architecture.layer_of("morphogen.behaviours.calibration").title   # 'Materials and behaviours'
"""

from __future__ import annotations

import ast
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
          "boxes, grids and voxel images; random numbers, laws of sizes and directions; "
          "symmetries; threads, devices and stops",
          ("domain", "image", "primitives", "seeding", "distributions", "orientations",
           "variants", "theory", "symmetry", "settings", "stopping", "gpu")),
    Layer("generation", "Generation",
          "the models of microstructures and their realizations, the processes that grow "
          "them, their design and optimization, and the compiled kernels behind them",
          ("models", "automata", "design", "optimization", "iga", "kernels")),
    Layer("geometry", "Geometry and files",
          "meshes of the realizations, files of images, meshes and geometries, other "
          "programs and libraries, figures",
          ("mesh", "io", "interop", "viz")),
    Layer("measures", "Measures",
          "measures of voxel images and of the exact geometry, segmentation, models "
          "fitted to images, crystallographic textures, synthetic images for digital "
          "volume correlation",
          ("analysis", "morphology", "texture", "imaging")),
    Layer("materials", "Materials and behaviours",
          "the materials of the phases by name, their constitutive behaviours assembled "
          "from bricks and identified on tests, behaviours learned from data",
          ("library", "behaviours", "learning")),
    Layer("computation", "Computation",
          "apparent properties and the solvers behind them, loading paths, waves, plates, "
          "fracture, contact, beams, generalized continua, couplings",
          ("homogenization", "fracture", "contact", "beams", "continua", "micromorphic",
           "coupling")),
    Layer("studies", "Studies",
          "configuration files, runs of realizations (processes, job arrays, MPI), "
          "statistics of volume elements, databases of results, the benchmarks open to "
          "other codes, simulations compared with experiments, the map of the program and "
          "the programs and packages it finds",
          ("config", "pipeline", "parallel", "rve", "results", "benchmarks", "validation",
           "architecture", "doctor")),
    Layer("applications", "Applications",
          "complete studies of one application: parts from CAD files, lattice structures "
          "of struts, additive manufacturing, laser-treated sheets, kirigami sheets, "
          "composite laminates and pressure vessels, panels and shells of variable "
          "stiffness, explicit dynamics",
          ("structures", "lattices", "printing", "laser", "kirigami", "laminates", "shells",
           "dynamics")),
    Layer("interfaces", "Front ends",
          "the command line and the interface in the browser, which call the functions "
          "that a script calls",
          ("cli", "gui")),
)  # fmt: skip

#: The themes of the modules of the largest packages (module names below the package)
THEMES: dict[str, dict[str, tuple[str, ...]]] = {
    "homogenization": {
        "problems and their solvers": (
            "core", "apparent", "fe", "elements", "solvers", "amg", "anderson", "fft", "kernels",
            "voxel_fe", "gpu", "xfem", "plane", "periodic_element", "dilatation",
            "fenicsx"),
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
            "plates", "panels", "plate_buckling", "plate_collapse", "plate_strength",
            "frames", "networks", "strands", "coextrusion", "hierarchy",
            "hierarchy_buckling"),
        "instabilities, fatigue and failure": ("bifurcation", "fatigue", "beremin"),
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

#: The stages of a study, in order, then the runs and the front ends
STAGES: tuple[Stage, ...] = (
    Stage("create", "Create a microstructure",
          "list and describe the models, generate realizations, grow, design and optimize "
          "them", ("models", "template", "run", "view", "alloy", "fit-rule", "optimize",
                   "hops"), "create"),
    Stage("characterize", "Characterize it",
          "measure images and realizations, find the model of an image, textures, "
          "percolation, the stiffness of frames",
          ("analyze", "identify", "texture", "percolation", "frame-stiffness"),
          "characterize"),
    Stage("behaviours", "Give the materials their behaviours",
          "the library of materials, behaviours of bricks and their identification on "
          "tests, Z-mat and MFront, behaviours learned from data",
          ("materials", "behaviour", "zmat", "mfront", "learn"), "behaviours"),
    Stage("simulate", "Simulate",
          "apparent properties, the periodic element of cells of any shape, properties in "
          "every direction, waves, compression and indentation, parts from CAD files, "
          "lattice structures of struts, printability, laser-treated sheets, kirigami "
          "sheets, dynamics",
          ("homogenize", "periodic", "directional", "bands", "compress", "indent",
           "structure", "lattice", "printability", "laser", "kirigami", "radioss"),
          "simulate"),
    Stage("share", "Export and compare",
          "convert images, meshes and geometries, run other programs on them, CAD files, "
          "the benchmarks that compare codes, the analysis of parts checked on published "
          "references",
          ("export", "amitex", "calculix", "code-aster", "openfoam", "cad", "benchmark",
           "verify"),
          "share"),
    Stage("studies", "Run studies and gather their results",
          "split runs and job arrays, their status and merge, RVE scaling laws, databases "
          "of results and Ashby charts", ("submit", "status", "merge", "fit", "db", "ashby")),
    Stage("interfaces", "Interfaces and settings",
          "the interface in the browser or in a window, the versions and settings, the "
          "programs and packages found, the map of the program",
          ("gui", "desktop", "info", "doctor", "map")),
)  # fmt: skip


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
    "INTERFACE",
    "LAYERS",
    "STAGES",
    "THEMES",
    "Layer",
    "Stage",
    "layer_of",
    "layers_table",
    "modules",
    "overview",
    "package_overview",
    "packages",
    "stage_of",
    "stages_overview",
]
