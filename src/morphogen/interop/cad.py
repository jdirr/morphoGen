"""morphoGen in CAD programs (Autodesk Fusion, Rhino): a body of the program filled with an
architecture of morphoGen inside a shell, and the part written back in the files the
program imports.

The program exports the body (a closed surface: STL, OBJ, or 3DM for Rhino) into a folder
with a request (JSON), and runs ``python -m morphogen cad run request.json`` in the Python
where morphoGen is installed (that of ``morphogen cad install``: the add-in of Fusion and
the script of Rhino run in the program's own Python, which cannot load morphoGen).
:func:`run_request` reads the request::

    {"body": "body.stl", "unit": "millimeter", "box": [[x0, y0, z0], [x1, y1, z1]],
     "architecture": "gyroid", "variant": "sheet", "cell_size": 5.0, "volume_fraction": 0.2,
     "shell": 0.8, "resolution": 128, "formats": ["stl", "step", "3dm"],
     "printability": {"build": "+z", "min_wall": 0.3, "min_hole": 0.5}}

(``infill``: the configuration of any model instead of the architecture; ``box``: the box
of the body in ``unit``, which the surface read is scaled and moved onto, whatever the unit
in which the program wrote it; a 3DM body is read in ``unit`` from the unit of its
document), fills the body (the model ``part``, ``shape: mesh``) and
writes beside the request ``part.<format>`` in each format (STL, 3MF, STEP, 3DM) and
``result.json``: the files, the volumes of the body and of the part and their ratio, the
printability of the part when asked, the configuration of the part, or the error. The
lines ``progress <fraction> <text>`` that it prints follow the steps.

:func:`install` copies the add-in of Fusion or the script of Rhino (the folder ``hosts``
beside this module) into their folders, with ``settings.json``: the Python of morphoGen
that they run.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from morphogen.mesh.surface import SurfaceMesh
from morphogen.units import known_unit, length_unit

#: The surfaces of the TPMS offered by name
SURFACES = ("gyroid", "schwarz_p", "schwarz_d", "neovius", "schoen_iwp", "schoen_frd",
            "fischer_koch_s", "lidinoid", "split_p", "i2_y")  # fmt: skip
#: The cells of the strut lattices offered by name
CELLS = ("octet", "bcc", "fcc", "cubic", "kelvin", "diamond", "pyrochlore", "octahedral",
         "rhombic_dodecahedron")  # fmt: skip
#: The variants of the solids of TPMS and spinodoids
VARIANTS = ("sheet", "network", "upper_network")
#: The formats of the part written back
FORMATS = ("stl", "3mf", "step", "3dm")
#: The programs that :func:`install` installs for
PROGRAMS = ("fusion", "rhino")
#: The keys of a request
REQUEST_KEYS = {"body", "unit", "box", "architecture", "variant", "cell_size", "volume_fraction",
                "infill", "shell", "resolution", "formats", "printability"}  # fmt: skip
#: The millimetres of the units of a request
UNITS = {name: length_unit(name) / 1e-3
         for name in ("millimeter", "centimeter", "meter", "inch", "foot", "micron")}  # fmt: skip


def infill_config(architecture: str, cell_size: float, volume_fraction: float,
                  variant: str = "sheet") -> dict:  # fmt: skip
    """The configuration of the model of an architecture by name: a TPMS of
    :data:`SURFACES` (``variant`` its sheet or one of its networks), a strut lattice of
    :data:`CELLS`, or ``spinodoid`` (isotropic, its wavelength the cell size)."""
    if not cell_size > 0.0:
        raise ValueError("cell_size: positive")
    if not 0.0 < volume_fraction < 1.0:
        raise ValueError("volume_fraction: between 0 and 1")
    if architecture in SURFACES:
        if variant not in VARIANTS:
            raise ValueError(f"variant: one of {', '.join(VARIANTS)}")
        return {
            "type": "tpms",
            "surface": architecture,
            "variant": variant,
            "cell_size": float(cell_size),
            "volume_fraction": float(volume_fraction),
        }
    if architecture in CELLS:
        return {"type": "strut_lattice", "cell": architecture, "cell_size": float(cell_size),
                "volume_fraction": float(volume_fraction)}  # fmt: skip
    if architecture == "spinodoid":
        if variant not in VARIANTS:
            raise ValueError(f"variant: one of {', '.join(VARIANTS)}")
        return {"type": "spinodoid", "wavelength": float(cell_size), "variant": variant,
                "volume_fraction": float(volume_fraction)}  # fmt: skip
    raise ValueError(f"architecture: a surface ({', '.join(SURFACES)}), a cell "
                     f"({', '.join(CELLS)}) or spinodoid, not {architecture!r}")  # fmt: skip


def placed(surface: SurfaceMesh, box) -> SurfaceMesh:
    """A surface scaled (one factor, the mean over the axes of the ratios of the extents)
    and moved so that its box is ``box`` (``[[x0, y0, z0], [x1, y1, z1]]``): the body that a
    program wrote in a unit of its own put back in the unit of the request; refused when
    the ratios differ (not the same body)."""
    box = np.asarray(box, dtype=float).reshape(2, 3)
    v = np.asarray(surface.vertices, dtype=float)
    lo, hi = v.min(axis=0), v.max(axis=0)
    extent, target = hi - lo, box[1] - box[0]
    if np.any(target <= 0.0) or np.any(extent <= 0.0):
        raise ValueError("box: a body of positive extents along the three axes")
    ratios = target / extent
    if float(np.ptp(ratios)) > 1e-3 * float(np.mean(ratios)):
        raise ValueError(f"box: the body does not fit it (ratios of the extents {ratios})")
    scale = float(np.mean(ratios))
    return SurfaceMesh((v - lo) * scale + box[0], np.asarray(surface.faces))


@dataclass
class FilledBody:
    """A body filled (:func:`fill`): the realization of the part, its closed surface, the
    surface of the body and their volumes."""

    micro: object
    part: SurfaceMesh
    body: SurfaceMesh
    config: dict

    @property
    def body_volume(self) -> float:
        return abs(self.body.volume())

    @property
    def part_volume(self) -> float:
        return abs(self.part.volume())

    @property
    def volume_fraction(self) -> float:
        return self.part_volume / self.body_volume


def fill(body, infill: dict, *, shell: float = 0.0, resolution: int = 128, folder=None,
         progress=None) -> FilledBody:  # fmt: skip
    """A closed surface (a :class:`~morphogen.mesh.surface.SurfaceMesh`, or a file: STL,
    OBJ, PLY, 3DM) filled with the model ``infill`` (a configuration) inside a ``shell``
    (the model ``part``, ``shape: mesh``), on ``resolution`` nodes along the longest edge of
    the box of the body; the closed surface of the part (its solid, phase 1). A surface
    given as it is goes through a file of ``folder`` (a temporary one by default)."""
    import tempfile

    from morphogen.domain import Domain
    from morphogen.io.meshes import write_stl
    from morphogen.mesh.distance import is_closed, read_surface
    from morphogen.mesh.surface import phase_surfaces
    from morphogen.models.base import model_from_config

    report = progress or (lambda f, text: None)
    if not 16 <= int(resolution) <= 1024:
        raise ValueError("resolution: from 16 to 1024 nodes along the longest edge")
    if shell < 0.0:
        raise ValueError("shell: 0 or more")
    work = Path(folder) if folder is not None else Path(tempfile.mkdtemp(prefix="morphogen_"))
    if isinstance(body, SurfaceMesh):
        path = work / "body_filled.stl"
        write_stl(path, body)
        surface = read_surface(path)
    else:
        path = Path(body)
        surface = read_surface(path)
    if not is_closed(surface):
        raise ValueError("body: not a closed surface (a solid body, watertight)")
    report(0.15, "the body read")
    v = np.asarray(surface.vertices, dtype=float)
    lo, hi = v.min(axis=0), v.max(axis=0)
    step = float(np.max(hi - lo)) / float(resolution)
    margin = 2.0 * step
    domain = Domain(size=tuple(float(x) for x in (hi - lo + 2.0 * margin)),
                    origin=tuple(float(x) for x in (lo - margin)), periodic=False)  # fmt: skip
    config = {"type": "part", "shape": "mesh", "mesh": str(path), "infill": dict(infill),
              "shell": float(shell), "resolution": int(resolution)}  # fmt: skip
    model = model_from_config(config)
    report(0.3, "the part generated")
    micro = model.generate(domain, 1)
    report(0.55, "the surface of the part")
    grid = domain.grid(int(resolution))
    part = phase_surfaces(micro, [1], grid)[1]
    return FilledBody(micro, part, surface, config)


def body_printability(body: SurfaceMesh, resolution: int = 128, *, build: str = "+z",
                      **options):  # fmt: skip
    """The printability of a closed surface (:func:`morphogen.analysis.printability.
    printability`) built along ``build``: its inside (the parity of the crossings of its
    faces) on a grid of ``resolution`` voxels along the longest edge of its box, with two
    voxels of margin but on the side of the build plate, which the body rests on."""
    from morphogen.analysis.printability import printability
    from morphogen.domain import Domain
    from morphogen.image import VoxelImage
    from morphogen.mesh.distance import signed_distance_grid

    v = np.asarray(body.vertices, dtype=float)
    lo, hi = v.min(axis=0), v.max(axis=0)
    margin = 2.0 * float(np.max(hi - lo)) / float(resolution)
    below, above = np.full(3, margin), np.full(3, margin)
    if len(build) == 2 and build[1] in "xyz":
        axis = "xyz".index(build[1])
        (below if build[0] == "+" else above)[axis] = 0.0
    domain = Domain(size=tuple(float(x) for x in (hi - lo + below + above)),
                    origin=tuple(float(x) for x in (lo - below)), periodic=False)  # fmt: skip
    grid = domain.grid(int(resolution))
    inside = signed_distance_grid(body, grid) < 0.0
    return printability(VoxelImage.from_grid(inside.astype(np.uint8), grid), build=build,
                        **options)  # fmt: skip


def _progress(fraction: float, text: str) -> None:
    print(f"progress {fraction:.3f} {text}", flush=True)


def run_request(path, progress=_progress) -> dict:
    """Fills the body of a request (JSON, see the module) and writes the part and
    ``result.json`` beside it; the result (an error written there too, then raised)."""
    from morphogen import __version__

    path = Path(path)
    folder = path.parent
    result_path = folder / "result.json"
    try:
        request = json.loads(path.read_text(encoding="utf-8"))
        unknown = set(request) - REQUEST_KEYS
        if unknown:
            raise ValueError(f"request: unknown keys {sorted(unknown)}")
        unit = known_unit(request.get("unit", "millimeter"), UNITS)
        if unit is None:
            raise ValueError(f"unit: one of {', '.join(UNITS)}, got {request['unit']!r}")
        formats = [str(f).lower() for f in request.get("formats", ["stl"])]
        bad = [f for f in formats if f not in FORMATS]
        if bad:
            raise ValueError(f"formats: among {', '.join(FORMATS)}, not {bad}")
        if "step" in formats:
            from morphogen.io.printing import UNITS_STEP

            if unit not in UNITS_STEP:
                raise ValueError(f"unit: one of {', '.join(UNITS_STEP)} for STEP files")
        if "infill" in request:
            infill = dict(request["infill"])
        else:
            infill = infill_config(str(request.get("architecture", "gyroid")),
                                   float(request.get("cell_size", 5.0)),
                                   float(request.get("volume_fraction", 0.2)),
                                   str(request.get("variant", "sheet")))  # fmt: skip
        progress(0.05, "reading the body")
        body = _read_body(folder / str(request["body"]), unit)
        if request.get("box") is not None:
            body = placed(body, request["box"])
        filled = fill(body, infill, shell=float(request.get("shell", 0.0)),
                      resolution=int(request.get("resolution", 128)), folder=folder,
                      progress=progress)  # fmt: skip
        progress(0.75, "writing the part")
        files = _write(filled, folder, formats, unit)
        out = {
            "files": files,
            "unit": unit,
            "body_volume": filled.body_volume,
            "part_volume": filled.part_volume,
            "volume_fraction": filled.volume_fraction,
            "faces": len(filled.part.faces),
            "model": filled.config,
            "version": __version__,
            "printability": None,
        }
        if request.get("printability") is not None:
            progress(0.85, "the printability")
            report = body_printability(filled.part, int(request.get("resolution", 128)),
                                       **dict(request["printability"]))  # fmt: skip
            out["printability"] = report.to_dict()
        result_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        progress(1.0, "done")
        return out
    except Exception as exc:
        result_path.write_text(json.dumps({"error": f"{type(exc).__name__}: {exc}",
                                           "traceback": traceback.format_exc()}, indent=2),
                               encoding="utf-8")  # fmt: skip
        raise


def _read_body(path: Path, unit: str) -> SurfaceMesh:
    """The closed surface of a body's file: a 3DM file in ``unit`` (from the unit of its
    document), the others as they are."""
    if path.suffix.lower() == ".3dm":
        from morphogen.io.rhino import read_3dm

        return read_3dm(path, unit=unit)
    from morphogen.mesh.distance import read_surface

    return read_surface(path)


def _write(filled: FilledBody, folder: Path, formats, unit: str) -> dict[str, str]:
    """The part written in each format; the files by format."""
    from morphogen.io.meshes import write_stl
    from morphogen.io.printing import write_3mf, write_step

    files = {}
    for fmt in formats:
        target = folder / f"part.{fmt}"
        if fmt == "stl":
            write_stl(target, filled.part)
        elif fmt == "3mf":
            write_3mf(target, [("part", filled.part)], unit=unit)
        elif fmt == "step":
            write_step(target, [("part", filled.part)], unit=unit)
        elif fmt == "3dm":
            from morphogen.io.rhino import write_3dm

            write_3dm(target, [("part", filled.part)], unit=unit,
                      metadata={"model": filled.config})  # fmt: skip
        files[fmt] = str(target)
    return files


def hosts_folder() -> Path:
    """The folder of the add-in of Fusion and of the script of Rhino (package data)."""
    return Path(__file__).with_name("hosts")


def default_folder(program: str) -> Path:
    """Where Fusion looks for its add-ins (on Windows and macOS), and the folder of the
    script of Rhino (``Documents/morphoGen/rhino``)."""
    home = Path.home()
    if program == "fusion":
        if sys.platform == "win32":
            base = Path(os.environ.get("APPDATA", home / "AppData" / "Roaming"))
            return base / "Autodesk" / "Autodesk Fusion 360" / "API" / "AddIns" / "MorphoGen"
        if sys.platform == "darwin":
            return (home / "Library" / "Application Support" / "Autodesk" / "Autodesk Fusion 360"
                    / "API" / "AddIns" / "MorphoGen")  # fmt: skip
        raise ValueError("Fusion runs on Windows and macOS: give the target folder")
    if program == "rhino":
        return home / "Documents" / "morphoGen" / "rhino"
    raise ValueError(f"program: one of {', '.join(PROGRAMS)}")


def install(program: str, target=None, python: str | None = None) -> Path:
    """The add-in of Fusion (folder ``MorphoGen``: ``MorphoGen.py``, its manifest, the
    bridge and the icons) or the script of Rhino (``morphogen_rhino.py`` and the bridge)
    copied to ``target`` (default: :func:`default_folder`), with ``settings.json``: the
    Python that runs morphoGen (default: this one) and morphoGen's version."""
    from morphogen import __version__

    if program not in PROGRAMS:
        raise ValueError(f"program: one of {', '.join(PROGRAMS)}")
    target = Path(target) if target is not None else default_folder(program)
    source = hosts_folder()
    target.mkdir(parents=True, exist_ok=True)
    if program == "fusion":
        addin = source / "fusion"
        for item in addin.iterdir():
            if item.name == "__pycache__":
                continue
            if item.is_dir():
                shutil.copytree(item, target / item.name, dirs_exist_ok=True)
            else:
                shutil.copy2(item, target / item.name)
    else:
        shutil.copy2(source / "rhino" / "morphogen_rhino.py", target / "morphogen_rhino.py")
    shutil.copy2(source / "morphogen_bridge.py", target / "morphogen_bridge.py")
    settings = {"python": python or sys.executable, "morphogen": __version__}
    (target / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    return target
