"""What morphoGen finds on this machine: the programs and the Python packages that it uses
when they are installed, where they are, their versions, and how to install those that are
missing (``morphogen doctor``).

The core of morphoGen needs only NumPy, SciPy, Numba and PyYAML. Each other program or
package serves some functions, and one that is missing turns off only those: conforming
meshes need MMG, the runs of input decks of CalculiX need ``ccx``, and so on. A program is
found as the module that runs it finds it (its environment variable first, then the path),
so that what is reported is what a run would use; an environment variable that names
nothing is reported too, where the module would fail or silently pass it over.
"""

from __future__ import annotations

import difflib
import importlib.metadata
import importlib.util
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

#: Seconds that a program has to print its version
TIMEOUT = 15.0

#: The kinds of the items
KINDS = ("program", "package")


@dataclass(frozen=True)
class Item:
    """A program or a Python package that morphoGen uses when it is installed: its ``key``
    (the name that :func:`check` and ``morphogen doctor`` take), ``title``, ``kind``
    (``"program"`` or ``"package"``), ``name`` (the program run, or the module imported),
    what it serves (``purpose``), how to install it (``install``), the environment variables
    that name it (``variables``) and the systems where morphoGen uses it (``systems``,
    prefixes of :data:`sys.platform`; empty for all)."""

    key: str
    title: str
    kind: str
    name: str
    purpose: str
    install: str
    variables: tuple[str, ...] = ()
    systems: tuple[str, ...] = ()

    def used_here(self) -> bool:
        """Whether morphoGen uses it on this system."""
        return not self.systems or sys.platform.startswith(self.systems)


@dataclass(frozen=True)
class Finding:
    """What :func:`check` found of an :class:`Item`: whether it is ``found`` (and can be
    used), ``where`` (the program, the command that runs it, the folder of an installation,
    or the device of the GPU), its ``version`` (empty when it is not known) and a
    ``detail``: why it is missing or cannot be used (an environment variable that names
    nothing, a library that does not load), or a warning about what was found."""

    item: Item
    found: bool
    where: str = ""
    version: str = ""
    detail: str = ""

    def as_dict(self) -> dict:
        """The finding as a mapping of plain values (for JSON)."""
        item = self.item
        return {
            "key": item.key,
            "title": item.title,
            "kind": item.kind,
            "name": item.name,
            "found": self.found,
            "where": self.where,
            "version": self.version,
            "detail": self.detail,
            "purpose": item.purpose,
            "install": item.install,
            "variables": list(item.variables),
        }


def _pip(extra: str) -> str:
    return f'python -m pip install "morphogen[{extra}]"'


#: The programs and packages that morphoGen uses when they are installed, in the order of
#: the report
ITEMS: tuple[Item, ...] = (
    Item("mmg", "MMG", "program", "mmg3d",
         "conforming tetrahedral meshes, for the finite element solver and the exports of "
         "meshes", f"{_pip('mesh')} (pymmg), or build mmg3d and set MORPHOGEN_MMG3D to it",
         ("MORPHOGEN_MMG3D",)),
    Item("calculix", "CalculiX", "program", "ccx",
         "runs the input decks of parts and lattices (morphogen calculix, morphogen "
         "structure)", "conda install -c conda-forge calculix, or set MORPHOGEN_CCX to its ccx",
         ("MORPHOGEN_CCX",)),
    Item("paraview", "ParaView", "program", "pvbatch",
         "draws the results of CalculiX (morphogen calculix --render)",
         "conda install -c conda-forge paraview, or set MORPHOGEN_PARAVIEW to its pvbatch",
         ("MORPHOGEN_PARAVIEW",)),
    Item("xvfb", "Xvfb", "program", "xvfb-run",
         "a virtual display for ParaView on a machine without one", "apt install xvfb",
         systems=("linux",)),
    Item("code-aster", "Code_Aster", "program", "run_aster",
         "runs the studies that morphogen code-aster writes",
         'conda create -n aster -c conda-forge "code-aster=*=*nompi*" (Linux), then set '
         "MORPHOGEN_RUN_ASTER to its run_aster", ("MORPHOGEN_RUN_ASTER",)),
    Item("opensg", "OpenSG", "program", "opensg",
         "runs the structure genomes that morphogen opensg writes (the laws of solids, "
         "plates and beams), and the cross-check of morphogen.validation.opensg_cases",
         "python -m pip install opensg in an environment of its own (Python 3.11 or newer), "
         "then set MORPHOGEN_OPENSG to its opensg", ("MORPHOGEN_OPENSG",)),
    Item("openfoam", "OpenFOAM", "program", "simpleFoam",
         "runs the flow and diffusion cases that morphogen openfoam writes",
         "apt install openfoam (Ubuntu, Debian), or set MORPHOGEN_OPENFOAM to the etc/bashrc "
         "of an installation", ("MORPHOGEN_OPENFOAM",)),
    Item("openradioss", "OpenRadioss", "program", "starter",
         "explicit dynamics (morphogen radioss)",
         "morphogen radioss install, or set OPENRADIOSS_PATH to the folder of an installation",
         ("MORPHOGEN_OPENRADIOSS", "OPENRADIOSS_PATH")),
    Item("mpi", "MPI", "program", "mpiexec",
         "parallel runs of OpenRadioss, morphogen run and structure --mpi (with mpi4py) and the "
         "scripts of AMITEX_FFTP",
         "Open MPI or MPICH from the packages of the system (MS-MPI on Windows)"),
    Item("amitex", "AMITEX_FFTP", "program", "amitex_fftp",
         "runs the FFT computations that morphogen amitex export writes",
         "AMITEX_FFTP of the CEA (Linux), its amitex_fftp on the path"),
    Item("mfront", "MFront", "program", "mfront",
         "compiles the MFront behaviours of the phases (morphogen mfront)",
         "conda install -c conda-forge mfront mgis cxx-compiler"),
    Item("blender", "Blender", "program", "blender",
         "runs the scenes of morphogen.interop.blender",
         "Blender from blender.org, on the path or named by MORPHOGEN_BLENDER",
         ("MORPHOGEN_BLENDER",)),
    Item("ffmpeg", "ffmpeg", "program", "ffmpeg", "mp4 videos (morphogen export ... .mp4)",
         f"{_pip('video')} (imageio-ffmpeg), or set MORPHOGEN_FFMPEG to an ffmpeg",
         ("MORPHOGEN_FFMPEG",)),
    Item("scikit-image", "scikit-image", "package", "skimage",
         "STL surfaces by marching cubes", _pip("surface")),
    Item("tifffile", "tifffile", "package", "tifffile", "TIFF stacks", _pip("io")),
    Item("meshio", "meshio", "package", "meshio", "the mesh formats of meshio", _pip("io")),
    Item("matplotlib", "matplotlib", "package", "matplotlib", "figures and animations",
         _pip("plot")),
    Item("clarabel", "Clarabel", "package", "clarabel",
         "the cone programs of limit analysis (morphogen.homogenization.limit_analysis)",
         _pip("conic")),
    Item("vtk", "VTK", "package", "vtk", "3D views and videos", _pip("video")),
    Item("gmsh", "gmsh", "package", "gmsh",
         "CAD files (STEP, IGES, BREP) and the tetrahedral meshes of their solids",
         f"{_pip('cad')}; on Linux, gmsh needs the GLU library (apt install libglu1-mesa)"),
    Item("pywebview", "pywebview", "package", "webview",
         "the interface in a window of its own (morphogen desktop)", _pip("desktop")),
    Item("gpu", "CuPy", "package", "cupy", "the FFT solvers on an NVIDIA GPU (device: gpu)",
         f"{_pip('gpu')} (a driver of CUDA 13; see the installation page for CUDA 12)"),
    Item("rhino3dm", "rhino3dm", "package", "rhino3dm", "Rhino files (3DM)", _pip("rhino")),
    Item("ghhops-server", "ghhops-server", "package", "ghhops_server",
         "the components of Grasshopper through Hops (morphogen hops)", _pip("rhino")),
    Item("vimseo", "VIMSEO", "package", "vimseo",
         "the credibility of simulations (morphogen.interop.vimseo)",
         f"{_pip('vimseo')} (Python 3.10 to 3.12)"),
    Item("tomojax", "TomoJAX", "package", "tomojax",
         "virtual X-ray tomography (morphogen.imaging.tomography)",
         f"{_pip('tomo')} (Linux and macOS; on Windows, in WSL)"),
    Item("mgis", "MGIS", "package", "mgis",
         "integrates MFront behaviours in the solvers", "conda install -c conda-forge mgis"),
    Item("fenicsx", "FEniCSx", "package", "dolfinx", "the finite element solver 'fenicsx'",
         "conda install -c conda-forge fenics-dolfinx dolfinx_mpc (Linux or WSL)"),
    Item("mpi4py", "mpi4py", "package", "mpi4py", "the ranks of --mpi (run, structure)",
         "python -m pip install mpi4py"),
    Item("h5py", "h5py", "package", "h5py", "the MED meshes of Code_Aster, laser commands in HDF5",
         "python -m pip install h5py"),
)  # fmt: skip


def item(name: str) -> Item:
    """The item of a key, a program or module (``ccx``, ``skimage``) or a title, in any case
    and with ``_`` for ``-``; raises KeyError, with the names closest to it, for none."""
    wanted = name.strip().lower().replace("_", "-")
    for it in ITEMS:
        if wanted in {it.key, it.name.lower().replace("_", "-"), it.title.lower()}:
            return it
    close = difflib.get_close_matches(wanted, [it.key for it in ITEMS], n=3)
    hint = f" (did you mean {', '.join(close)}?)" if close else ""
    raise KeyError(f"{name}: not a program or package of morphogen doctor{hint}")


# -- programs ------------------------------------------------------------------------------


def _words(command: str) -> list[str]:
    """The words of a command: a program (a path that exists, spaces and all) or a command
    line."""
    if os.path.exists(command):
        return [command]
    return shlex.split(command, posix=os.name != "nt")


def _program(command: str) -> str | None:
    """The program that a command runs (its first word, a file or a name on the path), or
    None."""
    try:
        first = _words(command)[0].strip('"')  # Windows keeps the quotes of its words
    except (IndexError, ValueError):
        return None
    return first if os.path.isfile(first) else shutil.which(first)


def _version(command: str, args: tuple[str, ...], pattern: str) -> str:
    """The version that a command prints with ``args``, the first group of ``pattern`` in
    its output; empty when it prints none within :data:`TIMEOUT` seconds."""
    try:
        run = subprocess.run(
            [*_words(command), *args],
            capture_output=True,
            text=True,
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=TIMEOUT,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""
    match = re.search(pattern, f"{run.stdout}\n{run.stderr}")
    return match.group(1) if match else ""


#: The arguments with which programs print their versions, and the pattern of the version
_VERSIONS: dict[str, tuple[tuple[str, ...], str]] = {
    "mmg": (("-h",), r"Release\s+([0-9][0-9.]*[0-9])"),
    "calculix": (("-v",), r"(?i)version\s+([0-9][0-9.]*[0-9])"),
    "paraview": (("--version",), r"(?i)version\s+([0-9][0-9.]*[0-9]\S*)"),
    "mpi": (("--version",), r"([0-9]+\.[0-9]+(?:\.[0-9]+)?)"),
    "mfront": (("--version",), r"Version\s*:\s*(\S+)"),
    "blender": (("--version",), r"Blender\s+([0-9][0-9.]*[0-9])"),
    "ffmpeg": (("-version",), r"version\s+(\S+)"),
}


def _command(key: str, command: str | None, variable: str, run: bool) -> tuple:
    """The finding of a program that its module runs as ``command`` (None when it finds
    none), which ``variable`` names when it is set."""
    if not command:
        return False, "", "", ""
    program = _program(command)
    if program is None:
        if variable and os.environ.get(variable) == command:
            return False, "", "", f"{variable} names {command}, which is not a program"
        return False, "", "", f"{command} is not a program"
    where = program if len(_words(command)) == 1 else command
    version = ""
    if run and key in _VERSIONS:
        version = _version(command, *_VERSIONS[key])
    return True, where, version, ""


def _mmg(run: bool) -> tuple:
    from morphogen.mesh.conforming import mmg_executable

    try:
        exe = mmg_executable()
    except FileNotFoundError as exc:  # MORPHOGEN_MMG3D names no program
        return False, "", "", str(exc)
    except ImportError:
        return False, "", "", ""
    return _command("mmg", exe, "", run)


def _calculix(run: bool) -> tuple:
    from morphogen.io.calculix import CCX, ccx_executable

    return _command("calculix", ccx_executable(), CCX, run)


def _paraview(run: bool) -> tuple:
    from morphogen.io.calculix import PARAVIEW, paraview_executable

    return _command("paraview", paraview_executable(), PARAVIEW, run)


def _code_aster(run: bool) -> tuple:
    from morphogen.io.code_aster import RUN_ASTER, aster_executable

    return _command("code-aster", aster_executable(), RUN_ASTER, run)


def _opensg(run: bool) -> tuple:
    from morphogen.io.opensg import OPENSG, opensg_executable, opensg_version

    found = _command("opensg", opensg_executable(), OPENSG, False)
    if run and found[0]:
        return (*found[:2], opensg_version(), found[3])
    return found


def _blender(run: bool) -> tuple:
    from morphogen.interop.blender import blender_executable

    return _command("blender", blender_executable(), "MORPHOGEN_BLENDER", run)


def _ffmpeg(run: bool) -> tuple:
    from morphogen.viz.video import ffmpeg_path

    found = _command("ffmpeg", ffmpeg_path(), "", run)
    named = os.environ.get("MORPHOGEN_FFMPEG")
    if named and not Path(named).exists():  # passed over by ffmpeg_path
        return (*found[:3], f"MORPHOGEN_FFMPEG names {named}, which does not exist")
    return found


def _on_path(key: str, *names: str) -> Callable[[bool], tuple]:
    def find(run: bool) -> tuple:
        for name in names:
            exe = shutil.which(name)
            if exe:
                return _command(key, exe, "", run)
        return False, "", "", ""

    return find


def _openfoam_version(path: Path) -> str:
    """The version that the file of OpenFOAM's environment sets, or empty."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    match = re.search(r"WM_PROJECT_VERSION=[\"']?([^\s\"';]+)", text)
    return match.group(1) if match else ""


def _openfoam(run: bool) -> tuple:
    from morphogen.io import openfoam

    variable = openfoam.OPENFOAM_ENVIRONMENT
    named = os.environ.get(variable)
    if named:
        if not Path(named).is_file():
            return False, "", "", f"{variable} names {named}, which is not a file"
        return True, named, _openfoam_version(Path(named)), ""
    packaged = openfoam._packaged_environment()
    if packaged is not None:
        return True, str(packaged), _openfoam_version(packaged), ""
    if openfoam.openfoam_found():
        solver = shutil.which("simpleFoam") or shutil.which("foamRun") or ""
        return True, solver, os.environ.get("WM_PROJECT_VERSION", ""), ""
    return False, "", "", ""


def _openradioss(run: bool) -> tuple:
    from morphogen.dynamics import openradioss

    wrong = []
    for variable in openradioss.ENVIRONMENT:
        value = os.environ.get(variable)
        if value:
            try:
                openradioss.find_openradioss(value)
            except FileNotFoundError:  # passed over by find_openradioss()
                wrong.append(f"{variable} names {value}, where no installation is found")
    try:
        install = openradioss.find_openradioss()
    except FileNotFoundError:
        return False, "", "", "; ".join(wrong)
    return True, str(install.root), install.version or "", "; ".join(wrong)


# -- packages ------------------------------------------------------------------------------


#: The distributions of the packages whose names differ from their keys
_DISTRIBUTIONS = {"gpu": ("cupy-cuda13x", "cupy-cuda12x", "cupy"), "fenicsx": ("fenics-dolfinx",)}


def _distribution_version(it: Item) -> str:
    for name in _DISTRIBUTIONS.get(it.key, (it.key,)):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return ""


def _gmsh() -> str:
    try:
        import gmsh  # noqa: F401
    except (ImportError, OSError) as exc:  # its library, or the GLU library, not loaded
        return f"gmsh does not load: {exc}"
    return ""


def _gpu() -> tuple[str, str, str]:
    """The GPU (its name and memory), the version of CuPy, and why it cannot be used."""
    from morphogen import gpu

    device = gpu.info()
    if device["gpu"] is None:
        return "", "", f"no usable GPU: {device['reason']}"
    return f"{device['gpu']} ({device['memory_gb']} GB)", device["cupy"], ""


def _mgis() -> str:
    from morphogen.homogenization import mfront

    return mfront.info()["reason"] if not mfront.available() else ""


def _fenicsx() -> str:
    from morphogen.homogenization import fenicsx

    try:
        fenicsx._modules()
    except ImportError as exc:
        return f"{exc}: {exc.__cause__}" if exc.__cause__ else str(exc)
    return ""


def _package(it: Item, run: bool) -> tuple:
    try:
        spec = importlib.util.find_spec(it.name)
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        return False, "", "", ""
    version = _distribution_version(it)
    where = str(Path(spec.origin).parent) if spec.origin else ""
    if not run:
        return True, where, version, ""
    detail = ""
    if it.key == "gpu":
        device, cupy, detail = _gpu()
        where, version = device or where, version or cupy
    elif it.key == "gmsh":
        detail = _gmsh()
    elif it.key == "mgis":
        detail = _mgis()
    elif it.key == "fenicsx":
        detail = _fenicsx()
    return not detail, where, version, detail


#: How each program is found
_PROGRAMS: dict[str, Callable[[bool], tuple]] = {
    "mmg": _mmg,
    "calculix": _calculix,
    "paraview": _paraview,
    "xvfb": _on_path("xvfb", "xvfb-run"),
    "code-aster": _code_aster,
    "opensg": _opensg,
    "openfoam": _openfoam,
    "openradioss": _openradioss,
    "mpi": _on_path("mpi", "mpiexec", "mpirun"),
    "amitex": _on_path("amitex", "amitex_fftp"),
    "mfront": _on_path("mfront", "mfront"),
    "blender": _blender,
    "ffmpeg": _ffmpeg,
}


def find(it: Item | str, *, run: bool = True) -> Finding:
    """What is found of an item (or the item of a name, :func:`item`). With ``run``, the
    programs are run to print their versions and the packages that can fail to load (gmsh,
    CuPy, MGIS, FEniCSx) are imported; without it, the programs are only looked for and the
    packages only located. Never raises for what it finds: a check that fails is reported as
    the detail of an item not found."""
    it = item(it) if isinstance(it, str) else it
    try:
        if it.kind == "program":
            found, where, version, detail = _PROGRAMS[it.key](run)
        else:
            found, where, version, detail = _package(it, run)
    except Exception as exc:  # a broken installation is a finding, not a crash
        found, where, version, detail = False, "", "", f"the check failed: {exc}"
    return Finding(it, bool(found), where, version, detail)


def check(names=None, *, run: bool = True) -> list[Finding]:
    """What is found of the items named (keys, programs, modules or titles, :func:`item`),
    or of every item that morphoGen uses on this system; ``run`` as in :func:`find`."""
    items = [it for it in ITEMS if it.used_here()] if names is None else [item(n) for n in names]
    return [find(it, run=run) for it in items]


# -- the report ----------------------------------------------------------------------------


def _wrap(text: str, indent: int, width: int, first: int | None = None) -> list[str]:
    """The lines of a text, indented by ``indent`` spaces (``first`` for the first line)."""
    import textwrap

    return textwrap.wrap(
        text, width, initial_indent=" " * (indent if first is None else first),
        subsequent_indent=" " * indent, break_on_hyphens=False, break_long_words=False,
    )  # fmt: skip


def report(findings: list[Finding] | None = None, *, versions: dict | None = None,
           width: int = 100) -> str:  # fmt: skip
    """The report of ``morphogen doctor``: the versions of morphoGen, Python and its
    dependencies (``versions``, by default :func:`morphogen.pipeline.versions`), then the
    programs and the packages, each found or missing, what it serves, where it is and its
    version, or how to install it, in lines of about ``width`` characters (its own words in
    ASCII, for every console)."""
    if findings is None:
        findings = check()
    if versions is None:
        from morphogen.pipeline import versions as current

        versions = current()
    head = ", ".join(f"{k} {v}" for k, v in versions.items() if k != "platform")
    lines = _wrap(head, 0, width)
    if "platform" in versions:
        lines.append(f"on {versions['platform']}")
    titles = {"program": "Programs", "package": "Python packages"}
    for kind in KINDS:
        group = [f for f in findings if f.item.kind == kind]
        if not group:
            continue
        lines += ["", f"{titles[kind]}:"]
        for f in group:
            it = f.item
            name = f" ({it.name})" if kind == "program" and it.name not in (it.title, "") else ""
            title = f"{it.title} {f.version}" if f.version else it.title
            mark = "found  " if f.found else "missing"
            lines += _wrap(f"{mark}  {title}{name}: {it.purpose}", 11, width, first=2)
            if f.found and kind == "program" and f.where:
                lines.append(" " * 11 + f.where)
            if f.detail:
                lines += _wrap(f.detail, 11, width)
            if not f.found:
                lines += _wrap(f.item.install, 11, width)
    found = sum(f.found for f in findings)
    summary = (
        f"{found} of {len(findings)} found. morphoGen needs none of them: each one missing "
        "turns off only what it serves."
    )
    lines += ["", *_wrap(summary, 0, width)]
    return "\n".join(lines) + "\n"


__all__ = ["ITEMS", "KINDS", "TIMEOUT", "Finding", "Item", "check", "find", "item", "report"]
