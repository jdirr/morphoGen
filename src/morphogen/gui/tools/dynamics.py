"""The tools of the tab Explicit dynamics: the crushing, tension, shear and impact of a
morphology simulated by OpenRadioss, the explicit finite element solver
(:mod:`morphogen.dynamics`), its results read back from a run made elsewhere, and the
installation of OpenRadioss from its releases on GitHub.

The forms take engineering units, converted to the consistent system Mg, mm, s of the
inputs of OpenRadioss: moduli and stresses in MPa, densities in kg/m³, velocities in m/s,
strain rates in 1/s, durations in ms, the lengths of the morphology in the unit chosen.
The results come in MPa, J, ms and MJ/m³ (the absorbed energy per unit volume of the box)
and J/g (per unit mass). Each run keeps the inputs of OpenRadioss, a README of the
commands that rerun them elsewhere, the curves (``curves.csv``: the nominal strain and
stress of the morphology in morphoGen's components too, E33 and S33 for a compression
along z, so that the Comparisons tab draws them with loading paths), the energies, the
frames of its animations (shown in 3D, the last one first) and a video when VTK renders."""

from __future__ import annotations

import os
import shutil
import warnings
import zipfile
from pathlib import Path

import numpy as np

from morphogen.gui.tools import Field, tab, tool

tab(
    "dynamics",
    "Explicit dynamics",
    "Explicit dynamics with OpenRadioss, the open-source crash and impact solver: the "
    "crushing, tension, shear or impact of a morphology at high strain rates, the drop of a "
    "striker or a blast on it, on its voxels, a conforming mesh or shells for its thin walls, "
    "its phases elastic, viscoelastic, "
    "von Mises elastoplastic (with Norton's viscosity) or Johnson–Cook, with failure, and the "
    "self contact of its folding struts and closing cells; its nominal stress–strain curves, "
    "energies, plateau stress, densification strain and absorbed energy, and its fields over "
    "time in 3D. OpenRadioss is installed from its releases on GitHub by the tool OpenRadioss "
    "installation; a run made elsewhere (a cluster) is read back.",
    order=67,
)

#: The units of the lengths of the morphologies, by their size in mm
LENGTH_UNITS = (("mm", "mm"), ("um", "µm"), ("cm", "cm"), ("m", "m"))
TO_MM = {"mm": 1.0, "um": 1e-3, "cm": 10.0, "m": 1e3}
LOADINGS = (
    ("compression", "compression: the upper face driven toward the lower one"),
    ("tension", "tension: the upper face pulled away"),
    ("shear", "shear: the upper face driven across"),
    ("impact", "impact: the morphology thrown against a rigid wall"),
    ("drop", "drop: a rigid striker meets the upper face and bounces back"),
    ("blast", "blast: the pressure of a charge or a pulse on the upper face"),
)
AXES = (("x", "x"), ("y", "y"), ("z", "z"))
MATERIALS_DOC = (
    "phase -> a material of the configurations in MPa and kg/m³, completing or replacing "
    'the fields above: {"1": {"johnson_cook": {"a": 300, "b": 450, "n": 0.6, "c": 0.01, '
    '"rate": 1}}} (Johnson–Cook), {"1": {"plasticity": {"yield": 250, "isotropic": '
    '[{"Q": 100, "b": 15}], "norton": {"K": 50, "n": 5}}}} (Voce, viscous), {"1": '
    '{"viscoelasticity": {"shear": [{"g": 0.5, "tau": 0.001}]}}} (a Prony series, times in '
    's), {"2": '
    '{"young": 3000, "poisson": 0.35, "density": 1200}}'
)
#: The duration of a blast when none is given (s): the clamped panels of some hundred mm that
#: a charge bends stop in less
BLAST_DURATION = 2e-3
#: The rows of the curves shown in the page (the file holds them all)
SHOWN_ROWS = 25
#: Run on this machine with all the cores but one by default
THREADS = max(1, (os.cpu_count() or 2) - 1)

FIELDS = [
    Field("source", "item", label="morphology", required=True),
    Field("length_unit", "choice", "mm", label="unit of its lengths", choices=LENGTH_UNITS),
    Field(
        "mesh",
        "choice",
        "voxels",
        choices=(
            ("voxels", "voxels: 8-node bricks (robust, any morphology)"),
            ("conforming", "conforming tetrahedra of its level set (MMG)"),
            (
                "shells",
                "shells on the mid-surfaces of thin walls (lattices of walls, "
                "folded, crossed, as a sandwich)",
            ),
        ),
    ),
    Field(
        "resolution",
        "int",
        24,
        label="voxels per edge",
        when={"mesh": "voxels"},
        doc="of its longest edge; the time step falls as the voxels shrink",
    ),
    Field(
        "element_size",
        "float",
        unit="length",
        when={"mesh": ["conforming", "shells"]},
        doc="the largest element, in the unit of the morphology (blank: 1/12 of the edge; "
        "shells: 1/4 of the median wall)",
    ),
    Field(
        "order",
        "choice",
        "1",
        when={"mesh": "conforming"},
        choices=(("1", "linear: TETRA4 (nodal pressures)"), ("2", "quadratic: TETRA10")),
    ),
    Field(
        "materials",
        "materials",
        of="source",
        default={"young": 70000, "poisson": 0.33},
        unit="MPa",
        doc="Young's moduli in MPa (an aluminium: 70000, a steel: 210000), or the materials "
        "of the library",
    ),
    Field(
        "density",
        "float",
        2700.0,
        unit="kg/m³",
        doc="of the solid phases (those of the library: their own)",
    ),
    Field(
        "yield_stress",
        "float",
        unit="MPa",
        label="yield stress",
        doc="of the solid phases, von Mises (blank: elastic)",
    ),
    Field("hardening", "float", 0.0, unit="MPa", doc="linear isotropic hardening modulus"),
    Field(
        "failure_strain",
        "float",
        label="failure strain",
        doc="plastic strain at which an element fails and is deleted (blank: none)",
    ),
    Field("behaviours", "json", label="materials of the phases", doc=MATERIALS_DOC),
    Field(
        "kept",
        "item",
        label="behaviour of the workspace",
        items=("behaviour",),
        none="none: the materials above",
        doc="a material point or an identification (B) in MPa, given to the phase below with "
        "the density above",
    ),
    Field("kept_phase", "int", 1, label="its phase"),
    Field("loading", "choice", "compression", choices=LOADINGS),
    Field("axis", "choice", "z", doc="normal to the loaded faces", choices=AXES),
    Field(
        "shear_axis",
        "choice",
        "x",
        label="shear along",
        when={"loading": "shear"},
        choices=AXES,
    ),
    Field(
        "strain",
        "float",
        0.3,
        label="final strain",
        when={"loading": ["compression", "tension", "shear", "impact", "drop"]},
        doc="nominal (shear: engineering); impact: the share of the length travelled at "
        "the impact speed (the duration, unless given); drop: the stroke expected (the "
        "duration is four times that of its travel)",
    ),
    Field(
        "strain_rate",
        "float",
        500.0,
        unit="1/s",
        label="strain rate",
        when={"loading": ["compression", "tension", "shear"]},
        doc="nominal, after a smooth start; quasi-static below about 1/s, impacts above 100/s",
    ),
    Field(
        "velocity",
        "float",
        10.0,
        unit="m/s",
        label="impact speed",
        when={"loading": ["impact", "drop"]},
    ),
    Field(
        "mass",
        "float",
        1.0,
        unit="kg",
        label="mass of the striker",
        when={"loading": "drop"},
    ),
    Field(
        "gravity",
        "float",
        9.81,
        unit="m/s²",
        doc="that pulls the striker (0: its weight neglected)",
        when={"loading": "drop"},
    ),
    Field(
        "blow",
        "choice",
        "charge",
        when={"loading": "blast"},
        choices=(
            ("charge", "a charge of TNT, by distance and incidence"),
            ("pulse", "a uniform pulse of pressure"),
        ),
    ),
    Field(
        "charge",
        "float",
        0.1,
        unit="kg",
        label="mass of TNT",
        when={"loading": "blast", "blow": "charge"},
        doc="of a charge over the middle of the upper face",
    ),
    Field(
        "distance",
        "float",
        120.0,
        unit="mm",
        label="distance of its centre",
        when={"loading": "blast", "blow": "charge"},
        doc="to the upper face",
    ),
    Field(
        "burst",
        "choice",
        "air",
        when={"loading": "blast", "blow": "charge"},
        choices=(("air", "in the air, a sphere"), ("ground", "on the ground, a hemisphere")),
    ),
    Field(
        "peak",
        "float",
        10.0,
        unit="MPa",
        label="peak of the pulse",
        when={"loading": "blast", "blow": "pulse"},
        doc="of a uniform pulse, a triangle that falls to zero",
    ),
    Field(
        "impulse",
        "float",
        1000.0,
        unit="Pa·s",
        label="impulse of the pulse",
        when={"loading": "blast", "blow": "pulse"},
        doc="per unit area, of a uniform pulse",
    ),
    Field(
        "support",
        "choice",
        "edges",
        when={"loading": "blast"},
        choices=(
            ("edges", "the lateral faces clamped: a panel"),
            ("base", "the lower face held: a block on the ground"),
        ),
    ),
    Field(
        "duration",
        "float",
        unit="ms",
        doc="blank: the final strain at the rate or speed; a blast: 2 ms",
    ),
    Field(
        "lateral",
        "choice",
        "fixed",
        label="loaded faces",
        when={"loading": ["compression", "tension", "drop"]},
        choices=(
            ("fixed", "held across the axis (bonded platens)"),
            ("free", "free to slide across the axis"),
        ),
    ),
    Field("contact", "bool", True, label="self contact", doc="folding struts, closing cells"),
    Field("friction", "float", 0.1, doc="Coulomb's coefficient of the contacts"),
    Field(
        "frames",
        "int",
        40,
        doc="animations written over the run (the curves of the faces "
        "from the time history, of 1000 samples)",
    ),
    Field(
        "video",
        "bool",
        False,
        doc="a video of the run (VTK); the frames go in the 3D view, and the export makes it",
    ),
    Field(
        "time_step",
        "float",
        unit="µs",
        label="minimum time step",
        doc="kept by adding mass to the smallest elements (mass scaling: faster, but heavier "
        "nodes); blank: the stable time step",
    ),
    Field("run", "bool", True, label="run OpenRadioss here", doc="else write its inputs only"),
    Field("threads", "int", THREADS, label="OpenMP threads", doc="of the Engine"),
    Field("mpi", "int", 1, label="MPI processes", doc="above 1: mpiexec and the Engine with MPI"),
    Field(
        "installation",
        "str",
        "",
        label="folder of OpenRadioss",
        doc="blank: OPENRADIOSS_PATH, ~/morphogen/openradioss or the PATH",
        browse="folder",
    ),
    Field("name", "str", "", doc="of the run (blank: the model of the morphology)"),
]


def _materials(p: dict, item: dict) -> dict:
    """The materials of the phases in Mg, mm, s: the moduli of the form (MPa), the
    density (kg/m³ in Mg/mm³; those of the materials of the library, their own), the
    plasticity and failure of the solid phases, then the materials of the JSON field and
    the behaviour of the workspace."""
    density = float(p["density"]) * 1e-12
    if density <= 0:
        raise ValueError("density: > 0 kg/m³")
    base = {int(k): v for k, v in (p.get("materials") or {}).items()}
    if not base:  # no editor yet: the phases of the morphology, a void kept void
        phases = item.get("phases") or {"0": "void", "1": "solid"}
        base = {
            int(k): ("void" if v == "void" else {"young": 70000.0, "poisson": 0.33})
            for k, v in phases.items()
        }
    out: dict = {}
    for q, spec in base.items():
        if spec == "void":
            out[q] = "void"
            continue
        own = spec.get("density")  # a material of the library: its density in kg/m³
        material = {
            "young": float(spec["young"]),
            "poisson": float(spec["poisson"]),
            "density": density if own is None else float(own) * 1e-12,
        }
        if p.get("yield_stress"):
            material["plasticity"] = {
                "yield": float(p["yield_stress"]),
                "hardening": float(p.get("hardening") or 0.0),
            }
        if p.get("failure_strain") and "plasticity" in material:
            material["failure_strain"] = float(p["failure_strain"])
        out[q] = material
    extra = p.get("behaviours") or {}
    if not isinstance(extra, dict):
        raise ValueError('materials of the phases: a mapping phase -> material, {"1": {...}}')
    for key, value in extra.items():
        try:
            q = int(key)
        except (TypeError, ValueError):
            raise ValueError(f"materials of the phases: phases are integers, got {key!r}") from None
        if isinstance(value, dict):
            value = dict(value)
            if "density" in value:
                value["density"] = float(value["density"]) * 1e-12
            base_q = out.get(q)
            if isinstance(base_q, dict) and not {"young", "poisson", "bulk", "shear"} & set(value):
                value = {**base_q, **value}
            value.setdefault("density", density)
            if "johnson_cook" in value:
                value.pop("plasticity", None)
        out[q] = value
    if p.get("kept"):
        q = int(p.get("kept_phase") or 1)
        material = dict(p["kept"]["material"])
        material.pop("expansion", None)
        material.setdefault("density", density)
        if "density" in p["kept"]["material"]:  # a behaviour of the workspace keeps its own
            material["density"] = float(p["kept"]["material"]["density"])
        out[q] = material
    return out


def _loading(p: dict):
    from morphogen.dynamics import ExplicitLoading

    duration = float(p["duration"]) * 1e-3 if p.get("duration") else None
    if p["loading"] == "blast":
        if p["blow"] == "charge":  # kg in Mg
            blow = {"charge": {"mass": float(p["charge"]) * 1e-3, "burst": p["burst"],
                               "distance": float(p["distance"])}}  # fmt: skip
        else:  # Pa·s in MPa·s
            blow = {"pulse": {"peak": float(p["peak"]), "impulse": float(p["impulse"]) * 1e-6,
                              "shape": "triangle"}}  # fmt: skip
        return ExplicitLoading(
            kind="blast",
            axis=p["axis"],
            duration=duration or BLAST_DURATION,
            support=p["support"],
            contact=bool(p.get("contact")),
            friction=float(p.get("friction") or 0.0),
            **blow,
        )
    return ExplicitLoading(
        kind=p["loading"],
        axis=p["axis"],
        strain=float(p["strain"]),
        strain_rate=float(p.get("strain_rate") or 1.0),
        shear_axis=p.get("shear_axis") if p["loading"] == "shear" else None,
        velocity=float(p.get("velocity") or 0.0) * 1e3,  # m/s in mm/s
        mass=float(p.get("mass") or 0.0) * 1e-3,  # kg in Mg
        gravity=float(p.get("gravity") or 0.0) * 1e3,
        duration=duration,
        lateral=p.get("lateral") or "fixed",
        contact=bool(p.get("contact")),
        friction=float(p.get("friction") or 0.0),
    )


def _scripts(folder: Path, name: str, threads: int) -> None:
    """The scripts that run the inputs of a folder elsewhere (bash and Windows)."""
    sh = folder / "run_openradioss.sh"
    sh.write_text(
        "#!/bin/bash\n"
        f"# OpenRadioss on the inputs of {name}: set OPENRADIOSS_PATH to its folder\n"
        "set -e\n"
        ': "${OPENRADIOSS_PATH:?set OPENRADIOSS_PATH to the folder of OpenRadioss}"\n'
        "export RAD_CFG_PATH=$OPENRADIOSS_PATH/hm_cfg_files\n"
        "export RAD_H3D_PATH=$OPENRADIOSS_PATH/extlib/h3d/lib/linux64\n"
        "export LD_LIBRARY_PATH=$OPENRADIOSS_PATH/extlib/hm_reader/linux64:"
        "$OPENRADIOSS_PATH/extlib/h3d/lib/linux64:$LD_LIBRARY_PATH\n"
        f"export OMP_STACKSIZE=400m OMP_NUM_THREADS=${{THREADS:-{threads}}}\n"
        'cd "$(dirname "$0")"\n'
        f"$OPENRADIOSS_PATH/exec/starter_linux64_gf -i {name}_0000.rad -np 1\n"
        f"$OPENRADIOSS_PATH/exec/engine_linux64_gf -i {name}_0001.rad -nt $OMP_NUM_THREADS\n"
        f"for f in {name}A[0-9][0-9][0-9]; do\n"
        '  $OPENRADIOSS_PATH/exec/anim_to_vtk_linux64_gf "$f" > "$f.vtk"\n'
        "done\n"
        f"$OPENRADIOSS_PATH/exec/th_to_csv_linux64_gf {name}T01\n",
        encoding="utf-8",
        newline="\n",
    )
    sh.chmod(0o755)
    bat = folder / "run_openradioss.bat"
    bat.write_text(
        "@echo off\r\n"
        f"rem OpenRadioss on the inputs of {name}: set OPENRADIOSS_PATH to its folder\r\n"
        "set RAD_CFG_PATH=%OPENRADIOSS_PATH%\\hm_cfg_files\r\n"
        "set RAD_H3D_PATH=%OPENRADIOSS_PATH%\\extlib\\h3d\\lib\\win64\r\n"
        "set PATH=%OPENRADIOSS_PATH%\\extlib\\hm_reader\\win64;"
        "%OPENRADIOSS_PATH%\\extlib\\intelOneAPI_runtime\\win64;%PATH%\r\n"
        f"set KMP_STACKSIZE=400m\r\nset OMP_NUM_THREADS={threads}\r\n"
        'cd /d "%~dp0"\r\n'
        f"%OPENRADIOSS_PATH%\\exec\\starter_win64.exe -i {name}_0000.rad -np 1\r\n"
        f"%OPENRADIOSS_PATH%\\exec\\engine_win64.exe -i {name}_0001.rad "
        "-nt %OMP_NUM_THREADS%\r\n"
        f"for %%f in ({name}A???) do "
        "%OPENRADIOSS_PATH%\\exec\\anim_to_vtk_win64.exe %%f > %%f.vtk\r\n"
        f"%OPENRADIOSS_PATH%\\exec\\th_to_csv_win64.exe {name}T01\r\n",
        encoding="utf-8",
        newline="",
    )


def _readme(manifest: dict, folder: Path, ran: bool) -> str:
    """The README of the inputs of a run."""
    from morphogen.dynamics import UnitSystem

    m = manifest
    name = m["name"]
    units = UnitSystem(*m["units"])
    loading = m["loading"]
    laws = ", ".join(f"phase {q}: {law}" for q, law in m["laws"].items())
    lines = [
        f"# OpenRadioss inputs: {m['title']}",
        "",
        f"* {name}_0000.rad: the Starter input, {m['n_nodes']} nodes, {m['n_elements']} "
        f"{m['elements']} elements (a part per phase), the materials ({laws}), the "
        f"loading ({loading['kind']} along {'xyz'[m['axis']]}), "
        + ("the self contact of the outer surface (TYPE24), " if loading.get("contact") else "")
        + "the time histories;",
        f"* {name}_0001.rad: the Engine input, to t = {m['end_time']:.6g} s, "
        f"{m['frames']} animations;",
        f"* {name}_mesh.npz and morphogen_radioss.json: what morphoGen reads the results "
        "back with.",
        "",
        f"Units: {units.describe()}. The stable time step is about "
        f"{m['critical_time_step']:.3g} s: about {m['cycles']:.3g} cycles"
        + (f" (mass scaling to {m['time_step']:.3g} s)." if m.get("time_step") else "."),
        "",
        "## Run",
        "",
        "With morphoGen (an installation found, or `morphogen radioss install`):",
        "",
        f"    morphogen radioss run {folder}",
        "",
        "or with the scripts of this folder (OPENRADIOSS_PATH set to the folder of OpenRadioss):",
        "",
        "    ./run_openradioss.sh          # Linux",
        "    run_openradioss.bat           # Windows",
        "",
        "then read the results back (the curves, energies and frames):",
        "",
        f"    morphogen radioss read {folder}",
        "",
        "or with the tool OpenRadioss results of the interface.",
    ]
    if ran:
        lines += [
            "",
            f"The run is in {folder} (the animations {name}A*, the time history "
            f"{name}T01 and their conversions, the listings {name}_0000.out and "
            f"{name}_0001.out).",
        ]
    return "\n".join(lines) + "\n"


def _archive(ctx, folder: Path, name: str) -> str:
    """An archive of the inputs of a run (not its outputs, which can be large)."""
    target = ctx.path(f"{name}_openradioss_inputs.zip")
    keep = (
        f"{name}_0000.rad",
        f"{name}_0001.rad",
        f"{name}_mesh.npz",
        "morphogen_radioss.json",
        "run_openradioss.sh",
        "run_openradioss.bat",
        "README.md",
    )
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in keep:
            if (folder / file).is_file():
                zf.write(folder / file, file)
    return ctx.url(target.name)


#: morphoGen's Voigt components of a normal and of a shear loading
_NORMAL = ("11", "22", "33")
_SHEAR = {frozenset((0, 1)): "12", frozenset((1, 2)): "23", frozenset((0, 2)): "31"}


def _report(ctx, result, *, title: str, extra: dict, video: bool = False) -> dict:
    """The page of the results of a run: the summary (MPa, J, ms, MJ/m³, J/g), the curves
    and energies, their figures, the frames for the 3D view (its steps), a video if
    asked."""
    from morphogen.dynamics import UnitSystem, summary, write_frames

    m = result.manifest
    units = UnitSystem(*m["units"])
    to_mpa = units.si("stress") / 1e6
    to_j = units.si("energy")
    to_ms = units.si("time") * 1e3
    values = dict(extra)
    s = summary(result)
    labels = {
        "end time": ("end time (ms)", to_ms),
        "stable time step (estimate)": ("stable time step, estimate (µs)", to_ms * 1e3),
        "mass": ("mass (g)", units.si("mass") * 1e3),
        "final stress": ("final stress (MPa)", to_mpa),
        "peak stress": ("peak stress (MPa)", to_mpa),
        "plateau stress (20-40 %)": ("plateau stress, 20-40 % (MPa)", to_mpa),
        "absorbed energy per volume": ("absorbed energy per volume (MJ/m³)", to_mpa),
        "absorbed energy per mass": (
            "absorbed energy per mass (J/g)",
            units.si("energy") / units.si("mass") * 1e-3,
        ),
        "peak force on the wall": ("peak force on the wall (N)", units.si("force")),
        "internal energy at the end": ("internal energy at the end (J)", to_j),
        "kinetic energy at the end": ("kinetic energy at the end (J)", to_j),
        "hourglass energy at the end": ("hourglass energy at the end (J)", to_j),
        "initial kinetic energy": ("initial kinetic energy (J)", to_j),
        "peak force": ("peak force on the support (N)", units.si("force")),
        "time of the peak": ("time of the peak (ms)", to_ms),
        "impulse": ("impulse (N·s)", units.si("force") * units.si("time")),
        "largest stroke": ("largest stroke (mm)", units.si("length") * 1e3),
        "time in contact": ("time in contact (ms)", to_ms),
        "rebound speed": ("rebound speed (m/s)", units.si("velocity")),
        "absorbed energy": ("absorbed energy (J)", to_j),
        "peak force on the support": ("peak force on the support (N)", units.si("force")),
    }
    for side in ("loaded face", "back face"):
        for name in (f"largest deflection, {side}", f"final deflection, {side}"):
            labels[name] = (f"{name} (mm)", units.si("length") * 1e3)
        labels[f"largest speed, {side}"] = (f"largest speed, {side} (m/s)", units.si("velocity"))
    for name in ("largest shortening", "final shortening"):
        labels[name] = (f"{name} between the faces (mm)", units.si("length") * 1e3)
    for key, value in s.items():
        label, factor = labels.get(key, (key, None))
        values[label] = value * factor if factor is not None and isinstance(value, float) else value
    values["forces from"] = result.source
    for note in result.warnings:
        warnings.warn(note, stacklevel=2)
    # the frames in a folder of their own, the last one beside the files for the 3D view
    frames = write_frames(result, ctx.path("frames"))
    if frames:
        shutil.copyfile(frames[-1], ctx.path("final_state.vtu"))
        steps = []  # the frames written (those with elements left), at their times
        for path in frames:
            t = result.frames[int(path.stem.rsplit("_", 1)[1]) - 1].time * to_ms
            steps.append(
                {"file": f"frames/{path.name}", "time": float(t), "label": f"t = {t:.3g} ms"}
            )
        ctx.steps("frames", steps)
    c = result.curves
    tables = []
    if c:
        columns = {}
        for key, value in c.items():
            if key == "time":
                columns["time (ms)"] = np.asarray(value) * to_ms
            elif key.startswith("stress"):
                columns[f"{key} (MPa)"] = np.asarray(value) * to_mpa
            elif key.startswith("force"):
                columns[f"{key} (N)"] = np.asarray(value) * units.si("force")
            elif key.startswith(("displacement", "deflection", "shortening")):
                columns[f"{key} (mm)"] = np.asarray(value) * units.si("length") * 1e3
            elif key.startswith("speed"):
                columns[f"{key} (m/s)"] = np.asarray(value) * units.si("velocity")
            else:
                columns[key] = np.asarray(value)
        if "stress_upper" in c:  # morphoGen's components, for the Comparisons tab
            axis, drive = int(m["axis"]), int(m["driven"])
            comp = _NORMAL[axis] if axis == drive else _SHEAR[frozenset((axis, drive))]
            sign = float(m["sign"])
            columns[f"E{comp}"] = sign * np.asarray(c["strain"])
            columns[f"S{comp}"] = sign * np.asarray(c["stress_upper"]) * to_mpa
            columns["time"] = np.asarray(c["time"]) * to_ms
        tables.append(
            _table(
                ctx,
                columns,
                "curves",
                "curves of the run (deflections along the blow and speeds of the middles of the "
                "faces)"
                if "deflection_front" in c
                else "curves of the run (nominal strain and stress "
                "of the faces; E and S in morphoGen's components, MPa)",
            )
        )
    if result.energies:
        columns = {
            ("time (ms)" if k == "time" else f"{k} (J)"): np.asarray(v)
            * (to_ms if k == "time" else to_j)
            for k, v in result.energies.items()
            if not k.startswith("momentum")
        }
        if len(columns) > 1:
            tables.append(_table(ctx, columns, "energies", "energies of the parts over time"))
    _figures(ctx, result, to_mpa, to_ms, to_j)
    if video:
        _video(ctx, result, to_mpa, to_ms)
    values["frames"] = len(frames)
    return {"title": title, "values": values, "tables": tables}


def _table(ctx, columns: dict, name: str, title: str) -> dict:
    """A table of curves written whole as .csv, every n-th row shown in the page."""
    from morphogen.io.tables import write_table

    path = write_table(ctx.path(f"{name}.csv"), columns)
    n = len(next(iter(columns.values())))
    rows = np.unique(np.linspace(0, n - 1, min(n, SHOWN_ROWS)).round().astype(int)) if n else []
    names = list(columns)
    from morphogen.gui.tools import _cell

    return {
        "title": title,
        "columns": names,
        "rows": [[_cell(float(columns[k][i])) for k in names] for i in rows],
        "count": n,
        "url": ctx.url(path.name),
    }


def _figures(ctx, result, to_mpa: float, to_ms: float, to_j: float) -> None:
    try:
        from matplotlib.figure import Figure
    except ImportError:
        warnings.warn("no figures without matplotlib: pip install 'morphogen[plot]'", stacklevel=2)
        return
    c = result.curves
    if result.manifest.get("striker") and c:
        from morphogen.dynamics import UnitSystem

        units = UnitSystem(*result.manifest["units"])
        _drop_figure(
            ctx,
            np.asarray(c["time"]) * to_ms,
            np.asarray(c["force_lower"]) * units.si("force"),
            -np.asarray(c["displacement"]) * units.si("length") * 1e3,
        )
    elif "deflection_front" in c:
        from morphogen.dynamics import UnitSystem

        units = UnitSystem(*result.manifest["units"])
        fig = Figure(figsize=(5.6, 3.9), layout="constrained")
        ax = fig.subplots()
        faces = (("front", "loaded face", "#2a78d6"), ("back", "back face", "#eb6834"))
        for side, label, colour in faces:
            ax.plot(
                np.asarray(c["time"]) * to_ms,
                np.asarray(c[f"deflection_{side}"]) * units.si("length") * 1e3,
                lw=1.6,
                color=colour,
                label=label,
            )
        ax.set_xlabel("time (ms)")
        ax.set_ylabel("deflection of the middle (mm)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False)
        ctx.figure(fig, "deflection", "deflection of the middles of both faces")
    elif "stress_upper" in c:
        fig = Figure(figsize=(5.6, 3.9), layout="constrained")
        ax = fig.subplots()
        strain = np.asarray(c["strain"])
        ax.plot(
            strain,
            np.asarray(c["stress_upper"]) * to_mpa,
            lw=1.8,
            color="#2a78d6",
            label="driven face",
        )
        ax.plot(
            strain,
            np.asarray(c["stress_lower"]) * to_mpa,
            lw=1.2,
            ls="--",
            color="#eb6834",
            label="held face",
        )
        kind = result.manifest["loading"]["kind"]
        ax.set_xlabel("nominal shear strain" if kind == "shear" else "nominal strain")
        ax.set_ylabel("nominal stress (MPa)")
        ax.set_title(
            f"{kind} at {result.manifest['loading'].get('strain_rate', 0):g} /s", fontsize=10
        )
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False)
        ctx.figure(fig, "stress_strain", "nominal stress–strain curves of the faces")
    elif "force_wall" in c:
        fig = Figure(figsize=(5.6, 3.9), layout="constrained")
        ax = fig.subplots()
        from morphogen.dynamics import UnitSystem

        units = UnitSystem(*result.manifest["units"])
        ax.plot(
            np.asarray(c["time"]) * to_ms,
            np.asarray(c["force_wall"]) * units.si("force"),
            lw=1.6,
            color="#2a78d6",
        )
        ax.set_xlabel("time (ms)")
        ax.set_ylabel("force on the wall (N)")
        ax.grid(alpha=0.3)
        ctx.figure(fig, "wall_force", "force on the wall (the change of the momentum)")
    e = result.energies
    shown = [k for k in ("internal", "kinetic", "hourglass") if k in e]
    if shown:
        fig = Figure(figsize=(5.6, 3.6), layout="constrained")
        ax = fig.subplots()
        colours = {"internal": "#2a78d6", "kinetic": "#eb6834", "hourglass": "#1baf7a"}
        for k in shown:
            ax.plot(
                np.asarray(e["time"]) * to_ms,
                np.asarray(e[k]) * to_j,
                lw=1.5,
                color=colours[k],
                label=k,
            )
        ax.set_xlabel("time (ms)")
        ax.set_ylabel("energy (J)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False)
        ctx.figure(fig, "energies", "energies of the parts")


def _drop_figure(ctx, times, force, stroke) -> None:
    """The force on the support (N) and the stroke of the striker (mm) of a drop over the
    time (ms)."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(5.6, 4.6), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True)
    top.plot(times, force, lw=1.6, color="#2a78d6")
    top.set_ylabel("force on the support (N)")
    bottom.plot(times, stroke, lw=1.6, color="#eb6834")
    bottom.set_ylabel("stroke (mm)")
    bottom.set_xlabel("time (ms)")
    for ax in (top, bottom):
        ax.grid(alpha=0.3)
    ctx.figure(fig, "drop", "force on the support and stroke of the striker")


def _video(ctx, result, to_mpa: float, to_ms: float) -> None:
    """The deformed morphology over time, coloured by its von Mises stress (VTK)."""
    if len(result.frames) < 2 or result.frames[0].displacement is None:
        return
    try:
        from morphogen.viz.video import history_frames, vtk_can_render

        if not vtk_can_render():
            return
        from morphogen.dynamics.results import display_mesh, frames_mesh

        mesh, owner = frames_mesh(result)
        follows = display_mesh(result.mesh)[3]
        fields = None
        if all("von_mises" in f.cells for f in result.frames):
            fields = [np.nan_to_num(f.cells["von_mises"][owner]) * to_mpa for f in result.frames]
        images = history_frames(
            mesh,
            [f.displacement[follows] for f in result.frames],
            fields,
            magnification=1.0,
            title="von Mises (MPa)" if fields is not None else "|u|",
            captions=[f"t = {f.time * to_ms:.3g} ms" for f in result.frames],
        )
        ctx.video(images, "deformation", "the morphology over time (von Mises stress)", mode="loop")
    except (ImportError, RuntimeError, ValueError) as exc:
        warnings.warn(f"no video of the run: {exc}", stacklevel=2)


@tool(
    "radioss_test",
    "dynamics",
    "Dynamic test (OpenRadioss)",
    "The crushing, tension, shear or impact of a morphology, the drop of a rigid striker on "
    "it or the blast of a charge, simulated by OpenRadioss: its "
    "mesh (voxels, conforming tetrahedra or shells for thin walls), the materials of its "
    "phases (elastic, "
    "viscoelastic, von Mises elastoplastic with a linear, Voce or viscous hardening, "
    "Johnson–Cook; failure by element deletion), the loaded faces held and driven at the "
    "strain rate after a smooth start (or the morphology thrown against a rigid wall), the self "
    "contact of its outer surface; its nominal stress–strain curves (both faces: their gap tells "
    "whether the test is quasi-static), energies, peak and plateau stresses, densification strain, "
    "absorbed energy per volume and mass, its fields over time in 3D (a video on demand). Without "
    "OpenRadioss here, the inputs and the scripts to run them elsewhere.",
    FIELDS,
    order=1,
    menu="OpenRadioss",
    groups=(
        ("Specimen", "source"),
        ("Materials", "materials"),
        ("Loading", "loading"),
        ("Solver and outputs", "frames", True),
    ),
)
def radioss_test(p: dict, ctx) -> dict:
    from morphogen import dynamics

    item = p["source"]
    micro = item.get("micro")
    if micro is None:
        raise ValueError(f"{item['title']}: no microstructure in this session")
    installation = None
    if p["run"]:  # before the mesh: say at once that OpenRadioss is missing
        try:
            installation = dynamics.find_openradioss(p.get("installation") or None)
        except FileNotFoundError as exc:
            raise ValueError(
                f"{exc} — or uncheck 'run OpenRadioss here' to write its inputs"
            ) from None
    materials = _materials(p, item)
    loading = _loading(p)
    model = (item.get("model") or {}).get("type") or getattr(micro, "kind", "") or "morphology"
    folder = ctx.path("openradioss")
    threads = int(p.get("threads") or THREADS)
    step = float(p["time_step"]) * 1e-6 if p.get("time_step") else None
    test = dynamics.explicit_test(
        micro,
        materials,
        loading,
        folder,
        mesh=p["mesh"],
        resolution=int(p.get("resolution") or 24),
        element_size=p.get("element_size"),
        order=int(p.get("order") or 1),
        units=dynamics.UnitSystem("Mg", "mm", "s"),
        length_scale=TO_MM[p["length_unit"]],
        name=p.get("name") or model,
        frames=int(p.get("frames") or 40),
        time_step=step,
        run=bool(p["run"]),
        threads=threads,
        mpi=int(p.get("mpi") or 1),
        installation=installation,
        progress=lambda f, message: ctx.progress(0.02 + 0.9 * f, message),
        phase_names={int(k): v for k, v in (item.get("phases") or {}).items()},
    )
    manifest = test.inputs.manifest
    name = test.inputs.name
    _scripts(folder, name, threads)
    readme = _readme(manifest, folder, bool(p["run"]))
    (folder / "README.md").write_text(readme, encoding="utf-8")
    shutil.copyfile(folder / "README.md", ctx.path("README.md"))
    archive = _archive(ctx, folder, name)
    extra = {"OpenRadioss": installation.version or str(installation.root)} if installation else {}
    if not p["run"]:
        values = {
            "nodes": manifest["n_nodes"],
            "elements": f"{manifest['n_elements']} {manifest['elements']}",
            "end time (ms)": manifest["end_time"] * 1e3,
            "stable time step, estimate (µs)": manifest["critical_time_step"] * 1e6,
            "cycles (estimate)": round(manifest["cycles"]),
            "mass (g)": manifest["mass"] * 1e6,
        }
        return {
            "title": f"OpenRadioss inputs of {model}",
            "values": values,
            "text": readme,
            "archive": archive,
        }
    extra["run time (s)"] = round(test.run.elapsed, 1)
    out = _report(ctx, test.result, title=f"Dynamic {loading.kind} of {model}", extra=extra,
                  video=bool(p["video"]))  # fmt: skip
    out.update(text=readme, archive=archive)
    return out


def _terms(text: str) -> list[tuple[float, float]]:
    """The terms ``g:τ`` of a relaxation, separated by commas or spaces, the times in ms."""
    out = []
    for word in str(text or "").replace(",", " ").split():
        g, _, tau = word.partition(":")
        try:
            out.append((float(g), float(tau) * 1e-3))
        except ValueError:
            raise ValueError(f"relaxation: terms g:τ (0.4:2, 0.3:50), got {word!r}") from None
    return out


@tool(
    "drop_estimate",
    "dynamics",
    "Drop test at once",
    "The impact of a rigid striker on a specimen, at once and without OpenRadioss: from the "
    "effective modulus of the specimen (that a homogenization gives), its height and its "
    "section, and the relaxation of its solid. Exact for a light specimen of one solid in "
    "small strains, whose walls do not touch: the force that it passes on, its impulse, the "
    "stroke, the time in contact and the rebound.",
    [
        Field("modulus", "float", 10.0, unit="MPa", label="effective modulus",
              doc="of the specimen along the drop, at once (its instantaneous one)"),
        Field("height", "float", 30.0, unit="mm", label="height of the specimen"),
        Field("area", "float", 1000.0, unit="mm²", label="section of the specimen"),
        Field("relaxation", "str", "", label="relaxation of the solid",
              doc="terms g:τ of its Prony series, shares of the instantaneous modulus and times "
              "in ms (0.4:2, 0.3:50); blank: elastic"),
        Field("mass", "float", 1.0, unit="kg", label="mass of the striker"),
        Field("speed", "float", 1.0, unit="m/s", label="speed of the impact"),
        Field("gravity", "float", 9.81, unit="m/s²", doc="0: the weight of the striker neglected"),
    ],
    order=4,
    menu="Estimates",
)  # fmt: skip
def drop_estimate_tool(p: dict, ctx) -> dict:
    from morphogen.dynamics import Striker, drop_estimate

    modulus, height, area = (float(p[k]) for k in ("modulus", "height", "area"))
    if not (modulus > 0 and height > 0 and area > 0):
        raise ValueError("a modulus, a height and a section > 0")
    stiffness = modulus * area / height * 1e3  # N/m
    striker = Striker(float(p["mass"]), float(p["speed"]), float(p.get("gravity") or 0.0))
    drop = drop_estimate(stiffness, striker, _terms(p.get("relaxation")))
    ms, mm = 1e3, 1e3
    values = {
        "stiffness (N/mm)": stiffness * 1e-3,
        "peak force (N)": drop.peak_force,
        "time of the peak (ms)": drop.peak_time * ms,
        "peak stress (MPa)": drop.peak_force / area,
        "impulse (N·s)": float(drop.impulse),
        "impulse / momentum": float(drop.impulse) / striker.momentum,
        "largest stroke (mm)": drop.max_stroke * mm,
        "largest nominal strain": drop.max_stroke * mm / height,
        "time in contact (ms)": drop.contact_time * ms if drop.rebounds else "the striker stays",
        "rebound speed (m/s)": drop.rebound_speed,
        "restitution": drop.restitution,
        "absorbed energy / impact energy": drop.absorbed_energy / striker.energy,
    }
    if drop.max_stroke * mm / height > 0.05:
        warnings.warn(
            "beyond some percents of strain, a cell softens, buckles or closes: the test "
            "with a model of the specimen (morphogen.dynamics.drop_test) or with OpenRadioss",
            stacklevel=2,
        )
    columns = {"time (ms)": drop.times * ms, "force (N)": drop.force,
               "stroke (mm)": drop.stroke * mm, "speed (m/s)": drop.speed}  # fmt: skip
    try:
        _drop_figure(ctx, *(columns[k] for k in ("time (ms)", "force (N)", "stroke (mm)")))
    except ImportError:
        warnings.warn("no figures without matplotlib: pip install 'morphogen[plot]'", stacklevel=2)
    return {"title": "Drop test at once", "values": values,
            "tables": [_table(ctx, columns, "drop", "the drop over time")]}  # fmt: skip


def _panel_core(p: dict, strength: float, density: float):
    """The core of a Blast on a panel, from its fields."""
    from morphogen.dynamics import Core

    if p["core"] == "none":
        return None
    if p["core"] == "given":
        return Core(float(p["core_density"]), float(p["core_crushing"]) * 1e6,
                    float(p["core_along"]) * 1e6, float(p["densification"]))  # fmt: skip
    return Core.estimate(p["core"], float(p["relative_density"]), strength, density,
                         float(p["yield_strain"]) / 100.0)  # fmt: skip


@tool(
    "panel_blast",
    "dynamics",
    "Blast on a panel",
    "A clamped panel, solid or sandwich, under the blast of a charge or an impulse, at once and "
    "without OpenRadioss: the front face set in motion, the core crushed, then the panel that "
    "bends and stretches until it stops. The deflection of its faces, the compression of its "
    "core and the energy that each part takes, by the strengths of the faces and the core "
    "(those of common cores estimated; those of a cell by a limit analysis or a crushing "
    "test). The elastic deflection and the tearing of the faces are not in it.",
    [
        Field("blow", "choice", "charge", label="blow",
              choices=(("charge", "a charge of TNT"), ("impulse", "a uniform impulse"))),
        Field("charge", "float", 0.1, unit="kg", label="mass of TNT", when={"blow": "charge"}),
        Field("distance", "float", 120.0, unit="mm", label="distance of its centre",
              when={"blow": "charge"}),
        Field("burst", "choice", "air", label="burst", when={"blow": "charge"},
              choices=(("air", "in the air, a sphere"), ("ground", "on the ground, a hemisphere"))),
        Field("impulse", "float", 1000.0, unit="Pa·s", label="impulse per unit area",
              when={"blow": "impulse"}),
        Field("outline", "choice", "rectangle", label="outline of the panel",
              choices=(("rectangle", "rectangle"), ("circle", "disc"),
                       ("strip", "long strip, held along two sides"))),
        Field("width", "float", 285.0, unit="mm", label="width or diameter",
              doc="between the clamped edges"),
        Field("length", "float", 285.0, unit="mm", label="length", when={"outline": "rectangle"}),
        Field("front", "float", 2.0, unit="mm", label="front face, or solid plate",
              doc="thickness of the face that takes the blow"),
        Field("back", "float", 2.0, unit="mm", label="back face",
              doc="thickness (not used by a solid plate)"),
        Field("strength", "float", 140.0, unit="MPa", label="strength of the faces",
              doc="their plastic flow stress at some per cent of strain"),
        Field("density", "float", 2700.0, unit="kg/m³", label="density of their solid"),
        Field("core", "choice", "square_honeycomb", label="core", choices=(
            ("none", "none: a solid plate"),
            ("square_honeycomb", "square honeycomb, its cells across the panel"),
            ("hexagonal_honeycomb", "hexagonal honeycomb, its cells across the panel"),
            ("corrugated", "corrugated, or diamond cells along the span"),
            ("pyramidal", "pyramidal struts"),
            ("foam", "foam"),
            ("ideal", "the best of its density"),
            ("given", "its strengths given"),
        )),
        Field("core_thickness", "float", 30.0, unit="mm", label="thickness of the core",
              doc="(not used by a solid plate)"),
        Field("relative_density", "float", 0.1, label="relative density of the core",
              doc="of a core estimated, of the solid of the faces"),
        Field("yield_strain", "float", 0.2, unit="%", label="yield strain of its solid",
              doc="of a core estimated: slender walls buckle before they yield"),
        Field("core_density", "float", 270.0, unit="kg/m³", label="density of the core",
              when={"core": "given"}),
        Field("core_crushing", "float", 2.0, unit="MPa", label="its crushing stress",
              when={"core": "given"}),
        Field("core_along", "float", 0.0, unit="MPa", label="its strength along the span",
              when={"core": "given"}),
        Field("densification", "float", 0.6, label="its densification strain",
              when={"core": "given"}),
    ],
    order=5,
    menu="Estimates",
)  # fmt: skip
def panel_blast(p: dict, ctx) -> dict:
    from morphogen.dynamics import BlastWave, ClampedPanel, blow_of, panel_response

    mm = 1e-3
    strength, density = float(p["strength"]) * 1e6, float(p["density"])
    core = _panel_core(p, strength, density)
    size = (0.5 * float(p["width"]) * mm,)
    if p["outline"] == "rectangle":
        size = (*size, 0.5 * float(p["length"]) * mm)
    faces = (float(p["front"]) * mm,)
    if core is not None:
        faces = (*faces, float(p["back"]) * mm)
    panel = ClampedPanel(p["outline"], size, faces, strength, density, core,
                         0.0 if core is None else float(p["core_thickness"]) * mm)  # fmt: skip
    values: dict = {}
    tables = []
    if p["blow"] == "charge":
        wave = BlastWave(float(p["charge"]), float(p["distance"]) * mm, p["burst"])
        impulse, centre = blow_of(wave, panel)
        values["scaled distance (m/kg^(1/3))"] = wave.scaled_distance
        values["reflected pressure in the middle (MPa)"] = wave.reflected_pressure / 1e6
        values["impulse in the middle (Pa·s)"] = centre
        values["uniform impulse of the same effect (Pa·s)"] = impulse
        values["time of arrival (ms)"] = wave.arrival * 1e3
        rows = wave.pulse().table()
        pulse = {
            "time after the arrival (ms)": rows[:, 0] * 1e3,
            "pressure (MPa)": rows[:, 1] / 1e6,
        }
        tables.append(_table(ctx, pulse, "pulse", "the pressure in the middle"))
    else:
        impulse, centre = float(p["impulse"]), None
    found = panel_response(panel, impulse, centre=centre)
    values["deflection of the back face (mm)"] = found.back / mm
    if core is not None:
        values["deflection of the front face (mm)"] = found.front / mm
        values["compression of the core (mm)"] = (found.front - found.back) / mm
        values["compression of the core (strain)"] = found.core.strain
        values["time of the crushing (ms)"] = found.times[0] * 1e3
    values["deflection by the bounds of the yield locus (mm)"] = (
        f"{found.bounds[0] / mm:.3g} to {found.bounds[1] / mm:.3g}"
    )
    values["time of the bending (ms)"] = found.times[1] * 1e3
    values["velocity of the front face (m/s)"] = found.velocities[0]
    values["velocity of the panel (m/s)"] = found.velocities[1]
    values["mean plastic strain"] = found.stretch
    total = sum(found.energy.values())
    unit = "J/m" if p["outline"] == "strip" else "J"
    values[f"energy of the blow ({unit})"] = total
    if core is not None:
        for name, value in found.energy.items():
            values[f"share of the energy, {name} (%)"] = 100.0 * value / total
    values["areal mass (kg/m²)"] = panel.areal_mass
    for note in found.notes:
        warnings.warn(note, stacklevel=2)
    return {"title": "Blast on a panel", "values": values, "tables": tables}


@tool(
    "radioss_results",
    "dynamics",
    "OpenRadioss results",
    "The results of a run of OpenRadioss made elsewhere (a cluster, the scripts of a Dynamic "
    "test): the folder of its inputs written by morphoGen, with its animations and time "
    "history, converted here when they are not (anim_to_vtk, th_to_csv of the installation "
    "found); its curves, energies, summary and frames in 3D, as a Dynamic test shows them.",
    [
        Field(
            "directory",
            "str",
            required=True,
            label="folder of the run",
            doc="the folder with morphogen_radioss.json, the inputs and the outputs",
            browse="folder",
        ),
        Field("convert", "bool", True, label="convert the outputs", doc="with OpenRadioss's tools"),
        Field("video", "bool", False, doc="a video of the run (VTK); the export makes it too"),
        Field(
            "installation",
            "str",
            "",
            label="folder of OpenRadioss",
            browse="folder",
            doc="blank: found as for a Dynamic test",
        ),
    ],
    order=2,
    menu="OpenRadioss",
)
def radioss_results(p: dict, ctx) -> dict:
    from morphogen import dynamics
    from morphogen.io.radioss import read_manifest

    folder = Path(str(p["directory"]).strip().strip('"')).expanduser()
    manifest = read_manifest(folder)
    if p["convert"]:
        try:
            install = dynamics.find_openradioss(p.get("installation") or None)
        except FileNotFoundError as exc:
            warnings.warn(f"outputs not converted: {exc}", stacklevel=1)
        else:
            run = dynamics.RadiossRun(folder, manifest["name"], [], None, {})
            dynamics.convert_outputs(run, install, progress=ctx.progress)
            for note in run.warnings:
                warnings.warn(note, stacklevel=1)
    result = dynamics.read_explicit_run(folder)
    if not result.curves and not result.frames:
        raise ValueError(
            f"no results in {folder}: run its inputs first ({manifest['name']}_0000.rad)"
        )
    return _report(
        ctx,
        result,
        title=f"OpenRadioss results of {manifest['title']}",
        extra={"folder": str(folder)},
        video=bool(p["video"]),
    )


@tool(
    "radioss_install",
    "dynamics",
    "OpenRadioss installation",
    "The installation of OpenRadioss that the Dynamic tests run: the one found (its "
    "folder, executables and release), or a release downloaded from GitHub (the latest, or "
    "a tag) and unpacked into a folder (~/morphogen/openradioss by default), which the "
    "tests then find. Releases are published for Linux and Windows; elsewhere build "
    "OpenRadioss from its sources and set OPENRADIOSS_PATH. OpenRadioss is free software "
    "(AGPL-3.0) of the OpenRadioss project, run as a separate program.",
    [
        Field(
            "action",
            "choice",
            "check",
            choices=(
                ("check", "show the installation found"),
                ("install", "download and install a release from GitHub"),
            ),
        ),
        Field(
            "target",
            "str",
            "",
            label="folder",
            when={"action": "install"},
            browse="folder",
            doc="blank: ~/morphogen/openradioss (replaced)",
        ),
        Field(
            "tag",
            "str",
            "",
            label="release",
            when={"action": "install"},
            doc="the tag of a release (blank: the latest)",
        ),
        Field(
            "installation",
            "str",
            "",
            label="folder of OpenRadioss",
            when={"action": "check"},
            browse="folder",
            doc="blank: OPENRADIOSS_PATH, ~/morphogen/openradioss or the PATH",
        ),
    ],
    order=3,
    menu="OpenRadioss",
)
def radioss_install(p: dict, ctx) -> dict:
    from morphogen import dynamics

    if p["action"] == "install":
        install = dynamics.install_openradioss(
            p.get("target") or None, tag=p.get("tag") or None, progress=ctx.progress
        )
        title = f"OpenRadioss {install.version or ''} installed"
    else:
        try:
            install = dynamics.find_openradioss(p.get("installation") or None)
        except FileNotFoundError as exc:
            raise ValueError(str(exc)) from None
        title = "OpenRadioss found"
    return {"title": title, "values": install.describe()}
