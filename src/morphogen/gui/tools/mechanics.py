"""The tools of the tab Mechanics on a morphology: its nonlinear homogenization along a
macroscopic loading path, by finite elements on the conforming mesh of its level set or by
FFT on its voxels, in small or finite strains (the periodic element: the
macroscopic components prescribed as stresses are unknowns); its reduced model by the
nonuniform transformation field analysis (NTFA; Michel & Suquet 2003, 2004) against the
full field; a material point of a behaviour along a loading path, to calibrate its law;
the identification of a behaviour on runs of the workspace or the points of a test; the
macroscopic law of a morphology; and the linear tensors of a morphology (stiffness, thermal
expansion, conductivity), with its crystals. The plates are in
:mod:`~morphogen.gui.tools.plates`, the frames of beams in
:mod:`~morphogen.gui.tools.frames`."""

from __future__ import annotations

import json
import time
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from morphogen._utils import write_yaml
from morphogen.gui.tools import Field, elastic_tables, given, tab, tool
from morphogen.gui.tools._mechanics import (
    BEHAVIOURS_FIELD,
    CLEAVAGE_PLANES,
    COMPONENTS,
    CRYSTALS,
    KEPT,
    MISES,
    PLASTIC,
    SHADES,
    STEM,
    _at_times,
    _behaviour,
    _behaviour_fields,
    _check_voxels,
    _comparison_figure,
    _device_field,
    _driven,
    _elastic,
    _elasticity_tables,
    _extra,
    _json,
    _kept_field,
    _materials,
    _path,
    _path_fields,
    _phase_figure,
    _plastic_fields,
    _point_figure,
    _reference,
    _register,
    _relative_error,
    _steps_written,
    _young_figure,
)
from morphogen.homogenization.behaviours import HILL_COMPONENTS

tab(
    "mechanics",
    "Mechanics",
    "The mechanics of a morphology of the workspace: its macroscopic response along a "
    "loading path (strain, stress or mixed components over time; finite elements or FFT, "
    "small or finite strains) with the fields of its steps, the reduced model of the "
    "nonuniform transformation field analysis (NTFA) against the full field, a material "
    "point to calibrate a behaviour, the identification of a behaviour on runs of the "
    "workspace or the points of a test, the macroscopic law of a morphology in one go (its "
    "tensions and shears, a von Mises or Hill law identified on them), the linear tensors "
    "of the morphology, and the stiffness of a fibre network or an open foam as a frame of "
    "beams.",
    order=40,
)


# -- the loading path of a morphology --------------------------------------------------------

FIELDS_SHOWN = (
    ("von_mises", "von Mises stress"),
    ("p", "cumulated plastic strain p"),
    ("displacement", "displacement (norm)"),
    *((f"stress_{c}", f"stress {c}") for c in COMPONENTS),
    *((f"strain_{c}", f"strain {c}") for c in COMPONENTS),
    *((f"plastic_strain_{c}", f"plastic strain {c}") for c in COMPONENTS),
)

CMAPS = ("viridis", "plasma", "inferno", "magma", "cividis", "turbo", "coolwarm", "RdBu_r", "jet")

#: The fields of the interfaces that debond, for the video of a path
INTERFACE_FIELDS = (
    ("interface_damage", "damage of the interfaces (those that debond)"),
    ("interface_opening", "opening of the interfaces (those that debond)"),
)

#: The fields of the crystals that twin or cleave
CRYSTAL_FIELDS = (
    ("twin_fraction", "twinned fraction (crystals that twin)"),
    ("twin_reoriented", "turned lattices (the share of the points that their twins turned)"),
    ("twin_misorientation", "disorientation of the twins (lattices that their twins turn)"),
    ("cleavage_damage", "damage of the cleavage planes (crystals that cleave)"),
    ("cleavage_opening", "opening of the cleavage planes (crystals that cleave)"),
    ("cleavage_microdamage", "microdamage of the cleavage planes (planes with a damage band)"),
)

FATIGUE = (
    ("none", "none"),
    ("crossland", "Crossland: amplitude of sqrt(J2), largest hydrostatic stress"),
    ("sines", "Sines: amplitude of sqrt(J2), mean hydrostatic stress"),
    ("dang_van", "Dang Van: shear and hydrostatic stress at each time of the cycle"),
    ("findley", "Findley: critical plane (shear amplitude and largest normal stress)"),
    ("matake", "Matake: plane of the largest shear amplitude"),
)

JUDGED = {"fatigue": ["crossland", "sines", "dang_van", "findley", "matake"]}

DEBOND = {"method": "fe", "interfaces": True}


def _interfaces(p: dict, edge: float) -> dict | None:
    """The interfaces that debond along the path of the form (``homogenization.nonlinear.
    interfaces``), or None: a bilinear law of their strength and fracture energy (blank:
    that of an opening at failure of 2 % of the edge of the domain), Coulomb friction of
    the lips that close, a viscous regularization."""
    if not p.get("interfaces"):
        return None
    strength = p["interface_strength"]
    if not strength or not strength > 0:
        raise ValueError("strength of the interfaces: a positive stress")
    energy = p["interface_energy"]
    if energy is None:
        energy = 0.01 * strength * edge
    if not energy > 0:
        raise ValueError("fracture energy of the interfaces: positive")
    out = {"normal_strength": strength, "mode_I": energy}
    for key, name in (("friction", "interface_friction"), ("viscosity", "interface_viscosity")):
        value = p.get(name) or 0.0
        if value < 0:
            raise ValueError(f"{key} of the interfaces: 0 or more")
        if value:
            out[key] = value
    if p["interface_faces"] != "phases":
        out["faces"] = p["interface_faces"]
    return out


def _fatigue(p: dict) -> dict | None:
    """The fatigue of the points along the path of the form (``homogenization.fatigue``),
    or None: a criterion and its two fatigue limits, the times of the cycle."""
    kind = p.get("fatigue") or "none"
    if kind == "none":
        return None
    names = {"bending": "fatigue_bending", "torsion": "fatigue_torsion",
             "repeated": "fatigue_repeated"}  # fmt: skip
    limits = ("torsion", "repeated") if kind == "sines" else ("bending", "torsion")
    out: dict = {"criterion": kind}
    for key in limits:
        value = p.get(names[key])
        if not value or not value > 0:
            raise ValueError(f"fatigue limit ({key}): a positive stress")
        out[key] = value
    if p.get("fatigue_cycle"):
        out["cycle"] = [float(v) for v in p["fatigue_cycle"]]
    return out


BEREMIN = {"beremin": True}

#: The stress that drives the cleavage of a point, in the criterion of Beremin
DRIVING = (
    ("principal", "the largest principal stress"),
    *((c[0], f"the normal stress of the planes {c[1]}") for c in CLEAVAGE_PLANES[1:]),
)


def _beremin(p: dict) -> dict | None:
    """The criterion of cleavage of Beremin along the path of the form
    (``homogenization.beremin``), or None."""
    if not p.get("beremin"):
        return None
    out = {}
    for key, label in (("modulus", "modulus of Weibull"), ("scale", "scale of the stresses"),
                       ("volume", "reference volume")):  # fmt: skip
        value = p.get(f"beremin_{key}")
        if not value or not value > 0:
            raise ValueError(f"cleavage (Beremin): {label}, a positive number")
        out[key] = value
    if (p.get("beremin_stress") or "principal") != "principal":
        out["planes"] = p["beremin_stress"]
        if p.get("c_over_a") is not None:
            out["c_over_a"] = p["c_over_a"]
    if p.get("beremin_plastic") is not None:
        out["plastic"] = p["beremin_plastic"]
    return out


def _beremin_figure(res, found, title: str = ""):
    """The probability of cleavage along a path (the criterion of Beremin) and its Weibull
    stress, against the strain that the path drives."""
    from matplotlib.figure import Figure

    strain, _, e_name, _, i = _driven(res)
    x = strain[-found.times.size :, i]
    fig = Figure(figsize=(5.4, 3.6), layout="constrained")
    ax = fig.add_subplot()
    ax.plot(x, found.probability, "-o", ms=3, color="#b2182b")
    ax.set_xlabel(f"{e_name}{COMPONENTS[i]}")
    ax.set_ylabel("probability of cleavage", color="#b2182b")
    ax.set_ylim(-0.02, 1.02)
    other = ax.twinx()
    other.plot(x, found.weibull, "--", color="#2166ac")
    other.set_ylabel("Weibull stress", color="#2166ac")
    if title:
        ax.set_title(title, fontsize=9)
    return fig


def _fatigue_figure(cycle, title: str = ""):
    """The share of the volume of the points judged above each utilization of a cycle
    (:class:`~morphogen.homogenization.fatigue.FatigueResult`): the points beyond their
    fatigue limit are right of 1."""
    from matplotlib.figure import Figure

    judged = np.isfinite(cycle.utilization)
    values = cycle.utilization[judged]
    weights = np.ones(values.shape) if cycle.weights is None else cycle.weights[judged]
    order = np.argsort(values)
    above = 1.0 - np.cumsum(weights[order]) / weights.sum()
    fig = Figure(figsize=(5.2, 3.6), layout="constrained")
    ax = fig.add_subplot()
    ax.step(values[order], np.clip(above, 0.0, 1.0), where="post", color="#2166ac")
    ax.axvline(1.0, color="#b2182b", lw=1.0, ls="--", label="fatigue limit")
    ax.set_xlabel("utilization (equivalent stress / limit)")
    ax.set_ylabel("share of the volume above")
    ax.set_xlim(0.0, max(1.05, 1.05 * float(values.max())))
    ax.set_ylim(0.0, 1.0)
    ax.legend(frameon=False)
    if title:
        ax.set_title(title, fontsize=9)
    return fig


@tool(
    "path",
    "mechanics",
    "Loading path of a morphology",
    "The macroscopic response of a morphology along a loading path (nonlinear "
    "homogenization): finite elements on the conforming mesh of its level set (periodic or "
    "kinematic conditions) or FFT on its voxels (periodic), in small or finite strains; the "
    "macroscopic components prescribed as stresses are unknowns (the periodic element of "
    "Z-set). On the mesh, the interfaces of the phases (or of the grains) may debond: "
    "cohesive zones that open, break and rub. A fatigue criterion judges the points along "
    "the cycle of the path (utilization, factor of safety), and the criterion of Beremin "
    "gives the probability of cleavage along it. The curves (macroscopic and "
    "mean of each phase), the values at the end, and the fields of the steps, drawn in the "
    "page in 3D (any field, any step; no other program needed) and written as files; a "
    "video of a field along the path on demand (here, or later in Export); the result "
    "joins the workspace as a simulation, with the configuration that runs it again.",
    [
        Field("source", "item", label="morphology", required=True),
        Field(
            "materials",
            "materials",
            of="source",
            doc="elastic constants of the phases (the unit of the stresses), or voids",
        ),
        Field(
            "phase",
            "int",
            label="phase of the behaviour",
            doc="blank: the first phase that is not a void (the matrix, the solid, the grains)",
        ),
        *_behaviour_fields("of that phase; the other phases are elastic, or voids"),
        BEHAVIOURS_FIELD,
        *_path_fields("tension"),
        Field(
            "method",
            "choice",
            "fe",
            choices=(
                ("fe", "finite elements on the conforming mesh of its geometry"),
                ("fft", "FFT on its voxels (periodic; B-bar or full integration)"),
            ),
        ),
        Field("voxels", "int", 16, label="voxels per edge", when={"method": "fft"}),
        Field(
            "integration",
            "choice",
            "bbar",
            when={"method": "fft"},
            choices=(
                ("bbar", "B-bar (F-bar in finite strains): no locking under plastic flow"),
                ("full", "full: 8 Gauss points per voxel (locks under isochoric flow)"),
            ),
        ),
        _device_field(when={"method": "fft"}),
        Field(
            "element_size",
            "float",
            unit="length",
            when={"method": "fe"},
            doc="largest edge of the elements (blank: 1/4 of the edge of the domain)",
        ),
        Field(
            "order",
            "choice",
            "2",
            label="elements",
            when={"method": "fe"},
            choices=(
                ("2", "10-node tetrahedra (accurate plastic flow)"),
                ("1", "4-node tetrahedra (fast; they lock under isochoric plastic flow)"),
            ),
        ),
        Field(
            "fe_integration",
            "choice",
            "full",
            label="integration",
            when={"method": "fe"},
            choices=(
                ("full", "full: every point of the elements"),
                (
                    "bbar",
                    "B-bar (F-bar in finite strains): the volume change of each 10-node "
                    "element as its mean, for nearly incompressible phases (elastomers)",
                ),
            ),
        ),
        Field(
            "bc",
            "choice",
            "periodic",
            label="boundary conditions",
            when={"method": "fe"},
            choices=(("periodic", "periodic"), ("kubc", "kinematic (u = E x on the boundary)")),
        ),
        Field(
            "kinematics",
            "choice",
            "small",
            choices=(
                ("small", "small strains"),
                ("finite", "finite strains (total Lagrangian; nominal and true measures)"),
            ),
        ),
        Field(
            "tolerance",
            "float",
            1e-6,
            label="Newton tolerance",
            doc="relative residual of the equilibrium and of the macroscopic stress",
        ),
        Field(
            "interfaces",
            "bool",
            False,
            label="the interfaces debond",
            when={"method": "fe"},
            doc="cohesive zones between the phases of the mesh (finite elements, every "
            "phase meshed): they open, soften and break, close again and rub along the path",
        ),
        Field(
            "interface_faces",
            "choice",
            "phases",
            label="interfaces",
            when=DEBOND,
            choices=(
                ("phases", "between the phases"),
                ("grains", "between the grains of a tessellation (and the phases)"),
            ),
        ),
        Field(
            "interface_strength",
            "float",
            0.002,
            label="strength of the interfaces",
            unit="stress",
            when=DEBOND,
            doc="the normal traction at which they start to soften (the same in shear)",
        ),
        Field(
            "interface_energy",
            "float",
            label="fracture energy of the interfaces",
            when=DEBOND,
            doc="per unit area (stress x length); blank: that of an opening at failure of "
            "2 % of the edge of the domain",
        ),
        Field(
            "interface_friction",
            "float",
            0.0,
            label="friction of the interfaces",
            when=DEBOND,
            doc="Coulomb coefficient of the lips that close again",
        ),
        Field(
            "interface_viscosity",
            "float",
            0.0,
            label="viscosity of the interfaces",
            unit="time",
            when=DEBOND,
            doc="a viscous regularization (0: none): the interfaces that break at once (a "
            "snap-back of the response) pass with a time of a few percent of the path",
        ),
        Field(
            "fatigue",
            "choice",
            "none",
            label="fatigue criterion",
            choices=FATIGUE,
            doc="high-cycle fatigue of the points of the solid phases along the cycle of "
            "the path: the equivalent stress of the criterion over its limit (the "
            "utilization), the factor of safety and the share of the volume beyond",
        ),
        Field(
            "fatigue_bending",
            "float",
            label="fatigue limit in bending",
            unit="stress",
            when={"fatigue": ["crossland", "dang_van", "findley", "matake"]},
            doc="fully reversed bending or tension-compression (R = -1)",
        ),
        Field(
            "fatigue_torsion",
            "float",
            label="fatigue limit in torsion",
            unit="stress",
            when=JUDGED,
            doc="fully reversed torsion (R = -1)",
        ),
        Field(
            "fatigue_repeated",
            "float",
            label="fatigue limit in repeated bending",
            unit="stress",
            when={"fatigue": "sines"},
            doc="the amplitude at the limit of a bending from zero (R = 0)",
        ),
        Field(
            "fatigue_cycle",
            "floats",
            label="times of the cycle",
            when=JUDGED,
            doc="start, end (blank: the whole path); e.g. the last cycle of a path that "
            "repeats, once the response is stabilized",
        ),
        Field(
            "beremin",
            "bool",
            False,
            label="probability of cleavage (Beremin)",
            doc="the local approach: the Weibull stress of the points that have yielded and "
            "the probability that the weakest link has failed, at each step of the path",
        ),
        Field(
            "beremin_modulus",
            "float",
            22.0,
            label="modulus of Weibull m",
            when=BEREMIN,
        ),
        Field(
            "beremin_scale",
            "float",
            label="scale of the cleavage stresses σu",
            unit="stress",
            when=BEREMIN,
            doc="of the reference volume: 63 % of them fail at it",
        ),
        Field(
            "beremin_volume",
            "float",
            label="reference volume V0",
            when=BEREMIN,
            doc="in the unit of the domain cubed; divided by the number of such cells that "
            "a part holds under the same loading",
        ),
        Field(
            "beremin_stress",
            "choice",
            "principal",
            label="stress that drives the cleavage",
            choices=DRIVING,
            when=BEREMIN,
            doc="the planes of the crystals of the grains, with their orientations",
        ),
        Field(
            "beremin_plastic",
            "float",
            label="plastic strain of the plastic zone",
            when=BEREMIN,
            doc="the points count once their cumulated plastic strain has passed it "
            "(blank: every point counts)",
        ),
        Field(
            "fields",
            "choice",
            "steps",
            label="fields written",
            choices=(
                ("steps", "at every step"),
                ("segments", "at the end of each segment"),
                ("end", "at the end"),
            ),
        ),
        Field(
            "field",
            "choice",
            "von_mises",
            label="field shown",
            doc="the field drawn first in the 3D view of the result (the view offers every "
            "field of the steps), and that of the video",
            choices=(*FIELDS_SHOWN, *INTERFACE_FIELDS, *CRYSTAL_FIELDS),
        ),
        Field(
            "video",
            "bool",
            False,
            label="video of the field along the path",
            doc="3D views of the deformed mesh (VTK), sections of the voxels; written on "
            "demand only (Export makes it later from the fields of the steps)",
        ),
        Field("cmap", "choice", "viridis", label="colormap", choices=CMAPS),
        Field(
            "clim",
            "floats",
            label="colour range",
            doc="low, high (blank: the 0.5 and 99.5 percentiles of the field along the path, "
            "so that a few singular points do not take the whole range)",
        ),
    ],
    order=1,
    groups=(
        ("Morphology and materials", "source"),
        ("Behaviour", "behaviour"),
        ("Loading", "loading"),
        ("Solver", "method"),
        ("Interfaces", "interfaces", True),
        ("Fatigue", "fatigue", True),
        ("Cleavage", "beremin", True),
        ("Output", "fields", True),
    ),
    menu="Loading paths",
)
def loading_path(p: dict, ctx) -> dict:
    from morphogen import pipeline
    from morphogen.config import load_config
    from morphogen.gui.api import _video_format, item_seed
    from morphogen.homogenization import homogenize
    from morphogen.homogenization.materials import any_oriented
    from morphogen.io.tables import write_table
    from morphogen.viz.figures import path_figure

    source = p["source"]
    micro = source["micro"]
    materials, phase = _materials(p, source, ctx.folder)
    name, spec = _path(p)
    fe = p["method"] == "fe"
    bc = p["bc"] if fe else "periodic"
    edge = float(np.max(micro.domain.lengths))
    key = f"{name}.{bc}"
    fmt = _video_format()
    views: dict = {"figures": [{"of": key, "kind": "curves"}], "cmap": p["cmap"]}
    if p["video"]:
        video = {"of": key, "color": p["field"], "formats": [fmt]}
        video.update({"frames": 60, "fps": 20} if fe else {"fps": 6})
        views["videos"] = [video]
    nonlinear = {"tolerance": p["tolerance"], "kinematics": p["kinematics"]}
    nonlinear["integration"] = p["fe_integration"] if fe else p["integration"]
    debonding = _interfaces(p, edge) if fe else None
    if debonding:
        nonlinear["interfaces"] = debonding
    elif p["video"] and p["field"] in dict(INTERFACE_FIELDS):
        raise ValueError(
            f"field of the video: {p['field']} is a field of the interfaces that debond "
            "(finite elements, 'the interfaces debond')"
        )
    judged = _fatigue(p)
    if p["video"] and p["field"] in dict(CRYSTAL_FIELDS):
        crystal = materials[phase].get("crystal_plasticity") or {}
        needed = "twins" if p["field"].startswith("twin") else "cleavage"
        if needed not in crystal:
            raise ValueError(
                f"field of the video: {p['field']} is a field of the crystals with {needed} "
                "(behaviour: crystal plasticity)"
            )
        banded = "regularization" in (crystal.get("cleavage") or {})
        if p["field"] == "cleavage_microdamage" and not banded:
            raise ValueError(
                "field of the video: cleavage_microdamage is that of planes with a damage "
                "band (give the width of the damage band of the planes)"
            )
        turns = ("twin_reoriented", "twin_misorientation")
        if p["field"] in turns and "twin_reorientation" not in crystal:
            raise ValueError(
                f"field of the video: {p['field']} is that of lattices that their "
                "twins turn (give the twinned fraction that turns the lattice)"
            )
    model = source.get("model") or {"type": "tpms", "volume_fraction": 0.5}  # a stand-in
    data: dict = {
        "model": model,
        "domain": source.get("domain")
        or {"size": [float(v) for v in micro.domain.lengths], "periodic": True},
        "seed": item_seed(source, 1),
        "homogenization": {
            "materials": {k: _relative(v, ctx.folder) for k, v in materials.items()},
            "method": p["method"],
            "boundary_conditions": [bc],
            "properties": [],
            "paths": {name: spec},
            "nonlinear": nonlinear,
            "fields": True,
        },
        "outputs": {"directory": str(ctx.folder), "name": "sample", "tables": ["xlsx"]},
        "visualization": views,
    }
    if judged:
        data["homogenization"]["fatigue"] = judged
    weakest = _beremin(p)
    if weakest:
        data["homogenization"]["beremin"] = weakest
    if fe:
        size = given(p, "element_size", edge / 4)
        if not edge / 200 <= size <= edge:
            raise ValueError(f"element size: between {edge / 200:g} and {edge:g}")
        data["mesh"] = {"size": size, "order": int(p["order"])}
        data["outputs"]["conforming_mesh"] = ["vtu"]
    else:
        n = p["voxels"]
        if not 4 <= n <= 128:
            raise ValueError("voxels per edge: from 4 to 128 for the loading paths")
        data["voxels"] = {"shape": n}
        data["homogenization"]["device"] = p["device"]
    cfg = load_config(data, base_dir=ctx.folder)  # the errors of the form, before solving
    homog = cfg.homogenization
    path = homog.paths[name]
    ctx.progress(0.02, "conforming mesh" if fe else "voxels")
    mesh = image = grains = None
    info: dict = {}
    if fe:
        mesh, info = pipeline._conforming_mesh(micro, cfg)
        from morphogen import io

        io.save_mesh(mesh, ctx.folder / f"{STEM}_tet.vtu")
    else:
        _check_voxels(micro, cfg.voxels.shape, len(path.schedule()), "loading path on voxels")
        image = micro.voxelize(**cfg.voxels.kwargs())
        if any_oriented(homog.materials) and getattr(micro, "orientations", None) is not None:
            grains = (micro.labels(grid=image.grid()), micro.orientations)
        info = {"voxels": int(np.prod(image.shape))}
    sample = mesh if fe else image
    crystals = {} if grains is None else {"grains": grains[0], "orientations": grains[1]}
    started = time.perf_counter()
    ctx.progress(0.1, "loading path", until=0.85)
    results = homogenize(sample, homog.materials, **homog.options(), fields="steps", **crystals)
    res = results[key]
    solve_s = time.perf_counter() - started
    if homog.fatigue or homog.beremin:
        ctx.progress(0.85, "criteria of the points of the path")
    cycle, found = pipeline.path_criteria(res, homog, sample, grains)
    ctx.progress(0.86, "fields and figures")
    _steps_written(res, ctx.folder, name, bc, p["fields"])
    rows = res.rows()
    write_table(ctx.folder / f"{STEM}_{name}_{bc}.xlsx", rows)
    values = res.components()
    values.update(
        steps=res.n_steps,
        iterations=int(np.sum(res.iterations)),
        cuts=int(res.info.get("cuts", 0)),
        solve_s=round(solve_s, 2),
        **info,
    )
    record = {"realization": 0, "seed": item_seed(source, ""), **micro.summary()}
    record.update({f"{key}.{k}": v for k, v in res.components().items()}, **info)
    pipeline._write_results(ctx.folder, [record], [res.row()], 0, 1, cfg.outputs.tables)
    title = f"{name} of {source['title']}"
    ctx.figure(path_figure(res, title=title), f"{STEM}_{name}_{bc}_curves", "curves")
    if res.phases:
        names = source.get("phases") or {}
        ctx.figure(_phase_figure(res, names, title), "phases", "mean of each phase")
    if cycle is not None and np.isfinite(cycle.utilization).any():
        ctx.figure(_fatigue_figure(cycle, title), "fatigue", "fatigue of the cycle")
    if found is not None:
        ctx.figure(_beremin_figure(res, found, title), "beremin", "probability of cleavage")
    if p["video"]:
        from dataclasses import replace

        from morphogen.viz.workflow import visualize

        ctx.progress(0.9, "video")
        clim = _colour_range(res, p["field"], p.get("clim"))
        view = replace(cfg.visualization.videos[0], clim=clim)
        spec_video = replace(cfg.visualization, figures=[], videos=[view])
        if clim is not None:
            data["visualization"]["videos"][0]["clim"] = list(clim)
        try:
            if fe:  # VTK aborts the process when it cannot render: ask it first
                from morphogen.viz.video import NO_RENDERING, vtk_can_render

                if not vtk_can_render():
                    raise RuntimeError(NO_RENDERING)
            visualize(spec_video, STEM, ctx.folder, image=image, mesh=mesh, results={key: res})
        except (RuntimeError, ImportError, ValueError) as exc:
            import warnings

            warnings.warn(f"no video of the field: {exc}", stacklevel=1)
        _register(ctx, f"{STEM}_{name}_{bc}_*.{fmt}", "videos")
    ctx.table(rows, f"{STEM}_{name}_{bc}", f"curves of the path {name} ({bc})")
    _configuration(data, source, ctx.folder)
    elastic = {str(k): v for k, v in _elastic(source, p.get("materials")).items()}
    method = "conforming mesh (FE)" if fe else "voxels (FFT)"
    _, stress, _, s_name, i = _driven(res)
    item = ctx.session.add(
        ctx.key,
        "simulation",
        f"{name} of #{source['number']}, {'FE' if fe else 'FFT'}",
        origin="mechanics",
        source=source["key"],
        property=None,
        method=p["method"],
        values=values,
        materials=elastic,
        behaviours={str(k): v for k, v in materials.items()},
        path={"name": name, **path.to_dict()},
        kinematics=p["kinematics"],
        phases=source.get("phases"),
        thumbnail=source.get("thumbnail"),
        info={
            "path": name,
            "method": method,
            "behaviour": f"{p['behaviour']} (phase {phase})",
            f"{s_name}{COMPONENTS[i]} at the end": float(stress[-1, i]),
            "p at the end": float(res.plastic[-1]),
            **({"interfaces": "debonding"} if debonding else {}),
            **(
                {"fatigue": f"{judged['criterion']}, utilization {cycle.largest:.3g}"}
                if cycle is not None
                else {}
            ),
            **(
                {"cleavage (Beremin)": f"probability {float(found.probability[-1]):.3g}"}
                if found is not None
                else {}
            ),
        },
        files={"folder": ctx.url("")},
    )
    ctx.items.append(ctx.session.public(item))
    # the fields drawn in the page at once: those of the steps, in the 3D view
    return {"values": values, "fields3d": {"field": p["field"], "cmap": p["cmap"]}}


def _colour_range(res, field: str, given=None) -> tuple[float, float] | None:
    """The colour range of a field along a path: the one given (low, high), else its 0.5
    and 99.5 percentiles over the steps (zero below for fields that do not change sign);
    None when the field is uniform."""
    if given:
        if len(given) != 2 or not given[0] < given[1]:
            raise ValueError("colour range: low, high (low < high)")
        return float(given[0]), float(given[1])
    from morphogen.viz.workflow import field_values, path_fields

    values = np.concatenate(
        [np.ravel(field_values(path_fields(res.fields[t]), field)) for t in sorted(res.fields)]
    )
    values = values[np.isfinite(values)]
    if not values.size:
        return None
    lo, hi = (float(v) for v in np.percentile(values, [0.5, 99.5]))
    lo = 0.0 if values.min() >= 0.0 else lo
    return (lo, hi) if hi > lo else None


def _relative(spec, folder: Path):
    """A material of the configuration with the files of the folder by their names (the
    configuration is written beside them)."""
    if isinstance(spec, dict) and isinstance(spec.get("zmat"), dict):
        file = Path(str(spec["zmat"].get("file", "")))
        if file.parent == Path(folder):
            return {**spec, "zmat": {**spec["zmat"], "file": file.name}}
    return spec


def _configuration(data: dict, source: dict, folder: Path) -> None:
    """The configuration that runs the simulation again (``morphogen run``), when the
    morphology is the realization of a model."""
    if source.get("model") is None:
        return
    data = json.loads(json.dumps(data))
    data["outputs"] = {**data["outputs"], "directory": "simulation"}
    (folder / "configuration.yaml").write_text(write_yaml(data), encoding="utf-8")


# -- the reduced model of the NTFA ---------------------------------------------------------

TRAINING = (
    *((f"tension_{c}", f"tension {c}") for c in COMPONENTS[:3]),
    *((f"shear_{c}", f"shear {c}") for c in COMPONENTS[3:]),
)


@tool(
    "ntfa",
    "mechanics",
    "NTFA reduced model",
    "The reduced model of the nonuniform transformation field analysis (NTFA; Michel & "
    "Suquet 2003, 2004) of a morphology on its periodic voxels: the plastic strain of each "
    "von Mises phase sought on a few modes, the proper orthogonal decomposition of the "
    "plastic strain fields of full-field simulations along training paths; the reduced "
    "model then follows any path in milliseconds. Its responses against the full field "
    "along the training paths and along another path, with their gaps.",
    [
        Field("source", "item", label="morphology", required=True),
        Field(
            "materials",
            "materials",
            of="source",
            doc="elastic constants of the phases (the unit of the stresses), or voids",
        ),
        Field(
            "phase", "int", label="plastic phase", doc="blank: the first phase that is not a void"
        ),
        Field(
            "behaviour",
            "choice",
            "mises",
            choices=(("mises", "von Mises elasto-(visco)plasticity (Lemaitre-Chaboche)"), KEPT),
            doc="the NTFA reduces isotropic von Mises phases",
        ),
        _kept_field(),
        *_plastic_fields(MISES, MISES),
        BEHAVIOURS_FIELD,
        Field("voxels", "int", 16, label="voxels per edge", doc="of the periodic image"),
        _device_field(),
        Field("modes", "int", 6, label="modes per plastic phase"),
        Field(
            "training",
            "choices",
            ["tension_11", "shear_12"],
            choices=TRAINING,
            label="training paths",
            doc="a strain component to the amplitude, the other "
            "stresses free; their directions must span those of the paths followed",
        ),
        Field(
            "training_amplitude",
            "float",
            0.004,
            label="equivalent strain of the training",
            doc="the strain of the tensions, the engineering strain of the shears √3 times "
            "it (the same von Mises equivalent strain); the original NTFA stiffens as the "
            "plastic flow spreads: at a few times the yield strain, a few percent of the "
            "full field",
        ),
        Field("training_increments", "int", 8, label="increments of the training paths"),
        *_path_fields("cycle", prefix="test_", amplitude=0.003),
        Field(
            "compare",
            "bool",
            True,
            label="the full field along the path too",
            doc="the gap of the reduced model (one more full-field simulation)",
        ),
        Field("tolerance", "float", 1e-6, label="Newton tolerance of the full field"),
    ],
    order=3,
    groups=(
        ("Morphology and materials", "source"),
        ("Behaviour", "behaviour"),
        ("Training", "voxels"),
        ("Test path", "test_loading"),
    ),
    menu="Loading paths",
)
def ntfa(p: dict, ctx) -> dict:
    from morphogen.homogenization import NonlinearFFTProblem, train_ntfa
    from morphogen.homogenization.materials import materials_from_config
    from morphogen.homogenization.paths import LoadingPath

    source = p["source"]
    micro = source["micro"]
    if not micro.domain.periodic:
        raise ValueError("NTFA: a periodic morphology (the model is trained on periodic voxels)")
    configs, phase = _materials(p, source, ctx.folder)
    if p["behaviour"] == "workspace" and set(configs[phase]) - {"young", "poisson", "plasticity"}:
        raise ValueError(f"the NTFA reduces isotropic von Mises phases: {p['kept']['title']} "
                         "is not one")  # fmt: skip
    materials = materials_from_config(configs)
    n = p["voxels"]
    if not 4 <= n <= 64:
        raise ValueError("voxels per edge: from 4 to 64 for the NTFA")
    if not p["training"]:
        raise ValueError("training paths: at least one")
    a, steps = p["training_amplitude"], p["training_increments"]
    if not a or steps < 1:
        raise ValueError("training paths: a nonzero amplitude and at least one increment")
    training = {}
    for name in p["training"]:
        kind, _, component = name.partition("_")
        strain = a if kind == "tension" else np.sqrt(3.0) * a  # the same equivalent strain
        spec = {"times": [0.0, 1.0], "increments": steps, "strain": {component: [0.0, strain]}}
        training[name] = LoadingPath.from_spec(spec)
    test_name, spec = _path(p, "test_")
    test = LoadingPath.from_spec(spec)
    if any(test.temperature):
        raise ValueError("NTFA: no change of temperature along the path")
    total = sum(len(t.schedule()) for t in training.values())
    _check_voxels(micro, n, total, "NTFA on voxels")  # the snapshots of the training
    total += len(test.schedule()) if p["compare"] else 0
    image = micro.voxelize(shape=n)
    done = [0]

    def monitor(state):
        done[0] += 1
        ctx.progress(0.05 + 0.9 * done[0] / total, f"full field: step {done[0]} of {total}")

    def full(path, name, keep):
        problem = NonlinearFFTProblem(image, materials, "periodic", tol=1e-8,
                                      newton_tol=p["tolerance"], integration="full",
                                      device=p["device"])  # fmt: skip
        times = [float(t) for t in path.schedule()] if keep else False
        return problem.run(path, name=name, fields=times, monitor=monitor)

    ctx.progress(0.02, "training: full-field paths")
    started = time.perf_counter()
    references, snapshots = {}, []
    for name, path in training.items():
        res = full(path, name, keep=True)
        snapshots += [
            np.asarray(res.fields[t]["plastic_strain"]).reshape(-1, 6) for t in sorted(res.fields)
        ]
        res.fields = {}
        references[name] = res
    model = train_ntfa(
        image,
        materials,
        list(training.values()),
        modes=p["modes"],
        newton_tol=p["tolerance"],
        snapshots=snapshots,
    )
    training_s = time.perf_counter() - started
    model.save(ctx.folder / "ntfa_model.npz")  # NTFAModel.load, homogenization.ntfa.save
    with zipfile.ZipFile(ctx.folder / "ntfa_model.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(ctx.folder / "ntfa_model.npz", "ntfa_model.npz")  # for the page
    values: dict = {"modes": model.n_modes, "training_s": round(training_s, 2)}
    values.update({f"energy_{r}": e for r, e in sorted(model.energy.items())})
    curves, tables = [], []
    for name, path in training.items():
        red = model.run(path, name=name)
        ref = references[name]
        _, _, _, _, k = _driven(ref)
        values[f"gap_{name}"], _ = _relative_error(ref, red, k)
        curves.append((f"training: {name}", ref, red))
        tables.append((name, ref, red))
    started = time.perf_counter()
    red = model.run(test, name=test_name)
    values["ntfa_ms"] = round(1e3 * (time.perf_counter() - started), 2)
    ref = None
    if p["compare"]:
        ctx.progress(0.6, "full field along the path")
        started = time.perf_counter()
        ref = full(test, test_name, keep=False)
        values["full_field_s"] = round(time.perf_counter() - started, 2)
        values["speed_up"] = values["full_field_s"] / max(values["ntfa_ms"] * 1e-3, 1e-9)
        _, _, _, _, k = _driven(ref)
        values[f"gap_{test_name}"], values[f"gap_{test_name}_end"] = _relative_error(ref, red, k)
    curves.append((test_name, ref, red))
    tables.append((test_name, ref, red))
    ctx.figure(
        _comparison_figure(curves, f"NTFA of {source['title']}: {model.n_modes} modes"),
        "ntfa",
        "NTFA (dashed) and full field",
    )
    for name, ref, red in tables:
        ctx.table(_comparison_rows(ref, red), f"ntfa_{name}", f"path {name}: NTFA and full field")
    values.update({f"S{c}_ntfa": v for c, v in zip(COMPONENTS, red.stress[-1], strict=True)})
    return {"values": values}


def _comparison_rows(ref, red) -> list[dict]:
    """The curves of the NTFA and of the full field (when given) along a path: the strain
    component that varies most and the stress components that vary."""
    _, stress, _, _, i = _driven(ref if ref is not None else red)
    spans = np.ptp(stress, axis=0)
    shown = [j for j in range(6) if spans[j] > 0.01 * spans.max()] or [i]
    full = _at_times(ref, red.times) if ref is not None else None
    rows = []
    for k, t in enumerate(red.times):
        row = {"time": float(t), f"E{COMPONENTS[i]}": float(red.strain[k, i])}
        for j in shown:
            if full is not None:
                row[f"S{COMPONENTS[j]} full"] = float(full[k, j])
            row[f"S{COMPONENTS[j]} NTFA"] = float(red.stress[k, j])
        row["p NTFA"] = float(red.plastic[k])
        rows.append(row)
    return rows


# -- a material point ------------------------------------------------------------------------


@tool(
    "point",
    "mechanics",
    "Material point",
    "One behaviour under a loading path at a material point (homogeneous strain and stress, "
    "no microstructure; the components prescribed as stresses solved for by Newton's "
    "method): its curves, with the points of a test to calibrate its law. "
    "The behaviour joins the workspace (B), for the loading paths of morphologies, cracks "
    "and the inputs of other solvers.",
    [
        Field("young", "float", 1.0, label="Young's modulus E", unit="stress"),
        Field("poisson", "float", 0.3, label="Poisson's ratio ν"),
        Field(
            "expansion",
            "float",
            label="thermal expansion α",
            doc="per unit change of temperature (the dT of custom paths; blank: none)",
        ),
        *_behaviour_fields("with the elasticity above (a Z-set file: its own)"),
        Field(
            "orientation",
            "floats",
            [0.0, 0.0, 0.0],
            label="orientation of the crystal",
            unit="degrees",
            when={"behaviour": ["crystal", "workspace"]},
            doc="Bunge angles φ1, Φ, φ2 (of crystal plasticity, or of a learned law: its "
            "material turned)",
        ),
        Field(
            "material",
            "text",
            label="material of the configurations (JSON)",
            doc='replaces the behaviour of the form: e.g. {"young": 1, "poisson": 0.3, '
            '"plasticity": {"yield": 0.002, "kinematic": [{"C": 0.5, "D": 300}]}}',
        ),
        *_path_fields("cycle"),
        Field(
            "kinematics",
            "choice",
            "small",
            choices=(
                ("small", "small strains"),
                ("finite", "finite strains (nominal and true measures)"),
            ),
        ),
        Field(
            "reference",
            "text",
            label="points of a test",
            doc="strain, stress along the component of the path (true measures in finite "
            "strains), one pair per line (comma, space or tab; or semicolons with decimal "
            "commas): drawn with the curves, and their gap",
        ),
    ],
    order=4,
    groups=(
        ("Elasticity", "young"),
        ("Behaviour", "behaviour"),
        ("Loading", "loading"),
        ("Test", "reference", True),
    ),
    menu="Behaviours of materials",
)
def material_point(p: dict, ctx) -> dict:
    from morphogen.gui.api import behaviour_config, behaviour_summary
    from morphogen.homogenization import simulate_point
    from morphogen.homogenization.materials import Material

    spec = _json(p.get("material"), "material of the configurations")
    kept = spec is None and p["behaviour"] == "workspace"
    if spec is None:
        spec = _behaviour(p, {"young": p["young"], "poisson": p["poisson"]}, ctx.folder)
        if p.get("expansion") and "zmat" not in spec and not kept:
            spec["expansion"] = p["expansion"]
    material = Material.from_config(spec)
    name, path_spec = _path(p)
    turned = material.crystal_plasticity is not None or material.learned is not None
    orientation = p.get("orientation") if turned else None
    if orientation is not None and len(orientation) != 3:
        raise ValueError("orientation of the crystal: three Bunge angles φ1, Φ, φ2")
    ctx.progress(0.1, "integration")
    res = simulate_point(
        material, path_spec, name=name, orientation=orientation, kinematics=p["kinematics"]
    )
    values = res.components()
    values.update(
        steps=res.n_steps, iterations=int(np.sum(res.iterations)), cuts=int(res.info.get("cuts", 0))
    )
    reference = _reference(p.get("reference"))
    strain, stress, _, _, i = _driven(res)
    if reference is not None:
        e = strain[:, i]
        if np.all(np.diff(e) >= 0) or np.all(np.diff(e) <= 0):
            order = np.argsort(e)
            inside = (reference[:, 0] >= e.min()) & (reference[:, 0] <= e.max())
            if inside.any():
                model = np.interp(reference[inside, 0], e[order], stress[order, i])
                gap = model - reference[inside, 1]
                scale = float(np.abs(reference[:, 1]).max()) or 1.0
                values["reference_rms_gap"] = float(np.sqrt(np.mean(gap**2)))
                values["reference_relative_gap"] = values["reference_rms_gap"] / scale
        else:
            import warnings

            warnings.warn("points of a test: their gap along monotonic paths only", stacklevel=1)
    kind = "material of the configurations" if p.get("material") else p["behaviour"]
    if kept:
        kind = p["kept"]["title"]
    ctx.figure(_point_figure(res, reference, f"material point: {kind}, {name}"), "point", "curves")
    ctx.table(res.rows(), f"point_{name}", f"curves of the path {name}")
    config = behaviour_config(material.to_config(), ctx.folder)
    (ctx.folder / "material.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    if kept:
        return {"values": values}
    # a behaviour of its own: it joins the workspace (the run with it), sent on from there
    label, info = behaviour_summary(config)
    item = ctx.session.add(ctx.key, "behaviour", f"{label} (material point, {name})",
                           material=config, info=info)  # fmt: skip
    return {"values": values, "items": [ctx.session.public(item)]}


# -- the identification of a behaviour on references ----------------------------------------

#: The parameters a form identifies (:mod:`morphogen.homogenization.identification`)
IDENTIFIED = (
    ("yield", "R0, the yield stress (of the matrix)"),
    ("hardening", "H, the linear hardening"),
    ("Q", "Q, the isotropic hardening"),
    ("b", "b, its rate"),
    ("C", "C, the kinematic hardening (elliptic: C)"),
    ("D", "D, its recall (Rousselier: D)"),
    ("K", "K, Norton's viscosity"),
    ("n", "n, Norton's exponent"),
    ("young", "E, Young's modulus"),
    ("poisson", "ν, Poisson's ratio"),
    *((f"hill{c}", f"h{c}, Hill's coefficient of {c}") for c in HILL_COMPONENTS),
    ("porosity", "f0, the initial porosity"),
    ("q1", "q1 of Gurson"),
    ("q2", "q2 of Gurson or Rousselier"),
    ("fc", "fc, the onset of coalescence"),
    ("fF", "fF, the porosity at failure"),
    ("sigma1", "σ1 of Rousselier"),
    ("F", "F, elliptic"),
)

#: The behaviours an identification starts from
STARTS = (
    ("mises", "von Mises elasto-(visco)plasticity (Lemaitre-Chaboche)"),
    ("porous", "porous plasticity (Gurson-Tvergaard-Needleman, Rousselier, elliptic)"),
    KEPT,
)

#: The fields of the behaviours of Mechanics that an identification starts from
STARTING = ("kept", "yield_stress", "hardening", "isotropic", "kinematic", "norton", "hill",
            "criterion", "porosity", "gurson", "coalescence", "rousselier", "elliptic",
            "nucleation", "nucleation_coefficients")  # fmt: skip

#: The workspace items whose curves an identification follows (runs of paths and points)
RUNS = ("simulation", "behaviour", "result")


def _path_of_run(run: dict, session) -> tuple[str, dict, str]:
    """The loading path (its name and specification) and the kinematics of a run of a
    loading path or a material point, read again from the parameters of its form (of an
    identification: those of its first reference)."""
    from morphogen.gui.tools import TOOLS, Tool

    params = run.get("params") or {}
    if run.get("tool") == "identify" and params.get("reference", "runs") == "runs":
        runs = Field("runs", "items", items=RUNS, required=True).parse(params.get("runs"), session)
        return _path_of_run(runs[0], session)
    tool = TOOLS[run["tool"]]
    # the prefix of the fields of its path (that of the validation path of a learned law)
    prefix = next((f.name[: -len("loading")] for f in tool.fields if f.name.endswith("loading")),
                  "")  # fmt: skip
    names = {f.name for f in _path_fields(prefix=prefix)} | {"kinematics", "reference"}
    fields = tuple(f for f in tool.fields if f.name in names)
    p = Tool("path of a run", "", "", "", fields, None).parse(params, session)
    name, spec = _path(p, prefix)
    return name, spec, p.get("kinematics") or "small"


def _varying(stresses) -> list[int]:
    """The stress components a reference compares: those that vary by more than a tenth of
    the one that varies most (the lateral stresses of a uniaxial strain, which tell the
    triaxiality; not the residues of the free components)."""
    ptp = np.ptp(np.asarray(stresses, dtype=float), axis=0)
    return [int(c) for c in np.flatnonzero(ptp > 0.1 * ptp.max())] or [int(np.argmax(ptp))]


def _test_reference(p: dict, start: dict):
    """The reference of the points of a test along the monotonic strain of the path of the
    form, placed in time by that strain (the material point of the starting values)."""
    from morphogen.homogenization import Material, simulate_point
    from morphogen.homogenization.identification import Reference

    name, spec = _path(p)
    points = _reference(p["points"])
    first = simulate_point(Material.from_config(start), spec, kinematics=p["kinematics"])
    i = int(np.argmax(np.ptp(np.asarray(first.strain), axis=0)))
    e = np.asarray(first.strain)[:, i]
    if not (np.all(np.diff(e) >= 0) or np.all(np.diff(e) <= 0)) or np.ptp(e) == 0:
        raise ValueError("points of a test: along a monotonic strain (tension, relaxation)")
    order = np.argsort(e, kind="stable")
    inside = (points[:, 0] >= e.min()) & (points[:, 0] <= e.max())
    if inside.sum() < 2:
        raise ValueError("points of a test: at least two within the strains of the path")
    times = np.interp(points[inside, 0], e[order], np.asarray(first.times)[order])
    stresses = np.zeros((int(inside.sum()), 6))
    stresses[:, i] = points[inside, 1]
    return name, Reference(spec, times, stresses)


@tool(
    "identify",
    "mechanics",
    "Identification of a behaviour",
    "The parameters of a von Mises, Hill or porous behaviour (yield stress, hardenings, "
    "viscosity, elastic constants, Hill's coefficients; the initial porosity, Gurson's q1, "
    "q2, the coalescence, "
    "Rousselier's and the elliptic coefficients) identified on references: the curves of "
    "runs of the workspace, each under its own path (the macroscopic "
    "responses of a morphology, to give it a macroscopic law: a porous morphology under "
    "several triaxialities, its Gurson model; material points), followed together (a "
    "tension and a cycle in shear tell the isotropic hardening from the kinematic one), or "
    "the points of a test along the path of the form; the gap of the stresses of a "
    "material point over time in the least-squares sense, each reference by its weight "
    "whatever its number of points, the parameters positive. It starts from the values of "
    "the form or of a behaviour of the workspace; the behaviour identified joins the "
    "workspace (B).",
    [
        Field(
            "reference",
            "choice",
            "runs",
            choices=(
                ("runs", "runs of the workspace: their curves, each under its path"),
                ("points", "the points of a test, along the path below"),
            ),
        ),
        Field(
            "runs",
            "items",
            items=RUNS,
            needs=("curves",),
            required=True,
            when={"reference": "runs"},
            doc="loading paths of a morphology (S), material points or identifications (B, "
            "R), all in small or all in finite strains",
        ),
        Field(
            "weights",
            "floats",
            label="weights of the runs",
            when={"reference": "runs"},
            doc="one per run checked, in the order of the list (by default 1 each)",
        ),
        Field(
            "points",
            "text",
            required=True,
            label="points of a test",
            when={"reference": "points"},
            doc="strain, stress along the component of the path (monotonic), one pair per "
            "line (comma, space or tab; or semicolons with decimal commas)",
        ),
        Field("behaviour", "choice", "mises", choices=STARTS),
        Field("young", "float", 1.0, label="Young's modulus E", unit="stress", when=PLASTIC),
        Field("poisson", "float", 0.3, label="Poisson's ratio ν", when=PLASTIC),
        *(f for f in _behaviour_fields() if f.name in STARTING),
        Field(
            "fit",
            "choices",
            ["yield", "Q", "b"],
            label="identified",
            choices=IDENTIFIED,
            doc="from the values above (positive), the others held",
        ),
        Field(
            "evaluations",
            "int",
            200,
            label="evaluations at most",
            doc="each a material point under the path of each reference",
        ),
        *(
            replace(f, when={**(f.when or {}), "reference": "points"})
            for f in _path_fields("tension")
        ),
        Field(
            "kinematics",
            "choice",
            "small",
            choices=(("small", "small strains"), ("finite", "finite strains")),
            when={"reference": "points"},
        ),
    ],
    order=5,
    groups=(
        ("References", "reference"),
        ("Starting behaviour", "behaviour"),
        ("Identified", "fit"),
        ("Path of the test", "loading", True),
    ),
    menu="Behaviours of materials",
)
def identify_behaviour(p: dict, ctx) -> dict:
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    from morphogen.gui.api import behaviour_summary, curves_of
    from morphogen.homogenization.identification import Reference, identify_references
    from morphogen.pipeline import read_rows

    # the values of the form, or those of a behaviour of the workspace (with its elasticity)
    start = _behaviour(p, {"young": p["young"], "poisson": p["poisson"]}, ctx.folder)
    if not p["fit"]:
        raise ValueError("identified: at least one parameter")
    references, labels = [], []
    if p["reference"] == "runs":
        runs = p["runs"]
        weights = p["weights"] or [1.0] * len(runs)
        if len(weights) != len(runs) or not all(w > 0 for w in weights):
            raise ValueError(f"weights of the runs: {len(runs)} positive values, one per run")
        kinematics = set()
        for run, weight in zip(runs, weights, strict=True):
            name, spec, kind = _path_of_run(run, ctx.session)
            rows = read_rows(curves_of(run, ctx.session.root))
            times = np.array([float(r["time"]) for r in rows])
            stresses = np.array([[float(r[f"S{c}"]) for c in COMPONENTS] for r in rows])
            references.append(Reference(spec, times, stresses, _varying(stresses), weight))
            labels.append((f"#{run['number']}", "custom" if name == "path" else name))
            kinematics.add(kind)
        if len(kinematics) > 1:
            raise ValueError("runs: all in small strains or all in finite strains")
        (kinematics,) = kinematics
        numbers = ", ".join(label for label, _ in labels)
        source = runs[0]["title"] if len(runs) == 1 else f"the runs {numbers}"
    else:
        kinematics = p["kinematics"]
        name, reference = _test_reference(p, start)
        references.append(reference)
        labels.append(("the test", "custom" if name == "path" else name))
        source = "the points of a test"
    total = max(int(p["evaluations"]), 1)

    def report(count, error):
        fraction = min(0.02 + 0.93 * count / total, 0.95)
        ctx.progress(fraction, f"evaluation {count}: gap {error:.3g}")

    fit = identify_references(start, references, p["fit"], kinematics=kinematics,
                              max_evaluations=total, callback=report)  # fmt: skip
    columns = min(len(references), 3)
    lines = -(-len(references) // columns)
    fig = Figure(figsize=(1.0 + 4.4 * columns, 3.8 * lines), layout="constrained")
    axes = fig.subplots(lines, columns, squeeze=False).ravel()
    for ax, (label, name), ref, initial, res in zip(
        axes, labels, fit.references, fit.initial_responses, fit.responses, strict=False
    ):
        handles = []
        for k, c in enumerate(ref.components):  # each component its colour
            shade = SHADES[k % len(SHADES)]
            ax.plot(ref.times, ref.stresses[:, c], "o", color=shade, ms=3.5, mfc="none")
            if initial is not None:
                ax.plot(initial.times, np.asarray(initial.stress)[:, c], "--", color=shade,
                        lw=1.0, alpha=0.6)  # fmt: skip
            handles += ax.plot(res.times, np.asarray(res.stress)[:, c], "-", color=shade,
                               lw=1.8, label=f"S{COMPONENTS[c]}")  # fmt: skip
        shown = source if len(references) == 1 else label
        handles += [
            Line2D([], [], color="k", marker="o", mfc="none", ls="", ms=3.5, label=shown),
            Line2D([], [], color="k", ls="--", lw=1.0, alpha=0.6, label="starting values"),
            Line2D([], [], color="k", ls="-", lw=1.8, label="identified"),
        ]
        ax.set_xlabel("time")
        ax.set_ylabel(f"S{COMPONENTS[ref.components[0]]}" if len(ref.components) == 1 else "stress")
        ax.set_title(f"{label}, path {name}", fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(handles=handles, fontsize=8, frameon=False)
    for ax in axes[len(references) :]:
        ax.set_visible(False)
    ctx.figure(fig, "identification", "the responses identified, under the paths followed")
    ctx.table([{"parameter": k, "start": fit.initial[k], "identified": v}
               for k, v in fit.values.items()], "parameters", "the parameters")  # fmt: skip
    _elasticity_tables(ctx, fit.material, "of the behaviour identified")
    followed = zip(labels, fit.references, fit.initial_gaps, fit.gaps, strict=True)
    ctx.table(
        [
            {
                "reference": label,
                "path": name,
                "components": ", ".join(f"S{COMPONENTS[c]}" for c in r.components),
                "points": len(r.times),
                "weight": r.weight,
                "starting gap": g0,
                "gap": g,
            }
            for (label, name), r, g0, g in followed
        ],
        "references",
        "the references followed",
    )
    for i, ((label, name), res) in enumerate(zip(labels, fit.responses, strict=True), start=1):
        ctx.table(res.rows(), f"identified_{i:02d}_{name}", f"curves of the path {name} ({label})")
    (ctx.folder / "material.json").write_text(json.dumps(fit.material, indent=1), "utf-8")
    label, info = behaviour_summary(fit.material)
    item = ctx.session.add(ctx.key, "behaviour", f"{label} (identified on {source})",
                           material=fit.material, info=info)  # fmt: skip
    values = {"gap": fit.error, "starting gap": fit.initial_error,
              "evaluations": fit.evaluations, **fit.values}  # fmt: skip
    if len(references) > 1:
        values.update({f"gap {label}": g for (label, _), g in zip(labels, fit.gaps, strict=True)})
    return {"values": values, "items": [ctx.session.public(item)]}


# -- the macroscopic law of a morphology ---------------------------------------------------

#: The laws a morphology may be given
LAWS = (
    ("hill", "Hill's criterion: its coefficients of the loadings run (that of the first stays 1)"),
    ("mises", "von Mises"),
    ("gurson", "Gurson's porous plasticity: q1, q2 of the matrix of the phase, its voids"),
)

#: The loadings of a macroscopic law
LOADING_CHOICES = (
    ("11", "tension along 1"),
    ("22", "tension along 2"),
    ("33", "tension along 3"),
    ("12", "shear in the plane 12"),
    ("23", "shear in the plane 23"),
    ("31", "shear in the plane 31"),
    ("confined11", "tension along 1, its lateral strains held (a high stress triaxiality)"),
    ("confined22", "tension along 2, its lateral strains held"),
    ("confined33", "tension along 3, its lateral strains held"),
    ("hydrostatic", "hydrostatic tension"),
)


@tool(
    "macroscopic_law",
    "mechanics",
    "Macroscopic law of a morphology",
    "The elasto-plastic law that gives a morphology its macroscopic behaviour, in one go: "
    "its responses (nonlinear FFT on its voxels) under a tension along each axis and a "
    "shear in each plane checked, the other stresses free (monotonic, or cycles that show "
    "the Bauschinger effect), then a von Mises or Hill law (Z-set's form) identified on "
    "them together, from a law estimated on the responses: Young's modulus, Poisson's "
    "ratio, the yield stress, the linear hardening, with cycles a kinematic hardening and, "
    "for Hill, the coefficients of the loadings run (an anisotropic morphology: aligned "
    "fibres, laminates, lattices); or Gurson's law of a porous morphology, the matrix that "
    "of the phase and the porosity its voids, q1 and q2 identified on loadings of several "
    "stress triaxialities (a tension, a confined or hydrostatic one), as on unit cells "
    "(Tvergaard 1981). The law joins the workspace (B) and is written as a Z-mat file for "
    "Z-set.",
    [
        Field("source", "item", label="morphology", required=True),
        Field(
            "materials",
            "materials",
            of="source",
            doc="elastic constants of the phases (the unit of the stresses), or voids",
        ),
        Field(
            "phase",
            "int",
            label="phase of the behaviour",
            doc="blank: the first phase that is not a void (the matrix, the solid, the grains)",
        ),
        *_behaviour_fields("of that phase; the other phases are elastic, or voids"),
        BEHAVIOURS_FIELD,
        Field(
            "loadings",
            "choices",
            ["11", "22", "33", "12", "23", "31"],
            choices=LOADING_CHOICES,
            doc="each a loading of its component (monotonic, or a cycle below), the other "
            "stresses free",
        ),
        Field("strain", "float", 0.01, label="strain of each loading", doc="the component loaded"),
        Field("increments", "int", 20, label="increments of each loading"),
        Field(
            "cycle",
            "bool",
            False,
            label="cycles",
            doc="each loading then back to -strain (twice the increments): its Bauschinger "
            "effect, and a kinematic hardening (C, D) in the law",
        ),
        Field("law", "choice", "hill", choices=LAWS),
        Field(
            "evaluations",
            "int",
            200,
            label="evaluations at most",
            doc="each a material point under the paths of the loadings",
        ),
        Field(
            "method",
            "choice",
            "fe",
            choices=(
                ("fe", "finite elements on the conforming mesh of its geometry"),
                ("fft", "FFT on its voxels (periodic)"),
            ),
        ),
        Field("voxels", "int", 16, label="voxels per edge", when={"method": "fft"}),
        Field(
            "integration",
            "choice",
            "bbar",
            when={"method": "fft"},
            choices=(
                ("bbar", "B-bar (F-bar in finite strains): no locking under plastic flow"),
                ("full", "full: 8 Gauss points per voxel"),
            ),
        ),
        _device_field(when={"method": "fft"}),
        Field(
            "element_size",
            "float",
            unit="length",
            when={"method": "fe"},
            doc="largest edge of the elements (blank: 1/4 of the edge of the domain)",
        ),
        Field(
            "order",
            "choice",
            "2",
            label="elements",
            when={"method": "fe"},
            choices=(
                ("2", "10-node tetrahedra (accurate plastic flow)"),
                ("1", "4-node tetrahedra (fast; they lock under isochoric plastic flow)"),
            ),
        ),
        Field(
            "fe_integration",
            "choice",
            "full",
            label="integration",
            when={"method": "fe"},
            choices=(
                ("full", "full: every point of the elements"),
                (
                    "bbar",
                    "B-bar (F-bar in finite strains): the volume change of each 10-node "
                    "element as its mean, for nearly incompressible phases (elastomers)",
                ),
            ),
        ),
        Field(
            "kinematics",
            "choice",
            "small",
            choices=(
                ("small", "small strains"),
                ("finite", "finite strains (the law in the space of the logarithmic strain)"),
            ),
        ),
    ],
    order=2,
    groups=(
        ("Morphology and materials", "source"),
        ("Behaviour of the phase", "behaviour"),
        ("Loadings", "loadings"),
        ("Law", "law"),
        ("Solver", "method", True),
    ),
    menu="Loading paths",
)
def macroscopic_law(p: dict, ctx) -> dict:
    from matplotlib.figure import Figure

    from morphogen import pipeline
    from morphogen.config import load_config
    from morphogen.gui.api import behaviour_summary, item_seed
    from morphogen.homogenization import homogenize
    from morphogen.homogenization.identification import loading_path
    from morphogen.homogenization.identification import macroscopic_law as law_of
    from morphogen.homogenization.materials import any_oriented
    from morphogen.homogenization.zmat import write_zmat

    source = p["source"]
    micro = source["micro"]
    materials, phase = _materials(p, source, ctx.folder)
    loadings = [c for c, _ in LOADING_CHOICES if c in (p["loadings"] or [])]
    voids = [k for k, m in materials.items() if m == "void"]
    if p["law"] == "gurson" and not voids:
        raise ValueError("Gurson's law: a porous morphology (one of its phases a void)")
    if not loadings:
        raise ValueError("loadings: at least one")
    fe = p["method"] == "fe"
    if not fe and not 4 <= p["voxels"] <= 64:
        raise ValueError("voxels per edge: from 4 to 64 for a macroscopic law")
    if not p["strain"] > 0 or p["increments"] < 2:
        raise ValueError("strain: positive, in two increments at least")
    data = {
        "model": source.get("model") or {"type": "tpms", "volume_fraction": 0.5},  # a stand-in
        "domain": source.get("domain")
        or {"size": [float(v) for v in micro.domain.lengths], "periodic": True},
        "seed": item_seed(source, 1),
        "homogenization": {
            "materials": {k: _relative(v, ctx.folder) for k, v in materials.items()},
            "method": p["method"],
            "boundary_conditions": ["periodic"],
            "properties": [],
            "paths": {  # those of the loadings (checked here; run by the identification)
                f"loading{c}": loading_path(c, p["strain"], p["increments"], bool(p["cycle"]))[0]
                for c in loadings
            },
            "nonlinear": {"kinematics": p["kinematics"]},
        },
        "outputs": {"directory": str(ctx.folder), "name": "sample"},
    }
    edge = float(np.max(micro.domain.lengths))
    if fe:
        size = given(p, "element_size", edge / 4)
        if not edge / 200 <= size <= edge:
            raise ValueError(f"element size: between {edge / 200:g} and {edge:g}")
        data["mesh"] = {"size": size, "order": int(p["order"])}
        data["homogenization"]["nonlinear"]["integration"] = p["fe_integration"]
    else:
        data["voxels"] = {"shape": p["voxels"]}
        data["homogenization"]["nonlinear"]["integration"] = p["integration"]
        data["homogenization"]["device"] = p["device"]
    cfg = load_config(data, base_dir=ctx.folder)  # the errors of the form, before solving
    homog = cfg.homogenization
    grains = {}
    if fe:
        ctx.progress(0.01, "conforming mesh")
        sample, _ = pipeline._conforming_mesh(micro, cfg)
    else:
        steps = p["increments"] * (3 if p["cycle"] else 1) + 1
        _check_voxels(micro, cfg.voxels.shape, steps, "macroscopic law on voxels")
        sample = micro.voxelize(**cfg.voxels.kwargs())
        if any_oriented(homog.materials) and getattr(micro, "orientations", None) is not None:
            labels = micro.labels(grid=sample.grid())
            grains = {"grains": labels, "orientations": micro.orientations}
    done = [0]

    def respond(path):
        c = next(iter(path["strain"]))
        at, done[0] = done[0], done[0] + 1
        ctx.progress(0.02 + 0.6 * at / len(loadings), f"loading {c} of the morphology",
                     until=0.02 + 0.6 * (at + 1) / len(loadings))  # fmt: skip
        options = {**homog.options(), "paths": {"path": path}}
        return homogenize(sample, homog.materials, **options, **grains)["path.periodic"]

    total = max(int(p["evaluations"]), 1)

    def report(count, error):
        ctx.progress(min(0.65 + 0.3 * count / total, 0.95), f"evaluation {count}: gap {error:.3g}")

    porous = {}
    if p["law"] == "gurson":  # the matrix of the phase, the voids of the morphology
        image = micro.voxelize(shape=32) if fe else sample
        porosity = float(np.isin(np.asarray(image.data), voids).mean())
        porous = {"matrix": materials[phase], "porosity": porosity}
    law = law_of(respond, law=p["law"], loadings=loadings, strain=p["strain"],
                 increments=p["increments"], cycle=bool(p["cycle"]),
                 kinematics=p["kinematics"], max_evaluations=total, callback=report,
                 **porous)  # fmt: skip
    fit = law.identification
    columns = min(len(loadings), 3)
    lines = -(-len(loadings) // columns)
    fig = Figure(figsize=(1.0 + 4.4 * columns, 3.8 * lines), layout="constrained")
    axes = fig.subplots(lines, columns, squeeze=False).ravel()
    for ax, c, ref, initial, res in zip(axes, loadings, law.responses, fit.initial_responses,
                                        fit.responses, strict=False):  # fmt: skip
        # the component loaded (the axis of a confined tension, 11 of a hydrostatic one)
        k = COMPONENTS.index(c if c in COMPONENTS else (c[-2:] if c[-1].isdigit() else "11"))
        strain = np.asarray(ref.strain)[:, k]
        ax.plot(strain, np.asarray(ref.stress)[:, k], "o", ms=3.5, mfc="none", color=SHADES[0],
                label="the morphology")  # fmt: skip
        if initial is not None:
            ax.plot(np.asarray(initial.strain)[:, k], np.asarray(initial.stress)[:, k], "--",
                    lw=1.0, alpha=0.6, color="k", label="estimated law")  # fmt: skip
        ax.plot(np.asarray(res.strain)[:, k], np.asarray(res.stress)[:, k], "-", lw=1.8,
                color=SHADES[1], label="law identified")  # fmt: skip
        ax.set_xlabel(f"E{COMPONENTS[k]}")
        ax.set_ylabel(f"S{COMPONENTS[k]}")
        if c in COMPONENTS:
            title = ("tension " if c[0] == c[1] else "shear ") + c
        else:
            title = "hydrostatic tension" if c == "hydrostatic" else f"confined tension {c[-2:]}"
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False)
    for ax in axes[len(loadings) :]:
        ax.set_visible(False)
    ctx.figure(fig, "macroscopic_law", "the responses of the morphology and of its law")
    ctx.table([{"parameter": k, "estimated": fit.initial[k], "identified": v}
               for k, v in fit.values.items()], "parameters", "the parameters")  # fmt: skip
    ctx.table([{"loading": c, "starting gap": g0, "gap": g} for c, g0, g in
               zip(loadings, fit.initial_gaps, fit.gaps, strict=True)], "loadings",
              "the loadings followed")  # fmt: skip
    _elasticity_tables(ctx, fit.material, "of the law identified")
    for c, res in zip(loadings, law.responses, strict=True):
        ctx.table(res.rows(), f"morphology_{c}", f"curves of the morphology under the loading {c}")
    title = f"the macroscopic law of #{source['number']} {source['title']}"
    write_zmat(fit.material, ctx.folder / "macroscopic_law.mat", title=title, digits=6)
    (ctx.folder / "material.json").write_text(json.dumps(fit.material, indent=1), "utf-8")
    label, info = behaviour_summary(fit.material)
    item = ctx.session.add(ctx.key, "behaviour",
                           f"{label} (macroscopic law of #{source['number']})",
                           material=fit.material, info=info)  # fmt: skip
    values = {"gap": fit.error, "starting gap": fit.initial_error,
              "evaluations": fit.evaluations, **fit.values}  # fmt: skip
    values.update({f"gap {c}": g for c, g in zip(loadings, fit.gaps, strict=True)})
    return {"values": values, "items": [ctx.session.public(item)]}


# -- the linear tensors of a morphology ----------------------------------------------------

TENSORS = (
    ("stiffness", "stiffness tensor (engineering constants, anisotropy)"),
    ("thermal_expansion", "thermal expansion tensor"),
    ("conductivity_tensor", "conductivity tensor"),
)


@tool(
    "tensors",
    "mechanics",
    "Linear tensors",
    "The apparent stiffness tensor of a morphology (its engineering constants, anisotropy "
    "indices and isotropic projection), its thermal expansion and its conductivity tensor, "
    "by FFT on its voxels, by finite elements on its conforming mesh (periodic, kinematic "
    "or static conditions), by those of its section in its plane (triangles, the structure "
    "along z: fibre composites, columnar grains; for misaligned fibres, the ply's estimates "
    "from the section turned along the segments of its fibres) or by extended finite "
    "elements (XFEM) on a regular grid that its level set cuts (periodic; no mesh to build, "
    "and the interfaces where the model puts them); crystals turned by the orientations of "
    "the grains of polycrystals; against the bounds of the phase fractions (Voigt, Reuss, "
    "Hashin-Shtrikman, Levin) and with the directional Young's modulus.",
    [
        Field("source", "item", label="morphology", required=True),
        Field(
            "materials",
            "materials",
            of="source",
            doc="isotropic elastic constants of the phases, or voids",
        ),
        Field("tensors", "choices", ["stiffness"], choices=TENSORS),
        Field(
            "expansions",
            "floats",
            label="thermal expansions of the phases",
            doc="one per phase, in the order of the materials (the thermal expansion)",
        ),
        Field(
            "conductivities",
            "floats",
            label="conductivities of the phases",
            doc="one per phase, in the order of the materials (the conductivity tensor)",
        ),
        Field("crystal", "choice", "none", label="crystals", choices=CRYSTALS),
        Field(
            "crystal_phase",
            "int",
            label="phase of the crystals",
            when={"crystal": ["cubic", "hexagonal"]},
            doc="blank: the first phase that is not a void; its grains turned by their "
            "orientations (tessellations with crystal orientations)",
        ),
        Field(
            "constants",
            "floats",
            [1.684, 1.214, 0.754],
            label="elastic constants of the crystal",
            unit="stress",
            when={"crystal": ["cubic", "hexagonal"]},
            doc="in its axes (the default: copper, in units of 100 GPa)",
        ),
        BEHAVIOURS_FIELD,
        Field(
            "method",
            "choice",
            "fe",
            choices=(
                ("fe", "finite elements on the conforming mesh of its geometry"),
                (
                    "plane",
                    "finite elements of its section in its plane (triangles; the structure "
                    "along z, in generalized plane strain)",
                ),
                ("fft", "FFT on its voxels (periodic)"),
                (
                    "xfem",
                    "extended finite elements (XFEM) on a grid cut by its level set (periodic, "
                    "two phases)",
                ),
            ),
        ),
        Field("voxels", "int", 32, label="voxels per edge", when={"method": "fft"}),
        Field(
            "cells",
            "int",
            16,
            label="cells per edge",
            when={"method": "xfem"},
            doc="of the grid of the extended finite elements, along the longest edge (4 to 48)",
        ),
        Field(
            "element_size",
            "float",
            unit="length",
            when={"method": ["fe", "plane"]},
            doc="largest edge of the elements (blank: 1/8 of the edge of the domain, 1/16 of "
            "that of its section)",
        ),
        Field(
            "z",
            "float",
            label="height of the section",
            unit="length",
            when={"method": "plane"},
            doc="of the plane of the section (blank: the middle of the domain)",
        ),
        Field(
            "order",
            "choice",
            "2",
            label="elements",
            when={"method": ["fe", "plane"]},
            choices=(
                (
                    "2",
                    "quadratic: 10-node tetrahedra, 6-node triangles (curved along the "
                    "interfaces; accurate)",
                ),
                ("1", "linear: 4-node tetrahedra, 3-node triangles (fast; stiff)"),
            ),
        ),
        Field(
            "bc",
            "choice",
            "periodic",
            label="boundary conditions",
            when={"method": ["fe", "plane"]},
            choices=(
                ("periodic", "periodic"),
                ("kubc", "kinematic (KUBC)"),
                ("subc", "static (SUBC)"),
            ),
        ),
    ],
    order=6,
    menu="Linear elasticity",
)
def linear_tensors(p: dict, ctx) -> dict:
    from morphogen.analysis.basic import phase_fractions
    from morphogen.config import MeshSpec
    from morphogen.homogenization import bounds, homogenize
    from morphogen.homogenization.materials import any_oriented, materials_from_config
    from morphogen.pipeline import _mesh_fractions

    source = p["source"]
    micro = source["micro"]
    wanted = list(p["tensors"] or [])
    if not wanted:
        raise ValueError("tensors: at least one")
    elastic = _elastic(source, p.get("materials"))
    configs: dict = {}
    for name, values in (
        ("expansions", p.get("expansions")),
        ("conductivities", p.get("conductivities")),
    ):
        if values and len(values) != len(elastic):
            raise ValueError(f"{name} of the phases: one per phase ({len(elastic)})")
    # the materials of the library of the editor give theirs (morphogen.library)
    library = {key: all(m == "void" or key in m for m in elastic.values())
               for key in ("expansion", "conductivity")}  # fmt: skip
    if "thermal_expansion" in wanted and not (p.get("expansions") or library["expansion"]):
        raise ValueError("thermal expansions of the phases: one per phase (the thermal expansion)")
    if "conductivity_tensor" in wanted and not (p.get("conductivities") or library["conductivity"]):
        raise ValueError("conductivities of the phases: one per phase (the conductivity tensor)")
    crystal = p["crystal"]
    phase = p.get("crystal_phase") if crystal != "none" else None
    if crystal != "none" and phase is None:
        phase = next((k for k, m in elastic.items() if m != "void"), None)
    if phase is not None and elastic.get(phase, "void") == "void":
        raise ValueError(f"phase of the crystals: phase {phase} is a void or no phase")
    for index, (k, m) in enumerate(elastic.items()):
        if m == "void":
            configs[k] = "void"
            continue
        spec = dict(m)
        if k == phase:
            constants = [float(c) for c in p.get("constants") or []]
            if len(constants) != (3 if crystal == "cubic" else 5):
                raise ValueError(
                    "elastic constants of the crystal: C11, C12, C44 (cubic) or C11, C12, C13, "
                    "C33, C44 (hexagonal)"
                )
            spec = {crystal: constants}
        if p.get("expansions"):
            spec["expansion"] = p["expansions"][index]
        if p.get("conductivities"):
            spec["conductivity"] = p["conductivities"][index]
        configs[k] = spec
    configs.update(_extra(p))
    materials = materials_from_config(configs)
    stage = {"fe": "conforming mesh", "plane": "mesh of the section",
             "xfem": "grid cut by the level set"}  # fmt: skip
    ctx.progress(0.05, stage.get(p["method"], "voxels"))
    extra_args: dict = {}
    if p["method"] == "xfem":
        from morphogen.homogenization import LevelSetSample

        n = p["cells"]
        if not 4 <= n <= 48:
            raise ValueError("cells per edge: from 4 to 48 for the extended finite elements")
        if micro.implicit_phases() != [0, 1]:
            raise ValueError(
                "extended finite elements: a morphology of two phases, cut by its level set; "
                "those of several phases by finite elements on their conforming mesh, or by FFT"
            )
        if not micro.domain.periodic:
            raise ValueError("extended finite elements: a periodic morphology")
        if any_oriented(materials):
            raise ValueError("extended finite elements: isotropic phases (crystals: FFT or FE)")
        sample = LevelSetSample.of(micro, n)
        bc = "periodic"
        fractions = sample.phase_fractions()
        info = {"cells": int(np.prod(sample.shape))}
    elif p["method"] == "fe":
        from morphogen.mesh.conforming import conforming_mesh

        edge = float(np.max(micro.domain.lengths))
        size = given(p, "element_size", edge / 8)
        if not edge / 200 <= size <= edge:
            raise ValueError(f"element size: between {edge / 200:g} and {edge:g}")
        voids = {int(k) for k, m in materials.items() if m.void}  # the solid phases are meshed
        spec = MeshSpec(size=size, order=int(p["order"]))
        sample = conforming_mesh(micro, **spec.kwargs(voids, micro))
        bc = p["bc"]
        fractions = _mesh_fractions(sample, materials)  # (those of the voids left out too)
        info = {"elements": sample.n_elements, "nodes": sample.n_nodes}
    elif p["method"] == "plane":
        from morphogen.mesh.triangles import plane_mesh

        if any_oriented(materials):
            raise ValueError("the section in its plane: isotropic phases (crystals: FE or FFT)")
        edge = float(np.max(micro.domain.lengths[:2]))
        size = given(p, "element_size", edge / 16)
        if not edge / 400 <= size <= edge:
            raise ValueError(f"element size: between {edge / 400:g} and {edge:g}")
        voids = {int(k) for k, m in materials.items() if m.void}
        options = MeshSpec(size=size, order=int(p["order"])).plane_kwargs(voids, micro)
        if p.get("z") is not None:
            options["z"] = float(p["z"])
        sample = plane_mesh(micro, **options)
        bc = p["bc"]
        fractions = _mesh_fractions(sample, materials)  # (those of the voids left out too)
        info = {"triangles": sample.n_elements, "nodes": sample.n_nodes}
        extra_args = {"plane": "generalized"}
        from morphogen.viz.figures import mesh_figure

        if sample.n_elements:  # (a plane that crosses the void phase alone has no mesh)
            title = f"the section, {sample.metadata.get('mesher', 'triangles')}"
            ctx.figure(mesh_figure(sample, title=title), "section", "the mesh of the section")
    else:
        n = p["voxels"]
        if not 4 <= n <= 256:
            raise ValueError("voxels per edge: from 4 to 256")
        sample = micro.voxelize(shape=n)
        bc = "periodic"
        fractions = phase_fractions(sample)
        if any_oriented(materials) and getattr(micro, "orientations", None) is not None:
            extra_args = {
                "grains": micro.labels(grid=sample.grid()),
                "orientations": micro.orientations,
            }
        info = {"voxels": int(np.prod(sample.shape))}
    ctx.progress(0.2, "solving")
    results = homogenize(sample, materials, bcs=[bc], properties=wanted, **extra_args)
    values: dict = dict(info)
    for name in wanted:
        res = results[f"{name}.{bc}"]
        tensor = np.asarray(res["tensor"])
        if name == "stiffness":  # with its compliance S = C⁻¹, in the same notation
            elastic_tables(ctx, tensor, f"({bc})", compliance=res["compliance"])
        else:
            labels = ("1", "2", "3")
            rows = [
                {"": a, **{b: float(tensor[i, j]) for j, b in enumerate(labels)}}
                for i, a in enumerate(labels)
            ]
            ctx.table(rows, name, f"{name.replace('_', ' ')} ({bc})")
        values.update({f"{name}.{k}": v for k, v in res.items() if isinstance(v, float)})
        if name == "stiffness" and np.isfinite(res["compliance"]).all():
            ctx.figure(_young_figure(tensor), "young_modulus", "directional Young's modulus")
    if p["method"] == "plane" and sample.n_elements:
        values.update(_misaligned_ply(ctx, micro, results, wanted, bc))
    present = {k: v for k, v in fractions.items() if k in materials}
    limits = bounds(present, materials) if any(present.values()) else {}
    rows = [{"property": prop, **values_} for prop, values_ in limits.items()]
    if rows:
        ctx.table(rows, "bounds", "bounds of the phase fractions")
    values.update({f"fraction_{k}": float(v) for k, v in sorted(fractions.items())})
    return {"values": values}


def _misaligned_ply(ctx, micro, results, wanted, bc) -> dict:
    """The tensors of a ply of misaligned fibres from those of its section (the fibres of a
    union of segments, some not along z): the bounds of Voigt and Reuss and the layers of
    :mod:`morphogen.homogenization.unidirectional`, their axial values in a table and the
    values; nothing for another structure."""
    from morphogen.homogenization.postprocess import engineering_constants
    from morphogen.homogenization.unidirectional import (
        fibre_directions,
        misaligned_conductivity,
        misaligned_expansion,
        misaligned_stiffness,
    )

    try:
        directions, volumes = fibre_directions(micro)
    except ValueError:
        return {}
    if np.all(np.abs(directions[:, 2]) >= 1.0 - 1e-12):
        return {}  # (straight fibres along z: the section is the ply)
    angle = float(np.degrees(np.sqrt(np.average(np.arccos(np.clip(directions[:, 2], -1.0, 1.0))
                                                ** 2, weights=volumes))))  # fmt: skip
    averages: dict = {}
    section = f"stiffness.{bc}"
    if "stiffness" in wanted:
        tensors = misaligned_stiffness(results[section]["tensor"], directions, volumes)
        averages["E3"] = {k: engineering_constants(c)["E3"] for k, c in tensors.items()}
        averages["E3"]["section"] = float(results[section]["E3"])
    if "conductivity_tensor" in wanted:
        tensor = results[f"conductivity_tensor.{bc}"]["tensor"]
        found = misaligned_conductivity(tensor, directions, volumes)
        averages["K33"] = {k: float(c[2, 2]) for k, c in found.items()}
        averages["K33"]["section"] = float(np.asarray(tensor)[2, 2])
    if "thermal_expansion" in wanted and "stiffness" in wanted:
        expansion = results[f"thermal_expansion.{bc}"]["tensor"]
        found = misaligned_expansion(results[section]["tensor"], expansion, directions, volumes)
        averages["A33"] = {k: float(c[2, 2]) for k, c in found.items()}
        averages["A33"]["section"] = float(np.asarray(expansion)[2, 2])
    if not averages:
        return {}
    names = {"section": "the section (straight fibres)", "voigt": "Voigt (a uniform strain)",
             "layers": "layers normal to z", "reuss": "Reuss (a uniform stress)"}  # fmt: skip
    rows = [{"": names[k], **{q: v[k] for q, v in averages.items()}} for k in names]
    ctx.table(rows, "misaligned_ply", f"the misaligned ply ({angle:.2f} degrees RMS), along "
              "the fibres")  # fmt: skip
    out = {"misalignment (degrees)": angle}
    for q, v in averages.items():
        out.update({f"ply.{q}.{k}": float(x) for k, x in v.items() if k != "section"})
    return out
