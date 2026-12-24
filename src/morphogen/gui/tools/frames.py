"""The tool of the tab Mechanics for frames: the stiffness of a fibre network, an open foam or a
random lattice as the frame of beams of its framework
(:mod:`morphogen.homogenization.networks`)."""

from __future__ import annotations

import json

import numpy as np

from morphogen.gui.tools import Field, elastic_tables, tool
from morphogen.gui.tools._mechanics import _young_figure

#: The beams of the frames of networks
BEAMS = (
    ("euler_bernoulli", "Euler–Bernoulli (rigid in transverse shear)"),
    ("timoshenko", "Timoshenko (transverse shear stiffness κGA)"),
)

#: The modes of the beams whose stiffness varies from beam to beam (Ban et al. 2016)
SOFTENING = (
    ("axial", "axial stiffness EA"),
    ("bending", "bending stiffness EI"),
    ("modulus", "Young's modulus (EA, EI, GJ and κGA)"),
    ("area", "area of a general section (EA and κGA)"),
)

#: The laws of the stiffness of the beams of the replicas (mean 1, coefficient of variation
#: CV; :func:`morphogen.homogenization.networks.fibre_scales`)
DISTRIBUTIONS = (
    ("normal", "normal (draws below 10⁻³ raised to it)"),
    ("lognormal", "lognormal"),
    ("bimodal", "bimodal: 1 ± CV, equally likely"),
)

#: The colours of the beams of the drawing of the frame under a uniaxial stress: the value
#: of each beam (``force``: its axial force; the others: its share of the energy of the
#: network), the scale of :func:`morphogen.viz.figures.frame_figure` and the label
DRAWN = {
    "force": ("symmetric", "axial force N under a stress of 1 along {axis} (tension > 0)"),
    "stretching": ("log", "share of the energy in the stretching of the beam"),
    "bending": ("log", "share of the energy in the bending of the beam (torsion, shear)"),
    "beams": ("linear", ""),
}

DRAWINGS = (
    ("force", "axial force (the force chains)"),
    ("stretching", "stretching energy of each beam"),
    ("bending", "bending energy of each beam (with its torsion and shear)"),
    ("beams", "the beams alone"),
)

#: The Voigt components of plane stiffnesses (11, 22, 12; engineering shear)
PLANE_COMPONENTS = ("11", "22", "12")


@tool(
    "frame",
    "mechanics",
    "Stiffness of the frame of beams",
    "The effective stiffness of a fibre network, an open foam or a random lattice of the "
    "workspace as the periodic frame of beams of circular sections along its fibres or "
    "struts. The realizations of delaunay_network, open_foam and random_lattice keep their "
    "framework; Euler–Bernoulli or Timoshenko beams (Cowper's shear coefficient by default), "
    "rigid over a few radii at the joints on request. Its Voigt stiffness and engineering "
    "constants, the split of the energy of a uniaxial stress along each axis into the "
    "stretching, bending, torsion and shear of the beams, its ratio to the affine estimate "
    "and the non-affinity of the deformation, a drawing of the beams coloured by their axial "
    "forces or energies under a uniaxial stress (the force chains, the beams that bend), and "
    "the softening of networks of non-identical beams (the coefficients s and v of Ban, "
    "Barocas, Shephard & Picu 2016, and replicas of the stiffness of the beams against them).",
    [
        Field(
            "source",
            "item",
            label="network",
            required=True,
            needs=("framework",),
            doc="a realization of delaunay_network, open_foam or random_lattice (Generate), "
            "whose framework becomes the frame",
        ),
        Field("beams", "choice", "euler_bernoulli", choices=BEAMS),
        Field(
            "shear_coefficient",
            "float",
            label="shear coefficient κ",
            when={"beams": "timoshenko"},
            doc="of the transverse shear stiffness κGA (blank: Cowper's, 6(1 + ν)/(7 + 6ν) "
            "for circular sections)",
        ),
        Field(
            "rigid_joints",
            "float",
            label="rigid joints",
            unit="radii",
            doc="the beams rigid over that many of their radii from each node, the struts "
            "merged in the joints of a continuum (blank: none; a third brings Timoshenko beams "
            "within a few per cent of the FFT solver on open foams)",
        ),
        Field("young", "float", 1.0, label="Young's modulus of the fibres", unit="stress"),
        Field("poisson", "float", 0.3, label="Poisson's ratio of the fibres"),
        Field(
            "draw",
            "choice",
            "force",
            label="colour of the beams",
            choices=DRAWINGS,
            doc="the beams in the cell (a 3D view; in its plane for a planar network) under "
            "a uniaxial stress: their axial force (red in tension, blue in compression), or "
            "the share of the energy of the network in their stretching or bending (a log "
            "scale); the strongest drawn widest",
        ),
        Field(
            "draw_axis",
            "choice",
            "x",
            label="axis of the stress drawn",
            choices=(("x", "x"), ("y", "y"), ("z", "z")),
            doc="of the uniaxial stress of the drawing (x or y in a plane)",
        ),
        Field(
            "softening",
            "choices",
            [],
            label="modes of the softening",
            choices=SOFTENING,
            doc="Ban et al.: the stiffness of a mode varying from beam to beam with a "
            "coefficient of variation CV, (E₀ − ⟨E⟩)/E₀ = s CV² and σ_E²/E₀² = v CV², exact "
            "to second order (one solve per beam and mode)",
        ),
        Field(
            "axis",
            "choice",
            "x",
            label="axis of the softening",
            choices=(("x", "x"), ("y", "y"), ("z", "z")),
            doc="of the uniaxial stress whose Young's modulus softens (x or y in a plane)",
        ),
        Field(
            "replicas",
            "int",
            0,
            label="replicas per CV",
            doc="replicas of the stiffness of the beams of each mode on the same geometry, "
            "against the exact coefficients (0: the coefficients alone; one solve each; 40 "
            "per CV give the softening within a few per cent at CV = 0.1, the first-order "
            "part of each replica removed as a control variate)",
        ),
        Field(
            "cvs",
            "floats",
            [0.1, 0.2, 0.3],
            label="coefficients of variation",
            doc="CV of the stiffness of the beams of the replicas, σ/⟨k⟩",
        ),
        Field(
            "distribution",
            "choice",
            "normal",
            label="distribution of the stiffness",
            choices=DISTRIBUTIONS,
        ),
        Field("seed", "int", 1, label="seed of the replicas"),
    ],
    order=7,
    groups=(
        ("Beams", "beams"),
        ("Drawing of the frame", "draw"),
        ("Softening of non-identical beams", "softening", True),
    ),
    menu="Linear elasticity",
)
def network_frame_stiffness(p: dict, ctx) -> dict:
    from morphogen._utils import to_jsonable
    from morphogen.homogenization.frames import cowper_coefficient
    from morphogen.homogenization.networks import (
        frame_stiffness,
        network_frame,
        softening,
        softening_coefficients,
    )
    from morphogen.homogenization.postprocess import notation

    timoshenko = p["beams"] == "timoshenko"
    kappa = None
    if timoshenko:
        kappa = "cowper" if p.get("shear_coefficient") is None else p["shear_coefficient"]
    young, poisson = float(p["young"]), float(p["poisson"])
    modes = list(dict.fromkeys(p.get("softening") or []))
    replicas = int(p.get("replicas") or 0)
    cvs = [float(c) for c in (p.get("cvs") or [])]
    if replicas:
        if not modes:
            raise ValueError("replicas: of the modes of the softening (choose one at least)")
        if replicas < 2:
            raise ValueError("replicas per CV: at least 2 (0: the coefficients alone)")
        if not cvs or min(cvs) < 0 or (p["distribution"] == "bimodal" and max(cvs) >= 1):
            raise ValueError("coefficients of variation: non-negative, one at least (below 1 "
                             "for the bimodal law)")  # fmt: skip
    ctx.progress(0.05, "the frame of the framework")
    frame = network_frame(p["source"]["micro"], young=young, poisson=poisson,
                          shear_coefficient=kappa, rigid_joints=p.get("rigid_joints"))  # fmt: skip
    dim = len(frame.lattice)
    axis = "xyz".index(p["axis"])
    if modes and axis >= dim:
        raise ValueError("axis of the softening: x or y for a plane network")
    drawn = p.get("draw") or "force"
    draw_axis = "xyz".index(p.get("draw_axis") or "x")
    if draw_axis >= dim:
        raise ValueError("axis of the stress drawn: x or y for a plane network")
    ctx.progress(0.1, f"the periodic problem of {len(frame.beams)} beams")
    result = frame_stiffness(frame)
    rows = result.by_axis()
    summary = result.summary(young)
    plane = dim == 2
    radius = float(np.sqrt(frame.area[0] / np.pi))
    density = "fibre volume per unit area" if plane else "fibre volume fraction"
    values: dict = {
        "E / E_s": summary["frame_young"],
        "Poisson's ratio": summary["frame_poisson"],
        "E / E affine": summary["frame_affinity"],
        "stretching energy": summary["frame_stretching"],
        "non-affinity": summary["frame_nonaffinity"],
        density: result.density,
        "E / (E_s φ)": summary.get("frame_young_per_density"),
        **result.engineering(),
        "beams": len(frame.beams),
        "nodes": len(frame.nodes),
        "fibre radius": radius,
        "mean beam length": result.mean_length,
    }
    if timoshenko:
        cowper = kappa == "cowper"
        values["shear coefficient κ"] = float(cowper_coefficient(poisson) if cowper else kappa)
    tensor = result.stiffness
    units = ("units of the modulus of the fibres", "their inverse")
    if plane:
        units = ("per unit area: units of the modulus of the fibres times a length",
                 "their inverse")  # fmt: skip
    compliance = elastic_tables(ctx, tensor, "of the frame", units=units)
    parts = [k for k in ("stretching", "bending", "torsion", "shear") if k in rows[0]]
    ctx.table(
        [
            {
                "uniaxial stress along": row["axis"],
                "E": row["young"],
                "E / E_s": row["young"] / young,
                "ν (the next axis)": row["poisson"],
                "E / E affine": row["affinity"],
                **{f"{k} energy": row[k] for k in parts},
                "non-affinity": row["nonaffinity"],
            }
            for row in rows
        ],
        "axes",
        "uniaxial stresses: the energy split, the affine ratio and the non-affinity",
    )
    if np.isfinite(compliance).all():
        ctx.figure(_young_figure(tensor), "young_modulus", "directional Young's modulus")
    stretching = summary["frame_stretching"]
    kind = "stretching" if stretching >= 0.5 else "bending"
    free = [row["axis"] for row in rows if not row["young"]]  # the stresses that it does not bear
    affine = summary["frame_affinity"]
    affine = f"{affine:.3g} of the affine estimate, " if np.isfinite(affine) else ""
    joints = ""
    if p.get("rigid_joints") is not None:
        joints = f", rigid over {p['rigid_joints']:g} radii at the joints"
    text = [
        f"A {'plane ' if plane else ''}frame of {len(frame.beams)} "
        f"{'Timoshenko' if timoshenko else 'Euler–Bernoulli'} beams of radius {radius:.4g} "
        f"between {len(frame.nodes)} nodes{joints}: E / E_s = {summary['frame_young']:.4g} on "
        "average over the axes"
    ]
    if free:
        text[0] += f". It bears no stress along {' and '.join(free)}: nothing holds its strain."
    else:
        text[0] += (
            f", {100 * stretching:.0f} % of the energy of a uniaxial stress in "
            f"the stretching of the beams ({kind}-dominated), {affine}non-affinity "
            f"{summary['frame_nonaffinity']:.3g}."
        )
    if plane:
        text.append("In the plane, the stiffness is per unit area and φ the fibre volume per "
                    "unit area.")  # fmt: skip
    out = {"stiffness": tensor, "compliance": compliance, "notation": notation(tensor),
           "engineering": result.engineering(), "axes": rows, "summary": summary,
           "affine": result.affine}  # fmt: skip
    ctx.progress(0.2, "the forces and energies of the beams, the drawing")
    drawing = _draw_frame(frame, drawn, draw_axis, ctx, borne="xyz"[draw_axis] not in free)
    values["beams storing half the energy"] = drawing.get("half")
    text.append(drawing["text"])
    out["drawing"] = {k: v for k, v in drawing.items() if k != "text"}
    if modes:
        softened, studies = [], []
        for k, mode in enumerate(modes):
            start, span = 0.3 + 0.65 * k / len(modes), 0.65 / len(modes)
            ctx.progress(start, f"softening: the {mode} of each beam")
            if replicas:

                def follow(done, total, start=start, span=span, mode=mode):
                    ctx.progress(start + span * (0.1 + 0.9 * done / total),
                                 f"replicas of the {mode}: {done} / {total}")  # fmt: skip

                study = softening(frame, mode, cvs, replicas=replicas, law=p["distribution"],
                                  axis=axis, seed=p["seed"], callback=follow)  # fmt: skip
                studies.append(study)
                c = study.coefficients
            else:
                c = softening_coefficients(frame, mode, axis)
            softened.append({"mode": mode, "s": c["mean"], "v": c["variance"], "E₀": c["young"]})
        ctx.table(
            softened,
            "softening",
            f"softening of non-identical beams along {p['axis']}: (E₀ − ⟨E⟩)/E₀ = s CV², "
            "σ_E²/E₀² = v CV²",
        )
        out["softening"] = {"axis": p["axis"], "modes": softened}
        found = ", ".join(f"s = {r['s']:.3g}, v = {r['v']:.3g} ({r['mode']})" for r in softened)
        text.append(f"Ban et al.'s softening along {p['axis']}: {found}.")
        if studies:
            text.append(_replicas_shown(studies, p, ctx))
            out["replicas"] = {"distribution": p["distribution"], "replicas": replicas,
                               "seed": p["seed"], "cv": cvs,
                               "rows": [r for s in studies for r in s.rows()]}  # fmt: skip
    ctx.path("frame_stiffness.json").write_text(
        json.dumps(to_jsonable(out), indent=2) + "\n", encoding="utf-8"
    )
    return {"values": values, "text": " ".join(text)}


#: The columns of the table of the replicas: their names in the page, from the keys of
#: :meth:`morphogen.homogenization.networks.Softening.rows`
REPLICA_COLUMNS = {
    "mode": "mode",
    "cv": "CV",
    "replicas": "replicas",
    "mean": "⟨E⟩/E₀",
    "mean_error": "± (σ/√n)",
    "corrected": "⟨E⟩/E₀ corrected",
    "corrected_error": "± (corrected)",
    "theory": "1 − s CV²",
    "std": "σ_E/E₀",
    "scatter": "σ_E²/E₀²",
    "scatter_error": "± (σ_E²/E₀²)",
    "theory_scatter": "v CV²",
}


def _replicas_shown(studies, p: dict, ctx) -> str:
    """The table and figure of the replicas of Ban et al. (one study per mode) and their
    sentence."""
    from morphogen.viz.figures import softening_figure

    rows = [{REPLICA_COLUMNS[k]: r[k] for k in REPLICA_COLUMNS} for s in studies for r in s.rows()]
    law, n = p["distribution"], studies[0].replicas
    ctx.table(rows, "replicas", f"replicas of non-identical beams along {p['axis']} ({law} law, "
              f"{n} per CV, seed {p['seed']}) against the second order")  # fmt: skip
    ctx.figure(
        softening_figure(studies, title=f"replicas along {p['axis']}: {law} law, {n} per CV"),
        "replicas",
        "replicas: the mean and scatter of E against the second order",
    )
    parts = []
    for study in studies:
        found = ", ".join(f"{1 - c:.4g} ± {e:.1g}" for c, e in zip(study.corrected, study.error,
                                                                   strict=True))  # fmt: skip
        theory = ", ".join(f"{t:.4g}" for t in study.predicted())
        parts.append(f"the {study.mode} softens by {found} (s CV² = {theory})")
    cv = ", ".join(f"{c:g}" for c in studies[0].cv)
    return (f"Replicas ({law} law, {n} per CV, corrected by the control variate) at CV = {cv}: "
            f"{'; '.join(parts)}.")  # fmt: skip


def _draw_frame(frame, drawn: str, axis: int, ctx, *, borne: bool = True) -> dict:
    """The drawing of the beams of a frame under a uniaxial stress along ``axis``, coloured
    by :data:`DRAWN` (the figure ``frame``), the share of the beams that store half its
    energy, the largest tension and compression and its sentence; the beams alone when the
    stress is not ``borne``."""
    from morphogen.homogenization.networks import beam_forces
    from morphogen.viz.figures import frame_figure

    view = "in its plane" if len(frame.lattice) == 2 else "in the cell"
    title = f"{len(frame.beams)} beams {view}"
    if not borne:
        ctx.figure(frame_figure(frame, title=title), "frame", "the frame: its beams")
        text = f"The beams alone are drawn, without a stress along {'xyz'[axis]}."
        return {"axis": "xyz"[axis], "colour": "beams", "text": text}
    loads = beam_forces(frame, axis)
    parts = [k for k in ("stretching", "bending", "torsion", "shear") if k in loads]
    energy = sum(loads[k] for k in parts)
    total = float(energy.sum())
    stored = np.cumsum(np.sort(energy)[::-1]) / total
    half = float((np.searchsorted(stored, 0.5) + 1) / len(energy))
    name = "xyz"[axis]
    scale, label = DRAWN[drawn]
    if drawn == "force":
        shown = loads["force"]
    elif drawn == "stretching":
        shown = loads["stretching"] / total
    elif drawn == "bending":
        shown = sum(loads[k] for k in parts if k != "stretching") / total
    else:
        shown = None
    caption = "the frame: its beams"
    if shown is not None:
        title += f", uniaxial stress along {name}"
        caption = f"the frame: {dict(DRAWINGS)[drawn]} under a stress along {name}"
    ctx.figure(frame_figure(frame, shown, scale=scale, label=label.format(axis=name), title=title),
               "frame", caption)  # fmt: skip
    force = loads["force"]
    text = (f"Under a uniaxial stress along {name}, {100 * half:.3g} % of the beams store half "
            f"the energy; axial forces from {force.min():.3g} to {force.max():.3g} for a stress "
            "of 1.")  # fmt: skip
    return {"axis": name, "colour": drawn, "half": half, "tension": float(force.max()),
            "compression": float(force.min()), "text": text}  # fmt: skip
