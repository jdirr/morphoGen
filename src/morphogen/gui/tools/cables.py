"""The tools of the tab Cables of the interface: the cell of a strand, periodic along its
axis, whose wires are beams with deformable sections in contact and friction (Durville;
:mod:`morphogen.homogenization.strands`). Its tangent stiffness in tension, torsion and
bending under a tension that presses the wires on one another, against the thin-rod theory
of its wires and Papailiou's bounds of its bending stiffness, and its bending under that
tension, in a cycle: the wires stick, then slide (the hysteresis of the slips)."""

from __future__ import annotations

import json

from morphogen.gui.tools import Field, given, tab, tool

tab(
    "cables",
    "Cables",
    "Strands and ropes of helical wires: the cell of a strand, its wires beams whose "
    "sections deform, in contact and friction with one another (Durville's intermediate "
    "geometries); its stiffness in tension, torsion and bending (Saadat & Durville) against "
    "the thin-rod theory, and its bending under tension, sticking then sliding.",
    order=53,
)

#: The strand of Utting & Jones (1987), the reference of the models of strands
DEFAULT_LAYERS = [
    {"wires": 1, "radius": 2.675},
    {"wires": 6, "radius": 2.59, "lay_length": 228.44, "direction": "Z"},
]


def _layers(p: dict) -> list[dict]:
    """The layers of the strand of a form: those of a strand of the workspace, or given."""
    source = p.get("source")
    if source is not None:
        from morphogen.models.strand import RopeStructure, StrandStructure

        micro = source["micro"]
        if isinstance(micro, RopeStructure):
            raise ValueError("strand: the cell of a strand (the strands of a rope one by one: "
                             "give the layers of its strands)")  # fmt: skip
        if not isinstance(micro, StrandStructure):
            raise ValueError("strand: a morphology of the model strand, or blank and its layers")
        return [layer.to_dict() for layer in micro.geometry.layers]
    layers = p.get("layers") or DEFAULT_LAYERS
    if isinstance(layers, str):
        layers = json.loads(layers)
    return list(layers)


def _figure(res, curvature_unit: str = "1/length"):
    """The moment against the curvature of the bending, with the slopes of Papailiou's
    bounds; and the stiffnesses of the cell against those of the thin rods."""
    import numpy as np
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9.4, 3.9), layout="constrained")
    left, right = fig.subplots(1, 2, width_ratios=(1.25, 1.0))
    if res.curve:
        kappa = np.array([r["curvature"] for r in res.curve])
        moment = np.array([r["moment_1"] for r in res.curve])
        left.plot(kappa, moment, "o-", ms=3, label="cell of the strand")
        span = np.array([kappa.min(), kappa.max()])
        least, most = res.bounds
        left.plot(span, least * span, "--", lw=1, label="wires sliding (E I min)")
        top = float(np.max(np.abs(moment))) or 1.0
        stuck = np.clip(span, -top / most, top / most)
        left.plot(stuck, most * stuck, ":", lw=1.2, label="wires stuck (E I max)")
        left.set_xlabel(f"curvature ({curvature_unit})")
        left.set_ylabel("bending moment")
        left.legend(fontsize=8)
    else:
        left.text(0.5, 0.5, "no bending", ha="center", va="center", transform=left.transAxes)
    left.grid(True, lw=0.4, alpha=0.5)
    k, rods = res.tangent, res.thin_rods
    names = ["tension", "coupling", "torsion"]
    cell = [k[0, 0], 0.5 * (k[0, 3] + k[3, 0]), k[3, 3]]
    thin = [rods[0, 0], 0.5 * (rods[0, 1] + rods[1, 0]), rods[1, 1]]
    x = np.arange(3)
    right.bar(x - 0.2, np.array(cell) / np.array(thin), 0.4, label="cell / thin rods")
    right.axhline(1.0, color="0.3", lw=0.8)
    right.set_xticks(x, names)
    right.set_ylabel("stiffness of the cell over the thin rods")
    lo = min(0.8, float(np.min(np.array(cell) / np.array(thin))) - 0.05)
    right.set_ylim(lo, max(1.2, float(np.max(np.array(cell) / np.array(thin))) + 0.05))
    right.grid(True, axis="y", lw=0.4, alpha=0.5)
    return fig


@tool(
    "strand_mechanics",
    "cables",
    "Strand mechanics",
    "The cell of a strand, one period of its lay lengths along its axis: each wire a beam "
    "whose section deforms (Durville's first-order kinematics: its centre and two "
    "directors), the wires in contact and Coulomb's friction (elements of contact on the "
    "intermediate geometries of the pairs of wires, the crossings found exactly, a "
    "regularized penalty). Under the macroscopic strains of a beam (an axial strain, two "
    "curvatures and a twist carried across the cell by a screw motion, Saadat & Durville "
    "2023), stretched by a tension that presses the wires on one another: its tangent "
    "stiffness (the 4 x 4 of the axial force and the three moments), the tension and "
    "torsion against the thin-rod theory of its wires (Costello), the bending between "
    "Papailiou's bounds (the wires sliding, each bent about its own axis, or stuck, the "
    "strand one section); bent under that tension, the moment against the curvature: the "
    "wires stick, slide, and the cycle leaves the hysteresis of their slips.",
    [
        Field(
            "source",
            "item",
            label="strand",
            none="none: the layers below",
            doc="a strand of the workspace (its layers and lay lengths) in place of the layers",
        ),
        Field(
            "layers",
            "json",
            DEFAULT_LAYERS,
            doc="from the axis out, as the model strand: wires, radius, lay_length, "
            "direction (Z or S); the default the strand of Utting & Jones (1987)",
        ),
        Field("young", "float", 210000.0, label="Young's modulus of the wires", unit="stress"),
        Field("poisson", "float", 0.3, label="Poisson's ratio of the wires"),
        Field(
            "friction",
            "float",
            0.0,
            label="friction between the wires",
            doc="Coulomb's coefficient (0: the wires slide freely)",
        ),
        Field(
            "tension",
            "float",
            1e-4,
            label="tension (axial strain)",
            doc="which presses the wires on one another before the tangent and the bending",
        ),
        Field(
            "elements_per_lay",
            "int",
            24,
            label="elements per lay length",
            doc="quadratic elements along each wire per lay length (and at most four wire "
            "diameters long)",
        ),
        Field(
            "contact_stiffness",
            "float",
            1.0,
            label="stiffness of the contacts",
            doc="of the penalty, relative to Young's modulus times the spacing of the contact "
            "elements (that of a line contact between elastic cylinders)",
        ),
        Field("bending", "bool", False, label="bend the strand under its tension"),
        Field(
            "curvature",
            "float",
            1e-4,
            label="largest curvature",
            unit="1/length",
            when={"bending": [True]},
        ),
        Field("steps", "int", 5, label="steps to the largest curvature", when={"bending": [True]}),
        Field(
            "cycle",
            "bool",
            True,
            label="a cycle",
            doc="back to the opposite curvature and up again: the hysteresis of the slips",
            when={"bending": [True]},
        ),
    ],
    order=1,
    menu="Strands",
    groups=(
        ("Strand", "source"),
        ("Wires", "young"),
        ("Loading", "tension"),
        ("Bending", "bending"),
    ),
)
def strand_mechanics(p: dict, ctx) -> dict:
    from morphogen.beams.elements import Material
    from morphogen.homogenization.strands import RESULTANTS, STRAINS
    from morphogen.homogenization.strands import strand_mechanics as mechanics

    layers = _layers(p)
    young, poisson = float(p["young"]), float(p["poisson"])
    if not young > 0.0 or not -1.0 < poisson < 0.5:
        raise ValueError("wires: a positive Young's modulus, Poisson's ratio in (-1, 0.5)")
    if not 6 <= int(p["elements_per_lay"]) <= 96:
        raise ValueError("elements per lay length: from 6 to 96")
    if not float(p["contact_stiffness"]) > 0.0:
        raise ValueError("stiffness of the contacts: positive")
    bending = bool(p.get("bending"))
    res = mechanics(
        layers,
        Material(young, poisson),
        friction=float(p["friction"]),
        tension=float(p["tension"]),
        elements_per_lay=int(p["elements_per_lay"]),
        contact_stiffness=float(p["contact_stiffness"]),
        curvature=float(p["curvature"]) if bending else None,
        steps=int(given(p, "steps", 5)),
        cycle=bool(p.get("cycle")),
        progress=lambda f, text: ctx.progress(0.05 + 0.9 * f, text),
    )
    ctx.progress(0.96, "results")
    k = res.tangent
    ctx.table([{"": RESULTANTS[i], **{STRAINS[j]: float(k[i, j]) for j in range(4)}}
               for i in range(4)], "tangent",
              "tangent stiffness: the resultants (rows) against the strains (columns)")  # fmt: skip
    rods = res.thin_rods
    rows = [
        {"stiffness": "tension (N / ε)", "cell": k[0, 0], "thin rods": rods[0, 0]},
        {"stiffness": "coupling (N / τ)", "cell": k[0, 3], "thin rods": rods[0, 1]},
        {"stiffness": "coupling (M / ε)", "cell": k[3, 0], "thin rods": rods[1, 0]},
        {"stiffness": "torsion (M / τ)", "cell": k[3, 3], "thin rods": rods[1, 1]},
        {"stiffness": "bending (M1 / κ1)", "cell": k[1, 1], "thin rods": None},
        {"stiffness": "bending, wires sliding (E I min)", "cell": None, "thin rods": res.bounds[0]},
        {"stiffness": "bending, wires stuck (E I max)", "cell": None, "thin rods": res.bounds[1]},
    ]
    ctx.table(rows, "stiffness", "the cell against the thin-rod theory and Papailiou's bounds")
    if res.curve:
        ctx.table(res.curve, "bending", "the bending under tension, step by step")
    ctx.figure(_figure(res), "strand", "moment against curvature; the cell over the thin rods")
    entries = res.entries()
    values = {
        "length of the cell": entries["cell_length"],
        "wires": int(entries["wires"]),
        "unknowns": int(res.cell.assembly.n_dofs),
        "axial force under the tension": entries["tension_force"],
        "torque under the tension": entries["tension_torque"],
        "contact elements (pressing)": f"{int(entries['contact_elements'])} "
        f"({int(entries['contact_pressing'])})",
        "largest penetration": entries["contact_penetration"],
        "tension stiffness / thin rods": k[0, 0] / rods[0, 0],
        "torsion stiffness / thin rods": k[3, 3] / rods[1, 1],
        "bending stiffness / E I min": k[1, 1] / res.bounds[0],
    }
    if res.curve:
        values["moment at the end"] = entries["bending_moment_at_end"]
        values["last slope / E I min"] = entries["bending_final"] / res.bounds[0]
        values["contact elements sliding at the end"] = int(entries["sliding_at_end"])
    title = p["source"]["title"] if p.get("source") else f"a strand of {len(layers)} layers"
    return {"values": values, "title": f"Mechanics of {title}"}
