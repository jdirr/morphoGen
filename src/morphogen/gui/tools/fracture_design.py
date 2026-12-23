"""The cells of the plane designed for their fracture, and their fracture in every direction:
a tool of the tab Design (stochastic fracture topology optimization, Berkovich & Buehler 2026;
:mod:`morphogen.optimization.fracture`) and a tool of the tab Fracture (the rose of a cell,
:mod:`morphogen.fracture.directions`)."""

from __future__ import annotations

import numpy as np

from morphogen.analysis.motifs import MOTIFS
from morphogen.gui.tools import Field, given, tool

OBJECTIVES = (
    ("work", "the work to break it (absorbed energy)"),
    ("peak", "its strength (peak stress)"),
    ("modulus", "its stiffness (deterministic)"),
)
MOTIF_CHOICES = tuple((m, m.replace("_", " ")) for m in MOTIFS)


def _solid_fields() -> list:
    return [
        Field("young", "float", 210.0, label="Young's modulus E₀", unit="stress"),
        Field("poisson", "float", 0.3, label="Poisson's ratio"),
        Field(
            "toughness",
            "float",
            8.0e-4,
            label="toughness G₀",
            doc="critical energy release rate of the solid (energy per unit area)",
        ),
        Field("strength", "float", 0.32, label="tensile strength f₀", unit="stress"),
        Field(
            "length",
            "float",
            label="regularization length",
            unit="length",
            doc="of the phase-field cohesive zone (blank: 2.5 pixels); the peak and the "
            "work do not depend on it",
        ),
        Field(
            "cov",
            "float",
            0.25,
            label="coefficient of variation of f_t and G_c",
            doc="lognormal multipliers of unit mean (0: a deterministic solid)",
        ),
        Field(
            "correlation", "float", 0.15, label="correlation length of the disorder", unit="length"
        ),
        Field("cross", "float", 0.75, label="correlation of f_t and G_c at a point"),
    ]


def _solid(p: dict, width: float, n: int):
    from morphogen.fracture.disorder import Disorder
    from morphogen.fracture.pfczm import CohesiveSolid

    length = given(p, "length", 2.5 * width / n)
    solid = CohesiveSolid(
        young=p["young"],
        poisson=p["poisson"],
        toughness=p["toughness"],
        strength=p["strength"],
        length=length,
    )
    disorder = False
    if p["cov"] > 0.0:
        disorder = Disorder(
            correlation_length=p["correlation"],
            strength_cov=p["cov"],
            toughness_cov=p["cov"],
            cross_correlation=p["cross"],
        )
    return solid, disorder


def _rose_figure(rose, title: str):
    """The polar figure of the specific peak stress and work of a rose (the half-plane
    mirrored: a uniaxial strain along phi and along phi + 180 are the same)."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9.4, 3.9), layout="constrained")
    axes = [fig.add_subplot(1, 3, k + 1, projection="polar") for k in range(3)]
    angles = np.radians(np.concatenate([rose.directions, rose.directions + 180.0]))
    order = np.argsort(angles)
    for ax, q, label in zip(
        axes,
        ("modulus", "peak", "work"),
        ("modulus", "specific peak stress", "specific work"),
        strict=True,
    ):
        y = rose.values(q)
        mean = np.concatenate([y.mean(axis=1), y.mean(axis=1)])
        a = np.append(angles[order], angles[order][0])
        m = np.append(mean[order], mean[order][0])
        ax.plot(a, m, "o-", ms=3)
        ax.set_ylim(0.0, 1.15 * float(m.max()))
        dep = rose.dependence(q)
        ax.set_title(f"{label}\nD = {dep['D']:.3f}", fontsize=9)
        ax.tick_params(labelsize=7)
    fig.suptitle(title, fontsize=10)
    return fig


def _design_figure(density, history):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9.4, 3.9), layout="constrained")
    left, right = fig.subplots(1, 2)
    left.imshow(
        np.tile(density, (2, 2)).T,
        origin="lower",
        cmap="Greys",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    left.set_title("the design, 2 x 2 cells", fontsize=9)
    left.set_xticks([])
    left.set_yticks([])
    it = history["iteration"]
    right.plot(it, -np.asarray(history["loss"]), "-", lw=1, label="CVaR of J / J_ref")
    right.set_xlabel("iteration")
    right.set_ylabel("objective over its reference")
    twin = right.twinx()
    twin.semilogy(it, history["beta"], "--", color="0.5", lw=1)
    twin.set_ylabel("sharpness β", color="0.4")
    right.grid(alpha=0.3)
    right.legend(fontsize=8, frameon=False)
    return fig


@tool(
    "fracture_design",
    "design",
    "Fracture design of a cell",
    "A periodic cell of the plane whose layout of solid is optimized for its fracture "
    "(Berkovich & Buehler 2026): the phase-field cohesive zone model of a solid of "
    "disordered strength and toughness, the cell under a uniaxial strain along a direction, "
    "fixed or random; each iteration draws fresh realizations of the disorder and minimizes "
    "the conditional value at risk of the work (or strength) over them, by the exact "
    "derivatives of their loading paths and the method of moving asymptotes. With random "
    "directions, the cells found fail alike in every direction without any symmetry. The "
    "design, the history, then the rose of the design in twelve directions and the "
    "canonical motif it is nearest to. A demonstration at these sizes: the objective of a "
    "few realizations is noisy, and short runs may not improve on their start; the paper's "
    "designs took 100 x 100 pixels and 1000 iterations (morphogen optimize, a section "
    "fracture_design).",
    [
        Field("pixels", "int", 24, label="pixels across the cell"),
        Field("objective", "choice", "work", choices=OBJECTIVES),
        Field(
            "direction",
            "choice",
            "random",
            choices=(
                ("random", "random: a direction drawn for each realization"),
                ("fixed", "fixed"),
            ),
        ),
        Field(
            "angle",
            "float",
            0.0,
            label="angle of the loading",
            unit="degrees",
            when={"direction": "fixed"},
        ),
        Field("fraction", "float", 0.35, label="solid fraction"),
        Field(
            "start",
            "choice",
            "squashed_honeycomb",
            label="initial design",
            choices=(("uniform", "uniform, with a dip at the centre (the paper)"), *MOTIF_CHOICES),
            doc="a canonical motif starts from a network of walls (a warm start, sharper "
            "projection from the start); from a uniform grey, short runs stay grey",
        ),
        Field("iterations", "int", 40),
        Field("batch", "int", 2, label="realizations per iteration"),
        Field(
            "move",
            "float",
            0.03,
            label="move limit",
            doc="the largest change of a design variable per iteration (the paper: "
            "0.012, over 1000 iterations)",
        ),
        Field("strain", "float", 0.02, label="strain at the end"),
        Field("steps", "int", 16, label="steps of the loading"),
        Field("sweeps", "int", 2, label="staggered sweeps per step"),
        *_solid_fields(),
        Field(
            "certify",
            "bool",
            True,
            label="the rose of the design",
            doc="its fracture in twelve directions, on fresh realizations",
        ),
        Field("realizations", "int", 3, label="realizations of the rose", when={"certify": True}),
        Field("seed", "int", 1),
    ],
    order=3,
    groups=(("Solid", "young", True), ("Result", "certify")),
)
def fracture_design(p: dict, ctx) -> dict:
    from morphogen.analysis.motifs import nearest_motif
    from morphogen.optimization.fracture import optimize_fracture

    n = int(p["pixels"])
    if not 12 <= n <= 128:
        raise ValueError("pixels across the cell: from 12 to 128")
    if not 0.05 <= p["fraction"] <= 0.95:
        raise ValueError("solid fraction: from 0.05 to 0.95")
    iterations = int(p["iterations"])
    if not 1 <= iterations <= 2000:
        raise ValueError("iterations: from 1 to 2000")
    solid, disorder = _solid(p, 1.0, n)
    direction = "random" if p["direction"] == "random" else float(p["angle"])

    def callback(it, record) -> bool:
        ctx.progress(
            0.8 * it / iterations,
            f"iteration {it}: objective {-record['loss']:.3f} of its reference",
        )
        return False

    design = optimize_fracture(
        (n, n),
        solid=solid,
        disorder=disorder,
        objective=p["objective"],
        direction=direction,
        volume_fraction=p["fraction"],
        batch=int(p["batch"]),
        iterations=iterations,
        move=p["move"],
        strain=p["strain"],
        steps=int(p["steps"]),
        sweeps=int(p["sweeps"]),
        beta_factor=2.0,
        beta_interval=max(4, iterations // 8),
        initial=None if p["start"] == "uniform" else p["start"],
        beta_start=1.0 if p["start"] == "uniform" else 8.0,
        seed=p["seed"],
        callback=callback,
    )
    history = design.history
    ctx.table(
        [dict(zip(history, v, strict=True)) for v in zip(*history.values(), strict=True)],
        "history",
        "iterations of the design",
    )
    ctx.figure(_design_figure(design.density, history), "design", "the design and its history")
    binary = design.binary()
    values = {
        "solid fraction (densities)": design.solid_fraction,
        "solid fraction (black and white)": float(binary.mean()),
        "iterations": design.iterations,
        "final sharpness β": history["beta"][-1],
        "final objective over its reference (CVaR)": -history["loss"][-1],
        "time (s)": design.time_s,
    }
    if binary.any() and not binary.all():
        motif = nearest_motif(binary)
        d = motif["descriptors"]
        values.update(
            {
                "nearest canonical motif": motif["motif"].replace("_", " "),
                "pores per cell": d["pores"],
                "neighbours of a pore": d["neighbours"],
                "topological disorder μ2": d["mu2"],
                "coefficient of variation of the walls": d["wall_cv"],
                "anisotropy of the walls": d["anisotropy"],
            }
        )
    if p["certify"]:
        from morphogen.fracture.directions import fracture_rose

        ctx.progress(0.8, "the rose of the design")
        rose = fracture_rose(
            binary,
            solid=solid,
            disorder=disorder,
            realizations=int(p["realizations"]),
            strain=p["strain"],
            steps=int(p["steps"]),
            sweeps=int(p["sweeps"]),
            seed=int(p["seed"]) + 1,
            progress=lambda f, text: ctx.progress(0.8 + 0.18 * f, text),
        )
        ctx.figure(
            _rose_figure(rose, "the black-and-white design"),
            "rose",
            "the design in twelve directions",
        )
        summary = rose.summary()
        ctx.table(_rose_rows(rose), "rose", "the twelve directions (specific values)")
        for q, label in (("peak", "peak stress"), ("work", "work")):
            values[f"D of the {label}"] = summary[q]["D"]
            values[f"swing of the {label}"] = summary[q]["swing"]
        values["D of the modulus"] = summary["modulus"]["D"]
    return {"values": values}


def _rose_rows(rose) -> list[dict]:
    peak, work, mod = rose.values("peak"), rose.values("work"), rose.values("modulus")
    return [
        {
            "direction (degrees)": float(a),
            "modulus": float(mod[k, 0]),
            "specific peak stress": float(peak[k].mean()),
            "specific work": float(work[k].mean()),
        }
        for k, a in enumerate(rose.directions)
    ]


@tool(
    "fracture_rose",
    "fracture",
    "Fracture of a cell in every direction",
    "The fracture of a periodic cell of the plane under a uniaxial strain along twelve "
    "directions (every 15°), on the same realizations of the disorder of its solid in every "
    "direction (Berkovich & Buehler 2026): the phase-field cohesive zone model, its strength "
    "and toughness lognormal and correlated in space. The cell: a canonical motif (hexagons, "
    "squashed honeycomb, squares, triangles, kagome, running bond, Voronoi foam) at a solid "
    "fraction, or a planar section of a morphology of the workspace. Its modulus, peak "
    "stress and work in each direction, and how much each depends on the direction: D, the "
    "spread of their log means over the directions corrected for the noise of the "
    "realizations, and the swing, the largest mean over the smallest.",
    [
        Field(
            "cell",
            "choice",
            "hexagon",
            choices=(*MOTIF_CHOICES, ("morphology", "a section of a morphology of the workspace")),
        ),
        Field("source", "item", label="morphology", when={"cell": "morphology"}),
        Field(
            "phase", "int", 1, label="solid phase of the morphology", when={"cell": "morphology"}
        ),
        Field("fraction", "float", 0.35, label="solid fraction of the motif"),
        Field("pixels", "int", 32, label="pixels across the cell"),
        Field("realizations", "int", 4),
        Field("strain", "float", 0.02, label="strain at the end"),
        Field("steps", "int", 24, label="steps of the loading"),
        Field("sweeps", "int", 2, label="staggered sweeps per step"),
        *_solid_fields(),
        Field("seed", "int", 1),
    ],
    order=7,
    menu="Phase field",
    groups=(("Solid", "young", True),),
)
def fracture_rose_tool(p: dict, ctx) -> dict:
    from morphogen.analysis.motifs import cellular_descriptors, motif_cell
    from morphogen.fracture.directions import fracture_rose

    n = int(p["pixels"])
    if not 12 <= n <= 128:
        raise ValueError("pixels across the cell: from 12 to 128")
    if p["cell"] == "morphology":
        if not p.get("source"):
            raise ValueError("morphology: choose one in the workspace")
        image = p["source"]["micro"].voxelize(shape=n)
        data = np.asarray(image.data)
        binary = (data[:, :, data.shape[2] // 2] == int(p["phase"])).astype(np.uint8)
        width = float(image.spacing[0]) * binary.shape[0]
        title = f"a section of {p['source']['title']}"
    else:
        shape = (
            (n, round(n * np.sqrt(3.0)))
            if p["cell"] in ("hexagon", "triangular", "kagome")
            else (n, n)
        )
        binary = motif_cell(p["cell"], shape, fraction=p["fraction"], seed=p["seed"])
        width = 1.0
        title = p["cell"].replace("_", " ")
    if not binary.any() or binary.all():
        raise ValueError("the cell is all solid or all void")
    solid, disorder = _solid(p, width, binary.shape[0])
    ctx.progress(0.02, "the paths")
    rose = fracture_rose(
        binary,
        width=width,
        solid=solid,
        disorder=disorder,
        realizations=int(p["realizations"]),
        strain=p["strain"],
        steps=int(p["steps"]),
        sweeps=int(p["sweeps"]),
        seed=p["seed"],
        progress=lambda f, text: ctx.progress(0.02 + 0.9 * f, text),
    )
    ctx.figure(_rose_figure(rose, title), "rose", "the cell in twelve directions")
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9.4, 3.6), layout="constrained")
    left, right = fig.subplots(1, 2)
    left.imshow(np.tile(binary, (2, 2)).T, origin="lower", cmap="Greys", interpolation="nearest")
    left.set_title("the cell, 2 x 2", fontsize=9)
    left.set_xticks([])
    left.set_yticks([])
    for k in range(0, len(rose.directions), 3):
        right.plot(
            rose.strain, rose.curves[k] / rose.solid_fraction, label=f"{rose.directions[k]:g}°"
        )
    right.set_xlabel("strain along the direction")
    right.set_ylabel("specific stress along it")
    right.legend(fontsize=8, frameon=False)
    right.grid(alpha=0.3)
    ctx.figure(fig, "curves", "the cell and its mean curves")
    ctx.table(_rose_rows(rose), "rose", "the twelve directions (specific values)")
    summary = rose.summary()
    d = cellular_descriptors(binary, width=width)
    values = {"solid fraction": rose.solid_fraction}
    for q, label in (("modulus", "modulus"), ("peak", "peak stress"), ("work", "work")):
        values[f"mean specific {label}"] = summary[q]["mean"]
        values[f"D of the {label}"] = summary[q]["D"]
        values[f"swing of the {label}"] = summary[q]["swing"]
        values[f"worst direction of the {label} (°)"] = summary[q]["worst_direction"]
    values["CVaR 0.5 of the specific work"] = summary["work"]["cvar50"]
    values["pores per cell"] = d["pores"]
    values["neighbours of a pore"] = d["neighbours"]
    return {"values": values, "title": f"Fracture rose of {title}"}
