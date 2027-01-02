"""The plane elasticity of lattices without a period: their stiffness read inside a box, the
Poisson's ratio of the family of the hat, isotropic auxetic lattices of arcs, and Penrose's
rhombi as springs (theory notes §467 to §470).

1. The Young's modulus of a Penrose lattice in boxes of 10 to 80 edges, without a period,
   against that of a large periodic approximant, and ``frame_gap``, which tells how far the
   box may be from the infinite tiling.
2. The Poisson's ratio of the lattices of Tile(a, b), from the comet to the chevron, by the
   ratio of their two sides: isotropic, from -0.05 to 0.63.
3. Penrose's rhombi whose edges are bent into arcs to alternate sides and thicker at the
   nodes, by the sagitta of the arcs: auxetic in every direction alike, as frames of
   beams and, with ``--solids``, as sheets in plane stress meshed wall by wall.
4. Springs along the edges and at the corners of Penrose's rhombi, by the ratio of their
   stiffnesses, against the limits printed by Rieger & Danescu (arXiv 2612.48062), and the
   Poisson's ratio of -1/3 of stiff corners.

The tables are written as CSV files, and the curves drawn, in ``out/aperiodic_elasticity``.

    python examples/aperiodic_elasticity.py              # half a minute
    python examples/aperiodic_elasticity.py --solids     # two minutes more
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

import morphogen as mg
from morphogen.homogenization.materials import Material
from morphogen.homogenization.plane_specimens import PlaneCell
from morphogen.mesh.triangles import section_mesh
from morphogen.models import AperiodicTiling
from morphogen.validation import penrose_springs as springs

OUT = Path("out/aperiodic_elasticity")
INK, GREY = "#191919", "#666666"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def table(name: str, header: list[str], rows: list) -> None:
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows([[f"{v:.6g}" if isinstance(v, float) else v for v in r] for r in rows])


def summary(model: AperiodicTiling, size, seed: int = 1, periodic: bool = False) -> dict:
    domain = mg.Domain(size=(*size, 0.4), periodic=periodic)
    return model.generate(domain, seed=seed).metadata["summary"]


def approximant(order: int, **options) -> dict:
    model = AperiodicTiling(tiling="penrose", approximant=order, frame_stiffness=True, **options)
    return summary(model, model.period()[:2], periodic=True)


def boxes(realizations: int = 4) -> list:
    """Young's modulus over that of the approximant of order 6, by the side of the box."""
    rows = []
    for radius in (0.03, 0.05):
        exact = approximant(6, radius=radius)["frame_young"]
        model = AperiodicTiling(tiling="penrose", radius=radius, frame_stiffness=True)
        for size in (10, 20, 40, 80):
            s = [summary(model, (size, size), seed) for seed in range(realizations)]
            young = np.array([v["frame_young"] for v in s]) / exact
            rows.append([radius, size, float(young.mean()), float(young.std(ddof=1)),
                         float(np.mean([v["frame_gap"] for v in s]))])  # fmt: skip
            print(f"  radius {radius}, box {size:3d}: E / E(approximant) {rows[-1][2]:.4f} "
                  f"+- {rows[-1][3]:.4f}, gap {rows[-1][4]:.3f}")  # fmt: skip
    table("boxes", ["radius", "box", "young_ratio", "deviation", "frame_gap"], rows)
    return rows


def hats(size: float = 60.0) -> list:
    """The Poisson's ratio of Tile(a, b), sides of mean length 1, by b / a."""
    rows = []
    for ratio in np.geomspace(0.05, 20.0, 19):
        a = 2.0 / (1.0 + ratio)
        model = AperiodicTiling(tiling="hat", edge=a, long_side=ratio * a, frame_stiffness=True,
                                radius=0.005 * a * min(1.0, ratio))  # fmt: skip
        s = summary(model, (size, size))
        rows.append([float(ratio), s["frame_poisson"], s["frame_anisotropy"]])
    table("hats", ["b_over_a", "poisson", "anisotropy"], rows)
    low = min(rows, key=lambda r: r[1])
    print(f"  from {max(r[1] for r in rows):+.3f} to {low[1]:+.3f} (b = {low[0]:.2f} a)")
    return rows


def arcs() -> list:
    """The Poisson's ratio of the frames of arcs, by their sagitta and the part of the struts
    whose radius is four times larger."""
    rows = []
    for share in (0.0, 0.5, 0.7):
        ends = {"end_ratio": 4.0, "end_share": share} if share else {}
        for h in np.linspace(0.0, 0.3, 13):
            s = approximant(4, radius=0.03, curvature=float(h), **ends)
            rows.append([share, float(h), s["frame_poisson"], s["frame_young"],
                         s["frame_anisotropy"]])  # fmt: skip
        print(f"  thick ends over {share:.0%} of the struts: {rows[-1][2]:+.3f} at sagitta 0.3")
    table("arcs", ["end_share", "sagitta", "poisson", "young", "anisotropy"], rows)
    return rows


def solids() -> list:
    """The same lattices (thick ends over 0.7) as sheets in plane stress."""
    rows = []
    for h in (0.15, 0.2, 0.25, 0.3):
        model = AperiodicTiling(tiling="penrose", approximant=2, radius=0.03, curvature=h,
                                end_ratio=4.0, end_share=0.7)  # fmt: skip
        domain = mg.Domain(size=(*model.period()[:2], 0.4))
        mesh = section_mesh(model.generate(domain, seed=1), size=0.02, phases="solid", order=2)
        cell = PlaneCell(mesh, Material(young=1.0, poisson=0.3))
        lam, mu = springs.lame(cell.stiffness_tensor)
        rows.append([h, springs.poisson(lam, mu), cell.fraction])
        print(f"  sagitta {h}: {rows[-1][1]:+.3f}, a solid fraction of {rows[-1][2]:.3f}")
    table("solids", ["sagitta", "poisson", "solid_fraction"], rows)
    return rows


def network(order: int = 6) -> list:
    """The Poisson's ratio of the springs by ``atan(k2 / k1)``, and the limits of the paper."""
    for law, found in springs.compare(8).items():
        print(f"  {law}: lambda, mu = {found['computed'][0]:.4f}, {found['computed'][1]:.4f}, "
              f"the paper {found['paper'][0]:.4f}, {found['paper'][1]:.4f}")  # fmt: skip
    rows = []
    for law in ("keating", "angular"):
        for degrees in np.r_[1.0, np.arange(3.0, 90.0, 3.0), 89.0, 89.9]:
            t = math.radians(degrees)
            lam, mu = springs.penrose_moduli(order, math.cos(t), math.sin(t), law)
            rows.append([law, float(degrees), springs.poisson(lam, mu)])
    table("springs", ["law", "degrees", "poisson"], rows)
    return rows


def draw(box, hat, arc, solid, spring) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GREY, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY,
                         "lines.linewidth": 1.8, "lines.markersize": 5.5})  # fmt: skip
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.0), constrained_layout=True)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)

    ax = axes[0, 0]
    for radius, colour, marker in ((0.03, BLUE, "o"), (0.05, ORANGE, "s")):
        r = np.array([v[1:] for v in box if v[0] == radius], dtype=float)
        ax.errorbar(r[:, 0], r[:, 1], r[:, 2], color=colour, marker=marker, capsize=3,
                    label=f"struts of radius {radius:g}")  # fmt: skip
    ax.axhline(1.0, color=GREY, linewidth=1.0, linestyle="--")
    ax.set(xscale="log", xlabel="side of the box (edges)",
           ylabel="Young's modulus over that of the approximant",
           title="Penrose rhombi in a box, without a period")  # fmt: skip
    ax.set_xticks([10, 20, 40, 80], ["10", "20", "40", "80"])
    ax.minorticks_off()
    ax.legend(frameon=False)

    def ratio(ax, **labels) -> None:
        ax.axhline(0.0, color=GREY, linewidth=1.0)
        ax.set(ylabel="Poisson's ratio", **labels)

    ax = axes[0, 1]
    r = np.array(hat, dtype=float)
    ax.plot(r[:, 0], r[:, 1], color=BLUE, marker="o")
    ax.set_xscale("log")
    ratio(ax, xlabel="b / a, the ratio of the two sides", title="Lattices of Tile(a, b)")
    for name, x, where in (("turtle", 3**-0.5, (1.2, 0.3)), ("hat", 3**0.5, (1.73, 0.07))):
        ax.annotate(name, (x, np.interp(math.log(x), np.log(r[:, 0]), r[:, 1])), where,
                    ha="center", arrowprops={"arrowstyle": "-", "color": GREY})  # fmt: skip

    ax = axes[1, 0]
    for share, colour, marker, name, where in (
        (0.0, BLUE, "o", "struts of one radius", (0.16, 0.62)),
        (0.5, ORANGE, "s", "ends 4 times thicker, over 0.5", (0.155, -0.13)),
        (0.7, AQUA, "^", "over 0.7", (0.035, -0.3)),
    ):
        r = np.array([v[1:3] for v in arc if v[0] == share], dtype=float)
        ax.plot(r[:, 0], r[:, 1], color=colour, marker=marker)
        ax.text(*where, name)
    if solid:
        r = np.array(solid, dtype=float)
        ax.plot(r[:, 0], r[:, 1], color=INK, marker="D", linestyle="none", markerfacecolor="white")
        ax.text(0.075, -0.82, "as a solid")
    ax.set_ylim(-1.0, 1.1)
    ratio(ax, xlabel="sagitta of the arcs over their length",
          title="Penrose rhombi of alternate arcs")  # fmt: skip

    ax = axes[1, 1]
    names = {"keating": "Kirkwood-Keating corners", "angular": "corners of the angle alone"}
    for law, colour in (("keating", BLUE), ("angular", ORANGE)):
        r = np.array([v[1:] for v in spring if v[0] == law], dtype=float)
        ax.plot(r[:, 0], r[:, 1], color=colour, label=names[law])
        lowest, at = springs.LOWEST[law]
        t = math.degrees(math.atan(0.1))
        ax.plot([t, at], [springs.poisson(*springs.PAPER[law]), lowest], color=colour, marker="o",
                markerfacecolor="white", linestyle="none")  # fmt: skip
    ax.plot([], [], color=INK, marker="o", markerfacecolor="white", linestyle="none",
            label="Rieger & Danescu")  # fmt: skip
    ax.axhline(-1.0 / 3.0, color=GREY, linewidth=1.0, linestyle="--")
    ax.text(1.0, -0.32, "-1/3", color=GREY, va="bottom")
    ratio(ax, xlabel="atan(corner / edge stiffness) (degrees)", title="Penrose rhombi as springs")
    ax.legend(frameon=False)
    fig.savefig(OUT / "aperiodic_elasticity.png", dpi=200)
    print(f"  {OUT / 'aperiodic_elasticity.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--solids", action="store_true", help="the arcs as solids too")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    print("Penrose lattices read in a box")
    box = boxes()
    print("the Poisson's ratio of Tile(a, b)")
    hat = hats()
    print("arcs to alternate sides, as frames")
    arc = arcs()
    solid = []
    if args.solids:
        print("the same as solids in plane stress")
        solid = solids()
    print("Penrose's rhombi as springs")
    draw(box, hat, arc, solid, network())


if __name__ == "__main__":
    main()
