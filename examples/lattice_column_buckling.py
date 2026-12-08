"""Finite lattice columns: which level of their hierarchy buckles first, and where.

Octet columns of Ti-6Al-4V struts (cells of 5 mm, struts of 0.2 mm radius, penalized
joints) are compressed between two rigid plates. Short columns buckle locally (their
struts, between their nodes), long ones globally (the column as a whole, as Euler's): the
critical load against the length shows the transition. Between plates, the struts at the
rims of the end faces of a wide column buckle first: a mode localized near the
boundaries. A hierarchical column, an octet column whose struts are lattice beams, buckles
at the level that its lattice beams set: the column as a whole, the lattice beams (its
level-0 struts) between its nodes, or the struts inside them (theory notes, §218).

Usage: python examples/lattice_column_buckling.py [output directory]
       (about two minutes; the figure lattice_column_buckling.png and the results as JSON)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from morphogen.lattices import (
    LatticeBeam,
    column_conditions,
    lattice_structure,
    linear_buckling,
    nested_lattice,
    strut_frame,
    with_plates,
)

out = Path(sys.argv[1] if len(sys.argv) > 1 else "out/lattice_column_buckling")
out.mkdir(parents=True, exist_ok=True)
MATERIAL, UNITS = "Ti-6Al-4V", "MPa mm"  # moduli in MPa, lengths in mm, forces in N
CELL, RADIUS = 5.0, 0.2
results = {}


def column(cells, family="octet", radius=RADIUS):
    """A column of ``cells`` between two rigid plates, along z."""
    structure = lattice_structure(cells, CELL, (family,), radius)
    return with_plates(strut_frame(structure, MATERIAL, units=UNITS, axis="z"))


def run(frame, ends="pinned", **options):
    t = time.perf_counter()
    res = linear_buckling(frame, column_conditions(frame, ends=ends), **options)
    report = res.report(0)
    print(f"  {res.info['dofs']:7d} dofs, {time.perf_counter() - t:5.1f} s: {report.describe()}")
    return res, report


# -- 1. the transition from local to global buckling -------------------------------------------
print("octet columns of 2 x 2 cells, pinned between plates:")
sweep = []
for n in (2, 3, 4, 6, 8, 10, 12, 14, 16, 20, 24):
    print(f" {n} cells:", end="")
    res, report = run(column((2, 2, n)), modes=4)
    sweep.append({"cells": n, "length": n * CELL, **report.to_dict()})
    if n in (4, 16):
        results[f"mode_{n}"] = res
results["sweep"] = sweep

# -- 2. a mode localized near the boundaries ---------------------------------------------------
print("a wide octet column of 4 x 4 x 4 cells, clamped between plates:")
wide, report = run(column((4, 4, 4)), ends="clamped", modes=4)
forces = -wide.strut_forces()
mid = 0.5 * (wide.frame.nodes[wide.frame.struts[:, 0]] + wide.frame.nodes[wide.frame.struts[:, 1]])
bow = report.members[0]
inner = (mid[:, 2] > CELL) & (mid[:, 2] < 3 * CELL) & (forces > 0)
print(
    f"  the strut that bows the most, at {np.round(mid[bow], 2)} mm, carries "
    f"{forces[bow] / np.median(forces[inner]):.2f} times the median compression of the inner cells"
)
results["wide"] = wide
print("a bcc column of 4 x 4 x 4 cells, clamped between plates:")
run(column((4, 4, 4), "bcc", 0.25), ends="clamped", modes=2)

# -- 3. hierarchical columns: the level that buckles first -------------------------------------
print("an octet column of 1 x 1 x 4 cells whose struts are lattice beams:")
coarse = column((1, 1, 4))
designs = {
    "octet beams": LatticeBeam("octet", cells=4, radius=0.05),
    "cubic beams": LatticeBeam("cubic", cells=5, radius=0.08),
    "thin octet beams": LatticeBeam("octet", cells=4, radius=0.025),
}
hierarchy = {}
for name, beam in designs.items():
    print(f" {name} ({beam.cells} cells, struts of {beam.radius} of a cell):", end="")
    res, report = run(nested_lattice(coarse, beam), modes=4, joints="none", elements=2)
    hierarchy[name] = res
    results[f"hierarchy {name}"] = report.to_dict()

summary = {k: v for k, v in results.items() if not hasattr(v, "modes")}
(out / "lattice_column_buckling.json").write_text(json.dumps(summary, indent=1))

# -- the figure ---------------------------------------------------------------------------------
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection  # noqa: E402

LEVEL = {"structure": "#257de0", "level-0 struts": "#f47230", "struts": "#00b894"}
INK, SECOND, GRID, AXIS, PALE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#d9d9d9"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS,
                     "axes.labelcolor": SECOND, "xtick.color": SECOND, "ytick.color": SECOND,
                     "text.color": INK})  # fmt: skip


def draw_mode(ax, res, title, k=0, scale=None):
    """The beams of mode ``k`` displaced, those of the members that bow the most in the
    colour of the level that governs it, the others pale."""
    mesh, mode, report = res.mesh, res.modes[k], res.report(k)
    level = res.levels[report.level]
    score = res.scores(k)[report.level]
    member = level.member[mesh.strut]
    if report.level == 0:  # global: the beams by the amplitude of the mode
        value = np.linalg.norm(mode[mesh.elements, :3], axis=2).mean(axis=1)
    else:
        value = np.where(member >= 0, score[np.maximum(member, 0)], 0.0)
    t = np.clip(value / value.max(), 0.0, 1.0) ** 1.5
    tint = np.array(to_rgb(LEVEL.get(report.name, LEVEL["struts"])))
    colors = (1 - t)[:, None] * np.array(to_rgb(PALE)) + t[:, None] * tint
    used = np.unique(mesh.elements)
    size = float(np.ptp(mesh.nodes[used], axis=0).max())
    p = mesh.nodes + (0.06 * size if scale is None else scale) * mode[:, :3]
    order = np.argsort(t)  # the bowing beams drawn last, on top
    ax.add_collection3d(Line3DCollection(p[mesh.elements][order], colors=colors[order],
                                         linewidths=(0.35 + 1.4 * t)[order]))  # fmt: skip
    lo, hi = p[used].min(axis=0), p[used].max(axis=0)
    for setter, a, b in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), lo, hi, strict=True):
        setter(a, b)
    ax.set_box_aspect(hi - lo)
    ax.view_init(elev=12, azim=-58)
    ax.set_axis_off()
    ax.set_title(title, fontsize=8.5, color=INK, loc="center", pad=0)


fig = plt.figure(figsize=(13.33, 7.5), dpi=150)
grid = fig.add_gridspec(2, 4, width_ratios=[1.55, 1, 1, 1], left=0.06, right=0.99, top=0.86,
                        bottom=0.08, wspace=0.12, hspace=0.32)  # fmt: skip
fig.text(0.06, 0.955, "Finite lattice columns: which level buckles first, and where",
         fontsize=15, weight="semibold", color=INK)  # fmt: skip
fig.text(0.06, 0.915, "morphoGen: linear buckling of the struts as Timoshenko beams, each mode "
         "given to the level whose members bow the most. Octet cells of 5 mm, Ti-6Al-4V, "
         "between rigid plates.", fontsize=9.5, color=SECOND)  # fmt: skip

# a. critical load against the length
ax = fig.add_subplot(grid[0, 0])
lengths = np.array([s["length"] for s in sweep])
loads = np.array([s["factor"] for s in sweep])
level = np.array([s["name"] for s in sweep])
glob = level == "structure"
if glob.sum() >= 2:
    ref = loads[glob][-1] * (lengths[glob][-1] / lengths) ** 2
    ax.loglog(lengths, ref, color=AXIS, lw=1.0, zorder=1)
    ax.text(lengths[-1], ref[-1] * 1.25, "∝ 1/L²", color=SECOND, ha="right", fontsize=8)
for name, label in (
    ("struts", "struts buckle (local)"),
    ("structure", "the column buckles (global)"),
):
    sel = level == name
    ax.loglog(lengths[sel], loads[sel], "o", ms=7, color=LEVEL[name], mec="white", mew=1.5,
              label=label, zorder=3)  # fmt: skip
ax.set_xlabel("length of a column of 2 × 2 × n cells (mm)")
ax.set_ylabel("critical load (N)")
ax.grid(True, which="major", color=GRID, lw=0.8)
ax.legend(frameon=False, loc="lower left", fontsize=8.5)
ax.set_title("a. The transition from local to global buckling", loc="left", fontsize=10, color=INK)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)

# b. the modes
for col, (res, title) in enumerate(
    (
        (results["mode_4"], "4 cells: the struts buckle\nthroughout (local)"),
        (results["mode_16"], "16 cells: the column\nbuckles (global)"),
        (wide, "4 × 4 × 4 clamped: the struts at\nthe rims of the end faces buckle"),
    )
):
    draw_mode(fig.add_subplot(grid[0, col + 1], projection="3d"), res, title)
fig.text(0.415, 0.86, "b. First modes", fontsize=10, color=INK)

# c. the hierarchical columns: the shares of the levels
ax = fig.add_subplot(grid[1, 0])
names = list(hierarchy)
lefts = np.zeros(len(names))
for j, lev in enumerate(("structure", "level-0 struts", "struts")):
    shares = np.array([hierarchy[n].report(0).shares[j] for n in names])
    ax.barh(names, shares, left=lefts, height=0.5, color=LEVEL[lev], edgecolor="white", lw=2,
            label={"structure": "the column", "level-0 struts": "the lattice beams",
                   "struts": "the struts"}[lev])  # fmt: skip
    for i, s in enumerate(shares):
        if s > 0.4:
            ax.text(lefts[i] + s / 2, i, f"{s:.2f}", ha="center", va="center", color="white",
                    fontsize=8.5, weight="semibold")  # fmt: skip
    lefts += shares
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("share of the levels in the first mode")
ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0.0, -0.16), fontsize=8.5)
ax.set_title("c. Octet columns whose struts are lattice beams", loc="left", fontsize=10, color=INK)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.tick_params(axis="y", length=0)
for col, name in enumerate(names):
    report = hierarchy[name].report(0)
    what = {"structure": "the column buckles", "level-0 struts": "the lattice beams buckle",
            "struts": "the struts buckle"}[report.name]  # fmt: skip
    draw_mode(
        fig.add_subplot(grid[1, col + 1], projection="3d"), hierarchy[name], f"{name}:\n{what}"
    )
fig.text(0.415, 0.415, "d. First modes of the hierarchical columns", fontsize=10, color=INK)
fig.savefig(out / "lattice_column_buckling.png", dpi=150, facecolor="white")
print(f"wrote {out / 'lattice_column_buckling.png'}")
