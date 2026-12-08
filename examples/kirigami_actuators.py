"""The multi-cut actuators of the line notation of kirigami, computed with the shell.

The actuators of Sec. VI of Hanakata (2026, arXiv:2612.00034), traced there from the
designs of Dias et al. (2017), are PET sheets (0.127 mm) stretched between clamped ends
whose cuts make a part of the sheet lift, pitch, roll or yaw by tens of degrees: two
parallel cuts lift the strip between them; a ribbon hung on two ligaments pitches about
the cross axis when the edge cracks through its ligaments are long (a concave cell) and
only lifts when they are short (a convex cell); the two halves of a panel roll about the
pull; an elliptical leaf hung on two S-shaped strips yaws in its plane. Cells in series
share the stretch: three pitch cells in a chain turn together, and a supercell of pitch
and roll cells deploys them in sequence. Each is run with the geometrically exact
Kirchhoff-Love shell (morphogen.kirigami.Shell), its motion measured by probes, pairs of
points on the moving part, and compared with the values of the paper.

    python kirigami_actuators.py                 # all of them: about four hours
    python kirigami_actuators.py pitch_concave   # one of them

The figures are written to kirigami_actuators.png (the motions against the stretch, the
paper's values as circles) and kirigami_actuators_shapes.png (the sheets at the end of
their paths): those of the guide (docs/kirigami.md, Sec. 7).
"""

import sys
import time

import numpy as np

from morphogen.kirigami import PET, Shell, check, corpus, mesh_sheet
from morphogen.kirigami.notation import Cut, Hole, Pattern, freeform, parse

PITCH = corpus.get("pitch actuator cell").string  # the concave cell: cracks of 18.75 mm
ROLL = corpus.get("roll actuator cell").string


def supercell() -> str:
    """The supercell [A, B; B, A] of the pitch cell (A) and the roll cell (B) on a sheet of
    290 x 121 mm (the paper's Sec. II I): two rows of 60 mm, a slot of 1 mm between them
    that stops 10 mm short of the clamped ends, the cracks that meet it written as slots of
    1 mm overlapping it, the top row the inversion of the bottom one through the centre."""
    length, width = 290.0, 121.0
    cuts, holes = [], []
    for string, cell, centre in ((PITCH, 180.0, 72.5), (ROLL, 150.0, 217.5)):
        p = parse(string).pattern(cell, 60.0)
        shift = np.array([centre - cell / 2, 0.0])
        for c in p.cuts:
            q = np.asarray(c.points, dtype=float) + shift
            on_slot = np.abs(q[:, 1] - 60.0) < 1e-9
            kerf = 1.0 if on_slot.any() else c.kerf
            q[on_slot, 1] = 60.5
            cuts.append(Cut(q, kerf, c.kind))
        holes += [Hole(np.asarray(h.points, dtype=float) + shift) for h in p.holes]
    corner = np.array([length, width])  # the inversion through the centre: corner - point
    top_cuts = [Cut(corner - c.points, c.kerf, c.kind) for c in cuts]
    top_holes = [Hole(corner - h.points) for h in holes]
    slot = Cut(np.array([[10.0, 60.5], [280.0, 60.5]]), 1.0, "polyline")
    whole = Pattern(length, width, (*cuts, *top_cuts, slot), (*holes, *top_holes))
    return freeform(whole)


def ribbon(x: float, y: float):
    """A segment of 60 mm along the pull through the middle of the ribbon of a pitch cell."""
    return ((x - 30.0, y), (x + 30.0, y))


def halves(x: float, y: float):
    """Segments across the pull on the two halves of the panel of a roll cell centred at
    (x, y), 9 mm beside its middle, from 10 to 25 mm off the fold."""
    return {"top": ((x + 9.0, y + 10.0), (x + 9.0, y + 25.0)),
            "bottom": ((x + 9.0, y - 10.0), (x + 9.0, y - 25.0))}  # fmt: skip


# each actuator: its string and sheet (mm), the element size at its cuts (None: 1 mm) and
# far from them (by default ten times as large, at most a tenth of the sheet), the
# largest stretch Delta/L, its probes and what the figure shows of them, the buckling
# mode(s) that seed its path (by default the first), and the values of the paper
# (Delta/L: {"probe" or "probe:kind": degrees or mm})
CASES = {
    "two_cuts": dict(string="(V40@5,0){mx}", sheet=(182.0, 100.0), h_cut=0.8, h_far=6.0,
                     strain=0.0034, probes={"strip": ((91.0, 45.0), (91.0, 55.0))}, kind="lift",
                     title="two cuts: lift", paper={0.0034: {"strip:lift": 2.65}}),
    "pitch_concave": dict(string=PITCH, sheet=(180.0, 60.0), h_cut=0.4, strain=0.062,
                          probes={"ribbon": ribbon(90.0, 30.0)}, title="concave cell: pitch",
                          paper={0.01: {"ribbon": 37.0}, 0.03: {"ribbon": 61.0},
                                 0.05: {"ribbon": 67.0}}),
    "pitch_convex": dict(string=PITCH.replace("K18.75@0", "K8@0"), sheet=(180.0, 60.0),
                         h_cut=0.8, strain=0.057, probes={"ribbon": ribbon(90.0, 30.0)},
                         title="convex cell: pitch",
                         paper={0.02: {"ribbon": 0.1}, 0.05: {"ribbon": 0.1}}),
    "roll": dict(string=ROLL, sheet=(150.0, 60.0), h_cut=None, strain=0.15,
                 probes=halves(75.0, 30.0), title="roll cell: roll",
                 paper={0.15: {"top": 54.0, "bottom": 53.0}}),
    "yaw": dict(string=corpus.get("yaw actuator cell").string, sheet=(150.0, 60.0),
                h_cut=None, strain=0.10, probes={"leaf": ((65.603, 26.580), (84.397, 33.420))},
                kind="rotation", title="yaw cell: yaw",
                paper={0.07: {"leaf:rotation": 3.0}, 0.092: {"leaf:rotation": 8.0},
                       0.095: {"leaf:rotation": 10.1},
                       0.10: {"leaf:rotation": 12.9, "leaf": 4.7, "leaf:lift": 20.0}}),
    "chain": dict(string=corpus.get("pitch actuator chain").string, sheet=(415.0, 60.0),
                  h_cut=0.8, strain=0.06, mode=2, imperfection=0.3,  # all the same way
                  probes={"first": ribbon(82.5, 30.0), "second": ribbon(207.5, 30.0),
                          "third": ribbon(332.5, 30.0)}, title="chain of pitch cells: pitch",
                  paper={0.03: {"first": 51.0, "second": 54.0, "third": 51.0},
                         0.06: {"second": 67.0}}),
    "supercell": dict(string=None, sheet=(290.0, 121.0), h_cut=0.8, strain=0.10,
                      mode=(0, 1),  # its two rows, each its own mode
                      probes={"pitch": ribbon(72.5, 30.0), "roll": halves(217.5, 30.0)["top"]},
                      title="supercell: pitch and roll",
                      paper={0.036: {"pitch": 1.0}, 0.06: {"pitch": 4.0},
                             0.10: {"pitch": 36.5, "roll": 67.0}}),
}  # fmt: skip


def run(name: str) -> dict:
    case = CASES[name]
    string = case["string"] or supercell()
    length, width = case["sheet"]
    assert check(string, length, width).valid, name
    mesh = mesh_sheet(string, length, width, h_cut=case["h_cut"], h_far=case.get("h_far"))
    shell = Shell(mesh, PET)  # clamped ends
    t0 = time.time()
    at = [d * length for d in case["paper"] if d < case["strain"]]
    seed = dict(mode=case.get("mode", 0), imperfection=case.get("imperfection", 1e-3))
    path = shell.run(case["strain"] * length, steps=40, probes=case["probes"], at=at, **seed)
    minutes = (time.time() - t0) / 60
    print(f"\n{name}: {mesh.n_triangles} triangles, threshold {shell.buckling(1).threshold:.4f} "
          f"mm, path to Delta/L = {path.delta[-1] / length:.4f} in {minutes:.0f} min")  # fmt: skip
    for d, values in case["paper"].items():
        k = int(np.argmin(np.abs(path.delta - d * length)))
        if abs(path.delta[k] - d * length) > 1e-9:
            continue  # beyond the end of the path
        for key, expected in values.items():
            probe, _, kind = key.partition(":")
            found = abs(path.probes[probe][kind or "tilt"][k])
            unit = "mm" if kind == "lift" else "deg"
            print(f"  Delta/L {d:.4f} {key:16s} {found:7.2f} {unit} (paper {expected:g})")
    return {"name": name, "length": length, "delta": path.delta, "probes": path.probes,
            "nodes": mesh.nodes, "triangles": mesh.triangles,
            "u": shell.fields(path.states[-1])["u"]}  # fmt: skip


def figures(results: list, prefix: str = "kirigami_actuators") -> None:
    """The motions measured by the probes against the stretch, the paper's values as
    circles (prefix.png), and the sheets at the end of their paths, coloured by their
    height (prefix_shapes.png). Each result: name, length, delta, probes (as returned by
    the paths), the nodes and triangles of the mesh and the displacement u of the vertices
    at the end."""
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    series = ("#257de0", "#f47230", "#00b894")  # the probes, in this order
    ink, grid = "#191919", "#e2e2e2"
    ramp = ["#cce3fd", "#6aabf1", "#1b64be", "#0e3d7e"]  # one hue, light to dark
    height = LinearSegmentedColormap.from_list("height", ramp)
    cols = min(4, len(results))
    rows = -(-len(results) // cols)
    fig = Figure(figsize=(3.2 * cols, 2.8 * rows), layout="constrained")
    for i, r in enumerate(results):
        case = CASES[r["name"]]
        kind = case.get("kind", "tilt")
        ax = fig.add_subplot(rows, cols, i + 1)
        stretch = r["delta"] / r["length"]
        for (probe, found), colour in zip(r["probes"].items(), series, strict=False):
            ax.plot(stretch, np.abs(found[kind]), lw=1.4, color=colour, label=probe)
        for d, values in case["paper"].items():
            for key, expected in values.items():
                if (key.partition(":")[2] or "tilt") == kind:
                    ax.plot(d, expected, "o", color=ink, mfc="none", ms=5, mew=1.0)
        ax.set_title(case["title"], fontsize=10, color=ink)
        ax.set_xlabel("stretch Δ/L")
        ax.set_ylabel(f"{kind} ({'mm' if kind == 'lift' else 'degrees'})")
        ax.grid(True, lw=0.5, color=grid)
        ax.set_axisbelow(True)
        if len(r["probes"]) > 1:
            ax.legend(frameon=False, fontsize=7)
    fig.savefig(f"{prefix}.png", dpi=150)

    cols = min(3, len(results))
    rows = -(-len(results) // cols)
    fig = Figure(figsize=(4.0 * cols, 2.7 * rows), layout="constrained")
    for i, r in enumerate(results):
        pos = np.column_stack([r["nodes"], np.zeros(len(r["nodes"]))]) + r["u"]
        if -pos[:, 2].min() > pos[:, 2].max():
            pos[:, 2] *= -1.0  # the larger deflection upwards: the mirror image is as valid
        faces = pos[r["triangles"]]
        z = faces[:, :, 2].mean(axis=1)
        ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
        colours = height(Normalize(z.min(), z.max())(z))  # light low, dark high
        ax.add_collection3d(Poly3DCollection(faces, facecolors=colours, edgecolors=colours,
                                             linewidths=0.1))  # fmt: skip
        low, high = pos.min(axis=0), pos.max(axis=0)
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]))
        ax.set_box_aspect(np.maximum(high - low, 1e-3), zoom=1.12)  # true proportions
        ax.view_init(elev=28, azim=-60)
        ax.set_axis_off()
        stretch = r["delta"][-1] / r["length"]
        title = CASES[r["name"]]["title"].split(":")[0]
        ax.set_title(f"{title}, Δ/L = {stretch:.3g}", fontsize=9, color=ink)
    fig.savefig(f"{prefix}_shapes.png", dpi=120)


if __name__ == "__main__":
    names = sys.argv[1:] or list(CASES)
    results = [run(name) for name in names]
    try:
        import matplotlib  # noqa: F401  (the extra `plot`)
    except ImportError:
        sys.exit(0)
    figures(results)
    print("figures: kirigami_actuators.png, kirigami_actuators_shapes.png")
