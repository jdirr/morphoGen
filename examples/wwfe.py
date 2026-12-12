"""The World-Wide Failure Exercise: morphoGen's criteria against its experiments.

The exercise (Soden, Hinton & Kaddour 1998) gave nineteen theories of the failure of
composite laminates the same laminae, laminates and fourteen cases, then set their
predictions against tests of tubes (Hinton, Kaddour & Soden 2002). The script:

1. scores the criteria of :mod:`morphogen.laminates` as the exercise ranked its theories:
   the ratio of the predicted strength to the measured one in each of its ranking cases
   (:data:`~morphogen.laminates.wwfe.TESTS`, the strengths that the paper prints), the
   final failure by the last ply to fail (the plies discounted as they fail), the initial
   one by the first, with and without the residual stresses of the cure;
2. draws the envelopes of four cases, the first and the last ply failure by Tsai-Wu,
   over the tests that the figures of the paper show (read from them, within 5 to 7 MPa;
   overlapping markers less precisely).

Usage: python examples/wwfe.py [output directory]
       (about a minute; the figure wwfe_envelopes.png and the results as JSON)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from morphogen.laminates import wwfe

out = Path(sys.argv[1] if len(sys.argv) > 1 else "out/wwfe")
out.mkdir(parents=True, exist_ok=True)
start = time.time()
CRITERIA = ("max_stress", "tsai_hill", "tsai_wu", "hashin")

# 1. the ranking cases
results: dict = {"scores": {}}
print(f"{'criterion':12s}{'cure':>7s}{'final ±10 %':>13s}{'±50 %':>8s}"
      f"{'initial ±10 %':>15s}{'±50 %':>8s}")  # fmt: skip
for criterion in CRITERIA:
    for cooled in (False, True):
        rows = wwfe.scores(criterion, cooled=cooled)
        ratio = np.array([r["ratio"] for r in rows])
        final = np.array([r["stage"] == "final" for r in rows])
        within = {f"{stage} {band}": float(np.mean(np.abs(ratio[mask] - 1.0) <= band))
                  for stage, mask in (("final", final), ("initial", ~final))
                  for band in (0.1, 0.5)}  # fmt: skip
        key = f"{criterion}{', cooled' if cooled else ''}"
        results["scores"][key] = {"within": within, "ratios": ratio.tolist()}
        print(f"{criterion:12s}{'yes' if cooled else 'no':>7s}"
              f"{within['final 0.1']:13.2f}{within['final 0.5']:8.2f}"
              f"{within['initial 0.1']:15.2f}{within['initial 0.5']:8.2f}")  # fmt: skip

print("\nTsai-Wu, the ratio of the predicted strength to the measured one:")
for row in wwfe.scores("tsai_wu"):
    sx, sy, txy = row["measured"]
    print(f"  case {row['case']:2d} {row['stage']:8s} σx {sx:7.0f} σy {sy:6.0f} "
          f"τxy {txy:5.0f} MPa: {row['ratio']:.2f}")  # fmt: skip

# 2. the envelopes over the tests (σy, σx in MPa, read from the figures of the paper)
TESTED = {
    3: [(0, -801), (-144, 0), (39, 0), (-138, 207), (-122, 510), (-108, 692), (-88, 832),
        (-66, 908), (29, 1028), (33, 1122), (37, 1198), (-79, 1111), (-59, 1140), (-42, 1202),
        (-3, 1247), (0, 1283)],
    4: [(-113, 0), (-107, 39), (-90, 110), (-78, 225), (-77, -182), (-44, 485), (-39, -347),
        (0, 605), (0, 565), (0, 540), (0, -352), (41, -265), (59, -266), (103, 665), (139, 619),
        (154, 630), (154, 598), (138, -194), (194, -163), (205, 582), (221, 605), (248, -114),
        (270, 558), (271, 0), (306, 0), (279, 628), (306, 52), (310, 148), (312, 293),
        (320, 473), (332, 61), (345, 667), (351, 386), (385, 725), (405, 550)],
    6: [(-404, 1), (-330, 0), (-338, -186), (-305, -416), (-301, -274), (-191, -638),
        (0, -328), (0, -380), (0, -539), (0, -639), (0, -733), (162, -280), (204, -368),
        (243, -264), (313, -281), (388, -223), (404, -297), (514, -231), (648, -15), (674, 37),
        (688, 217), (697, 126), (716, 46), (725, 204), (751, 5), (779, -86), (777, 254),
        (789, 173), (828, 439), (856, 439), (909, 505), (970, 729)],
    9: [(-889, -457), (-834, -429), (-800, -410), (-769, -312), (-715, -366), (-705, -281),
        (-692, -406), (-679, -346), (-586, -247), (-560, -237), (-550, -187), (-540, -321),
        (-520, -350), (-476, -173), (-453, -307), (-403, -329), (-381, -95), (-338, -50),
        (-287, -55), (-269, -272), (-92, -193), (0, -150), (0, 67), (108, 142), (115, -115),
        (198, 200), (256, -65), (331, 282), (373, 289), (494, -25), (525, 332), (517, 0),
        (540, 0), (600, 0), (627, 0), (598, 349), (675, 68), (718, 360), (749, 374),
        (818, 150), (835, 335), (867, 262), (919, 303), (923, 266), (934, 284)],
}  # fmt: skip
TITLES = {3: "Case 3: 0° E-glass/MY750", 4: "Case 4: (90/±30)s E-glass/LY556",
          6: "Case 6: (90/±45/0)s AS4/3501-6", 9: "Case 9: (±55)s E-glass/MY750"}  # fmt: skip
envelopes = {}
for case in TESTED:
    name, plane = wwfe.CASES[case]
    envelopes[case] = {stage: wwfe.envelope(name, plane, 360, stage=stage, criterion="tsai_wu")
                       / 1e6 for stage in ("first", "last")}  # fmt: skip
results["envelopes"] = {str(c): {s: e.tolist() for s, e in v.items()} for c, v in envelopes.items()}

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
    LAST, FIRST = "#257de0", "#f47230"  # categorical slots 1 and 2 (validated together)
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, case in zip(axes.flat, TESTED, strict=True):
        env = envelopes[case]
        for stage, colour, style, label in (
            ("last", LAST, "-", "last ply failure"),
            ("first", FIRST, "--", "first ply failure"),
        ):
            e = np.vstack([env[stage], env[stage][:1]])
            ax.plot(e[:, 0], e[:, 1], color=colour, lw=2, ls=style, label=label, zorder=2)
        pts = np.asarray(TESTED[case], dtype=float)
        ax.scatter(pts[:, 0], pts[:, 1], s=36, color=INK, edgecolors="white", linewidths=1.5,
                   label="tests (read from the figures)", zorder=3)  # fmt: skip
        ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
        ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(TITLES[case], color=INK, fontsize=11, loc="left")
        ax.set_xlabel("σy (MPa)", color=MUTED)
        ax.set_ylabel("σx (MPa)", color=MUTED)
        ax.tick_params(colors=MUTED)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle("Tsai-Wu envelopes against the tests of the World-Wide Failure Exercise",
                 color=INK, y=0.99)  # fmt: skip
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=3,
               frameon=False)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / "wwfe_envelopes.png", dpi=150)
except ImportError:  # pragma: no cover
    pass

results["seconds"] = time.time() - start
(out / "wwfe.json").write_text(json.dumps(results, indent=1))
print(f"\n{results['seconds']:.0f} s; the figure and the results in {out}")
