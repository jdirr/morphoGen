"""The World-Wide Failure Exercise: morphoGen's criteria against its experiments.

The exercise (Soden, Hinton & Kaddour 1998) gave nineteen theories of the failure of
composite laminates the same laminae, laminates and fourteen cases, then set their
predictions against tests of tubes (Hinton, Kaddour & Soden 2002). The script:

1. scores the criteria of :mod:`morphogen.laminates` as the exercise ranked its theories:
   the ratio of the predicted strength to the measured one in each of its ranking cases
   (:data:`~morphogen.laminates.wwfe.TESTS`, the strengths that the paper prints), the
   final failure by the last ply to fail (the plies discounted as they fail), the initial
   one by the first, with and without the residual stresses of the cure;
2. scores them again against every test of the envelopes that Soden, Hinton & Kaddour
   (2002) tabulate (:data:`~morphogen.laminates.wwfe.EXPERIMENTS`, 294 tests), and
   measures how far the tests repeated at the same ratio of stresses scatter;
3. draws the envelopes of four cases, the first and the last ply failure by Tsai-Wu,
   over those tests.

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

# 2. every test of the envelopes: the final failures by the last ply to fail, the initial
# ones and the leakage of the unlined tubes by the first
print(f"\nAgainst the {len(wwfe.EXPERIMENTS)} tests of the envelopes:")
print(f"{'criterion':12s}{'cure':>7s}{'final ±10 %':>13s}{'±50 %':>8s}"
      f"{'initial or leakage ±50 %':>26s}")  # fmt: skip
results["experiments"] = {}
for criterion in CRITERIA:
    for cooled in (False, True):
        rows = wwfe.scores(criterion, cooled=cooled, tests=wwfe.EXPERIMENTS)
        ratio = np.array([r["ratio"] for r in rows])
        final = np.array([r["stage"] == "final" for r in rows])
        within = {"final 0.1": float(np.mean(np.abs(ratio[final] - 1.0) <= 0.1)),
                  "final 0.5": float(np.mean(np.abs(ratio[final] - 1.0) <= 0.5)),
                  "early 0.5": float(np.mean(np.abs(ratio[~final] - 1.0) <= 0.5))}  # fmt: skip
        key = f"{criterion}{', cooled' if cooled else ''}"
        results["experiments"][key] = {"within": within, "ratios": ratio.tolist()}
        print(f"{criterion:12s}{'yes' if cooled else 'no':>7s}{within['final 0.1']:13.2f}"
              f"{within['final 0.5']:8.2f}{within['early 0.5']:26.2f}")  # fmt: skip

# how far the tests scatter: the final failures of a case loaded along the same direction
# of stresses (within 2°), each against the mean of its repeats
finals = [(case, np.asarray(s, dtype=float)) for case, stage, s, _ in wwfe.EXPERIMENTS
          if stage == "final"]  # fmt: skip
groups, taken = [], set()
for i, (case, s) in enumerate(finals):
    if i in taken:
        continue
    group = [j for j in range(i, len(finals)) if j not in taken and finals[j][0] == case
             and np.dot(s, finals[j][1]) / np.linalg.norm(s) / np.linalg.norm(finals[j][1])
             > np.cos(np.radians(2.0))]  # fmt: skip
    if len(group) > 1:
        taken.update(group)
        groups.append([float(np.linalg.norm(finals[j][1])) for j in group])
spread = np.concatenate([np.abs(np.array(g) / np.mean(g) - 1.0) for g in groups])
results["repeats"] = {"groups": len(groups), "tests": int(spread.size),
                      "within 0.1 of their mean": float(np.mean(spread <= 0.1))}  # fmt: skip
print(
    f"{spread.size} tests repeated at the same ratio ({len(groups)} ratios): "
    f"{np.mean(spread <= 0.1):.2f} of them within 10 % of the mean of their repeats"
)

# 3. the envelopes of four cases over their tests (σy, σx in MPa)
TESTED = {case: {stage: np.array([(s[1], s[0]) for c, st, s, _ in wwfe.EXPERIMENTS
                                  if c == case and (st == "final") == (stage == "final")])
                 for stage in ("final", "early")}
          for case in (3, 4, 6, 9)}  # fmt: skip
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
        pts = TESTED[case]["final"]
        ax.scatter(pts[:, 0], pts[:, 1], s=36, color=INK, edgecolors="white", linewidths=1.5,
                   label="tests: final failure", zorder=4)  # fmt: skip
        pts = TESTED[case]["early"]
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=20, color="white", edgecolors=INK,
                       linewidths=1.5, label="tests: initial failure or leakage",
                       zorder=3)  # fmt: skip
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
    handles, labels = axes.flat[3].get_legend_handles_labels()
    fig.suptitle("Tsai-Wu envelopes against the tests of the World-Wide Failure Exercise",
                 color=INK, y=0.99)  # fmt: skip
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=4,
               frameon=False, fontsize=9)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / "wwfe_envelopes.png", dpi=150)
except ImportError:  # pragma: no cover
    pass

results["seconds"] = time.time() - start
(out / "wwfe.json").write_text(json.dumps(results, indent=1))
print(f"\n{results['seconds']:.0f} s; the figure and the results in {out}")
