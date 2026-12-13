"""The dead leaves and sequential models of Jeulin (2021), ch. 11 and 12, against their
theory.

1. Packings of the intact grains of the dead leaves (§11.3): the exact volume fraction,
   number of grains and mean radius against realizations, for one radius at a constant
   intensity (Matérn's type II), a population of radii, and sizes shrinking with time;
   the pair correlation of the centres near contact, against the corrected formula and
   the book's Corollary 11.1.
2. Dead leaves of rank m (§11.7): the probability that two points see one leaf and the
   covariance of a phase, against realizations and the book's covariance.
3. Sequential Cox Boolean models (§12.2) and conditional dead leaves (§12.4–12.5): the
   fractions of the phases of realizations against the book's first-order theory and the
   closure on pairs of points.

Usage: python examples/dead_leaves_sequences.py [output directory]
       (about two minutes; the results as JSON)
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import morphogen as mg
from morphogen.models import (
    ConditionalDeadLeaves,
    DeadLeavesModel,
    DeadLeavesPacking,
    SequentialCoxBoolean,
)
from morphogen.theory import sphere_covariogram

out = Path(sys.argv[1] if len(sys.argv) > 1 else "out/dead_leaves_sequences")
out.mkdir(parents=True, exist_ok=True)
start = time.time()
results: dict = {}

# 1. packings of intact grains
print("Packings of intact grains: realizations (6 boxes of 20^3) against the theory")
print(f"{'case':28s}{'p sim':>9s}{'p theory':>10s}{'N_V sim':>10s}{'theory':>9s}"
      f"{'mean r':>9s}{'theory':>9s}")  # fmt: skip
uniform = {"type": "uniform", "low": 0.5, "high": 1.0}
cases = {
    "one radius, constant": {"radius": 1.0, "intensity": 1.0, "time": 2.0},
    "radii 0.5-1, constant": {"radius": uniform, "intensity": 1.0, "time": 3.0},
    "power, alpha 1": {"radius": 1.0, "intensity": 0.5, "time": 3.0, "schedule": "power"},
    "exponential, alpha 0.5": {
        "radius": 1.0,
        "intensity": 0.2,
        "time": 4.0,
        "schedule": "exponential",
        "size_exponent": 0.5,
    },
}
results["packings"] = {}
box = 20.0
for name, cfg in cases.items():
    model = DeadLeavesPacking(**cfg)
    p, n, r = [], [], []
    for seed in range(6):
        spheres = model.generate(mg.Domain.cube(box), seed=seed).spheres
        p.append(np.sum(4.0 / 3.0 * math.pi * spheres.radii**3) / box**3)
        n.append(len(spheres.radii) / box**3)
        r.append(spheres.radii.mean())
    th = model.theory()
    results["packings"][name] = {"simulated": [np.mean(p), np.mean(n), np.mean(r)],
                                 "theory": [th["volume_fraction"], th["number_density"],
                                            th["mean_radius"]]}  # fmt: skip
    print(f"{name:28s}{np.mean(p):9.4f}{th['volume_fraction']:10.4f}{np.mean(n):10.4f}"
          f"{th['number_density']:9.4f}{np.mean(r):9.4f}{th['mean_radius']:9.4f}")  # fmt: skip

model = DeadLeavesPacking(radius=1.0, intensity=1.0, time=5.0)
edges = np.array([2.0, 2.2, 2.4, 2.7, 3.0, 3.5, 4.0])
counts, n_points, boxes = np.zeros(len(edges) - 1), 0, 12
for seed in range(boxes):
    c = model.generate(mg.Domain.cube(30.0), seed=seed).spheres.centers
    tree = cKDTree(np.mod(c, 30.0), boxsize=30.0)
    d = tree.sparse_distance_matrix(tree, edges[-1], output_type="ndarray")["v"]
    counts += np.histogram(d[d > 0], edges)[0]
    n_points += len(c)
rho = n_points / (boxes * 30.0**3)
g = counts / (n_points * rho * 4.0 / 3.0 * math.pi * np.diff(edges**3))
mid = 0.5 * (edges[1:] + edges[:-1])
v = 4.0 / 3.0 * math.pi * 8.0
a = float(model.germ_density(0.0)) * model.time
u = 2.0 * v - sphere_covariogram(mid, 2.0)
book = (2 * v / u) ** 2 * (1 - np.exp(-a * u) * (1 + a * u)) / (1 - np.exp(-2 * a * v)
                                                                 * (1 + 2 * a * v))  # fmt: skip
matern = model.matern_pair_correlation(mid)
results["pair_correlation"] = {"h": mid.tolist(), "simulated": g.tolist(),
                               "matern": matern.tolist(), "book": book.tolist()}  # fmt: skip
print("\nPair correlation of the intact centres (one radius 1, a = 5 / E[V]):")
for row in zip(mid, g, matern, book, strict=True):
    print("  h {:.2f}  simulated {:.3f}  corrected {:.3f}  book (11.31) {:.3f}".format(*row))

# 2. dead leaves of rank m
print("\nDead leaves of rank m (radius 1, two phases 0.5): covariance and one leaf at h")
results["rank"] = {}
for m in (2, 3):
    leaves = DeadLeavesModel(radius=1.0, phase_fractions=(0.5, 0.5), rank=m)
    cov, same = [], []
    shifts = np.arange(0, 13, 3)
    for seed in range(4):
        micro = leaves.generate(mg.Domain.cube(16.0), seed=seed)
        labels = micro.labels(shape=96).data
        phase = micro.cell_phases[labels] == 1
        cov.append([np.mean(phase & np.roll(phase, s, axis=0)) for s in shifts])
        same.append([np.mean(labels == np.roll(labels, s, axis=0)) for s in shifts])
    h = shifts * 16.0 / 96.0
    q, kappa = leaves._rates(h)
    r = np.sum(q * kappa, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        book_cov = (0.5 * r + 0.5 * (1 - r)) * leaves.same_leaf_probability(h) / r
    results["rank"][m] = {"h": h.tolist(), "covariance": np.mean(cov, 0).tolist(),
                          "theory": leaves.covariance(h).tolist(),
                          "book": book_cov.tolist(),
                          "one_leaf": np.mean(same, 0).tolist(),
                          "one_leaf_theory": leaves.same_leaf_probability(h).tolist()}  # fmt: skip
    print(f"  rank {m}: h {np.round(h, 2)}")
    print(f"    covariance simulated {np.round(np.mean(cov, 0), 4)}")
    print(f"               theory    {np.round(leaves.covariance(h), 4)}")
    print(f"               book      {np.round(book_cov, 4)}")
    print(f"    one leaf   simulated {np.round(np.mean(same, 0), 4)}")
    print(f"               theory    {np.round(leaves.same_leaf_probability(h), 4)}")

# 3. sequential Cox Boolean and conditional dead leaves
print("\nSequential Cox Boolean (radius 1): the fraction of the grains")
print(f"{'case':36s}{'simulated':>11s}{'first order':>13s}{'pair':>8s}")
results["sequential_cox_boolean"] = {}
for name, cfg in {
    "outside only, c2 = 0.5": {"coverage_2": 0.5},
    "outside only, c2 = 1": {"coverage_2": 1.0},
    "outside only, c2 = 2": {"coverage_2": 2.0},
    "aggregates, c1 = 2, c2 = 1": {"coverage_2": 1.0, "coverage_1": 2.0},
    "aggregates, c1 = 5, c2 = 1": {"coverage_2": 1.0, "coverage_1": 5.0},
    "first variant, c1 = 1, c2 = 2": {"coverage_2": 2.0, "coverage_1": 1.0, "variant": "first"},
    "second variant, c1 = 1, c2 = 2": {"coverage_2": 2.0, "coverage_1": 1.0, "variant": "second"},
}.items():
    model = SequentialCoxBoolean(radius_2=1.0, **cfg)
    p = np.mean([model.generate(mg.Domain.cube(24.0), seed=s).voxelize(shape=96).data.mean()
                 for s in range(3)])  # fmt: skip
    th = model.theory()
    results["sequential_cox_boolean"][name] = {
        "simulated": p, "first_order": th["volume_fraction_first_order"],
        "pair": th["volume_fraction"]}  # fmt: skip
    print(f"{name:36s}{p:11.4f}{th['volume_fraction_first_order']:13.4f}"
          f"{th['volume_fraction']:8.4f}")  # fmt: skip

print("\nConditional dead leaves (radius 1): the fractions of the uncovered points and the "
      "colours")  # fmt: skip
results["conditional_dead_leaves"] = {}
for name, cov in {
    "colour 2 on colour 1 (Fig. 12.10)": [[3.0, 0.0], [0.0, 3.0], [0.0, 0.0]],
    "mixed": [[2.0, 1.0], [0.0, 3.0], [1.0, 0.0]],
    "unconditioned": [[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]],
}.items():
    for keep in ("first", "last"):
        model = ConditionalDeadLeaves(coverage=cov, radius=1.0, keep=keep)
        images = [model.generate(mg.Domain.cube(24.0), seed=s).voxelize(shape=96).data
                  for s in range(3)]  # fmt: skip
        sim = [float(np.mean([np.mean(im == k) for im in images])) for k in range(len(cov))]
        first, pair = model.fractions("first"), model.fractions("pair")
        results["conditional_dead_leaves"][f"{name}, {keep}"] = {
            "simulated": sim, "first_order": first.tolist(), "pair": pair.tolist()}  # fmt: skip
        print(f"  {name}, {keep} colour kept")
        print(f"    simulated {np.round(sim, 4)}  first order {np.round(first, 4)}  "
              f"pair {np.round(pair, 4)}")  # fmt: skip

results["seconds"] = time.time() - start
(out / "dead_leaves_sequences.json").write_text(json.dumps(results, indent=1, default=float))
print(f"\n{results['seconds']:.0f} s; the results in {out}")
