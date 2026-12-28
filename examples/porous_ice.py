"""Porous polycrystalline ice in creep: the volume element of a public record (Védrine et al. 2025)
computed again, from its image to its flow stress at three strain rates
(:mod:`morphogen.validation.porous_ice`).

1. Which row of the published table the image is, by the surfaces between its crystals and with its
   pores.
2. The dense polycrystal: its flow stress, and the bound that no polycrystal of this law can pass,
   against the published stresses; then with the two other laws of the paper.
3. The porous cell in 30, 50, 75, ... voxels a side (the record has 150), against the published
   stresses.

The files (28 MB) are fetched at run time into the data directory and checked against their SHA-256
sums; the results go to the output directory as JSON, one computation after the other.

Usage: python examples/porous_ice.py [data directory] [output directory] [sides]
       sides: those of the porous cell ("30,50" by default: about half an hour on four cores; each
       doubling of the side takes ten times longer)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from morphogen.validation import porous_ice as pi

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/porous_ice")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "out/porous_ice")
sides = [int(n) for n in (sys.argv[3] if len(sys.argv) > 3 else "30,50").split(",")]
out.mkdir(parents=True, exist_ok=True)
start = time.time()
results: dict = {}


def show(name: str, rates, stresses) -> None:
    results[name] = {"stresses": list(stresses), "exponent": pi.exponent(rates, stresses)}
    (out / "porous_ice.json").write_text(json.dumps(results, indent=1))
    print(f"{name}: " + ", ".join(f"{s:.4f}" for s in stresses)
          + f" MPa, exponent {results[name]['exponent']:.2f} ({time.time() - start:.0f} s)",
          flush=True)  # fmt: skip


files = pi.fetch(folder)
table = pi.read_table(files["table"])
cell = pi.read_cell(files)
found = pi.surface_ratio(cell)
rows = [r for r in table if abs(r["solid_fraction"] - cell.solid.mean()) < 1e-3]
row = min(rows, key=lambda r: abs(r["surface_ratio"] - found))
print(f"the cell: a solid fraction of {cell.solid.mean():.4f}, {len(cell.axes)} crystals, a ratio "
      f"of surfaces of {found:.3f}; the rows of that fraction have "
      + ", ".join(f"{r['surface_ratio']:.3f}" for r in rows))  # fmt: skip
rates = [abs(r[2]) for r in row["strain_rates"]]

dense = max(table, key=lambda r: r["solid_fraction"])
show("dense, published", rates, dense["stresses"][:, 2])
for what in ("bound", "stress"):
    values = []
    for v in dense["strain_rates"]:
        tensor = np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])
        tensor -= np.trace(tensor) / 3 * np.eye(3)
        values.append(pi.uniform_strain(cell.axes, tensor)[what])
    show(f"dense, {'uniform strain' if what == 'stress' else 'upper bound'}", rates, values)
for crystals, side in ((200, 16), (200, 24)):
    stresses = pi.flow_stress(pi.polycrystal(crystals, side, seed=1))["stresses"]
    show(f"dense, {crystals} crystals in {side} voxels a side", pi.RATES, stresses)
for name, slip in pi.OTHER_LAWS.items():  # the two other laws of the paper, for the same stresses
    stresses = pi.flow_stress(pi.polycrystal(200, 16, seed=1), slip=slip)["stresses"]
    show(f"dense, the law ({name}), 200 crystals in 16 voxels a side", pi.RATES, stresses)

show("porous, published", rates, row["stresses"][:, 2])
for side in sides:
    coarse = pi.sampled(cell, side)
    stresses = pi.flow_stress(coarse)["stresses"]
    show(f"porous, {side} voxels a side (solid {coarse.solid.mean():.4f})", pi.RATES, stresses)
print(f"done; results in {out / 'porous_ice.json'}")
