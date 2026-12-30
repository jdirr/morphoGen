"""Heat led out of a plate by graded cells: the benchmark of Hu, Tang & Liu (2027), a plate of
200 x 200 mm heated all over (5e-4 W/mm3) and cooled over 20 mm in the middle of one side, with
27.5 % of a material of conductivity 1 W/(mm K) (its symmetric half computed).

1. The family of a cell optimized for its conductivity, thickened and thinned about its
   skeleton, and its law k(density).
2. The plate designed with solid material, one uniform cell, the graded family, the family
   turned along the flux, and walls of independent thicknesses; the certified bound of every
   structure; the cells drawn at 4 mm and solved.
3. The joints between cells: members of the family, two different cells, bars that miss each
   other, each with a frame or without, at the same density.

Usage: python examples/heat_conducting_cells.py [law | plate | joints] [cells of the plate ...]
       [binary]
       (everything by default, about two minutes on one core; `binary` also solves the drawings
       in black and white, on 32 to 48 voxels per cell, half a minute to a minute each)
"""

import json
import sys
from pathlib import Path

import numpy as np

from morphogen.optimization import (
    CellFamily,
    CellOptimization,
    GridPart,
    HeatOptimization,
    cell_frame,
    cell_joint,
    conduction_bound,
)

VOLUME, VOID = 0.275, 1e-3
parts = [a for a in sys.argv[1:] if a in ("law", "plate", "joints")] or ["law", "plate", "joints"]
KINDS = ("solid", "uniform", "graded", "aligned", "walls", "free walls", "bound")
kinds = [a.replace("_", " ") for a in sys.argv[1:] if a.replace("_", " ") in KINDS] or KINDS
#: The voxels of a cell drawn in black and white: two at least across the thinnest walls
BINARY = {"uniform": 48, "graded": 48, "walls": 40, "free walls": 32}
out = Path("out/heat_conducting_cells")
out.mkdir(parents=True, exist_ok=True)


def optimized(target=(0.4342, 0.1791), volume=0.5, n=48, **options):
    """A planar cell of the conductivities of the second lattice of the paper."""
    return CellOptimization((n, n, 1), volume, objective="target_conductivity",
                            target=list(target), symmetry="orthotropic", filter_radius=2.0,
                            projection=32.0, **options).run()  # fmt: skip


def family():
    return CellFamily.from_design(optimized(), name="optimized")


def show(title, rows):
    print(title)
    for row in rows:
        print("   ", "  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                               for k, v in row.items()), flush=True)  # fmt: skip


if "law" in parts:
    cells = family()
    law = cells.law(9, void=VOID)
    law.save(out / "law.json")
    rows = [{"density": float(r), "kx": float(k[0, 0]), "ky": float(k[1, 1])}
            for r, k in zip(law.densities, law.conductivity, strict=True)]  # fmt: skip
    show("The law of the family", rows)
    print("   ", law.check()["conductivity"])

if "plate" in parts:
    half = GridPart((200.0, 100.0, 1.0), (100, 50, 1),
                    [{"type": "source", "value": 5e-4},
                     {"type": "temperature", "value": 0.0, "plane": {"x": "min"},
                      "box": [[0, 0, 0], [0, 10, 1]]}])  # fmt: skip
    options = {
        "solid": {},
        "uniform": {"density": 0.5},
        "graded": {},
        "aligned": {},
        "walls": {"widths": (0.05, 1.0)},
        "free walls": {"widths": (0.0, 1.0), "layout": False},
    }
    made = family() if {"uniform", "graded", "aligned"} & set(kinds) else None
    rows = []
    for kind in kinds:
        if kind == "bound":
            bound = conduction_bound(half, VOLUME, void=VOID)
            rows.append({"cells": "bound", "compliance": bound.value, "gap": bound.gap})
            continue
        cell = "walls" if "walls" in kind else kind
        extra = {"family": made} if cell in ("uniform", "graded", "aligned") else {}
        design = HeatOptimization(half, VOLUME, cell=cell, void=VOID, **options[kind],
                                  **extra).run()  # fmt: skip
        row = {"cells": kind, "compliance": design.compliance, "rise": design.max_rise,
               "volume": design.volume_fraction, "iterations": design.iterations,
               "seconds": design.time_s}  # fmt: skip
        if cell not in ("solid", "aligned"):
            drawn = design.resolve(4.0, 16)
            row.update(drawn=drawn["compliance"], drawn_volume=drawn["volume_fraction"])
            if "binary" in sys.argv:
                black = design.resolve(4.0, BINARY[kind], binary=True)
                row.update(black=black["compliance"], black_volume=black["volume_fraction"])
        rows.append(row)
    show("The plate (paper: solid 438.6, one uniform cell 557.7, one graded 382.5, two 331.0)",
         rows)  # fmt: skip
    (out / f"plate_{'_'.join(k.replace(' ', '_') for k in kinds)}.json").write_text(
        json.dumps(rows, indent=1)
    )

if "joints" in parts:
    n = 96
    frame = cell_frame((n, n, 1), 2)
    cells = family()
    cross = np.zeros((n, n, 1), dtype=bool)
    cross[n // 2 - 12 : n // 2 + 12] = cross[:, n // 2 - 12 : n // 2 + 12] = True
    crossed = CellFamily(cross, name="cross")

    def bars(first, density, framed):
        """Bars along x from the voxel ``first``, of a density, the frame included or not."""
        base = frame if framed else np.zeros_like(frame)
        width = 1
        while True:
            cell = base.copy()
            cell[:, first : first + width] = True
            if cell.mean() >= density:
                return cell.astype(float)
            width += 1

    # two cells of the same density, one designed for x and one isotropic, alone or each
    # designed around the same frame (its voxels held solid)
    targets, small = ((0.33, 0.12), (0.23, 0.23)), cell_frame((48, 48, 1), 1)
    a, b = (optimized(t, 0.4).binary.astype(float) for t in targets)
    af, bf = (optimized(t, 0.4, held_solid=small).binary.astype(float) for t in targets)
    pairs = {
        "one family, 0.3 and 0.5": (cells.member(0.3), cells.member(0.5)),
        "one family, 0.3 and 0.8": (cells.member(0.3), cells.member(0.8)),
        "two families at 0.35": (cells.member(0.35), crossed.member(0.35)),
        "  framed, at 0.35": (cells.framed(2).member(0.35), crossed.framed(2).member(0.35)),
        "two designs at 0.4": (a, b),
        "  designed around a frame": (af, bf),
        "bars that miss, at 0.25": (bars(12, 0.25, False), bars(60, 0.25, False)),
        "  framed, at 0.25": (bars(12, 0.25, True), bars(60, 0.25, True)),
    }
    rows = []
    for name, (one, two) in pairs.items():
        joint = cell_joint(one, two, "x", void=VOID)
        rows.append({"pair": name, "k1": joint.conductivities[0], "k2": joint.conductivities[1],
                     "stack": joint.stack, "efficiency": joint.efficiency,
                     "length": joint.equivalent_length, "contact": joint.contact,
                     "connected": joint.connected})  # fmt: skip
    show("Joints across x (stack: two cells of each in turn)", rows)
    (out / "joints.json").write_text(json.dumps(rows, indent=1))
