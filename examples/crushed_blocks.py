"""Blocks of cells of two kinds crushed in full, against the curves of their uniform blocks
(:mod:`morphogen.homogenization.block_crushing`; theory notes, §480).

The cells are Schwarz P sheets of 316L, of relative densities 0.15 and 0.30 and 5 mm wide: the
light one softens as it is crushed, the dense one hardens. They are arranged in layers one cell
high, in layers two cells high and in columns, and crushed in large strains between planes of
symmetry through the middle of the cells. Each block is compared with what the curves of the two
uniform blocks give, then with the light cell held on its sides in place of free.

Usage: python examples/crushed_blocks.py [output directory]
       (about 20 minutes on four cores)
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import morphogen as mg
from morphogen.homogenization import CrushLayer, Material, NonlinearFEProblem, block_curves
from morphogen.mesh import conforming_mesh
from morphogen.models import CellArrangement
from morphogen.validation.steel_blocks import CELL, STEEL

LIGHT, DENSE = 0.15, 0.30
#: The blocks: the kind (0 light, 1 dense) of each half cell between two planes of symmetry
BLOCKS = {
    "layers of one cell": [[[0, 1]]],
    "layers of two cells": [[[0, 0, 1, 1]]],
    "columns": [[[0], [1]], [[1], [0]]],
}
UNIFORM = {
    "light": (LIGHT, False),
    "light, held": (LIGHT, True),
    "dense": (DENSE, False),
}
COMPRESSION = 0.19  # of the blocks: the light layers are then crushed by nearly 0.4


def sheet(density):
    return {
        "type": "tpms",
        "surface": "schwarz_p",
        "variant": "sheet",
        "cell_size": CELL,
        "volume_fraction": density,
    }


def crushed(name):
    """The curve of a block: its compressions and its nominal stresses (MPa)."""
    half = 0.5 * CELL
    held, end = False, COMPRESSION
    if name in UNIFORM:
        density, held = UNIFORM[name]
        end = 0.4
        micro = mg.model_from_config(sheet(density)).generate(mg.Domain.cube(half, periodic=False))
    else:
        cells = np.array(BLOCKS[name])
        domain = mg.Domain(tuple(half * n for n in cells.shape), periodic=False)
        micro = CellArrangement(
            models=(sheet(LIGHT), sheet(DENSE)), pattern="map", map=BLOCKS[name], cell_size=half,
            width=0.25,
        ).generate(domain)  # fmt: skip
    mesh = conforming_mesh(micro, size=1.2, hausdorff=0.06, phases="solid", order=2)
    problem = NonlinearFEProblem(
        mesh, {1: Material(**STEEL)}, "mixed", kinematics="finite", integration="bbar",
        solver="direct", max_cuts=8, max_newton=12,
    )  # fmt: skip
    strain = {"33": [0.0, -0.01, -0.03, -end], "23": 0.0, "31": 0.0, "12": 0.0}
    if held:
        strain |= {"11": 0.0, "22": 0.0}
    increments = [4, 8, round((end - 0.03) / 0.004)]
    path = problem.run({"times": [0, 1, 2, 3], "increments": increments, "strain": strain})
    return name, (-path.strain[:, 2]).tolist(), (-path.stress[:, 2]).tolist()


def mean(strain, stress, end=COMPRESSION):
    at = np.linspace(0.0, end, 400)
    return float(np.trapezoid(np.interp(at, strain, stress), at) / end)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "out/crushed_blocks")
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        curves = {name: (e, s) for name, e, s in pool.map(crushed, [*UNIFORM, *BLOCKS])}
    rows = {}
    for name, cells in BLOCKS.items():
        readings = {}
        for light in ("light", "light, held"):
            uniform = [CrushLayer(1.0, *curves[one]) for one in (light, "dense")]
            found = block_curves(cells, uniform, beyond="stop")
            readings[light] = [mean(c.strain, c.stress) for c in (found.columns, found.layers)]
        rows[name] = readings | {"in full": mean(*curves[name])}
        print(f"{name}: {rows[name]['in full']:.1f} MPa to {COMPRESSION:.0%} of compression")
        for light in ("light", "light, held"):
            low, high = readings[light]
            print(f"    {light}: {low:.1f} by its columns, {high:.1f} by its layers")
    (out / "crushed_blocks.json").write_text(json.dumps({"curves": curves, "means": rows}))
    print(f"done in {time.time() - start:.0f} s; results in {out / 'crushed_blocks.json'}")
