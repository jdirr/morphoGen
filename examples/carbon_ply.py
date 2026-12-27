"""A carbon-fibre ply from its resin and its bean-shaped fibres, against its tests
(:mod:`morphogen.validation.carbon_ply`).

1. The micrograph of the ply: the number of fibres per unit area, the fibre fraction that it gives
   with the weight of the tow, and the kidney that has the moments of the sections, at three
   thresholds.
2. The constants of the ply at its nominal fraction, from those of the fibre and of the resin
   published by Gao et al. (2020): round fibres (the composite cylinders, and packed at random)
   and kidneys, over several packings, against the measured ones.
3. The same for resins of the shear moduli measured directly, above that of the published
   constants (Poisson's ratio kept).

The micrograph (6 MB) is fetched at run time and checked against its sum into the data directory;
the results go to the output directory as JSON.

Usage: python examples/carbon_ply.py [data directory] [output directory]
       (about 3 minutes on four cores)
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from morphogen.validation import carbon_ply as cp

NAMES = ("young_axial", "young_transverse", "shear_axial", "shear_transverse", "poisson_axial")
FRACTION, SEEDS = 0.5, 6


def run(job):
    name, seed, aspect_ratio, bend, resin = job
    return name, cp.ply(FRACTION, aspect_ratio, bend, seed=seed, resin=resin)


if __name__ == "__main__":
    data = Path(sys.argv[1] if len(sys.argv) > 1 else "data/carbon_ply")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "out/carbon_ply")
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    results: dict = {"sections": {}, "ply": {}}
    grey = cp.micrograph(cp.fetch(data))
    for threshold in (85.0, 100.0, 115.0):
        found = cp.sections(grey, threshold=threshold)
        results["sections"][threshold] = found
        print(f"threshold {threshold:.0f}: {found['count']} fibres, fraction "
              f"{found['fraction']:.3f}; sections of {found['area']:.1f} um2 above it, aspect "
              f"ratio {found['bright_aspect_ratio']:.1f} ({found['aspect_ratio']:.2f} at the area "
              f"of a filament), bend {found['bend']:.0f} degrees")  # fmt: skip
    shape = results["sections"][100.0]
    poisson = cp.RESIN[1]
    resins = {"": cp.RESIN}
    for source, (shear, _) in cp.RESIN_SHEAR.items():
        resins[f", resin of the {source}"] = (2.0 * shear * (1.0 + poisson), poisson)
    cases = {}
    for text, resin in resins.items():
        cases["discs" + text] = (1.0, 0.0, resin)
        cases["kidneys" + text] = (shape["aspect_ratio"], shape["bend"], resin)
    jobs = [(name, seed, *case) for name, case in cases.items() for seed in range(SEEDS)]
    runs: dict = {name: [] for name in cases}
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        for name, found in pool.map(run, jobs):
            runs[name].append(found)
    rows = {"measured": {k: v[0] for k, v in cp.PLY.items()},
            "composite cylinders": cp.round_fibres(FRACTION)}  # fmt: skip
    for name, found in runs.items():
        rows[name] = {k: float(np.mean([f[k] for f in found])) for k in NAMES}
        rows[name + ", spread"] = {k: float(np.std([f[k] for f in found], ddof=1)) for k in NAMES}
    results["ply"] = rows
    print(f"{'GPa':40s}" + "".join(f"{k:>18s}" for k in NAMES))
    for name, row in rows.items():
        print(f"{name:40s}" + "".join(
            f"{row[k]:18.4g}" if k in row else f"{'-':>18s}" for k in NAMES))  # fmt: skip
    (out / "carbon_ply.json").write_text(json.dumps(results, indent=1, default=float))
    print(f"done in {time.time() - start:.0f} s; results in {out / 'carbon_ply.json'}")
