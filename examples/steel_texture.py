"""The texture of a 1008 steel sheet stretched along five paths, against neutron diffraction
(:mod:`morphogen.validation.steel_texture`).

1. The orientations fitted to the sheet as received: the pole figures that they give, against those
   measured, for four widths of the kernel.
2. The orientations that the viscoplastic self-consistent model of the record (VPSC) predicts at 10,
   20 and 30 % on each path: the change of the pole figures against that measured.
3. The same crystal in the full field: periodic cubes of 1000 grains drawn from the orientations of
   the sheet, stretched in finite strains.

The data (11 MB) are fetched at run time and checked against their sum into the data directory;
the results go to the output directory as JSON.

Usage: python examples/steel_texture.py [data directory] [output directory]
       (about 8 minutes on four cores)
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from morphogen.validation import steel_texture as st

SEEDS = 2


def run(job):
    archive, path, seed = job
    data = st.read(archive)
    strains = [data.strains[f"{path}{level}"] for level in st.LEVELS]
    return path, seed, st.stretch(data, path, strains, seed=seed)


def line(name, found) -> str:
    return (f"  {name:24s} correlation {found['correlation']:.2f}, pace {found['pace']:.2f}, "
            f"explained {found['explained']:+.2f}")  # fmt: skip


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/steel_texture")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "out/steel_texture")
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    archive = st.fetch(folder)
    data = st.read(archive)
    results: dict = {"as received": {}, "VPSC": {}, "full field": {}}
    for width in (2.5, 4.0, 5.5, 7.5):
        found = st.pole_figures(
            data.orientations, data.start, weights=data.weights, halfwidth=width
        )
        rms = [float(np.sqrt((f.areas() * (p - f.density) ** 2).sum()))
               for p, f in zip(found, data.start, strict=True)]  # fmt: skip
        results["as received"][width] = rms
        print(f"as received, a kernel of {width} degrees: root mean square differences of "
              + ", ".join(f"{r:.3f}" for r in rms))  # fmt: skip
    before = st.pole_figures(data.orientations, data.start, weights=data.weights)
    for name, figures in data.figures.items():
        predicted = st.pole_figures(data.vpsc[name][0], data.start, weights=data.vpsc[name][1])
        results["VPSC"][name] = st.compare(predicted, before, figures, data.start)
    runs: dict = {path: [] for path in st.PATHS}
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        jobs = [(archive, path, seed) for seed in range(SEEDS) for path in st.PATHS]
        for done in as_completed([pool.submit(run, job) for job in jobs]):
            path, seed, found = done.result()
            runs[path].append(found)
            print(f"{path}, seed {seed}: {time.time() - start:.0f} s", flush=True)
    for path, found in runs.items():
        first = st.pole_figures(np.concatenate([f["start"] for f in found]), data.start)
        for level in st.LEVELS:
            name = f"{path}{level}"
            strain = data.strains[name]
            turned = np.concatenate([f["orientations"][strain] for f in found])
            got = st.compare(
                st.pole_figures(turned, data.start), first, data.figures[name], data.start
            )
            got["stress"] = np.mean([f["stress"][strain] for f in found], axis=0).tolist()
            results["full field"][name] = got
            print(name)
            print(line("VPSC", results["VPSC"][name]))
            print(line("full field", got))
    (out / "steel_texture.json").write_text(json.dumps(results, indent=1, default=float))
    print(f"done in {time.time() - start:.0f} s; results in {out / 'steel_texture.json'}")
