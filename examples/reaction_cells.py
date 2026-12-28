"""Cells grown by reaction and diffusion: their stiffness computed again and cells grown again,
against the public database of Deng et al. (2026) (:mod:`morphogen.validation.reaction_cells`).

1. The database: the cells that are all material tell the Poisson's ratio of the material and the
   scale of the shear moduli.
2. The stiffness of cells taken at random, by the FFT solver on one and two elements per side of a
   pixel, extrapolated: against the published moduli.
3. The same cells with the elements of the authors and their definition of the moduli: the published
   values themselves.
4. Cells grown from the parameters of others by the Gray-Scott generator: their density and their
   wavelength against those of the repeats of the database, which differ by their seeds alone.

The archive (309 MB) is read at run time and checked against its sum into the data directory; the
results go to the output directory as JSON.

Usage: python examples/reaction_cells.py [data directory] [output directory] [cells] [sets]
       (60 cells and 100 sets by default: about 25 minutes on four cores)
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from morphogen.validation import reaction_cells as rc

NAMES = ("Ex", "Ey", "Gxy", "nu_xy", "nu_yx")


def computed(job):
    row, cell = job
    found = [rc.stiffness(cell, refine, tol=1e-4) for refine in (1, 2)]
    limit = {k: found[1][k] + (found[1][k] - found[0][k]) / (2**rc.CORNER - 1) for k in NAMES}
    theirs = rc.as_published(cell, tol=1e-4)
    return row, [[values[k] for k in NAMES] for values in (*found, limit, theirs)]


def grown(job):
    parameters, seeds = job
    cells = [rc.grow(parameters, seed) for seed in seeds]
    return [float(c.mean()) for c in cells], [rc.wavelength(c) for c in cells]


def spread(errors) -> str:
    size = np.abs(errors)
    return (f"median {100 * np.median(errors):+.2f} %, in size {100 * np.median(size):.2f} %, "
            f"90 % within {100 * np.percentile(size, 90):.2f} %, at most "
            f"{100 * size.max():.1f} %")  # fmt: skip


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/reaction_cells")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "out/reaction_cells")
    cells, sets = (int(sys.argv[i]) if len(sys.argv) > i else n for i, n in ((3, 60), (4, 100)))
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    path = rc.fetch(folder)
    data = rc.read(path)
    p, parameters = data["properties"], data["parameters"]
    dense = p[:, 0] > 0.99999
    young = rc.by_young(p)
    stiff = np.minimum(p[:, 0], p[:, 1]) > 0.15
    results: dict = {
        "all material": int(dense.sum()), "poisson": float(p[dense, 6].mean()),
        "shear by Young": [int((young & dense).sum()), int((young & stiff & ~dense).sum()),
                           int((stiff & ~dense).sum())],
    }  # fmt: skip
    print(f"{len(p)} cells, {dense.sum()} of them all material: Poisson's ratio "
          f"{p[dense, 6].mean():.4f}, shear moduli {np.unique(p[dense, 2].round(4))}; the shear "
          f"modulus is over the Young's modulus in {(young & dense).sum()} of them and in "
          f"{(young & stiff & ~dense).sum()} of the {(stiff & ~dense).sum()} others stiffer than "
          "0.15")  # fmt: skip

    rng = np.random.default_rng(11)
    holding = np.flatnonzero((p[:, 0] > 0.02) & (p[:, 1] > 0.02) & (p[:, 0] < 0.95))
    rows = np.sort(rng.choice(holding, cells, replace=False))
    groups = rc.repeated(parameters)
    picked = []
    for j in np.random.default_rng(77).permutation(len(groups)):
        group = groups[j][:6]
        found = rc.read(path, group)["cells"]
        if 0.02 < found.mean((1, 2)).min() and found.mean((1, 2)).max() < 0.98:
            picked.append((parameters[group[0]], found))
        if len(picked) == sets:
            break

    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        growth = pool.map(grown, [(values, (0, 1)) for values, _ in picked])
        answers = dict(pool.map(computed, zip(rows, rc.read(path, rows)["cells"], strict=True)))
        growth = list(growth)

    q = p[rows]
    published = np.c_[q[:, 0], q[:, 1], rc.shear(q), q[:, 4], q[:, 5]]
    ours = np.array([answers[row] for row in rows])
    results["stiffness"] = {"rows": rows.tolist(), "published": published.tolist(),
                            "computed": ours.tolist()}  # fmt: skip
    print(f"the stiffness of {cells} cells over the published one:")
    for k, name in enumerate(("one element per pixel", "two", "extrapolated",
                              "as the authors")):  # fmt: skip
        for m, what in enumerate(NAMES):
            print(f"  {name}, {what}: {spread(ours[:, k, m] / published[:, m] - 1)}")
    largest = np.abs(ours[:, 3, :3] / published[:, :3] - 1).max()
    print(f"  the moduli as the authors compute them: within {largest:.1e} of the published ones")

    cells_of = [found for _, found in picked]
    density = np.array([np.mean(a) for a, _ in growth]) - [f.mean() for f in cells_of]
    waves = [np.mean([rc.wavelength(c) for c in f]) for f in cells_of]
    wave = np.array([np.mean(b) for _, b in growth]) / waves - 1
    scatter = np.median([f.mean((1, 2)).std() for f in cells_of])
    results["growth"] = {"parameters": [v.tolist() for v, _ in picked],
                         "density": density.tolist(), "wavelength": wave.tolist()}  # fmt: skip
    print(
        f"{sets} sets grown again: density, difference {spread(density)} (the repeats scatter "
        f"by {100 * scatter:.2f} %); wavelength {spread(wave[np.isfinite(wave)])}"
    )
    for i in np.argsort(-np.abs(density))[:4]:
        print(f"  furthest: {np.round(picked[i][0], 6).tolist()}: density "
              f"{picked[i][1].mean():.3f}, grown again {np.mean(growth[i][0]):.3f}")  # fmt: skip
    (out / "reaction_cells.json").write_text(json.dumps(results, indent=1))
    print(f"done in {time.time() - start:.0f} s; results in {out / 'reaction_cells.json'}")
