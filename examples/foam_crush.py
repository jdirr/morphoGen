"""An open-cell aluminium foam and two printed copies of it: their scale, their likeness and their
first collapse, against Matheson et al. (2017) (:mod:`morphogen.validation.foam_crush`).

1. The surfaces of the record: the factor from the file to the foam, by its height, its diameter
   and its density.
2. The copies laid on the cast foam: how much of the metal coincides, and by how much they are
   thicker.
3. The three crushed between two platens up to their limit load, with the strength of 6061-T6: the
   loads against those measured, and the strength of the metal that would give them.

The surfaces (117 MB) are read out of the archive of the record at run time and checked against
their sums into the data directory; the results go to the output directory as JSON.

Usage: python examples/foam_crush.py [data directory] [output directory]
       (about 4 minutes on four cores)
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from morphogen.io.meshes import read_stl
from morphogen.validation import foam_crush as fc


def surface(paths, name):
    found = read_stl(paths[name])
    return found, fc.scales(found, fc.FOAMS[name]["density"])


def crushed(job):
    paths, name, voxel, seat = job
    found, factors = surface(paths, name)
    image = fc.foam(found, factors["density"], voxel)
    return name, voxel, seat, fc.contact(image, seat), fc.crush(image, seat=seat)


def compared(job):
    paths, name = job
    images = []
    for which in (name, "cast"):
        found, factors = surface(paths, which)
        images.append(fc.foam(found, factors["density"], 0.1))
    motion = fc.register(*images)
    return name, motion, fc.likeness(*images, motion)


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/foam_crush")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "out/foam_crush")
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    paths = fc.fetch(folder)
    results: dict = {"scales": {}, "copies": {}, "crush": {}}
    for name in fc.FOAMS:
        results["scales"][name] = surface(paths, name)[1]
        print(f"{name}: factors " + ", ".join(
            f"{k} {v:.3f}" for k, v in results["scales"][name].items()))  # fmt: skip
    jobs = [(paths, name, voxel, seat) for voxel, seat in ((0.33, 0.5), (0.33, 1.0), (0.25, 0.5))
            for name in fc.FOAMS]  # fmt: skip
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        copies = pool.map(compared, [(paths, name) for name in ("copy A", "copy B")])
        loads = pool.map(crushed, jobs)
        for name, motion, same in copies:
            results["copies"][name] = {"correlation": motion["correlation"],
                                       "size": motion["size"], **same}  # fmt: skip
            print(f"{name} on the cast foam: correlation {motion['correlation']:.3f}, size "
                  f"{motion['size']:.4f}, overlap {same['overlap']:.3f}, volume x "
                  f"{same['ratio']:.3f}, {1e3 * same['apart']:.0f} um thicker (spread "
                  f"{1e3 * same['spread']:.0f}), {100 * same['beyond']:.1f} % of the surface "
                  "beyond 0.5 mm")  # fmt: skip
        for name, voxel, seat, touched, found in loads:
            measured = fc.FOAMS[name]["load"]
            strength = fc.METAL["yield"] * measured / found["peak"]
            results["crush"][f"{name} | {voxel} | {seat}"] = {
                "peak": found["peak"], "stiffness": found["stiffness"], "contact": touched,
                "load": found["load"].tolist(), "displacement": found["displacement"].tolist(),
                "strength": strength,
            }  # fmt: skip
            print(f"{name}, voxels of {voxel} mm, platens at {seat} mm: {found['peak']:.0f} N "
                  f"(measured {measured:.0f}), a metal of {strength:.0f} MPa; stiffness "
                  f"{found['stiffness']:.0f} N/mm", flush=True)  # fmt: skip
    (out / "foam_crush.json").write_text(json.dumps(results, indent=1, default=float))
    print(f"done in {time.time() - start:.0f} s; results in {out / 'foam_crush.json'}")
