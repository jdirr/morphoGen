"""The permeability of two sandstones by the lattice Boltzmann solver, against two published codes
and against the laboratory (:mod:`morphogen.validation.digital_rocks`).

1. **The Fontainebleau sandstone** of the digital rock physics benchmark (Andrä et al. 2013): the
   whole image (288 x 288 x 300 voxels of 7.5 µm) along its three axes, its faces joined across the
   box, against the two codes of the paper and the laboratory.
2. **The error of the lattice**, in six cubes of 72 voxels: each voxel divided in 2 (and in 3, in
   two of the cubes) along each axis.
3. **Its eight octants**, along z: the scatter of the rock, and what the faces do, joined or
   mirrored.
4. **Open ends**: the whole image along z between layers of fluid, 15 voxels at each end, as the
   lattice Boltzmann code of the paper had them.
5. **The Castlegate sandstone** of Esteves Ferreira et al. (2023), whose permeability was measured
   on the plug that was scanned: the first 1.44 mm of its middle cube over its whole section, in
   four blocks of 160 x 312 x 312 voxels of 9 µm, along the plug.

The images (1 MB and 291 MB) are fetched at run time into the data directory and checked against
their sums; the results go to the output directory as JSON, one part after the other.

Usage: python examples/rock_permeability.py [data directory] [output directory] [parts]
       parts: some of "whole,lattice,octants,open,plug" (all by default: about two hours on four
       cores and 10 GB)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from morphogen.image import VoxelImage
from morphogen.validation import digital_rocks as dr

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/digital_rocks")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "out/rock_permeability")
parts = (sys.argv[3] if len(sys.argv) > 3 else "whole,lattice,octants,open,plug").split(",")
out.mkdir(parents=True, exist_ok=True)
start = time.time()
results: dict = {}


def run(name: str, image, **options) -> float:
    found = dr.permeability(image, **options)
    found["seconds"] = round(time.time() - start)
    results[name] = found
    (out / "rock_permeability.json").write_text(json.dumps(results, indent=1))
    print(f"{name}: porosity {found['porosity']:.4f}, "
          + ", ".join(f"{k:.0f}" for k in found["permeabilities"])
          + f" mD (error {found['error']:.3f})", flush=True)  # fmt: skip
    return found["permeability"]


def cut(image, corner, size):
    data = np.asarray(image.data)[tuple(slice(c, c + n) for c, n in zip(corner, size, strict=True))]
    return VoxelImage(np.ascontiguousarray(data), spacing=image.spacing, periodic=True)


if {"whole", "lattice", "octants", "open"} & set(parts):
    rock = dr.fontainebleau(dr.fetch_digital_rocks(folder)["fontainebleau"])
if "whole" in parts:
    along = [run(f"Fontainebleau, along {'xyz'[a]}", rock, boundary="periodic", axes=(a,))
             for a in range(3)]  # fmt: skip
    published = dr.REFERENCES["fontainebleau"]["permeability"]
    print(f"Fontainebleau: {np.mean(along):.0f} mD; the codes of the paper {published['codes']}, "
          f"the laboratory {dr.LABORATORY['fontainebleau']['permeability']:.0f} mD and "
          f"{1e-12 * dr.SPECIMEN['permeability'] / dr.MILLIDARCY:.0f} mD")  # fmt: skip
if "lattice" in parts:
    corners = ((0, 0, 0), (144, 0, 75), (0, 144, 150), (144, 144, 225), (72, 72, 100),
               (200, 60, 20))  # fmt: skip
    for i, corner in enumerate(corners):
        cube = cut(rock, corner, (72, 72, 72))
        for refine in (1, 2, 3) if i in (0, 3) else (1, 2):
            run(f"cube {corner}, voxels divided in {refine}", cube, boundary="periodic",
                refine=refine, axes=(2,))  # fmt: skip
if "octants" in parts:
    for i, block in enumerate(dr.subsamples(rock, 2)):
        for boundary in ("periodic", "mirrored"):
            run(f"octant {i}, {boundary}", block, boundary=boundary, axes=(2,))
if "open" in parts:
    run("Fontainebleau, along z, open ends", rock, boundary="layer", axes=(2,))
if "plug" in parts:
    plug = dr.read_plug(dr.fetch_plug(folder))
    blocks = [run(f"Castlegate, block {j}, {k}", cut(plug, (0, j, k), (160, 312, 312)),
                  boundary="periodic", axes=(0,), max_steps=12000)
              for j in (0, 312) for k in (0, 312)]  # fmt: skip
    print(f"Castlegate: {np.mean(blocks):.0f} mD; the laboratory {dr.PLUG['permeability']:.0f} mD "
          f"to air, {dr.PLUG['klinkenberg']:.0f} mD to a liquid")  # fmt: skip
print(f"done in {time.time() - start:.0f} s; results in {out / 'rock_permeability.json'}")
