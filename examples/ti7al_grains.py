"""The elastic strains of the grains of a specimen of Ti-7Al under load, measured by Turner et al.
(2016) with high-energy X-rays, against those that morphoGen computes on the same grains
(:mod:`morphogen.validation.grain_strains`).

1. The specimen on voxels: the grains of the near-field map, and about them those of the nearest
   centroids.
2. Its linear elastic response, from the constants of the crystal alone, against the change of the
   strains of the grains between the loads, and the same with every grain under the stress of the
   specimen (no neighbours); how far the measurement agrees with itself from a load to the other.
3. At the last load, the slip of the grains with the strengths of Pagan et al. (2017), as they
   are and multiplied by the factor that gives the specimen its plastic strain.

The data (316 MB) are fetched at run time and checked against their sum into the data directory;
the results go to the output directory as JSON.

Usage: python examples/ti7al_grains.py [data directory] [output directory]
       (h5py needed; about 5 minutes on four cores, the data fetched once)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from morphogen.validation import grain_strains as gs

data_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data/ti7al")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "out/ti7al")
out.mkdir(parents=True, exist_ok=True)
start = time.time()
data = gs.read(gs.fetch(data_dir))
stress = data.macro_stress
groups = {"shape known": data.mapped, "confidence above 0.7": data.confidence > 0.7,
          "all": np.ones(data.count, bool)}  # fmt: skip
results: dict = {"grains": data.count, "shapes": int(data.mapped.sum()),
                 "shift_um": (1e3 * data.shift).tolist()}  # fmt: skip


def show(title: str, load: int, predictions: dict) -> None:
    found = gs.measured(data, load)
    names = list(predictions)
    for group, select in groups.items():
        for i, name in enumerate(names):
            got = gs.compare(predictions[name], found, select,
                             against=predictions[names[i - 1]] if i else None)  # fmt: skip
            gain = "" if not i else " gain on the last {:+.2f} to {:+.2f}".format(*got["gain"])
            print(f"  {title}, {group:20s} {name:22s} {got['grains']} grains: correlation "
                  f"{got['correlation']:.2f}, rank {got['rank']:.2f}, slope {got['slope']:.2f}, "
                  f"rms {1e6 * got['rms']:.0f}e-6{gain}")  # fmt: skip
            results[f"{title} | {group} | {name}"] = got


print(f"{data.count} grains, the shape of {data.mapped.sum()} known")
for spacing in (0.03, 0.02):
    elastic = gs.elastic(data, spacing)
    print(f"voxels of {1e3 * spacing:.0f} um: Young's modulus {elastic['modulus']:.1f} GPa")
    results[f"modulus_{spacing}"] = elastic["modulus"]
alone = gs.uniform_stress(data)
for load in (1, 3):
    step = stress[load] - stress[0]
    show(f"{stress[load]:.0f} MPa", load, {"uniform stress": alone[:, 1] * step,
                                          "elastic": elastic["strain"][:, 1] * step})  # fmt: skip

for group, select in groups.items():
    got = gs.compare(gs.measured(data, 1), gs.measured(data, 3), select)
    spread = [1e6 * float(np.std(gs.measured(data, k)[select])) for k in (1, 3)]
    print(f"  measured, first change against the last, {group}: correlation "
          f"{got['correlation']:.2f}, rank {got['rank']:.2f}; spreads {spread[0]:.0f}e-6 and "
          f"{spread[1]:.0f}e-6")  # fmt: skip
    results[f"measured | {group}"] = {**got, "spreads": spread}

kept = gs.plastic_strain(data)
results["plastic_strain"] = kept
print(f"plastic strain of the specimen at {stress[3]:.0f} MPa: {kept[1]:.2e} to {kept[0]:.2e}")
first = elastic["strain"][:, 1] * stress[0]
predictions = {"elastic": elastic["strain"][:, 1] * (stress[3] - stress[0])}
for scale in (1.0, 1.06):
    slip = gs.plastic(data, 3, 0.03, scale=scale)
    print(f"strengths x {scale}: plastic strain {slip['plastic']:.2e} "
          f"({time.time() - start:.0f} s)")  # fmt: skip
    results[f"plastic_{scale}"] = slip["plastic"]
    predictions[f"slip, strengths x {scale}"] = slip["strain"][:, 1] - first
show(f"{stress[3]:.0f} MPa, slip", 3, predictions)
(out / "ti7al_grains.json").write_text(json.dumps(results, indent=1, default=float))
print(f"done in {time.time() - start:.0f} s; results in {out / 'ti7al_grains.json'}")
