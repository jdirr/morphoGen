"""From images of microstructures to their stochastic models: the digital rock benchmark.

The images and the sphere pack of the digital rock physics benchmark of Andrä et al. (2013)
are fetched at run time (1.1 MB, checked against their MD5 sums;
:mod:`morphogen.validation.digital_rocks`):

1. **The sphere pack**, 621 grains of radius 3.5 (10^-4 m) packed by granular dynamics, a
   known structure. Its image is identified among the candidate models
   (:mod:`morphogen.morphology.identification`) and the best candidates are tested against
   it (the global envelope test). Its formation factor (the conductivity of the pores, the
   grains insulating) is computed on its image and on a realization of each of the first two
   models, against the codes of the benchmark (4.3 to 4.8).
2. **A section of the pack** at the resolution of a micrograph: the radius of the grains and
   their number per unit volume recovered from the sizes of their sections (Saltykov).
3. **The Fontainebleau sandstone** (micro-tomography, 7.5 µm): its porosity against the
   benchmark's; its pores identified on a cube of 160 voxels and the best model tested;
   whether the pores span the cube in the image and in a realization of the model, which
   none of the measures compared says.

Usage: python examples/images_to_models.py [output directory]
       (some fifteen to twenty-five minutes on four cores; the results as JSON)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from morphogen.analysis.connectivity import connected_components
from morphogen.domain import Domain, Grid
from morphogen.homogenization import Material, homogenize
from morphogen.image import VoxelImage
from morphogen.morphology import identification as ident
from morphogen.validation import digital_rocks as dr

out = Path(sys.argv[1] if len(sys.argv) > 1 else "out/images_to_models")
out.mkdir(parents=True, exist_ok=True)
start = time.time()
results = {}
files = dr.fetch_digital_rocks(out / "data")


def formation_factor(image, pores=0):
    """The conductivity of the fluid over that of the saturated medium: the pores of unit
    conductivity, the grains insulating (1e-6), the periodic FFT solver."""
    materials = {pores: Material(conductivity=1.0), 1 - pores: Material(conductivity=1e-6)}
    k = homogenize(image, materials, properties=["conductivity_tensor"])
    tensor = np.asarray(k["conductivity_tensor.periodic"]["tensor"], dtype=float)
    return float(1.0 / np.mean(np.diag(tensor)))


# 1. the sphere pack
pack = dr.sphere_pack(files["sphere_centres"], files["sphere_box"])
shape = tuple(round(x / 0.35) for x in pack.domain.lengths)  # 0.35: 10 voxels a radius
image = pack.voxelize(shape=shape)
porosity = float(np.mean(image.data == 0))
found = ident.identify(image, 1, realizations=2, calibration=2, seed=0)
print(found.table())
tests = {}
for candidate in found.candidates[:3]:
    if candidate.model is None or candidate.predicted is None:
        continue
    test = ident.envelope_test(image, candidate.model, 1, simulations=39, seed=100)
    tests[candidate.name] = test.as_dict()
    each = ", ".join(f"{k} {v:.3f}" for k, v in test.p_values.items())
    print(f"  {candidate.name}: p = {test.p_value:.3f} (each function: {each})")
f_image = formation_factor(image)
f_models = {}
for candidate in found.candidates[:2]:  # their realizations as the image (periodic if they can)
    realization = ident._simulated(candidate.model, found.descriptors, 7)
    f_models[candidate.name] = formation_factor(realization)
reference = dr.REFERENCES["sphere_pack"]
results["sphere_pack"] = {
    "porosity": porosity,
    "porosity_reference": reference["porosity"],
    "ranking": found.as_dict()["candidates"],
    "envelope_tests": tests,
    "formation_factor": {"image": f_image, "models": f_models,
                         "codes": reference["formation_factor"]["codes"]},
}  # fmt: skip
print(f"sphere pack: porosity {porosity:.4f} ({reference['porosity']}); formation factor "
      f"{f_image:.2f} (codes 4.3 to 4.8); models {f_models}")  # fmt: skip

# 2. a section of the pack, finely sampled
lx, ly, lz = pack.domain.lengths
section = pack.voxelize(grid=Grid(Domain((lx, ly, 0.07), origin=(0, 0, lz / 2), periodic=False),
                                  (int(lx / 0.07), int(ly / 0.07), 1)))  # fmt: skip
model, unfolding = ident.spheres_from_sections(section, 1, bins=20, separate=True)
law = unfolding.distribution()
radii, weights = np.array(law.values), np.array(law.weights) / np.sum(law.weights)
density = float(unfolding.density.sum())
results["sections"] = {
    "mean_radius": float(radii @ weights), "radius": dr.SPHERE_RADIUS,
    "number_density": density, "number_density_reference": 621 / float(np.prod([lx, ly, lz])),
}  # fmt: skip
print(f"sections: mean radius {radii @ weights:.2f} (3.5), {density:.5f} grains per unit "
      f"volume ({621 / np.prod([lx, ly, lz]):.5f})")  # fmt: skip

# 3. the Fontainebleau sandstone
rock = dr.fontainebleau(files["fontainebleau"])
porosity = float(np.mean(rock.data == 0))
c = np.array(rock.shape) // 2
cube = VoxelImage(rock.data[c[0] - 80 : c[0] + 80, c[1] - 80 : c[1] + 80, c[2] - 80 : c[2] + 80],
                  spacing=rock.spacing, periodic=False)  # fmt: skip
found_rock = ident.identify(cube, 0, realizations=2, calibration=2, seed=0)
print(found_rock.table())
best_rock = found_rock.best
test = ident.envelope_test(cube, best_rock.model, 0, simulations=39, seed=100)
model_image = ident._simulated(best_rock.model, ident.describe(cube, 0), 300)
pores_image = connected_components(cube, 0, connectivity=6)
pores_model = connected_components(model_image, 1, connectivity=6)
results["fontainebleau"] = {
    "porosity": porosity,
    "porosity_reference": dr.REFERENCES["fontainebleau"]["porosity"],
    "ranking": found_rock.as_dict()["candidates"],
    "envelope_test": {best_rock.name: test.as_dict()},
    "spanning_pores": {"image": pores_image.spanning_fraction,
                       "best_model": pores_model.spanning_fraction},
}  # fmt: skip
print(f"Fontainebleau: porosity {porosity:.4f} (0.147); best {best_rock.name}, p = "
      f"{test.p_value:.3f}; pores spanning the cube {pores_image.spanning_fraction:.2f} in the "
      f"image, {pores_model.spanning_fraction:.2f} in the model")  # fmt: skip

results["seconds"] = time.time() - start
(out / "images_to_models.json").write_text(json.dumps(results, indent=2, default=float))
print(f"written {out}/images_to_models.json ({results['seconds']:.0f} s)")
