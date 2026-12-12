"""Is an image a Boolean model? Jeulin's checks on its capacities, without simulations.

Jeulin (2021, §6.8) tests the hypothesis of a Boolean model by properties that its Choquet
capacity must have: the Steiner polynomials of convex grains (``-log Q(λK)`` of degree 1, 2
and 3 for segments, discs and balls), one set of coefficients for every convex set and Miles'
formula for the Euler density (isotropic grains), the infinite divisibility (``log Q(l)``
convex, the inequalities of the second and third order), no negative correlation. They can
only reject; `morphogen.morphology.boolean_checks` runs them with the errors of the block
jackknife (see its module). This example applies them to:

1. realizations of models: Boolean spheres (they pass), hard spheres, a Gaussian excursion
   and a Voronoi mosaic (they fail what their structures break);
2. the scan of hard spheres of the tutorial on images (its segmented phases), and Boolean
   spheres seen through the same imaging;
3. Diggle's heather, its three digitizations (fetched from CRAN at run time,
   `morphogen.validation.heather`);
4. the digital rock benchmark of Andrä et al. (2013): the grains and the pores of the sphere
   pack and of a cube of 160 voxels of the Fontainebleau sandstone (fetched at run time,
   `morphogen.validation.digital_rocks`).

The verdicts are compared with those of the global envelope test (theory notes §232).

    python examples/boolean_checks.py [output folder]       # some three minutes
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

import morphogen as mg
from morphogen.morphology.boolean_checks import boolean_checks
from morphogen.morphology.segmentation import segment
from morphogen.validation import digital_rocks as dr
from morphogen.validation import heather as hv

out = Path(sys.argv[1] if len(sys.argv) > 1 else "out/boolean_checks")
out.mkdir(parents=True, exist_ok=True)
start = time.time()
results = {}


def check(name, image, phase=1):
    """The checks of a phase of an image, printed and kept."""
    tic = time.time()
    result = boolean_checks(image, phase)
    print(f"\n{name} ({' x '.join(str(n) for n in image.shape)} voxels, "
          f"{time.time() - tic:.1f} s)")  # fmt: skip
    print(result.table())
    results[name] = result.as_dict()
    return result


# 1. realizations of models
cube = mg.Domain.cube(12.0)
check("Boolean spheres", mg.models.BooleanSpheres(radius=2.5, volume_fraction=0.3)
      .generate(mg.Domain.cube(48.0), seed=12).voxelize(96))  # fmt: skip
check("hard spheres", mg.models.HardcoreSpheres(radius=1.0, volume_fraction=0.25)
      .generate(cube, seed=11).voxelize(64))  # fmt: skip
check("Gaussian excursion",
      mg.models.GaussianExcursion(correlation_length=0.8, volume_fraction=0.35)
      .generate(cube, seed=11).voxelize(64))  # fmt: skip
check("Voronoi mosaic", mg.models.Voronoi(n_cells=150, phase_fractions=(0.6, 0.4))
      .generate(cube, seed=11).voxelize(64))  # fmt: skip

# 2. the scan of the tutorial (hard spheres of radius 1.2 at 0.2, 96³ voxels), and Boolean
# spheres through the same imaging: a blur, a noise, Otsu's threshold after a smoothing
rng = np.random.default_rng(7)


def imaging(phases):
    grey = 60.0 + 110.0 * ndimage.gaussian_filter(phases.data.astype(float), 0.8, mode="wrap")
    grey += rng.normal(0.0, 12.0, grey.shape)
    return segment(mg.VoxelImage(grey, spacing=phases.spacing, periodic=phases.periodic),
                   sigma=1.0)  # fmt: skip


for name, model in (("the scan of hard spheres", mg.models.HardcoreSpheres),
                    ("Boolean spheres through the imaging", mg.models.BooleanSpheres)):  # fmt: skip
    exact = model(radius=1.2, volume_fraction=0.2).generate(mg.Domain.cube(24.0), seed=7)
    check(name, imaging(exact.voxelize(shape=96)))

# 3. Diggle's heather
archive = hv.fetch_heather(out / "data")
for resolution in ("coarse", "medium", "fine"):
    check(f"heather, {resolution}", hv.heather(archive, resolution))

# 4. the digital rock benchmark
files = dr.fetch_digital_rocks(out / "data")
pack = dr.sphere_pack(files["sphere_centres"], files["sphere_box"])
image = pack.voxelize(shape=tuple(round(x / 0.35) for x in pack.domain.lengths))
check("sphere pack, grains", image, 1)
check("sphere pack, pores", image, 0)
rock = dr.fontainebleau(files["fontainebleau"])
c = np.array(rock.shape) // 2
middle = mg.VoxelImage(rock.data[c[0] - 80 : c[0] + 80, c[1] - 80 : c[1] + 80,
                                 c[2] - 80 : c[2] + 80], spacing=rock.spacing,
                       periodic=False)  # fmt: skip
check("Fontainebleau, pores", middle, 0)
check("Fontainebleau, grains", middle, 1)

print("\nverdicts:")
for name, result in results.items():
    failed = ", ".join(f"{c['name']} ({c['margin']:.1f} errors)" for c in result["checks"]
                       if c["passed"] is False)  # fmt: skip
    print(f"  {name}: {result['verdict']}" + (f": {failed}" if failed else ""))
(out / "boolean_checks.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
print(f"\n{time.time() - start:.0f} s; results in {out / 'boolean_checks.json'}")
