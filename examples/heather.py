"""Diggle's heather: is the mosaic of the heather a Boolean model of discs?

Diggle (1981) recorded where the heather covers a plot of 10 x 20 m in Sweden and fitted a
Boolean model of random discs to it; Ripley (1988) argued from its openings and closings that
the model does not fit. The data come with the R package spatstat.data (GPL >= 2): they are
fetched from CRAN at run time, checked against their MD5 sum, and read without R
(`morphogen.validation.heather`). This example identifies the model of the heather among the
candidates of `morphogen.morphology.identification` on two of its digitizations, and tests
the best ones by the global envelope test (covariance, capacities of discs and segments,
Euler characteristic of the heather eroded and dilated, combined; 99 realizations, so that
one of the four can reject a model alone).

The candidates are models of space whose sections are measured as the image is: a section of
Boolean spheres is a Boolean model of discs, of the radii of the sections.

    python examples/heather.py [output folder]          # some four minutes on one core
"""

import json
import sys
from pathlib import Path

import numpy as np

from morphogen.morphology import identification as ident
from morphogen.validation import heather as hv

out = Path(sys.argv[1] if len(sys.argv) > 1 else "out/heather")
out.mkdir(parents=True, exist_ok=True)
archive = hv.fetch_heather(out / "data")
results = {}
for resolution in ("coarse", "medium"):
    image = hv.heather(archive, resolution)
    desc = ident.describe(image, 1)
    print(f"{resolution}: {image.shape[0]} x {image.shape[1]} pixels of "
          f"{image.spacing[0]:.4f} m, heather {desc.volume_fraction:.4f}, "
          f"L_A {desc.specific_surface * np.pi / 4:.3f} 1/m, chi_A {desc.euler_density:.2f} "
          "1/m^2")  # fmt: skip
    found = ident.identify(image, 1, seed=0)
    print(found.table())
    tests = {}
    tested = list(found.candidates[:3])
    tested += [c for c in found.candidates[3:] if c.name == "boolean_spheres"]  # Diggle's
    for candidate in tested:
        if candidate.model is None or candidate.predicted is None:
            continue
        test = ident.envelope_test(image, candidate.model, 1, simulations=99, seed=100)
        tests[candidate.name] = test.as_dict()
        each = ", ".join(f"{k} {v:.3f}" for k, v in test.p_values.items())
        print(f"  {candidate.name}: p = {test.p_value:.3f} (each function: {each})")
    best = found.best
    boolean = next(c for c in found.candidates if c.name == "boolean_spheres")
    model = boolean.model
    radius = float(model.radius.mean())
    theta = -np.log(1.0 - model.volume_fraction) / (4.0 / 3.0 * np.pi * radius**3)
    discs = {  # the Boolean model of discs of its sections
        "intensity_per_m2": 2.0 * radius * theta,
        "mean_radius_m": np.pi * radius / 4.0,
        "radius_sd_m": radius * np.sqrt(2.0 / 3.0 - np.pi**2 / 16.0),
    }
    print(f"  the sections of the Boolean spheres: {discs['intensity_per_m2']:.2f} discs per "
          f"m^2 of mean radius {discs['mean_radius_m']:.3f} m "
          f"(standard deviation {discs['radius_sd_m']:.3f} m)")  # fmt: skip
    results[resolution] = {
        "shape": list(image.shape[:2]),
        "pixel_m": image.spacing[0],
        "fraction": desc.volume_fraction,
        "boundary_length_per_m2": desc.specific_surface * np.pi / 4.0,
        "euler_density_per_m2": desc.euler_density,
        "ranking": found.as_dict()["candidates"],
        "best": best.name,
        "envelope_tests": tests,
        "boolean_discs": discs,
    }
(out / "heather.json").write_text(json.dumps(results, indent=2, default=float))
print(f"written: {out / 'heather.json'}")
