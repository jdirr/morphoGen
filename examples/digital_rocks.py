"""The formation factor and the elastic moduli of the Fontainebleau sandstone of the digital
rock physics benchmark (Andrä et al. 2013), against its codes, the laboratory and the
continuum values of Arns et al. (2001, 2002).

The image (288 x 288 x 300 voxels of 7.5 µm, 1.1 MB) is fetched at run time and checked
against its MD5 sum (:mod:`morphogen.validation.digital_rocks`). Every property is computed
by the FFT solver of trilinear voxels with periodic conditions:

1. **The formation factor** of the whole image (its pores of unit conductivity, its grains
   insulating), the conductivities of the three axes averaged as in the paper, with the
   faces normal to the voltage treated as each code of the paper treated them: joined across
   the box (its explicit jumps), mirrored (its finite elements FEM-F), or joined by a layer
   of brine (FEM-C) (:func:`~morphogen.validation.digital_rocks.formation_factor`).
2. **The bounds of the voxel medium**, its grains at 1e-4 of the brine
   (:func:`~morphogen.homogenization.guaranteed.conductivity_bounds`): trilinear
   temperatures, the discretization of the FFT solver and of finite elements, which let the
   current through the edges and the corners that pores share, and fluxes of Raviart and
   Thomas, through the faces only. On the octants alone: the fluxes of the whole image need
   more than 13 GB.
3. **The moduli of the dry rock**, its grains of quartz: the isotropic projection of the
   stiffness of six loadings (:func:`~morphogen.validation.digital_rocks.dry_moduli`).
4. **The same on its eight octants** (144 x 144 x 150 voxels): the scatter of the
   subsamples, which measures the heterogeneity of the rock.

Usage: python examples/digital_rocks.py [output directory] [--octants-only]
       (about three hours on two cores, the whole image the most of it; the results as JSON)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from morphogen.homogenization.guaranteed import conductivity_bounds
from morphogen.validation import digital_rocks as dr

args = [a for a in sys.argv[1:] if not a.startswith("--")]
octants_only = "--octants-only" in sys.argv
out = Path(args[0] if args else "out/digital_rocks")
out.mkdir(parents=True, exist_ok=True)
start = time.time()
results: dict = {}
GRAINS = 1e-4  # the conductivity of the grains for the bounds (the lower one needs some)


def save() -> None:
    (out / "digital_rocks.json").write_text(json.dumps(results, indent=1))


def run(key: str, value: dict) -> None:
    value.pop("stiffness", None)
    value["seconds"] = round(time.time() - start, 1)
    results[key] = value
    save()
    print(f"{key}: {json.dumps(value)}", flush=True)


def bounds(image) -> dict:
    """The formation factors of the upper and the lower bounds of the conductivity."""
    data = np.asarray(image.data)
    found = conductivity_bounds(np.where(data == 0, 1.0, GRAINS), tol=1e-6)
    upper, lower = np.diag(found.upper), np.diag(found.lower)
    return {"formation_factor": 1.0 / float(upper.mean()),
            "formation_factor_faces": 1.0 / float(lower.mean()),
            "iterations": {k: list(v) for k, v in found.iterations.items()}}  # fmt: skip


files = dr.fetch_digital_rocks(out / "data")
rock = dr.fontainebleau(files["fontainebleau"])
porosity = float(np.mean(np.asarray(rock.data) == 0))
parts = [("whole", rock)] if not octants_only else []
parts += [(f"octant {i}", block) for i, block in enumerate(dr.subsamples(rock, 2))]
for name, image in parts:
    for boundary in dr.BOUNDARIES:
        run(f"{name}, {boundary}", dr.formation_factor(image, boundary=boundary))
    if name != "whole":  # the fluxes of the whole image need more than 13 GB
        run(f"{name}, bounds", bounds(image))
    run(f"{name}, moduli", dr.dry_moduli(image, tol=1e-4))  # the moduli to four digits

ref = dr.REFERENCES["fontainebleau"]
continuum = dr.arns(porosity)
rows = [("F, periodic", "periodic", "formation_factor", "EJ diffusion"),
        ("F, mirrored", "mirrored", "formation_factor", "FEM-F"),
        ("F, layer", "layer", "formation_factor", "FEM-C"),
        ("F, faces", "bounds", "formation_factor_faces", None),
        ("K (GPa)", "moduli", "bulk_modulus", "FEM-C"),
        ("G (GPa)", "moduli", "shear_modulus", "FEM-C")]  # fmt: skip
lab, specimen = dr.LABORATORY["fontainebleau"], dr.SPECIMEN
print(f"\nporosity {porosity:.4f} (the paper's {ref['porosity']}, laboratory {lab['porosity']}, "
      f"specimen {specimen['porosity']}); measured F {lab['formation_factor']:.1f} (Fredrich "
      f"et al. 1993) and {1.0 / specimen['conductivity']:.1f} (the specimen)")  # fmt: skip
print(f"{'':14s}{'whole':>9s}{'octants':>17s}{'codes':>24s}{'Arns, continuum':>17s}")
summary = {}
for label, kind, prop, code in rows:
    whole = results.get(f"whole, {kind}", {}).get(prop, float("nan"))
    values = np.asarray([results[f"octant {i}, {kind}"][prop] for i in range(8)])
    summary[label] = {"whole": whole, "octants": values.tolist()}
    name = "formation_factor" if prop.startswith("formation") else prop
    codes = ref[name]["codes"]
    span = f"{min(codes.values()):.1f}-{max(codes.values()):.1f}"
    span += f" ({code} {codes[code]:.1f})" if code else ""
    print(f"{label:14s}{whole:9.2f}{values.mean():9.2f} ± {values.std(ddof=1):5.2f}"
          f"{span:>24s}{continuum[name]:17.2f}")  # fmt: skip
results["summary"] = {"porosity": porosity, "arns": continuum, "rows": summary}
save()
print(f"\n{time.time() - start:.0f} s; the results in {out / 'digital_rocks.json'}")
