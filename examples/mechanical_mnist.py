"""Mechanical MNIST: heterogeneous blocks of handwritten digits pulled, against Lejeune (2020).

The bitmaps of the test set of Mechanical MNIST and the reaction forces of their uniaxial
extension, computed by Lejeune with quadratic triangles (FEniCS), are fetched at run time
(21 MB, OpenBU, CC BY-SA 4.0; :mod:`morphogen.validation.mechanical_mnist`). Each block, 28 x 28
pixels of moduli ``1 + 99 b / 255``, is pulled by 0.01 (the linear range) with the sections of
pixels of morphoGen, each pixel divided into 4 x 4 bilinear elements, and its reaction force
compared with the published one.

Usage: python examples/mechanical_mnist.py [output directory] [samples]
       (100 samples by default, about forty seconds; the results as JSON)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from morphogen.validation import mechanical_mnist as mm

out = Path(sys.argv[1] if len(sys.argv) > 1 else "out/mechanical_mnist")
samples = int(sys.argv[2]) if len(sys.argv) > 2 else 100
out.mkdir(parents=True, exist_ok=True)
start = time.time()
files = mm.fetch_mechanical_mnist(out / "data")
bitmaps = mm.read_bitmaps(files["images"], rows=samples)
reference = mm.read_reactions(files["reactions"], rows=samples)[:, 2]  # at d = 0.01
for refine in (1, 2, 4):
    computed = np.array([mm.uniaxial_reaction(b, 0.01, refine=refine) for b in bitmaps[:10]])
    error = computed / reference[:10] - 1.0
    print(f"pixels divided {refine} x {refine}: mean error {error.mean():+.4f} (10 samples)")
computed = np.array([mm.uniaxial_reaction(b, 0.01, refine=4) for b in bitmaps])
error = computed / reference - 1.0
results = {
    "samples": samples,
    "mean_error": float(error.mean()),
    "mean_absolute_error": float(np.abs(error).mean()),
    "max_absolute_error": float(np.abs(error).max()),
    "seconds": time.time() - start,
}
print(f"{samples} samples, 4 x 4 elements a pixel: mean error {error.mean():+.4f}, mean |error| "
      f"{np.abs(error).mean():.4f}, largest {np.abs(error).max():.4f}")  # fmt: skip
(out / "mechanical_mnist.json").write_text(json.dumps(results, indent=2))
