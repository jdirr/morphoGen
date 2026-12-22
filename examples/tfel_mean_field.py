"""morphoGen's mean-field estimates against TFEL/Material's (morphogen.validation.
tfel_mean_field): Hill's polarization tensors of spheroids of aspects 0.2, 1 and 5 in a turned
crystal of copper, the self-consistent estimates of polycrystals of copper of spherical and
elongated grains, and Hashin and Shtrikman's bounds of isotropic phases, well ordered or
not, against the homogenization of TFEL 5.2's Python bindings (tfel.material.homogenization).

Usage: python examples/tfel_mean_field.py [output directory] [--quick]
(five minutes, TFEL integrating Hill's tensors in anisotropic media; --quick: two)
Needs TFEL 5.2's Python bindings (conda install -c conda-forge 'mfront>=5.2'); without them
the script says so and exits.
"""

import json
import sys
from pathlib import Path

from morphogen.validation import tfel_mean_field as tmf

args = [a for a in sys.argv[1:] if not a.startswith("--")]
out = Path(args[0] if args else "out/tfel_mean_field")
if not tmf.available():
    print(f"TFEL's Python bindings of version 5.2 or later are not installed (found "
          f"{tmf.tfel_version()}): nothing to compare")  # fmt: skip
    sys.exit(0)
out.mkdir(parents=True, exist_ok=True)
cases = tmf.cross_check(quick="--quick" in sys.argv)
print(f"TFEL {'.'.join(map(str, tmf.tfel_version()))}")
print(f"{'case':<42s} {'difference':>11s} {'tolerance':>10s} {'morphoGen s':>12s} {'TFEL s':>8s}")
for name, case in cases.items():
    mine, theirs = case.seconds
    print(f"{name:<42s} {case.difference:11.2e} {case.tolerance:10.0e} {mine:12.2f} {theirs:8.1f}")
summary = {name: case.summary() for name, case in cases.items()}
(out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
failed = [name for name, case in cases.items() if not case.passed]
print("all within their tolerances" if not failed else f"beyond their tolerances: {failed}")
sys.exit(1 if failed else 0)
