"""morphoGen against Code_Aster and MFront: a notched round bar of steel, inelastic.

A round bar 10 mm in diameter and 30 mm long, with a circular groove of radius 4 mm at
mid-length that leaves a root diameter of 6 mm, clamped at one end; the other end is moved
rigidly (morphogen.validation.notched_bar):

(a) ``cyclic``: two cycles of axial displacement of +- 0.06 mm over 80 s, von Mises
    elasto-viscoplasticity (linear isotropic hardening, Norton's flow);
(b) ``tension_torsion``: one cycle of tension (up to 0.1 mm) and torsion (+- 0.03 rad) a
    quarter of a cycle out of phase, the porous plasticity of Gurson, Tvergaard and
    Needleman (an initial porosity, a constant nucleation, Tvergaard & Needleman's
    coalescence).

morphoGen solves each case on a structured mesh of 6,912 linear tetrahedra; Code_Aster
solves the same discrete problem (the same mesh, one Gauss point per TETRA4, the same
instants and displacements), its points integrated by MFront's brick, compiled from the
source that morphoGen exports (morphogen.io.mfront). The script prints the differences of
the two over the whole histories: the force, the torque, the mean cumulated plastic strain
of the notch (relative to their largest values), the cumulated plastic strain and the
porosity of every point at every instant (absolute). Without Code_Aster, morphoGen alone
runs the cases and the study of Code_Aster is written, to run by hand.

Usage: python examples/notched_bar_code_aster.py [output directory]
(a minute with morphoGen alone, four with Code_Aster; Code_Aster's run_aster on the PATH or
named by MORPHOGEN_RUN_ASTER, with MFront and a C++ compiler where it runs, as conda-forge's
code-aster gives them; with conda-forge's TFEL 5.1.0, set CXXFLAGS="-O2 -std=c++20")
"""

import json
import sys
from pathlib import Path

import numpy as np

from morphogen._platform import full_speed
from morphogen.io.code_aster import aster_executable
from morphogen.validation.notched_bar import (
    cases,
    cross_check,
    exact_volume,
    notched_bar_mesh,
    run_morphogen,
    write_aster_study,
)

full_speed()
out = Path(sys.argv[1] if len(sys.argv) > 1 else "out/notched_bar_code_aster")
out.mkdir(parents=True, exist_ok=True)
bar = notched_bar_mesh()
print(f"the bar: {bar.mesh.n_elements} tetrahedra, {bar.mesh.n_nodes} nodes; volume "
      f"{bar.volume:.2f} mm3 (exact {exact_volume():.2f})")  # fmt: skip
aster = aster_executable()
print(f"Code_Aster: {aster or 'not found: morphoGen alone, the studies written to run by hand'}")

summaries = []
for name, case in cases().items():
    if aster is None:
        history = run_morphogen(bar, case)
        study = write_aster_study(out / name, bar, case, times=history.times, name=name)
        last = history.rows()[-1]
        print(f"\n{name}: {len(history.times) - 1} steps in {history.seconds:.1f} s; at the end "
              f"force {last['force']:.1f} N, torque {last['torque']:.1f} N mm, mean cumulated "
              f"plastic strain of the notch {last['notch_plastic_strain']:.4f}")  # fmt: skip
        print(f"  the study of Code_Aster: run_aster {study.name}.export in {study.directory}")
        continue
    check = cross_check(case, out / name, bar=bar)
    summary = check.summary()
    summaries.append(summary)
    ours, theirs = check.morphogen, check.aster
    print(f"\n{name}: {summary['steps']} steps; morphoGen {ours.seconds:.1f} s, Code_Aster "
          f"{theirs.seconds:.1f} s (with the compilation of the law)")  # fmt: skip
    print(f"  largest force {summary['force_max']:.1f} N, torque {summary['torque_max']:.1f} "
          f"N mm, cumulated plastic strain {summary['plastic_strain_max']:.4f}")  # fmt: skip
    if ours.porosity is not None:
        print(f"  porosity from {ours.porosity.min():.4f} to {ours.porosity.max():.4f}")
    else:
        print(f"  no twist: torques of {np.abs(ours.torque).max():.1e} and "
              f"{np.abs(theirs.torque).max():.1e} N mm, zero")  # fmt: skip
    for quantity, error in check.errors.items():
        kind = "absolute" if quantity in ("plastic_strain", "porosity") else "relative"
        print(f"  {quantity:22s} {error:.2e} ({kind})")
if summaries:
    (out / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print(f"\n{out / 'summary.json'}")
