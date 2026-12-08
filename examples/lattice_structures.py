"""A lattice beam of hybrid cells in three-point bending, solved whole and cell by cell, its
radii optimized, its struts made rough; and its beams checked against their solid cells.

A beam of 12 x 2 x 4 cells of 5 mm, each holding BCC struts and cubic struts (a hybrid cell,
radii 0.4 and 0.3 mm), Ti-6Al-4V: pinned under its ends, pushed down in the middle of its
top. It is solved as a frame of Timoshenko beams whose joints are penalized, then cell by
cell with a surrogate of the Schur complements of its cells; its radii are optimized cell
by cell for its stiffness at the same relative density; the stiffness of its periodic cell
is computed with rough struts and against the smooth ones. With ``--table``, the beams of
the BCC, BCCZ and cubic cells against their solids (FFT on voxels) at five radii: the table
of the page Lattice structures (a quarter of an hour at 128 voxels).

Usage: python examples/lattice_structures.py [output directory] [--table [VOXELS]]
       (about twenty seconds without --table)
"""

import sys
import time
from pathlib import Path

import numpy as np

from morphogen.lattices import (
    BeamModel,
    Roughness,
    beam_versus_solid,
    decompose,
    force,
    lattice_structure,
    optimize_radii,
    pinned,
    rough_stiffness,
    train_surrogate,
)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
table = "--table" in sys.argv
out = Path(args[0] if args and not args[0].isdigit() else "out/lattice_structures")
out.mkdir(parents=True, exist_ok=True)
MATERIAL, UNITS = "Ti-6Al-4V", "MPa mm"  # moduli in MPa, lengths in mm, forces in N

# the beam: 60 x 10 x 20 mm of hybrid cells
beam = lattice_structure((12, 2, 4), 5.0, ("bcc", "cubic"), (0.4, 0.3))
conditions = [
    pinned({"box": [[0, 0, 0], [0, 10, 0]]}),
    pinned({"box": [[60, 0, 0], [60, 10, 0]]}),
    force({"box": [[30, 0, 20], [30, 10, 20]]}, [0.0, 0.0, -100.0]),
]
print(f"beam: {beam.n_struts} struts, {beam.n_nodes} nodes")

# the frame of beams, its joints penalized, rigid or none
for joints in ("none", "penalized", "rigid"):
    model = BeamModel.from_structure(beam, MATERIAL, units=UNITS, joints=joints)
    result = model.solve(conditions)
    print(f"  joints {joints:9s}: deflection {-result.displacements[:, 2].min():.4f} mm, "
          f"largest stress {result.stress().max():.1f} MPa")  # fmt: skip
    if joints == "penalized":
        result.write_vtu(out / "beam.vtu")
        whole = result

# cell by cell: the cells condensed on their faces, their Schur complements by a surrogate
t = time.perf_counter()
surrogate = train_surrogate(("bcc", "cubic"), 0.02, 0.12, samples=9, material=MATERIAL,
                            units=UNITS)  # fmt: skip
cells = decompose(beam, MATERIAL, units=UNITS, conditions=conditions)
reduced = cells.solve(conditions, surrogate=surrogate)
print(f"cell by cell, surrogate of {surrogate.basis.shape[1]} modes: compliance "
      f"{reduced.compliance:.5f} against {whole.compliance:.5f} "
      f"({abs(reduced.compliance / whole.compliance - 1):.1e}), "
      f"{time.perf_counter() - t:.2f} s")  # fmt: skip

# the radii optimized cell by cell at the same relative density (first order)
best = optimize_radii(beam, conditions, MATERIAL, units=UNITS, parameterization="cell",
                      bounds=(0.1, 1.0), maxiter=30)  # fmt: skip
summary = best.summary()
print(f"optimized: compliance {summary['initial_objective']:.4f} -> {summary['objective']:.4f} "
      f"({100 * summary['improvement']:.1f} % less), density {summary['density']:.4f}, "
      f"{summary['iterations']} iterations")  # fmt: skip
best.structure.save(out / "optimized.json")
radii = best.structure.cell_radii
print(f"  radii of the BCC struts {radii[:, 0].min():.2f} to {radii[:, 0].max():.2f} mm, "
      f"cubic {radii[:, 1].min():.2f} to {radii[:, 1].max():.2f} mm")  # fmt: skip

# the periodic cell with rough struts (relative units): the effect of the roughness alone
cell = lattice_structure((1, 1, 1), 1.0, "bcc", 0.1)
unit = {"young": 1.0, "poisson": 0.3}
smooth = rough_stiffness(cell, unit, Roughness(0.0), shape=48)[0]
rough = rough_stiffness(cell, unit, Roughness(0.02, hurst=0.8), shape=48, seeds=(0, 1))
e1 = np.mean([r["E1"] for r in rough])
print(f"BCC cell, r = 0.1: E1 smooth {smooth['E1']:.5f}, rough (Sq = 0.02) {e1:.5f} "
      f"({e1 / smooth['E1']:.3f} of it), densities {smooth['density']:.3f} and "
      f"{np.mean([r['density'] for r in rough]):.3f}")  # fmt: skip

if table:  # the beams against the solid cells
    voxels = int(next((a for a in args if a.isdigit()), 128))
    families = {"BCC": "bcc", "BCCZ": {"cell": "bcc", "reinforcement": "edges", "axis": "z"},
                "cubic": "cubic"}  # fmt: skip
    print(f"beams against solids, {voxels} voxels along the edge of the cell")
    print("cell   r      density  none   penalized  rigid")
    for name, family in families.items():
        for row in beam_versus_solid(family, [0.05, 0.075, 0.1, 0.15, 0.2], unit, shape=voxels):
            print(f"{name:6s} {row['radius']:<6g} {row['density']:.3f}    {row['none']:.3f}  "
                  f"{row['penalized']:.3f}      {row['rigid']:.3f}")  # fmt: skip
