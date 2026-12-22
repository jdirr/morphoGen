# 41. The FEniCSx solver (`homogenization.fenicsx`)

After the demos of J. Bleyer's COMET-FEniCSx,
`solver="fenicsx"` (configurations `homogenization:
solver: fenicsx`, the command line `--solver fenicsx`) solves the finite element
problems of tetrahedral meshes with dolfinx 0.11 and dolfinx_mpc 0.11.

*What FEniCSx does.* The weak forms are written in UFL on the same tetrahedra
(dolfinx's mesh made from the corner nodes, so that the Lagrange elements of the order
of the mesh have their nodes at morphoGen's, matched by coordinates): elasticity
`∫ ε_v(v)·C ε_v(u) = −∫ ε_v(v)·C (E − ΔT α) + ∫ (Σ n)·v` in Voigt notation with
engineering shears (`C`, `α` cellwise constant tensors from the material table, oriented
crystals included), conduction `∫ ∇v·K∇T = −∫ ∇v·K G − ∫ (q·n) v`; the macroscopic strain
or gradient, stress or flux and the change of temperature are `Constant`s of one compiled
form. Periodic fluctuations: one geometric constraint of dolfinx_mpc slaves every node of
the upper faces of the box (edges and corners included) to its image on the lower faces,
so that no slave has a slave master; a node inside the box holds the translations (holding
a master, such as a corner, breaks the condensation of dolfinx_mpc 0.11: the field stays
periodic but leaves equilibrium, its energy above `Σ:E`). Kinematic, static and mixed
conditions hold the very degrees of freedom that morphoGen's own solver constrains
(`_constraints`: the boundary nodes, the 3-2-1 supports of SUBC, the faces of MBC).
PETSc solves with MUMPS (up to `DIRECT_LIMIT` = 300 000 unknowns, each factorization kept
for the loadings of the same constraints) or with conjugate gradients preconditioned by
GAMG beyond.

*What morphoGen does.* The problems are subclasses of its finite element problems: only
the field of a native loading comes from FEniCSx, so that the averages, energies,
statistics of the phases, condensation of mixed loadings (`superpose`), apparent tensors
and RVE studies are evaluated identically, and the two solvers are interchangeable.

*Checks* (WSL, `tests/test_fenicsx.py`): random two-phase meshes, P1 and P2, apparent
stiffness and thermal expansion under periodic, kinematic and static conditions, mixed
conditions for triaxial and shear strains, the stress statistics of the phases, apparent
conductivities, `homogenize` end to end, and a polycrystal of four oriented cubic grains
(copper) under periodic and kinematic conditions: all equal to morphoGen's own solver
within 1e-8 (the KUBC and SUBC stiffnesses within 1e-15). Without FEniCSx (Windows) a
problem raises an error that gives the `conda install` command, and these tests are
skipped.
