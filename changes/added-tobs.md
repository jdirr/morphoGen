Binary designs by sequential integer linear programs: TOBS (topology optimization of
binary structures, Sivapuram & Picelli 2018), `method="tobs"` of `CellOptimization` and
of `UnitOptimization`. The voxels stay solid or void, and the units kept or removed
(presences 0 or 1, without projection), at every iteration; each step is an integer
linear program of the linearized objective and constraints, solved by HiGHS
(`scipy.optimize.milp`, no new dependency) on the orbits of the symmetry of the cell,
with the constraints relaxed toward their bounds (`relaxation`), a limit of the flips
(`flip_limit`) and, where no step meets the constraints, the step of their least
violation; it stops when the objective settles (`window`, `tolerance`: 0.001 by default
for TOBS), and returns the best design evaluated that meets the constraints. The flip
estimates are the mutual energies of the solid voxels, none of their own on the void
(whose tangents overestimate a flip), filtered and averaged with those of the iteration
before; a unit's are the changes of the scales of its voxels with and without it (for
units, a filter of their radius and 5 % of flips by default; motions, turns and weights
are refused). The history keeps the voxels or units added and removed. On 32² cells, 96 %
of the bounds of Hashin and Shtrikman, within 2 to 3 % of BESO and MMA (in space, it
trails MMA); on the units in place of the ground sets of §323, the largest conductivity
along x reaches 0.24, 0.30 and 0.73 of the bound of Wiener (particles, fibres, grains)
against MMA's 0.24, 0.31 and 0.65, and the conductors insulated across 0.41, 0.64 and
1.03 of their targets along x against 0.96, 0.79 and 0.88 ([theory notes](../docs/theory.md)
§342). Checked against its three papers (Sivapuram & Picelli 2018; Sivapuram, Picelli &
Xie 2018; Picelli, Sivapuram & Xie 2021, whose listing is their code): the cells of
section 6.1 of the second, posed as theirs on 100² voxels, come within 0.9 % of their bulk
modulus, D33 and conductivities (slow tests), while its problems of least volume, with
constraints of isotropy, stay open; the departures from the papers are stated with their
numbers (no estimate of its own on a void voxel, the relaxation of a constraint below its
bound, the mean over two iterations whatever the constraints, the step of least violation,
a tolerance of 0.001 where the listing takes 10⁻⁴). New:
`morphogen.optimization.tobs` (`binary_step`, `relaxed_changes`, `settled`, `SLACK`),
`Symmetry.orbits`, `Coverage.flip`, `UNIT_METHODS`, `TOBS_SETTINGS`; in configuration
files `method: tobs` with `flip_limit`, `relaxation` and `window`; in the interface, the
method *TOBS*, for designs of units too; `examples/unit_designs.py` takes the kind
`binary`. The default `tolerance` of `CellOptimization` is now None: 0.01 as before,
0.001 for TOBS; `CellOptimization` takes `flip_limit`, `relaxation` and `window`.
