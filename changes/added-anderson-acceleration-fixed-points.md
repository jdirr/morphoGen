Anderson's acceleration of fixed points, `morphogen.homogenization.anderson.Anderson`:
type II, a weighted norm, a ridge, and safeguards (a reach, the rejection of a candidate
whose merit grows back to the plain update, a wait for a contracting stage, a projection
on the admissible set). The alternate minimizations of the phase field of voxel images use it by
default in small strains (`acceleration=5`; on request in finite strains, where an
extrapolated damage can make Newton's iterations of a running crack fail): 209 → 171 alternations on
a cell with a stiff inclusion, 97 → 77 on a row of slits, the same strength and fracture
energy. The bending and section specimens of the phase-field cohesive zone model take it
on request (`run(..., acceleration=5)`: 26 to 36 % fewer alternations, the peak nearer to
that of a tight tolerance). The microdamage of cleavage planes mixes its updates through
it, at depth one as before ([theory notes](../docs/theory.md) §302).
