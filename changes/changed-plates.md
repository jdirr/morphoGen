Plates: the cell of a plate takes the strains of Kirchhoff and Love of its generalized
strains, `E + (z - zr) K` in its plane, at the points of integration, as the beams do,
instead of interpolating their displacements at the nodes. The curvatures' displacements
are quadratic, which 4-node tetrahedra do not hold: their interpolation added transverse
shears, and the plates of linear tetrahedra were too stiff in bending (on 2 x 2 x 2 boxes,
`D` two to four times too stiff; a fifth on four layers of a homogeneous plate, now its
contraction across it alone, 0.44 %). The stiffness is that of the fluctuations
(`PlateProblem.fluctuations()`, new) with the energies of these strains; the bending
gradient, the thermal, swelling and field resultants, the local fields
(`PlateProblem.fields`), the elastic limits (`plate_strength`) and the prestress of the
buckling of plate cells (`plate_buckling`, `plate_band_structure`, through
`initial_stress_matrix(..., plate=...)` and `largest_strain(..., plate=...)`) take them
likewise. `unit_displacements()` still gives the displacements at the nodes plus the
fluctuations, for display. On straight 10-node tetrahedra, which hold the displacements,
the results are unchanged to round-off; with `integration="bbar"` the loads stay those of
the nodal displacements, consistent with its matrix. The translations of the fluctuations
are held at one node where the material of the cell is one piece, without the shift of
the diagonal. `PlateProblem(..., prismatic=0)` (or 1) ties the nodes of each line along
that axis, for a plate the same along it: the cell of a plate extruded from its section,
whose fluctuations are then those of its 3- or 6-node triangles whatever the width of the
layer. OpenSG's plates of 2-D SGs of 3-node triangles (`validation.opensg_cases`, solved
so, by LU) now agree with their references to 2.3 x 10⁻⁸, where `D` was 6 x 10⁻⁵ to
1.2 x 10⁻⁴ higher: 26 of its 34 cases to the digits printed
([theory notes](../docs/theory.md) §122, §307).
