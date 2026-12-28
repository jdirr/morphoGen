Meshes of two phases without MMG (`morphogen.mesh.stuffed_mesh`;
[theory notes](../docs/theory.md) §348): isosurface stuffing (Labelle and Shewchuk 2007) of
a body-centred cubic lattice that fills the box, its vertices near the surface warped
onto it one after the other with the thresholds of the paper for one phase or both, its
tetrahedra cut by the paper's stencils (its parity rule for the diagonals), conforming
across the surface and the periodic faces, the dihedral angles off the faces of the box
within the paper's bounds (9.3–161.6° for one phase, 7.7–168.0° for two), with 4-node or
curved 10-node elements, in seconds where MMG takes a minute or two, and
`dihedral_angles` to measure them.
