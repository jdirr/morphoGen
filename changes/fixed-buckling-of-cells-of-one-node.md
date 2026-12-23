The periodic frames ([theory notes](../docs/theory.md) §45) count both ends of a beam that joins a
node to its own image, as in a square lattice of one node per cell and one beam per strut, or in a
network of a few nodes: `Frame.buckling`, `Frame.bloch_buckling` and `Frame.stiffness`, in the plane
and in space, kept one end of it. The first load factor of that square lattice at half a wave per cell
was 25, and is 8.3 as that of its larger cells. In other cells with such a beam, `axial_forces` (of
several nodes) and `SpaceFrame.macroscopic_stiffness` were wrong too, by up to a quarter for two nodes.
`effective_stiffness` was right, and so was all that is computed of the lattices of `lattice_of`, but
for the buckling of those of one node per cell and one beam per strut.
