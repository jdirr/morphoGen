The periodic frames ([theory notes](../docs/theory.md) §45) count both ends of a beam that joins a
node to its own image, as in a square lattice of one cell along an axis and one beam per strut, or in
a network of a few nodes: `Frame.buckling`, `Frame.bloch_buckling` and `Frame.stiffness`, in the plane
and in space, kept one end of it. The first load factor of the square lattice of one node per cell at
half a wave per cell was 25, and is 8.3 as that of its larger cells. In other cells with such a beam,
`axial_forces` (of several nodes) and `SpaceFrame.macroscopic_stiffness` were wrong too: by a third
and more in networks of two nodes, by less than a thousandth in the cubic lattices of `lattice_of`.
`effective_stiffness` was right.
