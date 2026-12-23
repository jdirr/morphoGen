The buckling of the periodic frames ([theory notes](../docs/theory.md) §45) counts both ends of a
beam that joins a node to its own image, as in a square lattice of one node per cell and one beam per
strut, or in a network of a few nodes: `Frame.buckling`, `Frame.bloch_buckling` and `Frame.stiffness`,
in the plane and in space, kept one end of it. The first load factor of that square lattice at half a
wave per cell was 25, and is 8.3 as that of its larger cells. The effective stiffness and the forces of
the struts were right, and so was the buckling of the struts cut into two beams or more, as
`lattice_of` cuts them.
