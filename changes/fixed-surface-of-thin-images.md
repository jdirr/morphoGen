`specific_surface` of an image one voxel thick, and the `boundary_density` of its cells, are those
of the medium that the image stands for. In a box, such as a micrograph, it is a plane section of
an isotropic medium: `S_V = 4 L_A / π`, `L_A` the length of the boundaries per unit area. It was a
third of it on cubic voxels, since the directions across the thickness counted for zero. A periodic
image repeats along its thickness, as the cell of parallel fibres does: `S_V = L_A`, where it was 2
to 11 % less, depending on the thickness of the voxels. `minkowski` gives the integral of mean
curvature in the same way: `M_V = 2π χ_A` in a box, and `M_V = π χ_A` for a periodic image, where
it was a third less. So the surface of the walls and the characteristic lengths of
`acoustic_parameters` change by about 2 % on planar cells. Volumes keep their values
([measures](../docs/measures.md), [theory notes](../docs/theory.md) §8, §39).
