The structures stretched by an `anisotropy` along turned axes are exact at every voxel, for any
number of phases: their phases, partial volumes, labels and level sets are those of the
isotropic structure at the preimages of the points. Those of several phases and the labels
were read in an image of the whole box before the stretch (1 to 14 % of the voxels in a
neighbouring phase, 4 to 11 % of the labels); their sections took up to a minute, now
a second or less, and the triangles of their planes (`plane_mesh`) ran out of memory. Their
level sets on a grid are computed at each point, as their voxels are, and no longer interpolated in
an image: up to 19 times faster for the tessellations and the dead leaves, in about the same time for
the lattices and the gyroids, 2 to 15 times longer for the sums of functions (`spinodoid`,
`alternate_function`) and the random lattices.
