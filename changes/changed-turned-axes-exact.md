The structures stretched by an `anisotropy` along turned axes are exact at every voxel, for any
number of phases: their phases, partial volumes, labels and level sets are those of the
isotropic structure at the preimages of the points. Those of several phases and the labels
were read in an image of the whole box before the stretch (1 to 14 % of the voxels in a
neighbouring phase, 4 to 11 % of the labels); their sections took up to a minute, now
a second or less, and the triangles of their planes (`plane_mesh`) ran out of memory. Their
level sets on a grid, computed at each point as their voxels are and no longer interpolated in
an image, take about the time of the voxels: four to nine times longer (11 s for a spinodoid of
128³ voxels).
