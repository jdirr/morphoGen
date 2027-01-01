A part of a periodic image of dead leaves holds the voxels of the whole image: a plane, a block or
a grid wider than the box, given to `voxelize(grid=...)`, `labels` or `field` (`models.deadleaves`,
`models.transparent`). The size of the grid was taken for the period of the box: with leaves of
radius 1 and 2 in a box of 8, 23 to 59 % of the voxels of planes, slabs and blocks were wrong, and
4 % of the nodes of the closed surfaces of each phase of transparent leaves
(`outputs.surface: {phases: all}`). Make these again. Whole images, files in slabs (6 to 11 times
faster) and toolpaths keep their voxels; sections of their unions are sharper beyond 256² pixels.
