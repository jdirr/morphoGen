A part of a periodic image of dead leaves holds the voxels of the whole image: a plane, a block or
a grid wider than the box, given by hand to `voxelize(grid=...)`, `labels` or `field`, for every
model of leaves of `models.deadleaves` and `models.transparent`. The size of the grid was taken for
the period of the box: in a box of 8, with leaves of radius 1 and 2, 23 to 59 % of the voxels of
planes, slabs and blocks were wrong. So were 4 % of the nodes from which the closed surfaces of each
phase of transparent leaves are made (`outputs.surface: {phases: all}`). Make these again. Whole
images do not change.
