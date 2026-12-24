An RVE study of sections (`voxels.section`) or of meshes of the plane (`mesh.plane`) counts the areas of
its samples, as that of plates does: `volume` is the square of the size in its tables, and K, γ, V_RVE
and its edge, the tensors by size and the figures are those of areas ([page](../docs/rve.md)). They were
those of the cubes of the sizes: with γ = 1 imposed, the edge of the section that represents a Boolean
model of spheres was half the right one (36 for 74), beside the integral range of the volume. The
exponent to impose is that of space again (1 for short correlations, where 2/3 made up for the cubes),
and `rve.min_volume` and `rve.max_volume` are areas. The integral range and the exponent that the model
gives for a volume, and the number of objects of an RVE, are left out of the report of planar samples,
plates too, and `morphogen fit` reads their tables by their areas. The tables of an earlier version are
read as before; `morphogen merge` writes those of its folder, and the report, again with the areas.

A study by windows (`rve.method: windows`) of one layer of voxels as thick as the box (`voxel_size:
[0.5, 0.5, 16]` for a box of 16) measures squares of the edges `rve.window_sizes`. It divided them by
the mean of the three sides of a voxel: windows of 2, 4 and 8 were all of one pixel, in one row of the
table, without a warning.
