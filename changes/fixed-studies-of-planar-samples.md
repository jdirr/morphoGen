A study by windows (`rve.method: windows`) of one layer of voxels as thick as the box (`voxel_size: [0.5,
0.5, 16]` for a box of 16) measures squares of the edges `rve.window_sizes`. It divided them by the mean
of the three sides of a voxel: windows of 2, 4 and 8 were all of one pixel, in one row of the table,
without a warning.
