Files written slab by slab (`io.voxelize_to_file` beyond 2²⁴ voxels, or with `slab`) hold the image
made at once. They were wrong for periodic Gaussian and Markov fields, periodic dead leaves and
coats measured on the voxels, as those of a gyroid (2 to 21 % of the voxels at 264³), periodic
`MeshParticles` and smoothed lattices; the last three are made at once, with a warning beyond
`max_voxels`. Closed surfaces of each phase (`outputs.surface: {phases: all}`) and `grid` meshes of
these fields had 2 to 11 % of wrong nodes, toolpaths of such coats and of transparent leaves 5 and
19 % of wrong pixels. Make them again. Files of periodic leaves take two to seven times as long,
toolpaths of such coats three to six times; these hold many layers at once, which a warning tells
(4.6 GB for a coat of 0.5 mm in a section of 40 mm, with the defaults of `pbf_lb_m`). Still wrong:
windows given by hand (`voxelize(grid=...)`) in periodic leaves or such coats, and closed surfaces
of each phase of transparent leaves (3 to 4 %).
