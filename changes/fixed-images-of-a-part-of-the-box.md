The image of a part of the box, a plane or a block of its voxels, is that part of the image of the
whole, whatever the structure, and so are the functions of its phases (`level_set`,
`phase_level_set`). The volumes written slab by slab (`io.voxelize_to_file`), the layers of a
toolpath voxelized some at a time, the sections and the meshes made from the values at the nodes of a
grid (`conforming_mesh(method="grid")`, the surfaces for CAD) are made of such parts. They were wrong
for these families, by the shares of the voxels found in the cases tried:

- the periodic Gaussian excursions, of two phases or three, and the Markov jump functions took the
  period of the part for that of the box as soon as it had more voxels along each axis than twice
  their highest mode: 27 to 56 % of the voxels of files by slabs of 32 or 48 layers, and the wrong
  side of the interfaces at 11 % of the nodes of a grid of 40 cells;
- the periodic dead leaves and transparent dead leaves were wrapped over the faces of the part instead
  of those of the box: 25 to 41 % of the voxels of a file of 64 layers (where every leaf counts, as for
  the transparent ones, a leaf wider than its box covers a voxel once, in a part too). The spheroids
  wider than their box were cut in the image of the whole: the nearest of their images along each axis
  was alone there, and 8 to 14 % of the voxels showed another leaf (up to 27 % at rank 2);
- the coatings and the shells of anything but spheres and fibres stopped their distances at these
  faces: 1 to 9 % of the voxels by slabs of 8 layers, 11 to 62 % layer by layer;
- the particles given by a surface that reach across were cut there;
- a hierarchy could lose a whole level in one slab, for one thickness of the slabs out of four or
  five where its cells have just the 8 voxels that they are drawn with;
- the lattices of cells with a `smoothing` showed their cells at once, and the smoothed ones in a part:
  up to 10 % of the voxels.

The distances between voxels, which are the functions of the structures without any of their own, were
wrapped over the faces of a part too, and those of the superposed tessellations stopped at the faces of
a periodic box, half a voxel off. The functions of the particles given by a surface are clipped to four
voxels, as all the others. The mesh of a plane (`plane_mesh`) and the image of one voxel through the box
measured the coat of a gyroid in the plane, and lacked a third of it, as did those of a sheet thinner
than its pixels: they are now those of the middle plane of cubes of the size of the pixels. One thing is
left to the rounding of the coordinates: a voxel whose centre lies just on a boundary may fall on either
side of it.

The sections of the coated structures are now made on their plane too, from the voxels around it
instead of a coarser image of the volume: that of 512 pixels through a coated gyroid is exact, in 3.4 s
where it took 8 s or more. `Grid.plane` and `Grid.part` give the grid of a plane or a block of the
voxels of another, which it knows (`Grid.whole`, `Grid.first`); `Grid.finer` that of its voxels cut
finer.
