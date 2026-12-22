The image of a part of the box, a plane or a block of its voxels, is that part of the image of the
whole, whatever the structure. The volumes written slab by slab (`io.voxelize_to_file`) and the
layers of a toolpath voxelized some at a time were wrong for three families. Periodic dead leaves
and transparent dead leaves were wrapped over the faces of the part instead of those of the box: 25
to 41 % of the voxels of a file of 64 layers. The coatings and the shells of anything but spheres
and fibres stopped their distances at these faces: up to 7 % of the voxels, near them. The
particles given by a surface that reach across were cut there. The mesh of a plane (`plane_mesh`)
and the image of one voxel along an axis measured the coat of a gyroid in the plane, and lacked a
third of it.

The sections of these structures are now made on their plane too, from the voxels around it instead
of a coarser image of the volume: that of 512 pixels through a coated gyroid is exact, in 3.4 s
where it took 8 s or more. `Grid.plane` and `Grid.part` give the grid of a plane or a block of the
voxels of another.
