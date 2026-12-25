The closed surface of a part (STL and the other surfaces of `morphogen export`, `write_part`, the
printability, the particles for the discrete element method) ends on the faces of its box by the
sections of the solid. Each end was either this section or the coarser polygon of the voxel centres
inside it, by the rounding of the size of the voxels in single precision: a radius of 0.307 at one
end of a cylinder of 0.31, 32 voxels across, and 0.31 at the other. A sheet one voxel thick has
upright walls instead of bevelled ones. For lengths below about 1e-3 units (a part of a millimetre
in metres), some of the caps stayed half a voxel inside the box: the volume of spheres in a box of 6
µm was 3 % too small, in a box of 6 nm 6 %, and the particles were smaller too. The surface of a
field at a level other than zero, `surface_mesh(image, level=300.0)`, is that of the field less the
level, whatever the precision in which the image holds its values: its volume was 12 % smaller for a
temperature known to 0.01 K. Values that are missing (NaN) away from the surface do not empty it any
more, and a closed surface that reaches some is refused, one that lies wholly among them too: the
particles as well, whose volumes came as NaN. Infinite values count as large ones: the surface came
empty or open beside those within the solid.
