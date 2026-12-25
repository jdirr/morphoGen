The particles of an image that has missing values (NaN: a scan masked by its cylinder) are judged
one by one: those that reach the mask have no volume (NaN), a warning says how many and that these
values can be filled, and no file of surfaces or spheres is written with them; the others are whole.
One value missing in the heart of a ball left it without a volume, and a masked scan some of the
balls beside the mask. Volumes and centres do not depend on the place of the origin: in coordinates
of a survey, 3·10⁵ voxels from it along the three axes, the volumes were off by 0.2 to 87 %
according to the size of the particles and the centres by hundreds of voxels and more, and at 10⁶
voxels some volumes were negative (along one axis alone they were right). The faces of an open
surface (`surface_mesh(image, closed=False)`) are counter-clockwise seen from the void wherever the
box stands: they followed the sign of a volume that such a surface does not have.
`SurfaceMesh.centroid()` gives the centre of what a closed surface holds.
