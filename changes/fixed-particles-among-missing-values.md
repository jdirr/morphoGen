The particles of an image that has missing values (NaN: a scan masked by its cylinder) are judged
one by one: those that reach the mask have no volume (NaN), a warning says how many and that these
values can be filled, and no file of surfaces or spheres is written with them; the others are whole.
One value missing in the heart of a ball left it without a volume, and a masked scan some of the
balls beside the mask. Volumes and centres do not depend on the place of the origin: in coordinates
of a survey, 3·10⁵ voxels from it, the volumes were up to 0.9 % off and the centres up to 660
voxels, 44 % at 10⁶ voxels, and some particles turned inside out beyond. The faces of an open
surface (`surface_mesh(image, closed=False)`) are counter-clockwise seen from the void wherever the
box stands: they followed the sign of a volume that such a surface does not have.
`SurfaceMesh.centroid()` gives the centre of what a closed surface holds.
