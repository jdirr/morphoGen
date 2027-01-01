The coats and shells (`coating`, `morphogen.models.nested`) of cells, grains, gyroids and images
keep their thickness in voxels that are not cubes: a `shape` or a `voxel_size` of three numbers,
print layers thicker than the pixels. Half of the shortest side of the voxel was taken off every
distance, also along the longer sides, where the layers came out too thin or missing: around
Voronoi cells, by 27 % in volume for a coat of 0.6 in voxels of 0.2 x 0.2 x 1, and by 57 % for one
of 0.3 in 0.4 x 0.4 x 0.1 (now within 5 %). Make such images again, and what was computed from
them. A coat thinner than the longest side stays rough: up to a third too thick, and none across
this side below half of it. Coats of spheres, fibres and struts, and cubes, do not change.
