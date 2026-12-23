The voxels inside a closed surface (the particles given by their surfaces, `MeshParticles`, and the
parts read from their surfaces) lost whole rows where a vertex or an edge of the surface lies on the
line through the centres of a row, to the rounding of its coordinates: a hole one voxel wide right
through a sphere centred on a voxel. Of 60 such spheres, 4 voxels in radius, 5 lacked more than 3 % of
their voxels, one of them 38 of 256.
