The structures whose phases have no functions of their own share one class, `VoxelFunctions`, for the
distances between their voxels: steel and titanium, the wheat endosperm, the polycrystals with twins and
other defects, the superposed tessellations, the osteomorphic blocks, the hybrid tokens and the particles
given by a surface. The voxels of a grid are computed once for the functions of all its phases where these
are asked together (a section, a mesh, the surfaces, the files of a run; `phases_kept` for a script), and
not kept beyond. A section is made of the distances between its pixels, on its plane alone: one of 512
pixels takes 1.8 s for steel (4.6 s before), 3.5 s for titanium (5.0 s), 3.6 s for the endosperm (5.4 s)
and 3.4 s for a polycrystal with defects (6.4 s).

The functions of the fractal sponges are given at points too (`level_set_at`), the same as on a grid and
in half the time there. The Cox spheres in a sponge turned by an `anisotropy` are then exact at each voxel,
and a section of 512 pixels takes 0.9 s (one of 256 took 20 s); the plane of another turned structure whose
functions are those of grids alone (`transparent_dead_leaves`) reads an image of 256³ voxels at most.
