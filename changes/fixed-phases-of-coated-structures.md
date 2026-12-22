The coatings, the shells (`coating`) and the hierarchical mosaics of a model of more than two
phases keep them all: `active_phases()`, `implicit_phases()` and the functions of the phases,
which the conforming meshes and the surfaces cut, only had those of the layer (there, the phases 2
and above counted as the phase 0 or as the layer), and the mosaics gave the voxels of the phases 2
and above the phase 0. A `phase` or `core_phase` that the model has already is refused: the
default `phase: 2` of a coating merged with the phase 2 of the model. A structure saved with such
a coating is still read, without its model and with a warning (`Microstructure.from_dict`, the
workspaces of the interface). The level sets of a mosaic and of a shell are clipped to four
voxels, as those of the other structures, and that of the cells of a STIT started from others
(`initial: voronoi` or `dead_leaves`) says that it does not exist. The mosaics whose cells are
coated and no unions of spheres and segments (coated gyroids) have the functions of all their
phases, from which the coat was missing: that of the phase 1 is exact, the others are read between
the voxels of images of the cells. The coats of spheres in aggregates (`cox_spheres`) are those of
the spheres at any point, as in their voxels, and the shell of a structure without phase 0 (a
steel, a polycrystal) no longer announces it, which wanted a material and stopped the surfaces.
