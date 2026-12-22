The coatings, the shells (`coating`) and the hierarchical mosaics of a model of more than two phases
keep them all: `active_phases()`, `implicit_phases()` and the functions of the phases, which
the conforming meshes and the surfaces cut, only had those of the layer (up to 40 % of the
voxels in none), and the mosaics gave the voxels of the phases 2 and above the phase 0. A
`phase` or `core_phase` that the model has already is refused: the default `phase: 2` of a
coating merged with the phase 2 of the model. A structure saved with such a coating is still
read, without its model and with a warning (`Microstructure.from_dict`, the workspaces of the
interface). The level set of a mosaic is clipped to four voxels, as those of the other
structures, and that of the cells of a STIT started from others (`initial: voronoi` or
`dead_leaves`) says that it does not exist. A mosaic of coated cells that are no unions of
spheres and segments (a coated gyroid) has the images of all its phases, but neither level sets
nor surfaces of them all, from which the coat was missing: `outputs.surface: {formats: [stl],
phases: [1]}` writes that of the phase 1.
