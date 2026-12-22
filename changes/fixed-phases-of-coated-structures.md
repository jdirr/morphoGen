The coatings, the shells (`coating`) and the hierarchical mosaics of a model of more than two phases
keep them all: `active_phases()`, `implicit_phases()` and the functions of the phases, which
the conforming meshes and the surfaces cut, only had those of the layer (up to 40 % of the
voxels in none), and the mosaics gave the voxels of the phases 2 and above the phase 0. A
`phase` or `core_phase` that the model has already is refused: the default `phase: 2` of a
coating merged with the phase 2 of the model. A structure saved with such a coating is still
read, without its model and with a warning (`Microstructure.from_dict`, the workspaces of the
interface). The level set of a mosaic is clipped to four voxels, as those of the other
structures, and that of the cells of a STIT started from others (`initial: voronoi` or
`dead_leaves`) says that it does not exist. The cells of a mosaic filled with a structure that
is known on grids only (a coated TPMS) are read in images of 256 voxels at most along the box.
