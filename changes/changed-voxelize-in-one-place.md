The images of all the kinds of structures are made in one place, `Microstructure.voxelize`,
from the phases that a kind gives at the centres of the voxels (`_phases_on`, one to four lines
where each of 65 classes had its copy of the whole method). The images are the same, bit for
bit. `supersampling` now gives the partial volumes of phase 1 for every kind: the
`hierarchical_mosaic`, `strand`, `wire_rope` and `tpms_layers` models, and the lattice models of
three phases or more, refused it; it goes from 1 to 6 for every kind, where the coatings, the
fractal sponges and the particles read from files set no limit to it. A class of one's own that
overrides `voxelize` works as before.
