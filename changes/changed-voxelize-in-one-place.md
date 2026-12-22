The images of nearly all the kinds of structures are made in one place, `Microstructure.voxelize`,
from the phases that a kind gives at the centres of the voxels (`_phases_on`, a few lines, where
each of 65 classes had its copy of the whole method); twelve kinds keep a faster or an exact one of
their own (the unions of spheres and segments, the TPMS, the textiles, the images, the
hierarchies...). The images are the same, bit for bit. `supersampling` now gives the partial volumes
of phase 1 for every kind: the `hierarchical_mosaic`, `strand`, `wire_rope` and `tpms_layers`
models, and the lattice models of three phases or more, refused it. A class of one's own that
overrides `voxelize` works as before.
