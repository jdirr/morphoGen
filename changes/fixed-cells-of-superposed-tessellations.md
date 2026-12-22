The `cells` measure of a `superposed_tessellation` (its classes are named by 31 bits of their
keys) no longer allocates 16 GB: the labels are numbered first, and the template of the model
runs on any computer. The surface of a phase that no voxel holds, such as a wall thinner than
the voxels, is refused with the reason, instead of "Surface level must be within volume data
range".
