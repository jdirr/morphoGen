The distances from the voxels to a phase that is known by its voxels (the coatings and the shells of
gyroids, of grains, of images...; the superposed tessellations) are computed as far as they are
needed, by a compiled transform that knows the periodic box: 14 to 34 times faster than the one of
SciPy on a box wrapped by its copies, for the same values, with a third of the memory. The image of
a coated gyroid of 256 voxels a side takes 1.7 s and 0.6 GB (6.6 s and 1.4 GB before).
