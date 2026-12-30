The lognormal law of the radii that `identify` and `fit` find, candidate
`boolean_spheres_lognormal` of `morphogen.morphology.identification`, is fitted to the second
differences of the covariance, in which the errors of neighbouring lags cancel, so that images of
spheres of one radius keep their own model ([theory notes](../docs/theory.md) §106, §442). The
lognormal candidate comes first for one of 256 such images, where the first fit put it first for
six; for spheres of lognormal radii, it comes first for all the volumes and 78 % of the sections.
One voxel in a hundred of the wrong phase gives no false law. The candidate is also left out when
the mean diameter found is under two voxels, or longer than the lags of the covariance, in an image
of a few spheres. Counted again on 64 images of each of eight known structures, with realizations of
its own for each image, the right family comes first for 92 % of the volumes (79 % in 1.6.0) and
78 % of the sections (56 %).
