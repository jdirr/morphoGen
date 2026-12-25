The random functions (`boolean_function`, `dead_leaves_function`, `alternate_function`,
`dilution_function`, `hierarchical_function`...) have the coverage and the volume fractions that are
asked, whatever the laws of their radii and heights. The sums that give their number and their
thresholds left out the widest and the highest functions, a few in a hundred, of the lognormal,
gamma, Weibull and normal laws: with the radii of the templates (`mean: 0.08`, `std: 0.03`),
`coverage: 1` gave 1.03 and `volume_fraction: 0.1` 0.11; with a standard deviation equal to the
mean, 1.6 and 0.2. The images made with these laws change. In a periodic box narrower than its
widest functions, which count once however many of their images overlap, the fractions are now below
those asked: a larger box, or a window (`periodic: false`), has them. The thresholds are found to
their own precision, whatever the largest height that can be drawn. They were moved up by 1e-7 of
that height: for `volume_fraction: 0.3` with lognormal heights of coefficient of variation 5, 0.299
of solid, and 0.268 at 30. Where a function keeps one value over a part of the space (between the
functions, or under cylinders of one height), the threshold stands on the side of this value that
gives the nearest fraction, but for an empty or a full space, and a warning says what is obtained if
it is not about what is asked. It is midway between two values that the function takes: a field kept
in single precision shows the phases of the image, where a fifth of the voxels of a
`dilution_function` (heights of 0.1 and 0.3, whose sums differ in their last digit) and all those of
the upper value of a `mosaic_function` (293.15 and 293.65) could be on the other side of the
threshold, and the surface of cylinders of one height passes halfway between the voxels that they
cover and the others. Cylinders of one height over 0.86466 of the space gave no solid at all for
`volume_fraction: 0.86466`; the template `hierarchical_function` asked for 30 % of functions that
cover 16 % of the space, and has more of them now. The fractions of `sequential_cox_function` and
`coupled_alternate` with cylinders of all heights were up to 0.009 off. Where a threshold is about
the value of the function outside its supports (the template `cox_function`), a warning says that
the surfaces and the cut elements made from it hold up to half a voxel too much around them.
