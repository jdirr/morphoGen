The DAMASK files give each grain its own phase for every structure with crystal orientations: the
grains of seeds (`seeded_laguerre`) took those of the first spheres that fill them (41 to 70 %
of the volume in another phase), those of a growth, of tubules and of crossed lamellae were
all of phase 1. The phase of each value of `labels()` is the new property `label_phases` of
the microstructures; `write_damask` refuses phases and orientations of different lengths, and
voxels without a grain.
