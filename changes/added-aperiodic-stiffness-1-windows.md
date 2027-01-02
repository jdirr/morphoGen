The stiffness of the tilings that have no period (`homogenization.networks`, `aperiodic_tiling`;
[theory notes](../docs/theory.md) §467): `frame_stiffness` and `morphogen frame-stiffness` take the
hats, the spectres, the pinwheel triangles and any box of a quasi-periodic tiling that is not
periodic. The nodes on its sides follow the mean strain, and the mean stress and strain are read
inside, with a smooth weight (`--share`): on boxes of 40 edges, the moduli of the periodic
approximants within 0.2 %. `frame_gap` tells when a box is too small, as for very slender struts.
