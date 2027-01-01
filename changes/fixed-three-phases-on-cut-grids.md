The extended finite elements (`homogenization.method: xfem`, `LevelSetSample.of`) cut a grid along
the boundary of phase 1 and take all the rest for phase 0. They refuse a structure with other
phases, also one of two phases named 1 and 2. With three phases the run ended with a wrong number:
a bulk modulus of 1.6 for 5.3 by its voxels for a `gaussian_excursion` of moduli 1, 10 and 100, of
1.1 for 3.2 for coated spheres. Make these results again on the voxels (`method: fft`) or on a
conforming mesh (`method: fe`); so for `seeded_laguerre` and graded structures of three phases,
`colour_dead_leaves`, and superalloys whose tertiary precipitates are phase 2. Not caught: a hollow
coating (`side: inside`) around a structure of three phases, for which only the voxels are right.
