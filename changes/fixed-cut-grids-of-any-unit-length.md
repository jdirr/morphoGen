The cut grids (`LevelSetSample`) and the tetrahedra of the voxels of an image (`voxel_tet_mesh`: the
waves, the buckling and the contact of a cell) depend neither on the unit of length nor on the place
of the box. With cells smaller than 1e-8 in that unit (a box of a micrometre in metres, of more than
100 cells along an edge) or than 1e-5 times the coordinates of its faces, the planes of nodes beside
the faces were drawn onto them, and the solvers stopped with "Singular matrix" or "division by
zero". In a box of 1e-5 and less, the cut grids also left out, without a word, the unknowns that give
the strain its jump at the interfaces: with 8³ cells, the stiffness of a composite was too high by
0.5 to 1 % at a contrast of 2 and up to 13 % at 100, and its stress in finite strains by 10 %.
