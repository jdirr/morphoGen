A cut grid (`homogenization.method: xfem`, `LevelSetSample`) no longer joins the two sides of a void of
less than two cells. A node that lies in such a void has unknowns of its own for each part of the solid
around it ([note](../docs/theory/solvers/063-extended-finite-elements-level-sets.md)), in the linear
problems and along the paths. Plates or grains apart bear nothing across the void, where they had
nearly the moduli of the full solid; a slit of 0.07 across half of the cell gives a modulus of 0.74 on
16 cells a side for 0.94 (0.69 by voxels, 32 a side), and overlapping spheres of radius 0.52 on a cubic
lattice 0.27 for 0.33 (0.22 by voxels, 64 a side). The curvature of the level set tells such a void from
a wall or a strut as thin, which stays in one piece. Wider pores and walls keep their values. The grid
still sees no void that its edges jump: count two cells and a quarter across the thinnest gap that is
oblique to its axes, and three between grains and rods of a few cells.
