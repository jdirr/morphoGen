# 8. Specific surface by Cauchy–Crofton

For any surface, the mean number of intersections per unit length of isotropic test
lines is $P_L = S_V/2$.

* $P_L(d)$ is counted along the lattice directions $d$: pairs of voxels
  $(x, x + d)$ with different values, divided by the length of the pairs.
* The sphere average is approximated by $\sum_d w_d P_L(d)$, where $w_d$ is the solid
  angle of the Voronoi cells of $\pm d/|d|$ on the unit sphere (3 axes: $w = 1/3$; 13
  directions: axes 0.0916, face diagonals 0.0740, body diagonals 0.0704 for cubic
  voxels).
* Biases, both tested:
  * the quadrature is exact for isotropic structures and has up to 7 % error for
    planes aligned with the grid;
  * chords shorter than a voxel are missed, which biases the estimate low by roughly
    $h/\bar\ell$.
