# 290. Geodesic Laguerre cells and a less anisotropic lattice distance (`models.geodesic`)

The lattice paths of the 26 neighbours of a voxel overstate a Euclidean distance by up to
12.8 % (8.2 % in a plane, with 8 neighbours): the geodesic zones of a uniform medium are
anisotropic polyhedra. The 98 primitive vectors of the `5³` block (16 in a plane), each
long edge weighed by the cost sampled at its middle, bring it to 4.9 % (2.8 %), and the
mean error from 8.0 % to 2.0 % (`stencil: 2`).

The Laguerre cell of a germ for a geodesic distance `d_G` is the set of the points of the
least power `d_G(x, x_k)² − R_k²`. The power is not additive along paths, so each germ has
a search of its own, bounded twice: the least power at a voxel is at most
`P = max_x (d_0(x)² − R_(k(x))²)`, `d_0` the distance to the nearest germ `k(x)` (one
search from all the germs), so the germ `k` wins only within `sqrt(P + R_k²)` of it; and
every voxel `u` of a shortest path from `k` to a voxel `x` that it wins has
`d_G(u, x_k)² ≤ d_0(u)² + R_k²` (from `d_0(x) ≤ d_0(u) + d_G(u, x)`). The zones are exact on
the lattice, at the cost of two or three searches over the lattice.
