# 258. Zones of influence of other distances: L^p metrics, geodesic tessellations, Johnson–Mehl germs (`models.geodesic`, `kernels.geodesic`)

**The L^p metrics** ((7.4), p. 237), `d_p(x, y) = (Σ|x_i − y_i|^p)^{1/p}`:
- `p = 2` gives the Voronoi tessellation;
- `p = 1` and `∞` give cells of piecewise planar faces;
- other `p` give curved faces.

The cell of each voxel is exact at its centre (a k-d tree in the Minkowski distance). Theorem
7.1 ((7.5)–(7.6), p. 238) gives the probability that `K` lies in the cell of one germ, for
any metric, from the flowers `F(K, y) = ∪_{x∈K} B(x, d(x, y))`:

$$P(K) = \theta\int \exp\big(-\theta\,|F(K, y)|\big)\,dy .$$

**Johnson–Mehl germs** ((7.7), p. 239). A germ starts growing at a delay uniform in
`[0, delay]` (its birth time times the speed). The cell of `x` is that of the least
`d(x, x_k) + τ_k`, and a germ reached before its birth is not born. For the L^p metrics a
k-nearest search, doubled until no farther germ can win, keeps the labels exact.

**Geodesic tessellations** (Definition 7.5, (7.10), p. 241) are the zones of influence for the
length of the shortest paths in a medium, here on a lattice. An edge of length `l` between
neighbours `a` and `b` weighs `l(c_a + c_b)/2 + w|f_a − f_b|`, and a multi-source Dijkstra
search gives the zones. Two media:
- `metric: speed` sets `c = 1/v`, the speeds of the phases of another model (grains grown at
  the speeds of the phases they cross);
- `metric: field` sets `w` to the relief of a Gaussian random function `f`. For a large
  relief this is the topographic distance `|f(x) − f(y)|` between neighbours of the book, its
  zones the catchment basins of `f` flooded from the germs (the stochastic watershed). For
  none, the Voronoi cells of the lattice.

Johnson–Mehl delays are initial costs. Theorem 7.2 ((7.11)–(7.12), p. 242) holds on the lattice
as in space. Given the medium, two voxels `a` and `b` lie in the zone of one germ with the
probability

$$P = \sum_y q\,(1-q)^{N(y)},\qquad q = 1 - e^{-\theta v},$$

where `N(y)` counts the voxels other than `y` nearer to `a` than `y` is, or nearer to `b`: the
geodesic flower. A Fenwick tree counts these dominances in `O(n log n)` (`flower_probability`).

The lattice has 26 neighbours (8 in the plane). Its path lengths exceed the Euclidean ones by 0
to 12.8 % (8.2 % in the plane) depending on the direction, so in a medium of one speed the zones
are the Voronoi cells up to that error at their boundaries. Outside a periodic box, the germs are
drawn in a window dilated by `min(3, 1.5 v_max/v_min)` mean spacings plus the largest delay.

**Checked:**
- Theorem 7.2 on the lattice, for random speeds and a relief of 3: 0.5076 and 0.5072 against
  0.5027 and 0.4990 (2500 trials, standard error 0.010);
- Theorem 7.1 for the maximum norm in the plane (flowers of squares): 0.3367 against 0.3424;
- one speed: 92.3 % of the voxels in the exact Voronoi cell, and every germ with its cell;
- Johnson–Mehl labels against a brute-force arg-min.
