# 271. Laguerre cells of the L^p metrics and crystals growing at the speeds of their births (`models.geodesic`)

The Johnson–Mehl tessellation of Jeulin (2021, Eq. 7.7) lets the growth rate of a crystal
depend on the time of its birth: the germ born at `t_k` grows at `α(t_k)`, and the class of
`x` is that of the least `d(x, x_k)/α(t_k) + t_k`, among the germs born outside the
crystals already there. `geodesic_voronoi` takes `growth_exponent` γ: born at the delay
`τ_k` (a distance of growth, uniform in `[0, delay]`), a germ grows at `(1 + τ_k/delay)^γ`.
- For the `L^p` metrics the classes are computed exactly at the voxel centres, the nearest
  germs searched farther and farther until no farther one can win. A fast crystal may pass
  beyond a slow one: its class then has several pieces, as Eq. 7.7 has it.
- In a medium (a geodesic distance) each crystal grows at its speed along the shortest paths
  and stops where it meets another (Definition 7.4): Dijkstra's algorithm with each edge
  weighed by the slowness of the crystal that crosses it. Its class is connected.

Laguerre cells (Eq. 7.8) generalize to the `L^p` metrics with the power `d_p(x, x_k)^p −
R_k^p` (§7.4.2): `geodesic_voronoi` takes a law of radii, `radius`, for the metric `lp`. For
`p = 2` they are the Laguerre cells, bounded by planes; otherwise their faces are curved, and
some germs have no cell. A geodesic power is not additive along paths: those cells would
need a search per germ over the whole lattice and are not made.

**Checked:** the labels against the brute-force arg-min of `d_p^p − R_k^p` and of `d/α_k +
τ_k` over the germs born outside the grains (`tests/test_tessellation_variants.py`).
