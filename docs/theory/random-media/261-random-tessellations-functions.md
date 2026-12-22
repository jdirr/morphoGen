# 261. Random tessellations of random functions (`models.function_tessellation`, `kernels.primary.influence`)

Each Poisson germ `x_k` carries a primary function `Z_k`, and each point goes to the germ of
least value (Jeulin 2021, ch. 10). The classes are the zones of influence of the infimum
Boolean random function `∧_k Z_k(x − x_k)` (10.12, 10.16, 10.18, p. 317–319):
- `d_k` for Voronoi cells;
- `d_k + t_k` for Johnson–Mehl cells, germs born at times `t_k` uniform on `[0, T]` (10.8,
  p. 314);
- `d_k² − R_k²` for the Laguerre cells (10.10, p. 315).

`d_k` is the distance in a local metric of the germ (§10.2.1, p. 312): a spheroid of unit
volume about a random axis, of a law of aspect ratios. It is divided by `1 + ρ g(u)`, `g =
Re((u_x + i u_y)^m)` of the direction turned by a random rotation of the germ: rough
boundaries, §10.4.2. The cells can be non-convex and non-connected.

**A reach.** A growth stopped at a level (§10.4.3, p. 323) leaves the points of `Z > reach`
to no cell. They form a phase of thick boundaries, the complement of a Boolean model of the
sets `{Z_k < reach}`. Their fraction is `q = exp(−θ E|B|)`, `|B| = 4/3 π r³ (1 + 3ρ² E[g²])`
(the metrics keep volumes, `E[g] = E[g³] = 0`), with:
- `r` the reach for cones;
- `reach − t` (positive part) for Johnson–Mehl;
- `sqrt(reach + R²)` for Laguerre.

**Two points in one cell** (10.7, 10.21, p. 314, 320). The probability is `θ ∫ E_k exp(−θ
E_l |B_l(x, z1) ∪ B_l(x + h, z2)|) dy` over the germ `y` of the cell and its function `k`,
`z_i = Z_k(x_i − y)` (both below the reach). `B_l(c, z)` is the set of germs whose function
`l` takes a value below `z` at `c`. The integrand is computed as follows:
- the flower is two ellipsoids of the metric of `l`, of volumes `E|{Z_l < z}|`, less their
  lens;
- the lens is averaged over 256 functions `l` and tabulated in the sum and difference of the
  levels, so that the kink of the containment at `h = 0` lies on the edge of the table;
- `y = x − A_k^{-1} r u` in the metric of `k` (unit determinant), so `z2` depends only on `r`
  and on the cosine of `u` with `A_k h`;
- `r` and the cosine are integrated by Gauss–Legendre, on the reached part only with a reach;
- the times or radii are taken on nodes of their laws, and the axes and aspect ratios
  drawn.
With independent phases of the cells of probabilities `p`, the covariance of a phase is `p
P_s + p² (P_r − P_s)`. `P_r = 1 − 2q + P_0` is the probability that both points are reached,
and `P_0 = exp(−θ E|B(x, reach) ∪ B(x + h, reach)|)`. The boundary phase adds `P_0 + 2p(q −
P_0)`.

**Simulation.** Every germ is evaluated over a ball about each of its periodic images: first
a ball beyond the nearest germ of every voxel, then the shell where it could still win.
Outside a periodic box, the germs are drawn in a window dilated until a germ beyond it owns
no point of the box but with a probability below `e^{−30}` a point.

**Checked** (`tests/test_function_tessellation.py`):
- cones and paraboloids give the labels of morphoGen's Voronoi and Laguerre tessellations;
- the probability of one cell against a direct quadrature (2e-3), and its slope at 0
  against Meijering's `S_V = (32π/3)^{1/3} Γ(5/3) θ^{1/3}`;
- against simulations, within 3 standard errors: Voronoi, spheroidal metrics of aspect 3 or
  of a uniform law, Johnson–Mehl, Laguerre, with a reach;
- the unreached fractions (cones, stretched, rough, Johnson–Mehl, Laguerre) and the
  covariance of the boundaries.
