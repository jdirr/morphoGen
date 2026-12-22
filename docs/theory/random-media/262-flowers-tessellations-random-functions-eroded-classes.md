# 262. The flowers of the tessellations of random functions, their eroded classes and their two scales (`models.function_tessellation`, `kernels.flowers`)

The tessellations of random functions (§262) give each point to the germ of the least primary
function. Jeulin (2021, ch. 10) gives the probability that a compact set `K` lies in one
class, eroded classes, and two scales; `function_tessellation` now has them all.

**P(K) by the flower** (Theorem 10.2, p. 319–320). `K ⊂ C_k`, the class of the germ `y` of
function `k`, when no germ `c` of any function `l` has `Z_l(x − c) < Z_k(x − y)` at a point `x`
of `K`: when no germ falls in the flower `F_lk(K, y) = ∪_{x ∈ K} {c : Z_l(x − c) < Z_k(x −
y)}` (10.19). So `P(K) = θ ∫ E_k exp(−θ E_l μ(F_lk(K, y))) dy` (10.21; the book writes the mean
over `l` outside the exponential, where the void probability of the marked Poisson process puts
it inside). `compact_probability(points)` computes it for any set of points:
- the germ at `y = c − A_k^{-1} ρ u` from the centre of the points, in the metric of `k` (`dy =
  ρ² dρ du`): Gauss–Legendre in `ρ`, a Fibonacci sphere of directions `u`, each with a
  function `k`;
- the mean measure of the flower by the estimator of Karp and Luby of the measure of a union:
  a set drawn with the probability of its measure, a point uniform in it, the sum of the
  measures over the number of sets that hold the point;
- the birth times and weights of the functions at their quantiles: drawn at random, they
  dominate the integrand (a single point gave 0.947 and 1.072 instead of 1);
- rough boundaries: the volumes of the pool of functions scaled to their exact mean
  `(4/3)π E[(1 + ρ g)^3]`.

A single point gives 1 for every growth; two points, the lens formula (within 0.004 for
Voronoi cells, 0.007 for Johnson–Mehl and Laguerre cells). With rough boundaries (ρ = 0.4,
`m = 4`), 0.182 for two points 1.6 apart, against 0.184 ± 0.003 on realizations; the two-point
probability now uses it there, instead of raising.

**Eroded classes** (§10.4.3, p. 326). `erosion = r` erodes every class by the ball of radius
`r`: the points within `r` of the boundary of their class form the boundary phase. Voronoi and
Laguerre cells of the Euclidean metric are convex, so the distance to their boundary is the
least distance to the planes that bound them, `(P_l(x) − P_k(x)) / (2 |x_l − x_k|)`, `P_j =
|x − x_j|² − w_j` (exact point by point). A set lies in one eroded class when its dilation by
the ball lies in one class. For a ball and Poisson–Voronoi cells, the flower seen from the germ
at `s` from its centre is star-shaped about the germ, of radius `2 (u·(c − y) + r)^+` along `u`:

`μ(F) = 4π / (3s) ((s + r)^4 − ((r − s)^+)^4)`, `P(B_r) = θ ∫ 4π s² exp(−θ μ(F)) ds`

(`eroded_probability`). At θ = 0.1: 0.3841 for `r = 0.3` (Monte Carlo of the cell of the
origin, 0.3831 ± 0.0024), 0.0928 for 0.6; the realizations leave 0.611 ± 0.002 and 0.903 ±
0.001 to the boundaries (0.616 and 0.907).

**Two scales** (§10.4.2, p. 321–323). Germs of a finer intensity carry the same primary
functions. `two_scale: composite`: each germ's function is completed by those of the fine germs
of its zone of influence, raised by `fine_offset`, `Z''_k = Z_k ∧ (∧_l Z_l + z2)` (10.22), and
each point goes to the germ of the least composite function: the boundaries take the shapes of
the fine cells near them. `two_scale: germs`: each fine cell goes whole to the class of its
germ (the combination of two tessellations). Far above (`z2` large), the composite functions
change nothing; at `z2 = 0.3`, 25 % of the voxels change class and the walls cross 24 % of the
pairs of neighbouring voxels, against 21 %.

**Watersheds** (§10.4.2, Figs 10.9–10.13). `watershed_labels` floods the function, or the
infimum of its erosions by segments (10.14), from the germs: the basins are the zones of
influence up to the voxels, and stretch along the segments.

**Checked** (`tests/test_function_tessellation_compact.py`): a point in one class for every
growth; two points by the flower and by the lens; a segment by its ends in convex cells; the
eroded cells against the Monte Carlo of the cell of the origin and against realizations; the
distances to the boundaries against every bisecting plane; the two scales (no change far above,
rougher walls, round trip, exact sections); the watersheds; rough boundaries against
realizations (slow).
