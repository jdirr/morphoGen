# 104. Measures of the implicit geometry (`morphology.measures`)

A realization is a random closed set described exactly: every phase has an implicit
function at any point of space (§75), whose sign says in which phase a point lies and
whose slope is bounded by `L` (`lipschitz`; 1 for the signed distances): the interface is
at least `|φ(x)| / L` from `x`. The measures of mathematical morphology are estimated from
probes answered by these functions, so that their only errors are those of the sampling,
which the estimators give and which more probes reduce, and the fluctuation of the
realization itself — not the bias of a voxel image (§39: the effective radius of digital
balls a third of a voxel short, the spheres closer than a voxel touching):

* *points*, uniform in the box (scrambled Sobol points, the first `n` of a power of two):
  the fraction `p` of a phase, of standard deviation `√(p(1 − p)/n)` over independent
  points;
* *pairs of points* `x`, `x + h u` along a direction `u` or along a random direction for
  each pair (the covariance averaged over the directions): `C(h) = P(x ∈ A, x + h u ∈ A)`;
* *segments* `[x, x + l u]`: the march from `x` along `u` by steps `max(φ(x_t)/L, τ)`
  (sphere tracing, Hart 1996: a step never crosses the interface) gives the distance of the
  first point of the phase, and every length at once: the Choquet capacity of segments
  `T(l) = P(t_hit <= l)` and the linear contact distribution `H_l(l) = P(t_hit <= l | x ∉
  A)`;
* *balls* `B(x, r)`: `T(B_r) = P(d(x, A) <= r)` from the distance to the phase, exact
  outside it for the unions of spheres and segments (their function is the signed
  distance, the minimum of the distances to the objects): the capacity of balls and the
  spherical contact distribution `H_s(r) = 1 − Q(B_r)/q`, every radius at once;
* *lines*: the crossings of the interface along lines, located by the march and then by
  bisection to `10⁻⁹` of the box: the chords of a phase (the intervals between an entry
  and an exit; on a line of length `ℓ` a chord of length `c` escapes the ends with the
  probability `(ℓ − c)/ℓ`, and is weighted by its inverse, as the frame corrections of Miles 1974 and Lantuéjoul
  1980) and the specific
  surface `S_V = 2 P_L` (Crofton), `P_L` the crossings per unit length of isotropic lines,
  a ratio estimator of standard deviation `2 sd(n_i − P_L ℓ_i) / (ℓ̄ √m)` over `m` lines.

In a periodic box the probes run around the torus; in another, the pairs and segments lie
in the box (minus sampling: their first points drawn in the box shrunk by their extent)
and the lines end on its faces. The dilation of a union of spheres and segments by a
ball is the union of the same objects, thicker by its radius (`dilation`): `A ⊕ B_r`
exactly, whose fraction is the capacity `T(B_r)` of the realization. `compare_with_theory`
puts the measures of a realization beside the closed forms of its model: the four
Minkowski densities exactly for a union of spheres in a periodic box (§105), else the
fraction and the specific surface by probes, and the covariance and the capacities of
balls and segments where the model has them.

Checked (`tests/test_morphology_probes.py`): along a ray through a ball of radius 1 the
first hit at `1` and the crossings at `1` and `3` (`10⁻⁸`), a grazing chord `2√(1 −
0.99²)` (`10⁻⁸`); the Crofton estimate of the specific surface of a ball in a periodic box
within four standard deviations of `4π/64`, the mean chord `4V/S = 4/3` within 3 %; on a
Boolean model of spheres (radius 1, fraction 0.3, cube of 12), the fraction within four
standard deviations of the exact fraction of the realization, the covariance and the
capacities of balls and segments within four standard deviations (plus 0.012, the
fluctuation of the realization) of the closed forms of the model, the chords of the
pores of mean `1/(θπR²)` within 8 % (their law exponential), the spherical contact
distribution; on a Gaussian excursion (fraction 0.4, correlation length 1, cube of 16)
the covariance (`P(Y(x) > u, Y(x + h) > u)`, its bivariate normal) within four standard
deviations plus 0.01 — `0.3994, 0.3244, 0.2588, 0.1804` against `0.4, 0.3246, 0.2587,
0.1803` at `h = 0, 0.5, 1, 2` — and the specific surface `(2/π) e^{−u²/2}/l` likewise; the
dilation of a union against the distance (exactly the same points), its exact fraction
against `T(B_r)`; the phases of the points of a mosaic of Voronoi cells.
