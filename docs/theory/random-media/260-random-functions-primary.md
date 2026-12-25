# 260. Random functions of primary functions: Boolean, dead leaves, alternate and dilution (`models.random_functions`, `kernels.primary`)

Jeulin (2021, ch. 9, 11, 13 and 15) builds random functions from *primary functions*
dropped on Poisson germs. A primary function is a radial profile of the distance `d` to its
germ, `Z'(x) = H f(d / R)` on its support `d <= R`:
- power cones `f(u) = 1 - u^α`: cones for `α = 1`, paraboloids for 2;
- half spheres `sqrt(1 - u²)`: the spherical thresholds of §14.2.8;
- cylinders `f = 1`: the cylinder primary functions of §14.2.6, the random tokens of §15.7;
- Gaussian bumps `exp(-8 u²)`, of standard deviation `R/4`;
- their Laplacian `(1 - 16 u²/k) exp(-8 u²)` (`hat`), of zero integral over `R^k`.

Their radius `R` and height `H` are random, `H = R` by default. The germs are Poisson points
of intensity `θ`, or isotropic Poisson lines or planes of length or area `θ` per unit
volume (the varieties, §9.13, §11.6.5, §13.6, §15.11). `m(r)` is the measure of the
section of radius `r` orthogonal to the germs: `4/3 π r³`, `π r²` or `2r`. `J(h; r1, r2)`
is the cross covariogram of two such sections about points `h` apart:
- the lens of two balls, (14.58), p. 525;
- for discs and segments, their overlap averaged over the isotropic directions of the
  varieties.

The coverage `c = θ E[m(R)]` is the mean number of supports over a point. With `r(z) = R
f^-1(z/H)` the radius of the section `{Z' > z}` of a function:

- **The Boolean random function** (`boolean_function`, ch. 9) is the supremum `Z = ∨_k
  Z'_k(x - x_k)` over a floor 0 (the Boolean islands), or the infimum of pits. Its
  thresholds are Boolean models of the sections. Exactly:
  - `P(Z < z) = exp(-θ E[m(r(z))])` (9.6, p. 279);
  - the bivariate law `exp(-θ E[m(r1) + m(r2) - J(h; r1, r2)])` (9.7, 9.10);
  - the supremum over a ball of radius ρ, `exp(-θ E[m(r(z) + ρ)])`: the change of support
    (9.8, §9.9.2).
  For cones of power `α`, `z0 − a|x|^α`, the law is Weibull's (exercise 9.15.3).
- **The dead leaves function** (`dead_leaves_function`, §11.5) keeps at each point the last
  function to cover it. Under a complete coverage:
  - `P(Z > z) = E[m(r(z))] / E[m(R)]`, the law of a function at a uniform point of its
    support (11.75, p. 371); times `1 - e^{-c}` for a finite coverage `c` over a floor 0;
  - the bivariate law (11.79, p. 373), from the first function, backwards in time, to cover
    either point: `(E[J(h; r1, r2)] − E[J(h; r1, R)] T(z2) − E[J(h; R, r2)] T(z1) + 2 E[m(R)]
    T(z1) T(z2)) / (2 E[m(R)] − E[J(h; R, R)])`, with (11.80) for cylinders;
  - the infimum over a ball `E[m(r(z) − ρ)] / E[m(R + ρ)]` (11.95, p. 378), for profiles
    vanishing on the edge of their support;
  - the visible summits, `(1 − e^{-c}) / E[m(R)]` per unit volume (11.105, p. 382).
- **The sequential alternate function** (`alternate_function`, ch. 13) applies in turn
  deposits `Z ∨ Z'_1` and abrasions `Z ∧ (top − Z'_2)`, pits hanging from a level `top`, at
  the shares `θ1 / (θ1 + θ2)` (`deposit_fraction`). After infinitely many:
  - `P(Z > z) = θ1 K1(z) / (θ1 K1(z) + θ2 K2(z))` (13.10, p. 492), with `K1` and `K2` the
    mean measures of the sections of the deposits above `z` and of the pits below `z`;
  - the bivariate law (13.14, p. 494) from the first event, backwards, at either point:
    `(K1(h) + (K1(z1) − K1(h)) T(z2) + (K1(z2) − K1(h)) T(z1)) / β`, with `K1(h)` the
    deposits above both levels at both points and `β` the measure of every event at either
    point.
  For cones of power `α` the law is `(z1 − z)^{n/α} / ((z1 − z)^{n/α} + (z − z2)^{n/α})`:
  uniform for `α = n`, as corrected in the exercise of §13.8.
- **The dilution function** (`dilution_function`, ch. 15) is the sum:
  - `E[Z] = θ E[H R^k] ∫ f` (15.8, p. 535);
  - the covariance `θ E[g(h)]`, `g` the transitive covariogram of the primary function
    (15.10, p. 535), tabulated once per profile;
  - with tokens of height 1, the number `N(x)` of grains over `x`, Poisson of mean `c`, and
    `(N(x), N(x + h))` bivariate Poisson with a shared part of mean `θ E[J(h; R, R)]` (15.20,
    p. 543);
  - the probability that a ball lies in `{N = m}`, `(θ E[m(R − ρ)])^m / m! exp(−θ E[m(R +
    ρ)])` (15.23, p. 544).
  Its law at a point comes from 10^6 compound Poisson draws.

The means over the laws of `R` and `H` are sums over 48 of their quantiles, with 25 nodes in the
place of the last three for the laws without an upper bound (§1, random radii): the quantiles alone
miss 39 % of `E[R³]` for lognormal radii whose standard deviation is their mean, 3 % for a standard
deviation of 0.375 times it.

The phases of a realization are classes of thresholds `t1 < … < tm`: a point is of the phase
`#{i : Z(x) > t_i}`. The thresholds are given, or set by the fractions of the phases from the
law. The implicit function of a phase is `max(t_{k−1} − Z, Z − t_k)`, scaled.

**Simulation.**
- The Boolean and dilution functions draw the germs whose supports meet the box.
- The dead leaves and alternate functions are simulated backwards in time (Kendall &
  Thönnes 1999). The functions are drawn from the last until every centre of a check grid
  (a third of the median radius) is settled, then a third more:
  - for the dead leaves, a point is settled by the first function to cover it;
  - for the alternate function, the composition of the events drawn is a clamp `x ↦ min(max(x,
    lo), hi)`, and the point is settled when `lo` reaches `hi`.
  A default `top` at the mean height of the deposits lets the pits reach the deposits. A point
  waits as long as some level `x` is above all its deposits and below all its pits: `n` functions
  per unit volume leave it so with a probability of the order of `exp(−n r)`, `r` the least over
  `x` of `θ_1 K_1(x) + θ_2 K_2(x)`, the mean measures of the deposits above `x` and of the pits
  below it: those of all the deposits under the deepest pits, of all the pits above the highest
  deposits. A domain that no function would settle, or not some 2·10^7 of them, is refused before
  any draw.
- One kernel combines the functions in their order on any grid of the box, periodic or not.
  The nearest image of each germ is taken, which gives the greatest value; a sum (dilution
  functions) adds all those that cover the point, several of a function wider than the box.
- In a periodic box, a function whose images overlap covers less of the space than the laws above
  count, and the fractions fall below those asked where many of the supports are wider than the box:
  0.28 for 0.4 with lognormal radii of mean and standard deviation 0.08 in a box of 1, 0.37 in a box of
  3. A window (`periodic: false`) has 0.4.

- Cut within a quarter of a voxel of the value that it keeps outside the supports (the template
  `cox_function`, at 0.0002 for cones of 0.02 to 0.04), the function is nearly zero at the centres of
  the voxels around the supports. The surfaces and the cut elements, which interpolate it between
  these centres, end there: up to half a voxel too far. The closed surface of this template holds
  59, 34, 22 and 16 % more than the phase on 32, 64, 96 and 128 voxels, and its cut elements twice
  the phase on 32. A warning says so; the images have the fraction, and so do the computations on
  voxels.

**Checked** (`tests/test_random_functions.py`, `examples/random_functions.py`):
- the lens against (14.58) (1e-12);
- the transitive covariograms against the integrals of the squared profiles, and the
  Gaussian's against its closed form;
- the exercises 9.15.1 (corrected), 9.15.3 and 13.8 (corrected), and (11.80), (13.15),
  (15.20), (15.23) against the general formulas;
- the moments of the laws with a long tail against their closed forms (within 0.2 %), and the
  fractions of cones with lognormal radii against the exact measure of their sections (within 1 %);
- realizations against every law (slow tests): within 0.006 to 0.01. Theorem 15.4 is
  exceeded, as it must be.
