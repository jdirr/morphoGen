# 267. Multiscale, sequential and restricted random functions (`models.cox_functions`, `models.markov_jump`, `models.restricted_functions`, `models.random_functions`)

**Cox random functions** (`cox_function`, §9.12, exercise 15.12.2). The germs of a Boolean,
dilution or dead leaves function (a finite coverage) are Poisson of its intensity `θ` in the
phase 1 of another model, the aggregates, and of `θ r` outside it; the primary functions are
whole. These are the two-scale Cox functions of Fig. 9.9 and the Cox dilution functions of
exercise 15.12.2. With `r = 0` they are the Boolean and dead leaves functions with a compact
support of §14.2.9–14.2.10, the support the aggregates. The law of `Z(x)` is the Laplace
transform of the measure of the sections in the aggregates (p. 298). When the functions are
small beside the aggregates, it is the mixture `F(z) = p F_θ(z) + (1 - p) F_θr(z)`, `p` the
fraction of the aggregates, and the thresholds of the phases are taken from it. For a dilution
function the mean is exact, `E[θ(x)] E[∫ Z']`, and the variance is `E[θ] g(0) + (W^2 * ǧ)(0)`
(p. 552), `W^2` the covariance of the intensity; for small functions, `(W^2 * ǧ)(0) = (θ (1 -
r))^2 p (1 - p) (∫ Z')^2`.

**Hierarchical Boolean random function** (`hierarchical_function`, exercise 9.15.2, p. 306).
The classes of a Poisson-Voronoi tessellation each hold a Boolean random function of their
own random intensity `Y`, independent from class to class and restricted to the class. With
`Φ(λ) = E[e^{-λ Y}]` and `r(h)` the probability that two points share a class (10.21, §261):
- `F(z) = Φ(E[m(r(z))])`;
- `F(h, z_1, z_2) = r(h) Φ(E[m(r_1) + m(r_2) - J(h; r_1, r_2)]) + (1 - r(h)) Φ(E[m(r_1)])
  Φ(E[m(r_2)])`.

The germs of a class are drawn about its extent (found on a grid of a quarter of the spacing of
the cells), dilated by the largest radius; each class is evaluated on its own voxels.

**Markov jump functions** (`markov_jump_function`, §11.10, Theorem 11.21). Events fall one after
the other; each brings an independent Gaussian field `Y_k` (unit variance, covariance
`exp(-h^2 / 2 l^2)`) on its support `{Y_k > z_0}`, and each point keeps the first value it
receives: the coverage is limited to the outside of what is defined. With `p_0 = P(Y > z_0)`:
- `P(Z > z) = P(Y > z) / p_0` above `z_0` (11.166): the law of `Y` above its level;
- between two points, the first event reaching either settles it, and the other later if it
  misses it: `P(Z(x) > z_1, Z(x + h) > z_2) = [B(z_1, z_2) + (P(Y > z_1) - B(z_1, z_0)) T(z_2) +
  (P(Y > z_2) - B(z_0, z_2)) T(z_1)] / (1 - D)`, `B(a, b) = P(Y(x) > a, Y(x + h) > b)` of the
  bivariate normal law, `T(z) = P(Y > z) / p_0`, `D` the probability that an event misses both;
- both points take their values from one event with the probability `B(z_0, z_0) / (2 p_0 -
  B(z_0, z_0))`.

The events are drawn until a grid of a third of the correlation length is defined, then a
third more; each is a field of Fourier modes, exact at any resolution.

**A stationary random function restricted to random balls** (`restricted_function`, §14.2.7).
Each primary function is an independent stationary field `m + a Y_k` on a ball of random radius
about a Poisson germ, independent of the ball. `Y_k` is a random-phase field of `M` cosines,
`sqrt(2 / M) Σ_j cos(κ_j · x + φ_j)`: wave vectors normal of variance `1 / l^2` (the covariance
`exp(-h^2 / 2 l^2)` on average), uniform phases, unit variance. At a point its law is that of a
sum of `M` arcsine variables, tabulated from 10^6 draws. Following (14.48)–(14.53), replace the
tail `T(z)` of a primary function by that of the field and its bivariate law `T_2(h, z_1, z_2)`:
- `sup`, the Boolean function over the floor `m - a sqrt(2 M)`: `P(Z <= z) = exp(-c T(z))`, `c`
  the coverage of the balls; `P(Z(x) <= z_1, Z(x + h) <= z_2) = exp(-θ [E m(B) (T(z_1) +
  T(z_2)) - E K(h) T_2(h, z_1, z_2)])`, `K` the geometric covariogram of the balls;
- `first`, the dead leaves of the restricted fields: `Z` has the law of the field, and
  `P(Z(x) > z_1, Z(x + h) > z_2) = s(h) T_2 + (1 - s(h)) T(z_1) T(z_2)`, `s(h) = r / (2 - r)` the
  probability that one leaf shows at both points (§260).

`T_2` is estimated from 4·10^5 pairs of fields.

**Intact primary functions of the dead leaves function** (§11.5.6, (11.109)–(11.110)). A
function fallen at `u` is intact at `t` when no later one overlaps its support. Its intact
functions per unit volume are `E_R[(1 - e^{-c M(R) / E[m(R)]}) / M(R)]`, `M(R) = E_R'[m(R + R')]`,
`c` the coverage; `E_R[1 / M(R)]` for a complete one, an eighth of the visible summits for one
radius. Their radii are biased to the small, which the large hide less. `RandomFunction.intact()`
lists them in a realization.

**The number of grains over three points** (§15.9.3, (15.21)–(15.22)). The numbers `N(x_1)`,
`N(x_2)`, `N(x_3)` of grains of a Boolean model over three points are sums of the Poisson
numbers of germs in the seven parts of the union of the three reflected grains, `n_1 + n_12 +
n_13 + n_123` for `N(x_1)` and so on, each of mean `θ` times the mean measure of its part. The
measures of the pairs are those of §260; that of the three, by quasi Monte Carlo in the ball.
`DilutionFunction.count_trivariate` gives `P(N(x_1) = n_1, N(x_2) = n_2, N(x_3) = n_3)` for
points in line or not.

**Cumulants of the dilution function and its convergence to a Gaussian** (§15.10). The
cumulant of order `l` of `Z(x)` is `θ E[H^l R^k] ∫ f^l` (15.25), so its skewness falls as
`θ^{-1/2}` and its excess kurtosis as `1/θ`: many small functions make a Gaussian function, the
random tokens approach of §15.10.

**Checked** (`tests/test_random_function_extensions.py`):
- the intact functions per unit volume (0.0307 ± 0.0006 against 0.0310 for radii uniform on
  [0.6, 1.4]; 0.0293 against 0.0298 for a coverage of 1.5) and their mean radius (0.928 against
  0.922), an eighth of the summits for one radius;
- the skewness of a dilution of Gaussian bumps (3.89 and 1.94 simulated for coverages 1 and 4,
  3.78 and 1.89 in theory) and its excess kurtosis (18.5, 4.6 against 17.0, 4.3);
- a Cox Boolean function at a fraction of 0.15 and a Cox dilution function of the aggregates of
  a Boolean model of spheres of radius 2 (mean 0.02652 against 0.02628, variance 0.003270
  against 0.003270);
- the hierarchical function's fraction (0.401 ± 0.022 against 0.4) and bivariate law (0.391
  against 0.388), independent classes far apart;
- the Markov jump function's fraction (0.4008 against 0.4), its bivariate law at 0.5, 1 and 2
  correlation lengths (0.2339, 0.1817, 0.1630 against 0.2338, 0.1815, 0.1615) and the
  probability of one event (0.631, 0.406, 0.215 against 0.632, 0.408, 0.216);
- the trivariate law of the numbers of grains over three points in line and in a triangle,
  within 0.0025 of the counts in realizations;
- the restricted functions:
  - the fraction above the threshold (0.3045 Boolean, 0.2975 dead leaves, against 0.3);
  - the floor of the Boolean one (0.233 against 0.223);
  - the bivariate law at 0.25 to 2 within 0.006 (Boolean) and 0.002 (dead leaves);
  - the grid against the points, to 1e-14.
