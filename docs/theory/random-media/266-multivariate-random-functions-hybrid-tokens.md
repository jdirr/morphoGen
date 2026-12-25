# 266. Multivariate random functions and hybrid tokens (`models.multivariate_functions`)

A multivariate random function has `m` components built on the same Poisson germs (Jeulin
2021, §9.14, §11.6, §15.2). Each germ carries a primary function of every component about the
same centre: a common support of radius `R` and a height `H_i` of each component, drawn
independently. Germs of single primary functions carry one component only. Each component is
then a scalar random function of §260, and the components are correlated through the germs
they share. They are independent when every germ is single (Proposition 9.8, p. 302).

**The combinations.** `multivariate_function` combines each component as one model of §260:
- `sup` (§9.14): the supremum of its primary functions, a multivariate Boolean random
  function;
- `first` (§11.6): the dead leaves of the composite functions, complete coverage, every germ
  carrying all the components (the common support of Proposition 11.12, p. 388);
- `sum` (§15.2): the sums, a multivariate dilution random function.

The phases come from one threshold per component: `bits` makes each combination of levels a
phase (`Σ_i 2^i [Z_i > t_i]`), `priority` gives the phase of the first component above its
threshold. The thresholds are given, or set by the fraction of each component above its own.

**The theory.** With `r_i(z) = R f^-1(z / H_i)` the radius of the section `{H_i f > z}`, `θ` the
intensity of the germs of all the components and `θ_i` that of the single ones:
- **sup** (9.42–9.44, p. 302–303): the sections of one germ are concentric, so their union is
  the largest. At a point, `P(Z_1 <= z_1, ..., Z_m <= z_m) = exp(-θ E[m(max_i r_i(z_i))] - Σ_i
  θ_i E[m(r_i(z_i))])`. Between the component `i` at `x` and `j` at `x + h`, `F_ij = F_i(z_1)
  F_j(z_2) exp(θ E[J(h; r_i, r_j)])` (`θ + θ_i` for `i = j`): never below the product of the
  marginals, so no negative correlation (p. 303).
- **first** (11.127, p. 389): at a point the components are those of the same leaf, at a
  uniform point of its support, `P(Z_1 > z_1, ..., Z_m > z_m) = E[m(min_i r_i(z_i))] / E[m(R)]`;
  between two points, the law (11.79) of §260 with the sections of the two components, which
  (11.131) reduces to for a common support.
- **sum** (15.12–15.14, p. 535–536): the means `(θ + θ_i) E[H_i] E[R^k] ∫ f` and the cross
  covariances `θ E[H_i] E[H_j] E[R^k] g(h / R)` (`θ + θ_i` and `E[H_i^2]` for `i = j`), `g` the
  transitive covariogram of the unit profile; the joint law at a point from 2·10^5 draws.

The fractions of the phases follow from the joint law at a point by inclusion and exclusion. The
expectations are sums over the laws of the radii and of the heights (§1, random radii). The section
of a cylinder is its support or nothing: its heights count by their exact probability to be above
the levels.

**Hybrid tokens** (`hybrid_tokens`, exercise 15.12.3, p. 553): Poisson spheres of space and
vertical Poisson cylinders (discs of the horizontal plane extruded), each a token of value 1,
the inclusions of the elastic media of Jeulin's model. Phase 1 holds the points under one sphere
and no cylinder, phase 2 those under one cylinder and no sphere. With `θ'_S` and `θ'_C` the mean
numbers of spheres and cylinders over a point, `θ' = θ'_S + θ'_C`, and `r_S`, `r_d` the reduced
covariograms of a sphere and of a disc (at `h` and its horizontal projection):
- `p_s = θ'_S e^{-θ'}`, `p_c = θ'_C e^{-θ'}`;
- `C_sc(h) = p_s p_c (1 - r_S)(1 - r_d) e^{θ' r}`, `θ' r = θ'_S r_S + θ'_C r_d`;
- `C_ss(h) = e^{θ' r} (p_s² (1 - r_S)² + p_s r_S e^{-θ'})`, and `C_cc` the same with `r_d`.

The book's answer (p. 554) has only the first term of `C_ss` and `C_cc`: two different tokens
over the two points. It leaves out one token over both, so that its covariance falls to 0 at
`h = 0` instead of `p_s`. The simulations give 0.0577 at `h = 0.75`, against 0.0549 here and
0.0109 for the book's.

**Checked** (`tests/test_multivariate_functions.py`):
- the rules of the phases;
- dead leaves and alternate functions of cylinders of random heights, whose laws at a point are
  those of the heights themselves, to `10⁻⁹`;
- single germs alone give the product of the marginals (Proposition 9.8), shared germs a joint
  law above it, and none between points beyond the supports;
- for each combination, the fractions of the four phases of two components within 0.02 of 6
  realizations, the bivariate law (sup, first) or the cross covariance (sum) of the two
  components 1.8 apart, and the means of a sum;
- the fractions and the three covariances of the hybrid tokens, `C_ss` reaching `p_s` at 0.
