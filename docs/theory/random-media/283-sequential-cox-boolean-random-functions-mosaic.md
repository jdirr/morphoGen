# 283. Sequential Cox Boolean random functions and the sequential Cox mosaic random function (Jeulin 2021, §12.3)

**Sequential Cox Boolean random function** (Definition 12.5). The grains of the sequential
Cox Boolean model (§249: candidates of two kinds over the unit time, the first kept inside
the union `A(τ)` of the grains already there, the second outside it, or the variants)
carry primary functions `H_i f(|x − x_k| / R)`, `H_i` of a law of each kind, and `Z` is
their supremum, so that `{Z ≥ z}` is the Cox Boolean model of the sections
`A_{Z_i'}(z)`. Taking the state of a germ as that of a point at random (the book's first
order), the grains of the kind `i` whose section covers a point are Poisson with the mean
`c_i κ_i(z) J_i`, `c_i = θ_i E[V_i]`, `κ_i(z) = E[m(A_{Z_i'}(z))] / E[V_i]` and `J_i =
∫_0^1 P_i(τ) dτ`, `P_1 = 1 − q`, `P_2 = q` (12.31)–(12.32):

`F(z) = P(Z(x) < z) = exp(−c_1 κ_1(z) J_1 − c_2 κ_2(z) J_2)`,

whose limit at `z → 0⁺` is the fraction `q` of space out of the grains. The closure on
pairs of the random set (§249: the germ at its distance from the point, the pair out of
the grains as a Boolean model gives it) changes the exposures `J_i`; carried to the
sections with the same `J_i`, it gives the thresholds of the phases. On realizations
(radii 0.6 and 1, coverages 0.6 and 0.3, variant cox) the fraction above the level is
0.179 for a target of 0.2 by the first order and 0.1793 by the closure on pairs; with
strong aggregates (coverages 2 and 0.2) neither is close (0.136 against 0.2 and 0.115):
the germs of the sections that cover a point lie nearer to it than those of the supports,
which the exposures of the supports do not see.

**Sequential Cox mosaic random function** (Definition 12.6). Spheres of `n` kinds carry
cylinders of values `z_1 < ... < z_n`; a candidate of the kind `i` is kept with the
probability `c_ji / max_j c_ji`, `j` the value under its germ (the highest kind over it; 0
out of the grains), `c_ji = θ_ji E[V_i]` the coverage of the kind `i` at the intensity
`θ_ji`. The function, the value of the highest kind over each point, is a mosaic of `n +
1` phases that steer their own growth. With the first order, the means `Λ_i(τ)` of the
numbers of grains of the kind `i` over a point solve `Λ_i' = Σ_j c_ji P_j(τ)`, `P(Z_τ <
z_j) = exp(−Σ_{i ≥ j} Λ_i)` and `P_j = P(Z_τ = z_j)` (the differential equations after
(12.41)); when the germs fall out of the grains only, `q(τ) = 1 / (1 + a τ)` with `a = Σ_i
c_0i`, and `F(z, τ) = q(τ)^{a(z)/a}`, `a(z) = Σ_{z_i ≥ z} c_0i` (p. 450). On realizations
the first order is within 0.02 of the fractions when each phase feeds the next (rows (0.6,
0.3), (0, 0.8), (0, 0.8): measured 0.419, 0.222, 0.359 against 0.420, 0.206, 0.373), 3 %
above the matrix when the germs fall out of the grains (0.607 against 0.625: repulsion),
and up to 20 % off when the germs follow the values closely (rows (0.3, 0.3), (1, 0), (0,
1.5): 0.484, 0.200, 0.316 against 0.447, 0.171, 0.382).
