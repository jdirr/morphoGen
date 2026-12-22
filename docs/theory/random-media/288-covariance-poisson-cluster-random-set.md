# 288. The covariance of the Poisson cluster random set (`models.aggregates`)

Jeulin (2021, exercise 15.12.1) builds a Cox Boolean model of grains `A'1` whose intensity is
`θ1` in the grains `A'2` of a Boolean model of intensity `θ2` and 0 elsewhere; equivalently a
Boolean model of aggregates, each the grains of a Boolean model `θ1` whose germs fall in `A'2`,
`log Q(K) = −θ2 ∫ (1 − exp(−θ1 μ((A'1 ⊕ Ǩ)_x ∩ A'2))) dx`. It is `boolean_aggregates` with
`construction: germs` (§277). For two points `K = {0, h}`, with balls `B'` of radius `R` and
grains of radius `r`, `E μ(A' ⊕ Ǩ) = ∫ (1 − exp(−θ1 E_r μ(B'_x ∩ (B_r(0) ∪ B_r(h))))) dx`, the
measure the two lenses of `B'_x` with the balls less the triple intersection, sliced across
the axis (two discs in each plane), integrated in cylindrical coordinates about the axis
(Gauss–Legendre, 48 nodes in `ρ`, two panels of 48 in `z`); then `C(h) = 1 − 2q + exp(−θ2 E μ(A'
⊕ Ǩ))`, `q = exp(−θ2 E μ(A'))`. Checked: at `h = 0` the measure of the aggregate (to 1e-4), and
within 0.0004 of six periodic realizations at four lags.
