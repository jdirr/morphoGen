# 294. Colour dead leaves whose intensities vary in time (`models.colour_leaves`)

Between `t` and `t + dt`, independent infinitesimal Boolean sets of grains `A'_i` and
intensities `θ_i(t)` fall on the space; a point takes the phase of the last grain over it
(the coverage, (11.33): dead leaves seen from above) or of the first (the germination in a
melt, (11.34): a crystal grows in the liquid only), and stays liquid while none covers it
(Jeulin 2021, §11.4.1, p. 353–354). At constant rates the two constructions give one
tessellation (reversing the time); `colour_dead_leaves` gives each phase a rate growing as a
power of the time, `θ_i(u) E V_i = c_i (a_i + 1) u^(a_i)` over `u` in `[0, 1]` (`c_i` the
mean number of leaves of the phase over a point by the end of the fall, `a_i = 0` a constant
rate), the leaves spheres of random radii. With `λ_i = θ_i E V_i`, `Λ_i(u) = c_i u^(a_i + 1)`
and `Λ = Σ_i Λ_i`, the fractions are (11.36) for the coverage and (11.37) for the
germination,

    P_i = ∫_0^1 λ_i(u) exp(−(Λ(1) − Λ(u))) du,   P_i = ∫_0^1 λ_i(u) exp(−Λ(u)) du,

and `exp(−Λ(1))` for the liquid. The covariances of the coverage are (11.40): looking back
from the end, the last event over `{x, x + h}` at `u` covers both with one leaf of phase `i`
(rate `λ_i r_i(h)`, `r_i` the reduced covariogram of its leaves) or one point only (rate
`λ_i (1 − r_i)` for each), the other having then the phase `j` with the probability
`P_j(u)`. For the germination the first event over the two points at `u` does the same, the
other point then taking the phase `j` with the probability `G_j(u)` that its first leaf after
`u` be of phase `j`:

    C_ij(h) = ∫_0^1 (δ_ij λ_i r_i + λ_i (1 − r_i) G_j(u) + λ_j (1 − r_j) G_i(u)) Q(h, u) du,

`Q(h, u) = exp(−Σ_k Λ_k(u) (2 − r_k(h)))` that neither point be covered before `u`,
`G_j(u) = ∫_u^1 λ_j(w) exp(−(Λ(w) − Λ(u))) dw`, and for the liquid `G(u) = exp(−(Λ(1) −
Λ(u)))` with no rate of its own (`C` of the liquid with itself `Q(h, 1)`). A row of
covariances sums to the fraction of its phase. At constant rates the coverage gives (11.42),
`C_ii = P_i (r_i + 2 P_i (1 − r_i)) / (2 − r) (1 − Q(h, t)) − 2 P_i² (1 − r_i) / (1 − r)
(Q(0, t) − Q(h, t))`, with `Q(h, t) = exp(−θ t K(0) (2 − r(h)))`.

*Checks.* Two phases, the second falling late (rate in t³): the fractions on 40
realizations within their standard errors of (11.36)–(11.37) (germination 0.663 against
0.660 for the early phase, coverage 0.240 against 0.238), the covariances within 0.004;
(11.42) to 2e-6 at constant rates, where the two orders agree.
