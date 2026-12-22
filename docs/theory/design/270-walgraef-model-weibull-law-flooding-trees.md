# 270. Walgraef's model, the Weibull law and flooding trees (`automata.kinetics`, `distributions`, `analysis.flooding`)

**Walgraef's model** (16.21): `∂Z₁/∂t = D₁ ΔZ₁ + f`, `∂Z₂/∂t = D₂ ΔZ₂ - f`, `f = β Z₁² Z₂ - α
Z₁`, the transfer between a slow species and a fast one (immobile and mobile dislocations).
The total `m = Z₁ + Z₂` is kept; the homogeneous state `Z₁ Z₂ = α/β`, `Z₁ = (m + √(m² -
4α/β))/2`. The determinant of `J - k² D` is `k² (β Z₁² D₁ - α D₂) + D₁ D₂ k⁴`: the band `k² <
(α D₂ - β Z₁² D₁)/(D₁ D₂)` grows when `1 < Z₁/Z₂ < D₂/D₁`. The book gives no coefficients: `α
= β = 1`, `m = 2.5`, `D₂/D₁ = 20` here, the fastest wavelength 13.1 cells. The test of a
Turing instability leaves out the zero eigenvalue of the kept total.

**The Weibull law**, `P(X <= x) = 1 - exp(-(x/λ)^k)`, `E[X^a] = λ^a Γ(1 + a/k)`: the lengths
of the branches of the trees of §5.9.4 (`random_tree`), any length or radius.

**Flooding trees** (§5.9.3). A function flooded from its lowest level fills its catchment
basins from their minima, the leaves of a tree; a node joins basins at the level where they
meet. `flooding_tree` builds it on a grid (face neighbours, periodic or not) by a union–find
over the voxels sorted by value; the tree of `-Z` has the maxima as leaves. Random functions
of primary functions on Poisson points have locally finite extrema, so their realizations
give random trees, whose probabilistic properties are an open question of the book. One
follows from the univariate law: the apex of a primary function of height `H` of a Boolean
random function is a maximum when no other function exceeds `H` there, with probability
`F(H)` (9.6), so that the maxima number `θ E[F(H)]` per unit volume.

**Checked**: Walgraef's total kept, its Turing band, its early wavelength (25 %); the Weibull
moments and law; three cone wells, three leaves and two joins; the maxima of a Boolean random
function of cones, 0.195 ± 0.007 per unit volume against `θ E[F(H)]` = 0.201.
