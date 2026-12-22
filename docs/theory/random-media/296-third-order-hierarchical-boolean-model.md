# 296. The third order of the hierarchical Boolean model (`models.hierarchical_boolean`)

For the Boolean models implanted in the cells of a tessellation `π` (the theory note on the
hierarchical Boolean models, exercise 6.15.2),
three points `x`, `x + h1`, `x + h2` lie in one cell with the probability `s(h1, h2)`, in two
cells in three configurations with the probabilities `P2(h_i) = r(h_i) − s` (`h3 = h2 − h1`),
and in three with `P3 = 1 + 2 s − Σ r(h_i)`, so that (iv, p. 217–218)

    Q(h1, h2) = s Φ(μ(A' ∪ A'_h1 ∪ A'_h2)) + Σ_i P2(h_i) Φ(μ(A' ∪ A'_hi)) Φ(μ(A'))
                + P3 Φ(μ(A'))³,

`Φ` the Laplace transform of the intensity of a cell (with the empty cells), the measures
averaged over the grains. Only the points in one cell contribute to the central correlation
functions of the medium of properties `Z_1` in the grains and `Z_2` out of them (v):

    W2(h) = (Z_2 − Z_1)² r(h) (Φ(μ(A' ∪ A'_h)) − q²),
    W3(h1, h2) = (Z_2 − Z_1)³ s(h1, h2) (Φ(μ(A' ∪ A'_h1 ∪ A'_h2))
                 − q (Φ(μ(A' ∪ A'_h1)) + Φ(μ(A' ∪ A'_h2)) + Φ(μ(A' ∪ A'_h3))) + 2 q³),

as `Q − q Σ Q(h_i) + 2 q³` gives once the bivariate laws are replaced. For Poisson planes and
STIT tessellations, isotropic of surface density `S_V`, three points lie in one cell when no
plane hits their triangle, whose mean width is a quarter of its perimeter:
`s(h1, h2) = exp(−S_V (|h1| + |h2| + |h2 − h1|) / 4)`. The union of three spheres is
`3 V − Σ K(h_ij) + V(∩)`, the intersection of the three computed over the plane of their
centres (twice the smallest half-chord).

*Checks.* The union of three spheres against Monte Carlo within 0.002; the law collapses to
the bivariate one when two points coincide; on realizations `Q(h1, h2)` within 0.008 and
`W3` within 0.001.
