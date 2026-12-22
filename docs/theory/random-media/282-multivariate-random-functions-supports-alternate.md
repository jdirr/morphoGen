# 282. Multivariate random functions of own supports and multivariate alternate functions (Jeulin 2021, §11.6.2–11.6.4, §13.5)

The germs of a multivariate random function may carry primary functions whose supports
differ (`supports: own`): here the radius of the support of each component of a germ is
drawn independently from the law of `R`. A Boolean component (`sup`) keeps its law; at one
point the components are below their levels when no germ has one of its sections there:
`P(Z_i ≤ z_i, i ∈ S) = exp(−θ ∫ (1 − E Π_{i∈S} (1 − a_i(ρ))) dm(ρ) − Σ_{i∈S} θ_i ∫ E a_i(ρ)
dm(ρ))`, `a_i(ρ)` the probability that the section `{H_i f > z_i}` of a germ at the distance
`ρ` covers the point and `m` the measure of the balls (discs, segments for germs on lines
and planes); between two points, (9.44) with the cross covariogram of the sections of the
two components, of independent radii.

Dead leaves (`first`) and sequential alternate (`alternate`) components are settled, at a
point and backwards in time, by the first germ that touches them: a leaf whose support of
component `i` covers the point fixes `Z_i` (above or below `z_i` as its section covers the
point or not); a deposit whose section `{H_i f > z_i}` covers it puts `Z_i` above `z_i`, an
abrasion whose section `{top − H_i f ≤ z_i}` covers it puts it below (13.2). A germ fixes at
once all the components it touches, the others wait for the next. With `rate(C | S)` the
rate of the germs that touch exactly the components `C` of the set `S` left and settle them
all as wanted, and `rate(S)` that of the germs touching any of `S`,

`P(S) = Σ_{∅ ≠ C ⊆ S} rate(C | S) / rate(S) · P(S \ C)`, `P(∅) = 1`,

the rates being integrals over the distance of the germ of the products of the
probabilities of the components (independent given the radius of a common support, or
independent with own supports). One component gives `K_i(z) / K_i(0)` (11.127) for dead
leaves and `θ_1 K_1(z) / (θ_1 K_1(z) + θ_2 K_2(z))` (13.10) for alternate functions; two
components, at one point, (11.132) and (13.30) at `h = 0`; for a common support it
recovers (11.127). Between the components `i` at `x` and `j` at `x + h`:

* dead leaves of own supports (Theorem 11.17, (11.132)): `T_ij(h) [K_i(0) + K_j(0) −
  K_ij^{00}(h)] = K_ij^{zz}(h) − K_ij^{z0}(h) T_j − K_ij^{0z}(h) T_i + [K_i(0) + K_j(0)] T_i
  T_j`, with `T_i = P(Z_i > z_i)` and `K_ij^{ab}(h) = E μ(A_i(a) ∩ (A_j(b) − h))` the mean
  intersections of the sections of level `a` of the component `i` and `b` of `j` of one
  germ (level 0: the supports);
* alternate functions (Theorem 13.4, (13.30)): `T_ij(h) = [K_1ij + (K_1i − K_1ij) t_j +
  (K_1j − K_1ij) t_i] / β_ij`, `t_i` the law (13.10), `β_ij = θ_1 μ(A_i ∪ A_j−h) + θ_2 μ(B_i
  ∪ B_j−h)` the rate of the germs touching either point, `K_1ij` (deposits) the mean
  intersection of the sections, all weighted by the shares `θ_1, θ_2` of the deposits and
  the abrasions (the germs deposit or dig in all their components at once).

Simulation: the germs are drawn backwards in time until every component is settled at the
centres of a check grid, then a third more (as for the scalar functions), each germ with
its kind (deposit or abrasion), the heights of its components and one radius or one per
component; each component is the composition of its functions (fork A's kernel), from 0
where nothing settled it.
