# 250. Boolean models on Poisson varieties (`models.varieties`)

Poisson flats are the lines and planes of a Poisson process of flats (Matheron 1975; Jeulin
2021, §6.13, pp. 197–210). Dilated by random balls, they give layered and fibrous media:
strata and Poisson fibres. Poisson points implanted on them are the germs of grains aligned
in rows or gathered in planes: the iterated varieties of §5.6 (pp. 143–148) and §6.13.5
(pp. 208–210). `boolean_varieties` builds both.

**Poisson flats.** The model is set by the density of its first flats:
- isotropic Poisson planes of space have a surface density `S_V`, and a ball of radius ρ is
  hit by a Poisson number of them of mean `2 S_V ρ`;
- isotropic Poisson lines of space have a length density `L_V`, and `π L_V ρ²` of them hit
  the ball (`L_V S/4` hit a convex body of surface `S`, by Cauchy's formula);
- Poisson lines of the plane have a length density `L_A`, and `2 L_A ρ` of them hit a disc
  of radius ρ.

The book counts the flats by a `θ` per unit solid angle:
- `θ M(K)` planes hit `K` (Eq. 6.50, p. 202), so `S_V = 2πθ`;
- `θ L(K)` lines of the plane hit it (Eq. 6.49, p. 201), so `L_A = πθ`;
- `(π/4) θ S(K)` lines of space hit it (Prop. 6.3, Eq. 6.44, p. 199), so `L_V = πθ`.

For lines of space, (6.52)–(6.53) count `(π/2) θ S(K)` instead (see "Disagreements"). The
parameter `density` is `S_V`, `L_V` or `L_A`, or the model is set by `volume_fraction`.
`theory()` reports the book's `θ` as `theta_jeulin`.

**Strata, fibres and strips.** Each flat is dilated by an independent ball of random
radius `R`. A ball `B_r` hits the union when a flat comes within `R + r` of its centre:

$$T(B_r) = 1 - e^{-\psi(r)},\qquad
\psi(r) = \begin{cases}
2 S_V\,E(R+r) & \text{planes (6.50, p. 202)}\\
\pi L_V\,E(R+r)^2 & \text{lines of space (6.52, p. 203)}\\
2 L_A\,E(R+r) & \text{lines of the plane (6.49, p. 201)}
\end{cases}$$

The volume fraction is `p = T(B_0)`, with `q = 1 − p`. The specific surface is `T'(0)`, by
Steiner's formula:
- `2 S_V q` for strata;
- `2π L_V E(R) q` for fibres;
- `2 L_A q` for strips.

Two points `h` apart both miss the union with the probability (6.48, p. 201)

$$Q(h) = q^2\exp\Big(\int\theta(d\omega)\,K(\omega,h)\Big),$$

where `K(ω, h)` is the mean covariogram of the section of a dilated flat normal to it.

For isotropic planes, the section is the segment `[−R, R]` along the normal. The cosine `c`
of `h` with the normal is uniform on `[0, 1]`, so that for a constant radius

$$Q(h) = q^2\exp\big(S_V\,E(2R-|h|c)^+\big) =
\begin{cases} q^2 e^{S_V(2R-|h|/2)} & |h|\le 2R\\ q^2 e^{2S_VR^2/|h|} & |h|> 2R.\end{cases}$$

For lines of space, the section is a disc of radius `R`, met at the distance `|h| sin φ`. The
covariance is a quadrature of the covariogram of the disc over `φ` and over the law of
`R`. It equals that of `poisson_fibers`. Strips of the plane are handled like strata, with
the angle of the normal uniform on the circle.

`C(h) − p²` decays as a power of `|h|`: as `1/|h|` for strata and strips, and as `1/|h|²`
for fibres. The integral range is therefore infinite. The variance of the volume fraction
of a domain of volume `V` decreases as `V^{−γ}`, with `γ = (n − k)/n` for flats of dimension
`k` in `R^n` (Prop. 6.5, Eq. 6.54, p. 204):
- `γ = 1/3` for strata;
- `γ = 2/3` for fibres;
- `γ = 1/2` for strips.

`theory()` gives `variance_exponent = γ` and `integral_range = inf`.

**Iterated varieties.** The germs of the balls are Poisson points of intensity `θ` (per
unit length of a line, or per unit area of a plane) on the flats. Alternatively, they are
Poisson points on Poisson lines of density `L_A` drawn in the planes. The flats are counted
by their distance to the centre of `B_r`. This gives Jeulin's generating functions
(5.40)–(5.47), with the Laplace transforms of the chords of the ball replaced by their
integrals over the law of `R`:

| variety | ψ(r) | book |
|---|---|---|
| points on lines of space | `L_V ∫_0^∞ 2πd [1 − exp(−θ E 2√((R+r)² − d²)⁺)] dd` | (5.45), p. 146 |
| points on planes | `S_V ∫_ℝ [1 − exp(−θ π E((R+r)² − t²)⁺)] dt` | (5.43), p. 145 |
| lines in planes | `S_V ∫_ℝ [1 − exp(−L_A E 2√((R+r)² − t²)⁺)] dt` | sections of §5.6.2 |
| points on lines in planes | `S_V ∫_ℝ [1 − exp(−L_A ∫_ℝ [1 − exp(−θ E 2√((R+r)² − t² − s²)⁺)] ds)] dt` | (5.47), p. 147 |
| points on lines of the plane | `L_A ∫_ℝ [1 − exp(−θ E 2√((R+r)² − s²)⁺)] ds` | (5.41), p. 144 |

The integrals are computed by Gauss–Legendre on pieces that end at each of the radii that stand
for their law (§1, random radii). On each piece `[a, b]`, the substitution `t = b − (b − a) s⁴`
smooths the square-root endpoints of the chords, and gathers the offsets near `b`: everywhere else
dense germs are met with near certainty. More than 48 radii are cut into 24 cells of two sizes each
(§1, lists of measured sizes), equal steps of the mean of two numbers that go from 0 to 1 at the
largest radius: the share of `E[R²]` that the smaller ones bear, which counts where the germs are
few, and the probability that no germ is met at the offset `t = R`, which the few largest radii
decide where the germs are many.

For points on lines in planes, the probability `G(u)` that a line at the distance `u` from the
centre of the ball is met decreases with `u`, as the probability that a random radius `ρ` exceeds
`u`. The inner integral is then a mean chord, `∫_ℝ G(√(t² + s²)) ds = E 2√(ρ² − t²)⁺`: the lines
are met as those that meet discs of radius `ρ`, whose law is found once for every offset `t`.

The volume fraction is `T(B_0)`. The specific surface `T'(0)` is `ψ'(0) e^{−ψ(0)}`. The integrals
are analytic functions of `r`, and `ψ'(0)` is the imaginary part of `ψ(iε)/ε` for a tiny `ε`. The
variance of the volume fraction scales as that of the first flats (§6.13.5): `γ = 2/3` on lines of
space, `1/3` in planes, `1/2` in the plane.

**Realizations.** The flats that hit a ball about the box, enlarged by the largest radius,
are drawn exactly:
- their numbers are Poisson, with the means above;
- the planes have uniform normals and uniform offsets;
- the lines have uniform directions and uniform points on the disc normal to them;
- the points (or the lines in the planes) are then drawn on the sections of the flats with
  the ball.

The slabs form a `SlabUnion`, whose signed distance `min_i |u_i·x − t_i| − R_i` is exact.
The cylinders and balls form a `PrimitiveUnion`. Infinite flats do not wrap around a
periodic box, so the model is built in non-periodic domains only (`supports_periodic =
False`). `dimension: 2` builds the planar model in `(x, y)`, with its strips and discs
extruded along `z`.

**Checked.**
- With the radii tending to zero, ψ equals the book's generating functions (5.41), (5.43)
  (with Dawson's integral), (5.45) and (5.47), evaluated independently.
- For a constant radius, `ψ(0)` and `ψ'(0)` of the points on lines of space and on planes are
  integrals in closed form (with Dawson's function for the planes): the volume fraction to
  `10⁻⁶` and the specific surface to `10⁻⁴`, up to 1500 germs per radius.
- For lists of 25 to 1000 measured radii (lognormal, exponential, power law, in clusters, one radius
  30 times the others, two coarse ones among fines a thousand times smaller) and 0.1 to 100 germs
  per mean radius, against integrals over every radius: `ψ(0)` and `ψ'(0)` within `4·10⁻⁵`. For 450
  lists of 50 to 1200 radii drawn at random, with unequal weights, some up to 160 times their mean,
  and `10⁻³` to 1000 germs: within `4·10⁻⁴` and `7·10⁻⁴`, the largest differences beyond 300 germs.
- For uniform, lognormal, gamma, Weibull and normal laws of the radii: within `10⁻⁴` up to 1 germ
  per mean radius, `2·10⁻⁴` for 10 and `5·10⁻⁴` for 100, the largest differences for lognormal radii
  whose standard deviation is their mean.
- For points on lines in planes, against the double integral: within `5·10⁻⁵` for 1 to 45 radii, and
  `7·10⁻⁴` for lognormal radii whose standard deviation is their mean.
- For lines of space, the volume fraction, specific surface, capacities of balls and
  covariance equal those of `poisson_fibers`.
- For strata and strips, `T(B_r)`, `Q(h)` on both sides of `2R` and the specific surface
  match the closed forms above.
- The capacities `P(d(x, A) ≤ r)` for `r = 0, 0.5, 1` were measured at 3000 random points
  of each of 60 realizations, in a box of 12, at a fraction of 0.2 (slow test). The four
  varieties checked are planes, points on lines, lines in planes, and points on lines in
  planes. All lie within 4 standard errors + 0.01 of `T(B_r)`.
- The mean number of balls in a box is `θ` times the length (or area) of the flats in it.
- The variance exponents were computed from the covariance itself:
  `D²(L) = |B_L|⁻² ∫ (C(h) − p²) γ_{B_L}(h) dh` over balls (discs in the plane) of radius
  `L` = 50 to 800, with `p = 0.2` and `R = 0.5`. The local slopes of `log D²` against
  `log V` are 0.3334 for strata, 0.6667 for fibres and 0.5003 for strips, against 1/3, 2/3
  and 1/2.
