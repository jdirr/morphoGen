# 257. Cauwe tessellations: Poisson planes doubled by parallel planes (`models.cauwe`)

Cauwe (1973) modelled the fragments of milled ores by Poisson planes, each replaced by a
doublet of parallel planes a random distance `H` apart. Matheron (1971) worked out the model's
theory (Jeulin 2021, Definition 7.7, p. 250).

**Construction.**
- The doublets are a Poisson process of planes of surface density `γ_e = γ/(1 + p)`, where
  `γ` is the surface density of all the planes.
- Each doublet has a twin at the distance `H` (law `spacing`) with the probability `p`
  (`doublets`): the mixture with single Poisson planes of §7.8.4, p. 253.
- In the book's convention `λ₁ = γ_e/2` for isotropic normals.
- Periodic boxes: for planes normal to the axes, whose twins wrap around.

**What it shares with Poisson planes of density γ.** Each plane alone is a stationary plane of
law `φ`, and the planes of a doublet are parallel. Hence:
- a line meets `γE_φ|u·v|` planes per unit length;
- `S_V = γ`;
- the edges, vertices and cells have the intensities of Poisson planes;
- every cell has 6 faces, 12 edges and 8 vertices on average;
- a box meets as many cells.

**What differs: the capacity** (Theorem 7.5, (7.40), p. 252). A convex `K` of projection `d(u)`
on the normal `u` lies in one cell with the probability

$$\log Q(K) = -\gamma_e\,E_\varphi\big[d(u) + p\,E\min(H, d(u))\big],$$

that is, `∫₀^{d}(2 − F_n)` for `p = 1`. A segment of length `l` along `v` has `d(u) = l|u·v|`,
and:
- **spacing along lines:** a doublet crossing a line leaves on it two points `H/|u·v|` apart,
  of law (7.36) (p. 250), `F₁(h) = ∫₀¹ 2c F₃(hc) dc` in space, inverted by (7.39) (p. 251);
- **crossings of a segment:** it crosses `C₁` single planes and `C₂` whole doublets,
  independent Poisson numbers of means `Λ₁ = γ_e E_φ[(1 − p)s + 2p E min(H, s)]` and
  `Λ₂ = γ_e p E_φ[s − E min(H, s)]` (`s = l|u·v|`);
- **lineal path function:** the segment lies in phase `k` with the probability
  `p_k exp(−Λ₁q_k − Λ₂(1 − p_k²))`;
- **chords:** the cells cut a line into chords of survival
  `Q(l) E_φ[|u·v|(1 + p(1 − F(l|u·v|)))] / E_φ[|u·v|(1 + p)]`, which is `(1 − F₁(l)/2)Q(l)`
  for `p = 1` (p. 252);
- **mosaic:** the covariance is `p_k² + p_k q_k Q(h)`, and the integral range is `∫Q(h)dh`;
- **walls** of thickness `t` leave `exp(−γ_e(t + p E min(H, t)))` free.

The slabs between the planes of a doublet make more short chords than Poisson planes give.

**Realizations.** The doublets are drawn as the Poisson planes of `Hyperplanes` (density `γ_e`,
in a ball enlarged by the largest spacing), each doubled with the probability `p`. The cells are
those of the arrangement: counted, labelled and given phases by the keys of their planes, as in
`poisson_mosaic` (§227).

**Checked** over 80 realizations, by the exact crossings of their planes (Poisson planes of the
same `γ` in parentheses):
- two points `h` = 0.3, 1, 2 apart in one cell: 0.813, 0.557, 0.375 against 0.810, 0.552,
  0.364 (0.799, 0.472, 0.223);
- the lineal path functions within 0.005;
- the chords longer than 0.1, 0.4, 1, 2: 0.884, 0.611, 0.312, 0.174 against 0.890, 0.633,
  0.335, 0.192 (0.928, 0.741, 0.472, 0.223);
- 0.738 planes per unit length (0.75);
- (7.36) and its inversion (7.39);
- the reduction to Poisson planes without doublets, or with spacings that vanish or grow
  without bound;
- the walls.
