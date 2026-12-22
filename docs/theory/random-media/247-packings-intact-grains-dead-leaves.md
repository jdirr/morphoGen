# 247. Packings of the intact grains of the dead leaves (`models.dead_leaves_packing`)

Spheres fall one after the other on the Poisson germs of space and time (Jeulin 2021,
§11.3). Seen from below, a sphere is intact when no sphere fallen before it overlaps it,
whether that one is intact or not. The intact spheres never overlap: a random packing whose
statistics follow from the Boolean model of all the spheres fallen before each one.

**The fall.** The germs come at the intensity `θ(u)` per unit volume and time, with
`θ(u) μ(A'_0) = θ g(u)`, `μ(A'_0) = E[(4/3) π S^3]`, and the spheres have the radius
`S λ(u)`: `S` from a law, `λ(0) = 1`. Schedules (`schedule`): constant (`λ = g = 1`);
`power`, `λ = (1 + u)^-α`, `g = (1 + u)^β`; `exponential`, `λ = e^{-αu}`, `g = e^{βu}`. The
default `β = 3α` is the book's constant rate of implantation: the spheres falling per unit
time cover a constant fraction of space.

**The theory, exact.** The sphere fallen at `u` with the factor `S` is intact when no germ of
`[0, u)` lies within the sum of the radii: the probability `exp(-∫_0^u θ(v) E_{S'}[V(S λ(u) +
S' λ(v))] dv)`, the inner expectation a polynomial in the moments of `S`. Hence
(11.26)–(11.29), p. 344–345:
- the volume fraction `p(t) = ∫_0^t θ(u) E_S[V(S λ(u)) P(intact)] du`; for one radius at a
  constant intensity `p(t) = (1 - e^{-8 θ t}) / 8` (Matérn's hard-core process of type II),
  at most 1/8 of space, and less for a population of radii;
- the number of intact spheres per unit volume, and the moments of their radii counted by
  number and by volume;
- the pair correlation of their centres, for one radius at each time: the two spheres
  fallen at `w < u` and `h` apart, both intact when no germ of `[0, u)` comes near the later
  and none of `[0, w)` near the earlier, with `h >= R(u) + R(w)`. For one radius at a constant
  intensity it is Matérn's type II, `g(h) = 2 (U (1 - e^{-aV}) - V (1 - e^{-aU})) / (V U (U -
  V) ρ^2)`, `V` the volume of the ball of radius `2R`, `U(h)` that of the union of two of
  them `h` apart, `a` the germs per unit volume, `ρ = (1 - e^{-aV}) / V`.

The book's Theorem 11.4 and Corollary 11.1 (p. 349–351) keep the earlier sphere clear of the
germs until `u` instead of `w`. That gives `(2 / (2 - r_2(h)))^2` as `a` grows, where Matérn's
formula gives `2 / (2 - r_2(h))`: near contact, 1.36 against 1.17, and 1.155 ± 0.017 in the
simulations. Its disks (p. 352) lack the factor `2/π` of their covariogram.

Shrinking sizes fill more space: `power` with `α = 1`, `θ = 0.5` and `t = 3` fills 0.166;
`exponential` with `α = 0.5`, `θ = 0.2` and `t = 4`, 0.201. The book's fractions near 1
(p. 346–349) need sizes over a hundred orders of magnitude.

**Checked** (`tests/test_sequential_models.py`, `examples/dead_leaves_sequences.py`):
- the intact grains against a brute-force search;
- the number of grains and the fraction of Matérn's type II in closed form, and 1/8 as
  `t → ∞`, less for a population of radii;
- the pair correlation of the general formula against Matérn's closed form (1e-6), and
  against the simulations near contact (slow);
- the volume fraction, number and mean radius of realizations of four schedules within a
  few per cent; no two spheres overlap.
