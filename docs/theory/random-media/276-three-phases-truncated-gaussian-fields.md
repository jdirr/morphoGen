# 276. Three phases of truncated Gaussian fields (`models.gaussian`, `theory.bivariate_normal_box`)

Thresholds cut random sets out of Gaussian fields (Jeulin 2021, ch. 4). Two thresholds,
or two fields, cut three phases (§4.4, §9.11.3), as in the electrodes of fuel cells and in
food microstructures. `gaussian_excursion` takes them as options:
- `thresholds: [a, b]` (or `phase_fractions` of phases 1 and 2) cut two levels of one
  field `Y`: phase 0 is `{Y ≤ a}`, phase 1 the band `{a < Y ≤ b}`, phase 2 `{Y > b}`;
- with `fields: 2`, two independent fields `Y_1`, `Y_2` (of correlation lengths `l` and
  `correlation_length_2`): phase 1 is `{Y_1 > z_1}`, phase 2 `{Y_2 > z_2}` outside it, and
  phase 0 the rest, the construction of §4.4.2 and exercise 4.5.1.

Phase 1 of one field never touches phase 0 at a point where the field is smooth, whereas
the phases of two fields all meet.

**The theory.** For one field, `C_ij(h) = P(Y(x) ∈ I_i, Y(x + h) ∈ I_j)`, a box of the
bivariate normal law of correlation `ρ(h) = exp(-h²/2l²)`, computed by Plackett's identity:
`Φ_2(x, y; ρ) = Φ(x) Φ(y) + ∫_0^ρ φ_2(x, y; t) dt`. Its derivative in `ρ` gives the book's
central covariances: (4.35), p. 128, for one level, and that of the band (§9.11.3, p. 297).
For two fields, each phase is an event of each field (in, out or either), so that
`C_ij(h)` is the product of a box of each field ((4.29)–(4.34), p. 125–126; (4.36)–(4.37),
p. 129). The specific surface of a level `z` is `(2/π) exp(-z²/2)/l`: the band has those of
its two levels; with two fields, `∂(A ∩ B^c)` is `∂A` outside `B` and `∂B` inside `A`.

**Checked** (`tests/test_random_sets_extra.py`): Plackett's integral against the bivariate
normal law; the fractions and every covariance `C_ij(h)` of realizations within 0.003 (four
boxes of 24³); their margins; the specific surfaces as `-4 C_ii'(0)`; the point queries,
voxels, implicit functions and round trip.
