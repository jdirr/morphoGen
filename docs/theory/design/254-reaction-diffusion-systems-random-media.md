# 254. Reaction–diffusion systems of random media (`automata.kinetics`, `models.automata`)

Jeulin (2021, §16.4, pp. 567–575; Decker 1999) simulates random textures with non-linear
reaction–diffusion systems:

$$\partial_t Z_i = D_i\,\Delta Z_i + F_i(Z).$$

`reaction_diffusion` takes them as `kinetics`, next to Gray–Scott.

**The kinetics**, with the coefficients of the book's figures where it gives them:

| kinetics | `F` | coefficients | book |
|---|---|---|---|
| `schlogl` | `k₀ − k₁Z + k₂Z² − k₃Z³` | `k = (0.002, 0.039, 0.07125, 0.030625)`, `D = 0.1` | (16.20), p. 568 |
| `maginu` | `F₁ = Z₁ − Z₁³/3 − Z₂`, `F₂ = (Z₁ − kZ₂)/c` | `k = 0.9`, `c = 0.45`, `D₂/D₁ = 6` | (16.22), p. 569 |
| `brusselator` | `F₁ = α − (β + 1)Z₁ + Z₁²Z₂`, `F₂ = βZ₁ − Z₁²Z₂` | `α = 2.3`, `β = 3.4`, `D₂/D₁ = 8` | (16.23), p. 571 |
| `ginzburg_landau` | `∂Z = DΔZ + AZ − B|Z|²Z`, `A = α + iγ`, `B = β + iδ` | `α = β = 1`, `γ = 0`, `δ = 1.2` (not in the book) | (16.24), p. 572 |
| `propeller` | three species (Decker) | Fig. 16.12 | (16.25), p. 574 |
| `membrane` | four species (Decker); cubic signs corrected | Fig. 16.13 | (16.26), p. 575 |

`coefficients`, `diffusion`, `time_step` and `threshold` override the defaults. The
structure is the species `threshold_species` above `threshold`, or the quantile that gives
`volume_fraction`. The kinetics need a square lattice (2D or 3D).

**The scheme.** The integration starts from the homogeneous state plus a weak white noise:
- the unstable middle root for Schlögl;
- `(α, β/α)` for the Brusselator;
- the origin otherwise.

Each step treats the reaction explicitly and the diffusion implicitly, by the discrete
Fourier transform of the periodic lattice:

$$\hat Z \leftarrow \frac{\hat Z + dt\,\hat F(Z)}{1 + dt\,D\,|k|^2_h},\qquad
|k|^2_h = \sum_a 4\sin^2(k_a/2),$$

where `|k|²_h` is the symbol of the 7-point Laplacian (5-point in 2D). The scheme is
unconditionally stable for the diffusion.

**Turing instability.** The homogeneous state is Turing-unstable when it is stable to
uniform perturbations but `max Re eig(J − k²D) > 0` for some wavenumber `k`. The fastest
mode gives the wavelength of the pattern (`dispersion`, `turing`):
- Brusselator: unstable for `β > (1 + α√(D₁/D₂))²`, oscillating (Hopf) for `β > 1 + α²`;
- Maginu: unstable for `√(D₁/D₂) ≤ (1 − √(1 − k))√c / k` (with `0 < c < k`).

`theory()` reports:
- the homogeneous state, `turing_unstable` and `turing_wavelength`;
- for Schlögl, the stable roots `stable_low` and `stable_high`;
- for Ginzburg–Landau, the modulus `√(α/β)` of the uniform oscillation. Spiral waves of
  wavenumber `q` have `|Z|² = (α − Dq²)/β` (Aranson & Kramer 2002).

**Checked.**
- **Brusselator:** onset at `β = 3.2876`, Hopf at 6.29. The fastest wavelength is 6.90 cells,
  and the spots of a 128² run of 6000 steps have a spectral peak at 6.56 cells (test
  tolerance 25 %). The onset wavelength is within 3 % of `2π(D₁D₂)^{1/4}/√α`.
- **Maginu:** bound 0.5097 against `√(D₁/D₂) = 0.408`, so the state is unstable, with a
  wavelength of 12.5 cells.
- **Schlögl:** the roots are 0.0571, 0.7557 and 1.5138. After 4000 steps on 96², 72 % of
  the cells lie within 0.05 of the two stable roots.
- **Ginzburg–Landau:** on 64² after 3000 steps, `|Z|` has a maximum of 1.006, a median of
  0.918, and a 10–90 % range of 0.883–0.975. The theoretical modulus is 1; it is lower in
  the cores of the spirals and on their waves.
- **Membrane:** bounded with the corrected signs.
- **Model:** every kinetics thresholds to two phases; Maginu at a fraction of 0.3 gives
  0.3 ± 0.03.
