# 255. Matérn's hard-core processes (`models.hardcore`)

Matérn (1960) thinned Poisson points so that no two are closer than a distance `d`
(Jeulin 2021, §5.4, p. 137, definitions i and ii). `hardcore_spheres` with
`method: matern_i | matern_ii` thins Poisson points of intensity `θ` at `d = 2R + gap` and
places spheres of constant radius `R` at the points kept:
- **Matérn I** deletes every point that has a neighbour within `d`;
- **Matérn II** gives each point a uniform mark and keeps the points whose neighbours within
  `d` all have larger marks. These are the intact grains of a dead leaves model of balls.

Let `V = (4/3)πd³`, `L(r)` the lens of two balls of radius `d` whose centres are `r` apart,
and `U(r) = 2V − L(r)` their union. Then (Stoyan & Stoyan 1985):

$$\lambda_I = \theta e^{-\theta V},\qquad g_I(r) = e^{\theta L(r)}\quad (r\ge d);$$

$$\lambda_{II} = \frac{1-e^{-\theta V}}{V},\qquad
\rho_{2}(r) = \frac{2\big[U(r)(1-e^{-\theta V}) - V(1-e^{-\theta U(r)})\big]}{V\,U(r)\,(U(r)-V)}\quad (r\ge d),$$

with `g_II = ρ₂/λ_II²`. Both vanish within `d`. The fraction of spheres is `λ (4/3)πR³`,
and it is bounded:
- Matérn I: at most `1/(eV)` points per unit volume, so `1/(8e) = 0.046` for touching
  spheres (`d = 2R`);
- Matérn II: at most `1/V` points, so `1/8`.

`volume_fraction` sets `θ` (by Brent's method; for Matérn I, on the branch of low
intensities, `θ < 1/V`), and a fraction above the bound raises an error. The thinning uses a
periodic k-d tree (`query_pairs`).

**Checked.**
- The intensities and limits above.
- A thinning leaves no pair within the hard core.
- Realizations with `R = 0.5`, 24 periodic boxes of 18, and `g` in shells (theory averaged
  over each shell with weight `r²`):

  | | fraction | `g` on [1, 1.25] | [1.25, 1.6] | [1.6, 2.2] |
  |---|---|---|---|---|
  | I, theory | 0.035 | 1.110 | 1.048 | 1.004 |
  | I, realizations | 0.0355 ± 0.0003 | 1.082 | 1.080 | 0.993 |
  | II, theory | 0.090 | 1.078 | 1.034 | 1.003 |
  | II, realizations | 0.0903 ± 0.0003 | 1.064 | 1.050 | 1.004 |

  The test uses 12 boxes, with tolerances of 5 % on the fraction and 0.06 on `g`.
