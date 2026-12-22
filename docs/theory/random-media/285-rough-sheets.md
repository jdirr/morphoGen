# 285. Rough sheets: indentations of zero volume and the roughness transfer of rolling (`models.sheets`)

A sheet is the set of points under its height, `z < z0 + s(x, y)`, `z0` at a fraction `level`
of the box; `s` is a random function of the plane (`SheetSurface`: a sum over impacts or a
lattice interpolated bilinearly; its normal distance `(z − z0 − s) / sqrt(1 + |∇s|²)` gives the
level set, and its sections are exact on any plane).

**Indentation** (Jeulin 2021, exercise 15.12.4, p. 554–555). Droplets hitting a surface at
random, as in plasma spraying, remove matter under them and deposit it about: a dilution
random function `s(x) = a Σ_k Z'(|x − x_k| / R)` on Poisson points of intensity `θ`, whose primary
function has a negative core and a positive rim of zero integral, the volume conserved:

* `difference`: `Z'(u) = e^{−u²} − 2 e^{−2u²}`;
* `hat`: `Z'(u) = (u² − 1) e^{−u²}`.

The mean height is zero and the centred covariance `C(h) = θ a² R² g(|h| / R)` (15.10), `g` the
transitive covariogram of `Z'` in the plane, `g(s) = (π/6)(6e^{−s²} − 8e^{−2s²/3} + 3e^{−s²/2})`
and `(π/32)(8 + s⁴ − 8s²) e^{−s²/2}`, `C(0) = θ a² R² π/6` and `π/4`. Both turn negative (a hole
effect) and their integral range is zero, since `∫ C = θ a² R⁴ (∫ Z')² = 0`. The cumulants are
`κ_n = θ aⁿ R² ∫ 2π u Z'(u)ⁿ du` (Gauss–Legendre). The book writes the zero integral over the
quadrant, the same for radial functions. Checked: `g` against the integral over the plane to
1e-6 at four lags, `∫ 2π r g(r) dr = 0`; a realization's height variance within 3 % of `C(0)`
and its volume fraction at `level`.

**Roughness transfer** (§9.10.2, p. 291–292). The roll is a Boolean random function of peaks
`P(x) = ∨_k h_k (1 − (|x − x_k| / w_k)^α)^+` on Poisson points of intensity `θ`, of law
`F(z) = P(P(x) < z) = exp(−θ E[π w² ((1 − z/h)^+)^{2/α}])` (9.6). It presses the sheet by
increments of its penetration `d`: at each increment the sheet is flattened where the roll
meets it, `s = min(s, H − d − P)` (`H` the highest peak), and the volume each peak removes rises
in a rim about its print, the plastic flow of the metal: at the distance `r` from the boundary
of the print, `B(r) = k r exp(−β r²)` (9.33), `k` conserving the volume, the rims of
neighbouring prints added. The book determines the law of `β`, which depends on the volume of
the print, from punching experiments it does not give; here the crest of the rim of a print of
equivalent radius `a` lies at `c a`, `β = 1/(2c² a²)`, `c = rim_width`. Rims that rise under
the roll are pressed again as their own groups at the next increment, and a few passes at the
final penetration (`relaxations`) leave no overlap. The process runs on a periodic lattice of
the plane (the distance to a print by the Euclidean distance transform in a window about it,
widened if the rim finds no free point). Without rims the fraction in contact is that the roll
reaches, `1 − F(H − d)`; the rims raise it. The book reports "an excellent agreement" with
punching experiments (its reference 337), without numbers. Checked: the volume kept to 1e-18,
no overlap left, the law of the roll on the lattice within 0.03 of (9.6), the contact above its
bound without rims.
