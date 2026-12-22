# 221. A polyurethane adhesive in tension: coupons, rates and ranges held out (`validation.holdout`, `validation.polyurethane`)

**The data** (Nowak et al. 2026). PS, a two-component polyurethane adhesive, cured 21 days
at 20 °C and 65 % relative humidity; eighteen dumb-bells of ISO 527 type 1A pulled to
break on a Zwick/Roell 1455 machine, six at each of the strain rates 0.1, 1 and 10 per
minute, which gave the same curves. The files of Zenodo (record 18617429, CC BY 4.0)
hold, for each rate, six arrays of the engineering strain `ε` and the stress; the stress
is read as the Cauchy stress `σ`, as the paper's eq. (25) reads it: with this reading the
parameters of its virtual fields method fall within the curves up to 30 % of strain, as
the paper says, and their nominal stresses would miss them by a quarter. The packaged
curves (`polyurethane_curves`) keep the points of positive strain up to the largest
stress of each array, averaged over blocks of 4 (the first and the last points kept):
the errors of the fits of §221 change by less than a tenth of a point, their parameters
by less than 2.5 %. The nominal stress of the incompressible dumb-bell is `P = σ/λ`, `λ =
1 + ε`.

**Held-out groups** (`cross_validate`). For items in groups `G₁, ..., G_m` (each item its
own group by default: leave one out), a fit `f` and a score `s`, the score of the group
`k` is `s(f(∪_{j≠k} G_j), G_k)`: the model never sees the group that scores it. The groups
say what the score measures: replicates of the conditions fitted measure the scatter of
the specimens; a group per batch, per rate or per range of loading measures a shift of
the conditions.

**The stable range** (`stable_range`). A homogeneous bar of a hyperelastic solid in
tension is stable while its nominal stress rises with its stretch, `dP/dλ > 0`; beyond
the first maximum of `P` its force falls as it stretches and it necks (Considère).
`stable_range` gives the stretch of that maximum on a sampled response, or its last
stretch. For the incompressible Mooney–Rivlin solid,

$$P = 2 C_{10} (\lambda - \lambda^{-2}) + 2 C_{01} (1 - \lambda^{-3}),\qquad
\frac{dP}{d\lambda} = 2 C_{10} (1 + 2\lambda^{-3}) + 6 C_{01} \lambda^{-4},$$

so that with `C₁₀ < 0 < C₀₁` the force peaks at the root of `λ⁴ + 2λ = 3 C₀₁/|C₁₀|`:
λ = 1.2982 for the parameters of the virtual fields method (`C₁₀ = −5.023`, `C₀₁ =
9.103` MPa), a strain of 30 %.

**The case study** (`docs/case_polyurethane.md`). Four laws fitted to the nominal stresses
of the incompressible solid in uniaxial tension (`fit_hyperelasticity`), their error on a
curve the root mean square of their gap over the curve's largest stress, averaged over
the curves:

| Law | All the curves | A coupon held out | A rate held out | Slow to fast, within reach | Beyond | Stable up to: fitted to all, to the slowest |
|---|---|---|---|---|---|---|
| neo-Hookean | 15.9 % | 16.1 % | 16.7 % | 10.9 % | 42.9 % | 2.0, 2.0 |
| Mooney–Rivlin | 3.4 % | 3.6 % | 4.9 % | 2.6 % | 16.2 % | 1.430, 1.349 |
| Yeoh | 4.0 % | 4.5 % | 5.4 % | 2.9 % | 79.5 % | 1.368, 2.0 |
| Ogden, two terms | 3.5 % | 3.8 % | 7.1 % | 2.6 % | 16.8 % | 1.425, 1.345 |

The slowest dumb-bells reach a stretch of 1.372, the fastest 1.613 (the stable ranges read
up to 2). A held-out coupon moves the errors by half a point at most, the scatter of
replicates; a held-out rate by 0.8 to 3.6 points; the range beyond the fitted stretches
by up to twenty times (Yeoh's law, whose cubic term turns up outside its range). The laws
fitted to all the curves, but the neo-Hookean solid, stop rising within the stretches of
their own tests, while the nominal stress of every dumb-bell still rises at its break;
that of the virtual fields method (7.7 % on all the curves, 3.2 % on the slowest) stops at
1.298, as the paper warns.

**Checked** (`tests/test_validation.py`): the eighteen curves shipped, six at each rate,
each up to its break at its largest stress, the slowest broken at 28 % on average and the
faster later, the dumb-bells within 5 % of each other at a given strain and the rates
within 2 %; raw files of known curves processed (the points of positive strain up to the
largest stress, the blocks averaged, the first and last points kept, the text written as
returned, blocks of one point keeping them all); the files downloaded once and checked
against their MD5 sums, a wrong sum refused and its file removed; the scores of the groups
held out of a mean (leaving one of `n` out: `n/(n − 1)` times the gap to the mean of all),
groups by key or by function, in the order of their first item, the model never fitted to
the items that score it, a single group or groups not one per item refused; the stable range of the Mooney–Rivlin
solid at the root of `λ⁴ + 2λ = 3C₀₁/|C₁₀|` in closed form and by the law of morphoGen,
the last stretch of a response that keeps rising, curves of different lengths or
decreasing stretches refused. The case study (`tests/test_cases.py`): the errors on a
held-out coupon within a point of those on all the curves, Yeoh's law beyond the slow
range five times worse than within it, the stability of the law of the virtual fields
method ending at 1.30 and that of the fitted Mooney–Rivlin law before 1.6, the
neo-Hookean solid stable.
