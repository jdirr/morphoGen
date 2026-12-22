# 326. The compressive strength of a ply by kinking, from the law of its misalignment (`laminates.kinking`)

The plies of §229 take their compressive strength `Xc` as a number. It is set by the
kinking of their fibres, a band in which misaligned fibres rotate under the shear of the
matrix (Argon 1972; Budiansky 1983; Budiansky & Fleck 1993). This section gives `Xc` from
the law of the misalignment, measured (§325) or a model's.

**The shear law.** The ply shears in its plane by Ramberg & Osgood's law (1943, their
equation 8, with their secant yield at `m_1 = 0.7` of the modulus):
$$\gamma(\tau) = \frac{\tau}{G} + \frac37\,\gamma_y\Big(\frac{|\tau|}{\tau_y}\Big)^n\operatorname{sign}\tau,
\qquad \gamma_y = \frac{\tau_y}{G},$$
so that the secant modulus at `τ_y` is `0.7 G`. `ShearLaw.tau` inverts it by Newton's
iterations from the smaller of the elastic and plastic estimates. `ShearLaw.fit` fits it
to a measured curve by least squares on the strains, in the logarithms of `τ_y`, `n − 1`
and, unless it is given, `G`. The start is the slope of the points below 0.3 of the largest
stress, and the stress where the secant falls to 0.7 of it. Papers write the law
`γ = τ/G + K(τ/τ_ref)^n` with a coefficient `K` of its own (Ueda et al. 2021, 2023;
Ichihara et al. 2026): `ShearLaw.from_coefficient` gives the same curve, of `τ_y =
((7/3)GKτ_ref^{−n})^{1/(1−n)}`. Mechin et al. (2025) write it as here. The law of a ply
whose fibres do not shear, from its matrix's (`from_matrix`): the matrix carries the ply's
shear stress and its strain over `1 − V_f` of the width (Ueda et al. 2021, eq. 7),
`γ_12 = (1 − V_f)γ_m(τ)`, that is `G/(1 − V_f)` with the same `τ_y` and `n`.

**One angle.** Fibres misaligned by `φ`, in a band normal to them, rotate by `γ` under the
axial stress `σ` that the shear `τ` of the band balances: `σ = τ/(φ + γ(τ))` (Budiansky &
Fleck 1993, eq. 44; Ueda et al. 2021, eq. 6; Ichihara et al. 2026, eq. 1). Its largest
value is the strength of the angle. It is reached where `φ + γ = τγ'(τ)`, at
`τ* = τ_y (7φ/(3(n − 1)γ_y))^{1/n}` for Ramberg & Osgood's law:
$$\sigma_c = \frac{G}{1 + n\,(3/7)^{1/n}\big(\phi/((n-1)\gamma_y)\big)^{(n-1)/n}}
\quad\text{(Budiansky \& Fleck 1993, eqs. 46, 48)}.$$
As `n` grows the law becomes elastic, perfectly plastic at `τ_y`, and `σ_c` becomes
Budiansky's `G/(1 + φ/γ_y)`; with a rigid matrix, Argon's `τ_y/φ`; at `φ = 0`, Rosen's `G`.
A band inclined by `β` to the normal of the fibres, its transverse yield stress `R` times
its shear's (`R² = E_T/G` for an elastic band), kinks as the normal band of the law of
`G* = α²G` and `γ_y* = γ_y/α`, `α = √(1 + R² tan²β)` (their eqs. 54 to 59; `peak(...,
band_angle, transverse_ratio)`).

**The path.** At the shear `τ` the ply is turned by `ψ = φ + γ` in its plane. Its axial
strain is that of the off-axis compliance for small angles, the shear at its secant
compliance `γ/τ` (Ichihara et al. 2026, eq. 4: total strains, which they show consistent
with incremental ones in proportional loading):
$$e = \sigma\Big(s_f(\sigma) + \frac{\psi^4}{E_2} + \Big(\frac{\gamma}{\tau} -
\frac{2\nu_{12}}{E_1}\Big)\psi^2\Big).$$
Here `s_f = 2/(E_1 + √(E_1² − 4aE_1σ))` is the secant compliance of fibres softening in
compression, `σ_f = E_1e(1 − ae)` (Keryvin & Marchandise 2024: `a` from 6 to 23 for carbon
fibres, their α′_f), held at its largest stress `E_1/4a`; it is `1/E_1` for `a = 0`. At
`φ = 0` the ply first loads straight, `e = σs_f(σ)` up to `σ = G`, before the band forms.
Keryvin et al. (2020) identify the same law as a secant modulus `E_0 + αε` in bending, and
Murphey, Peterson & Grigoriev (2015) theirs as a tangent modulus `E_0(1 + γ_1C ε)`, that is
`a = γ_1C/2`. Ueda et al. (2023, eq. 2) put the tangent compliance `dγ/dτ` in place of the
secant one (`modulus="tangent"`), which stretches the paths of the large angles in strain:
their strengths are found again with it, and the secant one gives up to 30 % less (below).
Under an increasing strain the stress rises to its peak and falls. Where the strain turns
back (a snap-back), the ply jumps at the strain of the turn to the branch after the
strain's next minimum, where it rises again. A path that turns back twice, or stops short
of the strains asked, is an error; the shear stresses are then doubled, up to six times.

**A law of angles.** The angles fall in bins of `Δ` = 0.01° by default
(`misalignment_weights`, `step`): `[0, Δ/2)` for 0, `[a − Δ/2, a + Δ/2)` for `a`, Ueda et
al.'s fibre groups (2023, eq. 5; their `Δ` 0.1°). Ichihara et al. (2026, eqs. 2, 3) group
their deviation angles, which are positive, in `[kΔ, (k + 1)Δ)` at the midpoints, with `Δ`
= 0.01°: the angles differ by `Δ/2`. The probability of each comes from:
- measured angles, their histogram (a `FibreOrientation`: the angles of its voxels to
  their mean direction);
- a von Mises–Fisher, beta or girdle law, the folded law of §325 about its axis, exactly;
- another law of `orientations`, a million draws;
- a normal law of the signed angle, the probability of `|x|`;
- one angle, its bin.

The grid ends at the largest angle measured, where less than 10⁻⁶ of a von Mises–Fisher,
beta or girdle law lies beyond, at the 0.9999 quantile of the draws of another law, or six
standard deviations past the mean of a normal law, unless `max_angle` is given; a law that
leaves more than 10⁻³ beyond it is an error. The path of each angle is taken on a grid of strains (4000
steps, by default up to 1.2 times the strain of the straight ply at `G`), weighted by its
probability and summed (Ueda et al. 2021, 2023; Ichihara et al. 2026). The strength is the
largest of the sum, at its strain. `KinkingResult.ply` returns the ply with it as `Xc`, and
`stress_at` reads the sum at a strain: Ueda et al. (2023) read their strengths at the failure
strain of their tests. The strain is that of the band. A strain gauge of length `L_g`
records `ē = e w_k/L_g + (σ/E_1)(1 − w_k/L_g)` over a band of width `w_k` (Ichihara et al.
2026, eq. 5; `gauge = w_k/L_g`, `average_strains`): the same stresses, a stiffer curve
that can snap back.

**IM7/8552.** The catalog's ply holds the means of NASA's characterization (Maurya et al.
2023): `E1` 159.3 GPa, `ν12` 0.3235, `Xt` 2705 MPa (Table 6); `E2` 8.96 GPa, `Yt` 81 MPa
(Table 8); `Yc` 240 MPa (Table 14); `G12` 4.49 GPa and `S` 99.9 MPa, the stress at the
engineering shear strain of 0.05 where the report ends its curves, the tests unbroken
(Table 18); `G23` 2.86 GPa (Table 20); `G13` 5.27 GPa (Table 22). The cured ply is 0.18 mm
thick, and its density, 1624 kg/m³, is 190 g/m² of fibres at 35 % resin by weight in that
thickness (Table 1). Its `Xc` is left unknown: the specimens of Table 12, 805 MPa, failed by
crushing at their ends. Its fibres soften in compression by `a` = 11.5 (`extra["softening"]`,
which `kinking_strength` takes by default): half of the `γ_1C` of 23.0 that Murphey, Peterson
& Grigoriev (2015) measured on IM7/8552 in bending, their `E_0(1 + γ_1C ε)` integrated.

Its shear law comes from the report's Figure 34, the curves of the three V-notched beam
tests, drawn as vector paths in its PDF. Their axes are mapped through the grid lines, the
curves' Bézier segments sampled, the tensorial strains of the figure doubled into
engineering ones, and the curves interpolated every 0.0005 up to 0.05
(`laminates/data/im7_8552_shear.csv`; a work of the US government). Their largest
stresses, 15088, 14204 and 14185 psi, are those of Table 18 (15089, 14202, 14184) within
0.02 %. With `G` the report's 4.49 GPa, `τ_y` 82.25 MPa and `n` 6.277 are fitted to the
mean of the three curves. With `G` fitted too: 4.20 GPa, 85.8 MPa, 7.03 (an RMS error of
3.4·10⁻⁴ in the strain). The chord moduli of the curves between 0.0015 and 0.0055, 4430,
4898 and 4480 MPa, are those of Table 18 (4290, 4596, 4574) within 7 %.

**Checked against the papers** (`tests/test_kinking.py`):
- Ueda et al. (2021), Table 1: the strengths of T700S/epoxy at 0.5°, 1° and 1.5° from the
  laws of their Figs. 5, 7 and 9, within 0.7 % (1899, 1383, 1102; 1905, 1337, 1047; 2079,
  1535, 1233 MPa against 1900, 1380, 1110; 1910, 1340, 1050; 2080, 1530, 1230). Two slips
  of the paper are found. The `K` of the V-notched beam, printed 0.0006, is 0.00006: the
  curve of its Fig. 5 (0.05 at 62.5 MPa) and its table need it. The epoxy's law is carried
  to the ply by the two-dimensional fibre fraction, 0.64, not the 0.58 of its eq. 7 (with
  0.58: 1882, 1419, 1153).
- Ichihara et al. (2026), Table 2: Budiansky & Fleck's strengths of their CF/PEKK (Table 1)
  at 1° and 2°, 1605.4 and 1064.5 MPa, to the printed digit.
- Ueda et al. (2023), §4.3: T800S/#2592 (their Table 1 and Fig. 3a), normal laws of mean 0
  and standard deviations 0.2° to 1°, groups every 0.1°, the tangent modulus, read at the
  failure strain of 0.0092: 1503, 1422, 1307, 1206 and 1123 MPa, within 0.2 % (1503, 1422,
  1307, 1206, 1123 found). With the secant modulus: 1480, 1231, 1024, 892, 802 MPa.
- Budiansky & Fleck (1993): the inclined band against their eq. 59, β = 20°, `R` = 2.

**Checked** besides: the 0.7 secant at `τ_y`; the law inverted within
10⁻⁹, odd, its compliance against finite differences; the fit recovering `G`, `τ_y` and `n`
of a law within 10⁻⁶, with `G` given or not; the closed form at 0.3°, 1°, 2° and 5° against
the largest of `τ/(φ + γ)` on two million shears (10⁻⁹), and against Budiansky & Fleck's
expression (10⁻¹²); Budiansky's elastic-plastic limit approached as `n` grows (within
2·10⁻³ at `n` = 5000), and Argon's `τ_y/φ` for a rigid matrix (5·10⁻³); the path of 1°, its
peak the closed form, its strain at the peak the formula; the straight path at 0° up to
`G` at `G/E1`; softening fibres on `σ = E1 e(1 − ae)`. The laws of angles: one angle in its
bin, a normal law's bin at 0 exact, 200 000 normal draws within 2·10⁻³ of it, a von
Mises–Fisher law against 400 000 of its draws, a mixture, the laws left out beyond
`max_angle`. One angle's strength equal to its peak (2·10⁻⁶ on 20 000 strains); the strength
falling as the spread grows and with softening fibres; a fibre orientation measured on wavy
long fibres giving the strength of its angles; a law with a coefficient against its own
formula, and a matrix's law carried to the ply; the strains of a gauge; IM7/8552: its
constants, the report's peaks, its law refitted within 10⁻⁵, its softening weakening it,
its `Xc` set by the result.

**Measured** (IM7/8552, its catalog law, bins of 0.01°; 0.1 to 0.6 s for a law):

| normal law of `sd` | 0.5° | 1° | 1.5° | 2° | 3° |
|---|---|---|---|---|---|
| strength, fibres softening by 11.5 (MPa) | 2124 | 1716 | 1528 | 1408 | 1237 |
| strain at it | 1.99 % | 1.57 % | 1.37 % | 1.29 % | 1.24 % |
| strength, fibres linear (MPa) | 2183 | 1786 | 1596 | 1467 | 1280 |
| all the fibres at `sd` (MPa) | 2600 | 1951 | 1587 | 1348 | 1050 |

A narrow law is weaker than its standard deviation would make it: fibres at larger angles
kink first and the others carry less at that strain. A wide law is stronger, since the many
fibres at small angles still carry load. The softening of the fibres takes 3 to 4 % off.

*Limits.* The summed curves are those of a band normal to the fibres, without transverse
stresses; the inclined band is in `peak` only. The strain is that of small angles. Each
angle carries its own curve at the same strain (fibres in parallel), with no interaction
between bands and no length of band or of misalignment. The compression is uniform: a
gradient of strain (bending) is not taken. The shear law is that of the ply in its plane.
