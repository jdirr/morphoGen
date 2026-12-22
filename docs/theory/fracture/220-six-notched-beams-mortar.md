# 220. Six notched beams of mortar: softening laws, yoke, RILEM's energy and the comparison of V&V 20 (`fracture.bending`, `validation`)

**The softening laws** (Wu 2017; Wu and Nguyen 2018). The phase-field cohesive zone model
of the sections in bending (§197) degrades the elastic energy by

$$\omega(d) = \frac{(1-d)^p}{(1-d)^p + a_1 d\,(1 + a_2 d + a_2 a_3 d^2)},\qquad
a_1 = \frac{4 E G_c}{\pi \ell f_t^2},$$

whose parameters `(p, a₂, a₃)` set the law of softening of the crack to which the band
converges as `ℓ → 0` (`softening`, `SOFTENING`):

* linear, `(2, −1/2, 0)`: `σ = f_t (1 − w/w_c)`, `w_c = 2 G_c/f_t`;
* exponential, `(5/2, 2^{5/3} − 3, 0)`: `σ = f_t exp(−f_t w/G_c)`;
* Cornelissen et al. (1986), `(2, 1.3868, 0.6567)`, the law of concrete: `σ/f_t = (1 +
  (c₁ w/w_c)³) exp(−c₂ w/w_c) − (w/w_c)(1 + c₁³) exp(−c₂)`, `c₁ = 3`, `c₂ = 6.93`, `w_c =
  5.1361 G_c/f_t`.

All three start at the strength: `ω'(0) = −a₁` whatever `(p, a₂, a₃)`, since the
polynomial `1 + a₂ d + a₂ a₃ d²` is 1 at `d = 0`, so that the damage starts where the
stress reaches `f_t`. Their first slopes differ: `−f_t²/G_c` times 0.5, 1 and 1.354. A
notched beam peaks while its process zone is short, on that first part of the law, so its
peak falls from the linear law to the exponential and to Cornelissen's at the same `f_t`
and `G_c`. `ω`, its first two derivatives in `d` and its derivatives in `a₁` are exact (the
staggered solution takes Newton steps on the damage, and the derivatives of the path of
the periodic cells in the strength and the toughness, §152, go through `a₁`). Each phase of
a section has its law, and the laws of the phases of one section may differ; the cells of
§152 keep the linear law.

**The yoke.** A yoke reads the deflection of a beam at mid-span relative to the points of
the beam above its supports, at mid-depth or at another height (RILEM 1985): the
indentation under the nose and on the supports, which the displacement of the nose holds,
is not part of it. `gauge = y` takes the nodes of the row nearest to the height `y`: at the
middle (or the nearest solid nodes on either side of a notch) and above each support. The
deflection is the mean vertical displacement of the middle less the mean of those above
the supports, positive downwards, and `gauge_stiffness` the slope of its first step. The
displacement of a node under a point load grows like the logarithm of the mesh size in
plane elasticity, so that the stiffness read at the nose drifts as the pixels shrink, and
the yoke's converges.

**The fracture energy of RILEM** (1985). `G_F = (W₀ + m g δ₀)/A_lig`: `W₀` the work of the
force up to the last deflection `δ₀` of the curve, `m` the mass of the beam between the
supports (its mass times the span over its length), whose weight works through `δ₀` with
the force, and `A_lig` the area of the ligament (`rilem_fracture_energy`).

**The beams** (Carpiuc 2015; Poncelet 2018). Six beams of one mortar, 70 × 70 × 284 mm,
notched by a saw cut 5 mm wide and 35 mm deep, broken in three-point bending over 210 mm,
tests 1 to 3 after 168 hours out of the water and 4 to 6 after 12 hours. The files of
their tests (time, crosshead, force, sensor) are on Zenodo, record 3233491 under the CC BY
4.0 licence, named `ep3` to `ep20`; their fracture energies (the thesis's Table D.1) and
their peaks (tests 1 and 2 the strongest, as the thesis says) give the test of each file.
`fetch_mortar_beams` downloads them and checks their MD5 sums; `prepare_mortar_beams`
writes the curves that the package holds (`mortar_beams`). The deflection is the
sensor's from its first reading, cut at its first jump of more than 0.05 mm (the sensor
falling off the beam); blocks of 2 samples are averaged up to the peak and down to 30 %
of it, then blocks of 10, the first sample, the peak and the last kept as recorded. The
work, the peak and the slope of each curve are those of its raw file within 0.3 %. The
slope of a curve is the least squares line of its first loading, from its last point
below 20 % of the peak to its first above 60 % (`loading_stiffness`): beams 4 and 6 were
unloaded and reloaded before their peak.

**The comparison of V&V 20** (ASME 2009). The comparison error `E = S − D` of a
simulated quantity `S` and the measured `D` sums the error of the model and those of the
numerics, the inputs and the data, of standard uncertainties `u_num`, `u_input` and
`u_D`. Independent, these give the validation uncertainty and the interval of the error
of the model

$$u_\mathrm{val} = \sqrt{u_\mathrm{num}^2 + u_\mathrm{input}^2 + u_D^2},\qquad
\delta_\mathrm{model} \in [E - k\,u_\mathrm{val},\ E + k\,u_\mathrm{val}].$$

The comparison is consistent at the coverage `k` when `|E| ≤ k u_val`: the model's error is
then not told apart from the uncertainties. `compare(S, D, ...)` takes `D` as a value with
its `u_D`, or as a series of measurements: `D` their mean, `u_D = √(s²/n + u_inst²)` from
their standard deviation `s` and the uncertainty of the instrument. `input_uncertainty`
propagates the inputs' standard uncertainties `u_i` to first order, `u_input = √(Σ (∂S/∂X_i
· u_i)²)`, the sensitivities by finite differences. `numerical_uncertainty` reads the grid
convergence index of §219 as a band of two standard uncertainties, `u_num = GCI |S|/2`.
Roache's index, with its safety factor of 1.25, is meant as a band of about 95 %; reading
it as `k = 2` is a choice of morphoGen, not a rule of the standard.

**The case study** (`docs/case_mortar.md`). The beams are computed on pixels in plane
stress, notched by the pixels whose centres fall in the saw cut, with a phase field 2.5 mm
wide, Cornelissen's softening, `ν = 0.2`, the beams' mean RILEM energy (114.6 N/m) and
the yoke at mid-depth. Three readings of the mortar's characterization give the peak, at
pixels of 1 mm:

| Reading | E (GPa) | f_t (MPa) | Peak (N) | Against the beams | Deflection at the peak (mm) | Elastic slope (kN/mm) |
|---|---|---|---|---|---|---|
| the prisms as measured: `f_t` identified on the prism of EN 196-1 | 20.03 | 1.80 | 967 | −40 % | 0.051 | 45.0 |
| 4.1 MPa as the tensile strength | 20.03 | 4.1 | 1613 | +1 % | 0.062 | 45.0 |
| the modulus of the beams' elastic slope | 32.4 | 4.1 | 1789 | +11 % | 0.046 | 72.7 |
| the same, linear softening | 32.4 | 4.1 | 2048 | +28 % | 0.058 | 72.7 |

The beams peak at 1605 ± 156 N at 0.029 ± 0.005 mm, with a slope of 72.7 ± 6.0 kN/mm
from 20 to 60 % of their peak. The prism of EN 196-1 (40 × 40 × 160 mm, span 100 mm)
bends to its measured 4.1 MPa when `f_t` = 1.80 MPa: its characteristic length `E
G_F/f_t²` = 0.71 m is eighteen of its depths, and its nominal strength is 2.3 times its
tensile strength. Read as a tensile strength, 4.1 MPa gives the measured peak with the
prisms' modulus, but at twice the measured deflection, the beam 38 % too soft: two errors
that cancel. With the beams' modulus the model peaks 11 % high, still late: it bends more
than the beams before its peak. The third reading is compared, on three grids of pixels
of 1.25, 0.83 and 0.56 mm (the phase field 2.5 mm wide): 1814, 1781 and 1758 N, of
order 0.93 and extrapolated to 1709 N, give a GCI of 3.5 % (31 N as a standard
uncertainty); the steps halved and the tolerance divided by ten add 0.8 and 7.8 N, so
`u_num` = 32 N. The inputs raised by their standard uncertainties, one at a time (`f_t` by
0.28 MPa, `G_F` by 7.7 N/m, `E` by 3.4 %), give `u_input` = 75 N (71, 24 and 10 N), and
the data give `u_D` = 156/√6 = 64 N, so `u_val` = 104 N. The comparison error, `E` =
1758 − 1605 = +153 N (+9.6 %), lies within `2 u_val`: the interval [−54, 361] N holds
zero, consistent at `k = 2` and not at `k = 1`. The deflection at the peak, 0.046 mm in
the model against 0.029 ± 0.005 mm, would not be consistent.

**Checked** (`tests/test_validation.py`): the six curves shipped, in the order of the tests,
their peaks between 1.4 and 1.85 kN, the two beams of a week the strongest, their slopes
between 60 and 90 kN/mm, their RILEM energies 1.5 to 5 % below the thesis's and in the
same order; raw files of a known curve read and processed (the curve cut where the sensor
falls, its peak, work, slope and energy kept, the points thinned), a file of another beam
and a file of no test refused; the raw files downloaded once and checked against their
MD5 sums, a file of a wrong sum refused and removed; the slope of the first loading
whatever cycles follow it, and its bounds; `E`, `u_val`, the interval and the consistency
of V&V 20 on numbers worked by hand, a series of measurements giving its mean and
`√(s²/n + u_inst²)`, the propagation of the inputs and the reading of the GCI; RILEM's
energy with and without the weight; the yoke of a slender beam within 1 % of Timoshenko's
on two meshes while the nose drifts, and across a notch the nodes either side of it; the
three degradations (1 sound, 0 broken, the slope `−a₁` at the origin, decreasing) and
their derivatives in `d` and `a₁` against finite differences; a notched beam broken by
each law: one elastic slope, the peak falling from the linear law to the exponential and
to Cornelissen's, the energy of the crack `G_c` times the ligament within the bias of the
pixels and below the work along the yoke. The case study (`tests/test_cases.py`, slow, on
pixels of 2.5 mm): the ratio of the prism's flexural strength to its tensile strength
between 1.5 and 3.5, the modulus of the beams above 1.4 times the prisms', the first
reading below 0.8 times the measured peak and the third above 0.9 times, linear softening
above Cornelissen's, and the parts of the comparison.
