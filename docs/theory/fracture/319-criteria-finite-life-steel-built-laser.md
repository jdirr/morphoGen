# 319. The criteria in finite life on a steel built by laser powder bed fusion (`validation.multiaxial_fatigue`)

**The record.** Karolczuk & Kurek (2025) tested thin-walled tubes of 18Ni300 maraging
steel built by laser powder bed fusion, aged, their surfaces left as built, under an axial
force and a torque of constant amplitude. Their paper gives the tubes (6 mm outside and
5 mm inside over a gauge of 12 mm, a wall of 0.5 mm, built upright on an EOS M280 in layers
of 40 µm, cleared of loose powder by glass beads at 300 kPa, aged directly at 490 °C for
6 h, the gauge not machined: `S_a = 4.0 ± 0.3 µm`, `S_v = 46 ± 10 µm`, pits of some 40 µm)
and the steel (`E = 184` GPa, `ν = 0.294`, a yield stress of 1969 MPa and a strength of
2017 MPa in tension; 1268 and 1325 MPa in torsion, `G = 70.7` GPa); the tests ran under
force and torque control until the specimen parted. Their record (Mendeley Data, version 1,
CC BY 4.0) gives for each of its 313 tests the amplitudes and the means of the nominal
axial and shear stresses, the phase between them (0 or 90°), the life and whether a crack
was found (`karolczuk_tests`); it is fetched at run time and checked by the SHA-256 sum
that Mendeley publishes (`fetch_karolczuk`). Path 1 is a fully reversed tension (27
tests), path 2 a fully reversed torsion (30); paths 7 and 8 are tensions at `R = 0` and
`−0.5` (19 and 15 tests), paths 9 and 10 torsions at the same ratios (18 and 17). The
sixteen others combine both stresses:

| in phase | at 90° | `τ_a/σ_a` | `R` of `σ` | `R` of `τ` | tests |
|---|---|---|---|---|---|
| 3, 4 | 5, 6 | 0.988, 0.494 | −1 | −1 | 15, 17; 16, 13 |
| 11, 12 | 18, 17 | 1.318, 0.659 | −0.5 | −1 | 10, 12; 11, 10 |
| 13, 14 | 19, 20 | 0.371, 0.741 | −1 | −0.5 | 11, 12; 10, 10 |
| 15, 16 | 21, 22 | 0.494, 0.988 | −0.5 | −0.5 | 10, 10; 10, 10 |

The failures last 277 to 1.0 × 10⁷ cycles. The record was read as published, with two
remarks, each in the module. Its stresses are amplitudes, not ranges: each of its ratios
`R = (m − a)/(m + a)` agrees with the mean `m` and the amplitude `a` of its row within
`1e-9`. Its description gives the complete fracture of the specimen as the end of a test,
but nine tests hold no crack at 2.5 × 10⁶ to 1.4 × 10⁷ cycles, the longest lives of their
paths: they are read as run-outs (the two of path 21 hold a ratio `τ_a/σ_a` of 0.513 and
0.515 where its eight failures hold 0.494, read as given).

**The curves.** The fully reversed tensions and torsions give the two curves of the
criteria, the repeated tensions (path 7, two run-outs) that of Sines, each fitted with its
run-outs (§313): medians of slopes 4.6, 7.1 and 5.5, with `f(N) = 1332`, 808 and 490 MPa
at 10³, 10⁴ and 10⁵ cycles and `t(N) = 816`, 590 and 426 MPa. The tension falls the
faster: `t/f` grows from 0.61 at 10³ cycles to 0.87 at 10⁵ and reaches 1 at 6.4 × 10⁵.
Near 10⁵ cycles the tests themselves show it, 437 MPa of shear lasting 4.8 × 10⁴ to
1.2 × 10⁵ cycles and 475 MPa of tension 4.5 × 10⁴ to 9.4 × 10⁵. The criteria then have a
meaning over part of the lives searched only (§314): Crossland from 484 cycles on, the
first life of its grid where `t/f ≥ 1/sqrt(3)`, Findley up to 5.8 × 10⁵ (`t/f ≤ 1`); Dang
Van and Matake from 69 cycles on, Sines over all of them.

**The lives** (`life_ratios`). Each criterion predicts the lives of the tests that did not
give its two curves: Crossland, Dang Van, Findley and Matake judge the repeated tensions of
path 7 too, Sines the fully reversed tensions of path 1. The median of the predicted over
the measured lives of the failures, and the shares within factors 2 and 3, by kind of
loading (`summary(rows, key="ratio", by=("criterion", "kind"))`):

| criterion | proportional (95) | non-proportional (87) | tension or torsion with a mean (65) | fully reversed tension (27) |
|---|---|---|---|---|
| Crossland | 0.82 · 76 % · 89 % (94) | 1.84 · 46 % · 71 % | 2.65 · 34 % · 54 % | |
| Dang Van | 0.69 · 71 % · 89 % | 2.43 · 22 % · 61 % | 2.10 · 38 % · 63 % | |
| Findley | 0.58 · 64 % · 91 % | 0.72 · 72 % · 86 % | 1.06 · 71 % · 91 % | |
| Matake | 0.62 · 65 % · 89 % | 0.67 · 57 % · 70 % | 2.10 · 38 % · 63 % | |
| Sines | 1.46 · 47 % · 76 % | 4.67 · 13 % · 29 % | 2.02 · 44 % · 58 % (48) | 4.09 · 22 % · 41 % |

The kinds are those of `Test.kind`: a path of both stresses, with or without means, is
proportional in phase and non-proportional at 90°; a path of one stress with a mean
(7 to 10; 8 to 10 for Sines, calibrated on 7) is of the third column. In phase, the four
criteria calibrated on `f` and `t` predict 0.58 to 0.82 times the lives measured, on the
safe side, Crossland within a factor 2 for three quarters of the tests. A quarter of a
cycle apart the tubes last about as long as in phase: the median curves fitted to paths 5
and 6 (their axial amplitudes the stress) give 0.43 to 1.98 times the lives of those of
paths 3 and 4 from 400 to 800 MPa. The criteria of the invariants, whose amplitude of the
deviator (the smallest hypersphere of §85) falls out of phase, let these tests last too
long, Crossland 1.8 and Dang Van 2.4 times; the critical planes hold, Findley at 0.72
with 72 % within a factor 2, as on the aluminium alloys of §315.

Under a mean stress, Findley's normal stress on its plane follows the means: median 1.06,
91 % within a factor 3. The criteria of the invariants ignore a mean shear, and so does
Matake's plane in torsion: a torsion from zero (path 9) lasts 4.4 times less than
Crossland, Dang Van and Sines predict and 4.3 times less than Matake (Findley 0.64),
while at `R = −0.5` (path 10) they find the lives (median 1.00). A tension from zero
(path 7) lasts 3.4 times less than Crossland predicts and 2.6 times less than Dang Van
and Matake (Findley 1.39); at `R = −0.5` (path 8), 1.2 to 1.7 times. Sines, calibrated on
the torsion and the repeated tension, sees a fully reversed tension `sqrt(3)` times as
strong as the torsion at every life, where these curves give `f/t` from 1.63 at 10³ cycles
to 0.97 at 10⁶: the tensions of path 1 last 4.1 times less than it predicts, the paths at
90° 4.7 times.

Beyond 10⁶ cycles the curves are straight lines that two torsions reach and no tension
(the longest failed at 9.4 × 10⁵ cycles): the eleven failures from 1.05 × 10⁶ to
1.01 × 10⁷ cycles are predicted 8 to 20 times too short by the four criteria calibrated on
`f` and `t` (median ratios 0.05 to 0.12). The lives of two tests fall outside a span:
Crossland's of the first test of path 3 (428 cycles measured) and Findley's of the run-out
of path 15: NaN, not counted.

*Checked* (on a workbook of the record's form): the columns read by their heads, the load
paths, the tests without a crack read as run-outs, the means and the phase; the lives of a
series built on Crossland's curves (repeated tensions, tests in phase and a quarter of a
cycle apart, fully reversed and with means) found again within 5 %, each criterion judging
the tests but those of its own two curves (Sines the fully reversed tensions, the others
the repeated ones); the workbook fetched from its second host where the first refuses it
(HTTP 403) or serves another file, checked by its SHA-256 sum and kept once there. On the
records of §315, whose series have no curve of repeated tension, the lives are those
reported there, row for row.

*Limits.* The stresses are taken as the record gives them, nominal and elastic: neither
the record nor the paper says at which radius of the wall the shear is given, the elastic
shear of the outer surface lying 8 % above the mean of a thin wall of these tubes. The
largest stresses of the tests stay below the yield (1689 MPa in tension, 1251 MPa in
shear, at most 0.86 and 0.99 of the yield stresses), but where the two combine at their
peaks the von Mises stress may reach 2170 MPa: a yield at the shortest lives is not seen by
the criteria. Each curve is one straight line over three to four decades, without a knee.
The surface as built and its pits enter through the curves of the same tubes, not through
the criteria (no defect size, no gradient). The frequencies of the tests are not given;
both stresses of a test are taken at one.
