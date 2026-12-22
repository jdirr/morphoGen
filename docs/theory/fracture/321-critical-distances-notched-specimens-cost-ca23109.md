# 321. Critical distances against the notched specimens of COST CA23109 (`validation.notched_fatigue`)

**The specimens.** The benchmark of COST CA23109 (§315) holds 466 tests of notched
specimens, without their notches' dimensions. Those of seven publications, read from their
drawings (`SPECIMENS`; outer diameter `D`, net diameter at the root `d`, opening angle `2α`,
root radius `ρ` as measured where the papers measured it, mm), are round bars with a
circumferential notch or flat plates with a notch, a cutout or a hole:

| material, publication | family of the record | `D` | `d` | `2α` | `ρ` | tests |
|---|---|---|---|---|---|---|
| 42CrMo4+QT, Santus et al. 2018 | sharp, tension | 20 | 14 | 90° | 0.21 | 14 |
| 42CrMo4+QT, Benedetti et al. 2022 | sharp, tension | 20 | 14 | 60° | 0.120 | 14 |
| | sharp, torsion | 30 | 22.5 | 60° | 0.157 | 9 |
| EN-GJS-600-3, Pedranz et al. 2023 | sharp, tension, `R = -1` (c) | 20 | 14 | 60° | 0.30 | 12 |
| | sharp, tension, `R = 0.1` (i) | 20 | 14 | 90° | 0.22 | 24 |
| | sharp, torsion (d) | 18.6 | 14 | 60° | 0.23 | 16 |
| | sharp, tension–torsion (e) | 20 | 14 | 60° | 0.23 | 33 |
| | blunt, tension (f), torsion (g), tension–torsion (h) | 20, 18.6, 20 | 14 | 60° | 1 | 21, 23, 48 |
| Ti-6Al-4V, Meneghetti et al. 2018 | sharp, tension and torsion | 25 | 13 | 90° | 0.1 | 6, 10 |
| | sharp, bending, torsion, both | 24 | 12 | 90° | 0.1 | 5, 3, 8 |
| | blunt (a U-notch), bending, torsion, both | 24 | 12 | 0° | 4 | 4, 4, 6 |
| En3B, Susmel & Taylor 2008 | tension–torsion; torsion (TSN) | 8 | 5 | 60° | 0.2 | 24; 9 |
| | tension–torsion | 8 | 5 | 60° | 1.25 | 27 |
| | tension–torsion (a groove) | 8 | 5 | – | 4 | 30 |
| En3B, Susmel & Taylor 2007 | plates 25 × 6, an edge V-notch 4 deep | | | 60° | 0.12 | 27 |
| | an edge U-notch 5 deep; holes of 8 and 3.5 | | | 0° | 1.5; 4, 1.75 | 15; 16, 16 |
| AISI 316L wrought, Braun et al. 2024 | plates 14 × 4, an edge notch 4 deep, a cutout of 30 opposite | | | 135°; 0° | 0.05; 2 | 22; 20 |

The record keeps Pedranz et al.'s two sharp notches in tension in one family; their tables
tell them apart by the load ratio, as `specimen_of` does. Braun et al.'s notched tests in
the record are those of their wrought plates (their tables of stress ranges, halved); the
plain bars of the record (a round hourglass of 4 mm) give the wrought steel's plain limit of
the record's summary. The stresses are those of the record: nominal over the net section of
round bars (`σ_n = 4 F / (π d²)`, `32 M / (π d³)` in bending, `τ_n = 16 T / (π d³)`; the
record's torques and diameters give them again) and of Braun et al.'s plates (6 × 4 mm),
over the gross width of Susmel & Taylor's (25 mm, as their paper gives them). The elastic
constants are those of each publication, or of the record's summary (`ELASTIC`).

**The fields** (`notch_field`). A tension and a torsion of a round bar are each a problem of
its meridian: the half `z >= 0`, the plane of the notch a plane of symmetry (`u_z = 0` in
tension, `u_θ = 0` in torsion), the far end `2 D` away loaded by the stresses of the
unnotched bar, `u_r` and `u_θ` zero on the axis; the strains `ε_rr`, `ε_zz`, `ε_θθ = u_r /
r`, `γ_rz` of `(u_r, u_z)`, or `γ_rθ = ∂u_θ/∂r - u_θ / r` and `γ_zθ` of `u_θ`, on 9-node
quadrilaterals integrated by Gauss' rule of 3 × 3 points weighted by `2 π r`. Bending is the
first harmonic of the meridian, `u_r = U cos θ`, `u_z = W cos θ`, `u_θ = V sin θ`, the
strains `ε_θθ = (U + V) / r`, `γ_rθ = V_r - (U + V) / r`, `γ_zθ = V_z - W / r` and the
others as in tension, weighted by `π r`, the far end loaded by the linear stress of the
unnotched bar; on the axis `W = 0` and `U + V = 0` (the displacement single-valued), and
`U = 0` at the centre of the plane of the notch. A plate is read in its plane in plane
stress, the plane of the notch a plane of symmetry, its far end loaded by a uniform stress
(the plate free to turn) or held in a grip that does not turn; a central hole is the quarter
of the plate whose outer edge is the other plane of symmetry, a cutout the arc of the other
edge, and a plate notched alike on both edges the half whose other edge is a plane of
symmetry (`symmetric_axis`). The mesh (`meridian_mesh`) is a transfinite interpolation of
the surface (the arc of
the root, the flank, the outer surface: steps from a fortieth of `ρ` growing by 12 %, a node
on each turn of the surface and at the end of a cutout), the plane of the notch graded alike
towards the root, the other edge and the far end. Its rows are straight, at the heights of
the nodes of the surface for V-notches, so that the elements at the root are squares of the
first step; where the flanks run across the bar (U-notches) a row starts on the other edge
higher by half the arc length that the surface has gone beyond its height. Along the
bisector the stresses are read in the first row of elements; the mean over the ball about
the root of a round bar integrates the meridian (8 × 8 points per element) and the arc of
each circle about the axis inside the ball, `|θ| <= arccos((r² + r_0² + z² - R²) / (2 r
r_0))`, by Gauss' rule of 24 points, the components turned to the frame of the root.

The stress concentration factors found again (theirs in brackets):

| specimens | tension | torsion | bending |
|---|---|---|---|
| Santus et al., sharp | 5.55 | 2.62 | |
| Meneghetti et al., sharp, `d = 13` | 7.83 (7.76) | 3.27 (3.26) | |
| Meneghetti et al., sharp, `d = 12` | | 3.19 (3.19) | 5.85 (5.85) |
| Meneghetti et al., blunt, `d = 12` | | 1.21 (1.21) | 1.39 (1.39) |
| Susmel & Taylor 2008, 0.2; 1.25; 4 mm | 3.79 (3.8); 1.78 (1.8); 1.27 (1.3) | 2.04 (2.0); 1.27 (1.3); 1.10 (1.1) | |
| Susmel & Taylor 2007, V; U; holes of 8 and 3.5 (gross) | 16.1 (16.2); 6.11 (6.1); 3.44 (3.4); 3.07 (3.1) | | |
| Braun et al., V; U (net) | 5.01 (5.75); 1.65 (1.87) | | |
| the same notches on both edges, V; U (net) | 5.77 (5.75); 1.87 (1.87) | | |

Susmel & Taylor's plates are found with their ends free to turn (held in grips that do not
turn: 15.5 and 5.7 for their notches). Braun et al.'s factors are not those of the plates
they tested, whose notch faces a cutout as deep, but those of a plate of the same width
notched alike on both edges (`symmetric_axis`: 5.77 and 1.87 here, whatever holds its ends;
an independent solve, scikit-fem on quadratic triangles of a mesh of its own, gives 5.772
and 1.874); the paper does not describe its model. The plates tested give 13 and 12 % less
with their ends free to turn, and 13 and 16 % more held at their ends in grips that do not
turn (6.48 and 2.16; 7.0 and 2.36 with 30 mm in each grip): the cutout centres the net
section on the plate's axis, but the sections beside the notch, narrowed by the cutout
alone, lie off it, so that grips that do not turn bend the notch open. The lives of the
U-notched plates side with ends free to turn (below), as the plates are read.

**Published lengths found again.** From Santus et al.'s fatigue limits at 10⁷ cycles (P50,
amplitudes: plain 390 and 337 MPa, blunt 163 and 119, sharp 87.5 and 80.5 at `R = -1` and
0.1) the inverse search finds, in the fields solved here (`santus_lengths`, mm):

| `R` | notch | `K_t` | line | point | volume | theirs (line, point) | El Haddad |
|---|---|---|---|---|---|---|---|
| −1 | sharp | 5.547 | 0.0271 | 0.0503 | 0.0407 | 0.0273, 0.0505 | 0.0433 |
| −1 | blunt | 2.838 | 0.0955 | 0.1799 | 0.1476 | 0.0970, 0.1836 | 0.0433 |
| 0.1 | sharp | 5.547 | 0.0370 | 0.0671 | 0.0532 | 0.0367, 0.0671 | 0.0363 |
| 0.1 | blunt | 2.838 | 0.0010 | 0.0020 | 0.0017 | 0.0078, 0.0063 | 0.0363 |

Within 1 % of theirs for the sharp notch, 2 % for the blunt one at `R = -1`. At `R = 0.1`
the blunt notch's fatigue factor, `337 / 119 = 2.832`, lies within 0.2 % of its `K_t`: the
length is then the small difference of two close numbers, theirs and these both near zero;
Santus et al. found the sharp notch the one that gives a robust length. The volume method's
lengths of the sharp notch lie within 6 % of El Haddad's at `R = -1`. From the plain and
V-notched curves of Susmel & Taylor (`PUBLISHED`), the lengths of the point method follow
their power laws: for the plates 2.91 and 0.466 mm at 10⁴ and 2 × 10⁶ cycles at `R = -1`
(theirs, `67.4 N^-0.342`: 2.89 and 0.472), 1.08 and 0.423 mm at `R = 0.1` (`6.9 N^-0.193`:
1.17 and 0.420); for the bars an exponent of −0.571 (theirs −0.565).

**The lengths in finite life** (`calibrate`, the point method). At thirteen lives over those
that the failures of both series reach (or that the published curves span), the median S–N
curves (§313, the run-outs kept) give the strengths; the lengths:

* 42CrMo4+QT, Santus et al. (plain and sharp in tension): 0.148 mm at 4.0 × 10⁵ cycles,
  0.122 at 10⁶, 0.099 at 2.6 × 10⁶, the plain strength 416 to 347 MPa.
* 42CrMo4+QT, Benedetti et al.: in tension 0.155 mm at 1.3 × 10⁵ cycles to 0.076 at 1.3 ×
  10⁶; in torsion 1.07 mm at 6.3 × 10⁵ to 0.49 at 2.7 × 10⁶, nearly ten times the length of
  tension at their common life: the sharp notch, of `K_t` 3.7 in torsion, lowers the torsion
  strength by a factor 1.5 only (225 MPa nominal against 330 MPa plain for 1.5 to 2.7 × 10⁶
  cycles), as Benedetti et al. found the control radius of mode III far larger than that of
  mode I.
* EN-GJS-600-3 (two notches, sharp and blunt, no plain series in the record): in tension
  0.201 to 0.204 mm and the intrinsic strength 402 to 287 MPa from 2.6 × 10⁵ to 3.7 × 10⁶
  cycles (311 MPa at 2 × 10⁶, twice the plain limit of 156 MPa that the record's summary
  gives: the plain bars fail from the shrinkage pores of the thick casting); in torsion
  0.340 to 0.362 mm and 366 to 299 MPa from 7.8 × 10⁴ to 9.5 × 10⁵ cycles.
* Ti-6Al-4V (the plain curves of Meneghetti et al.'s Table 3, 507 MPa of slope 50 in
  tension and 447 MPa of slope 22 in torsion at 2 × 10⁶ cycles, the record holding six of
  their plain tests in tension, all within 28 MPa; the sharp notch of `d = 13`): 0.128 to
  0.081 mm in tension from 5 × 10³ to 5.7 × 10⁵ cycles, 0.246 to 0.130 mm in torsion.
* En3B (Susmel & Taylor's curves): the bars 0.570, 0.206 and 0.041 mm at 10⁴, 10⁵ and 10⁶
  cycles in tension, 0.353 to 0.113 mm in torsion; the plates as above.
* AISI 316L (plain bars and V-notched plates at `R = 0`): 0.110 to 0.088 mm from 7.0 × 10⁴
  to 1.0 × 10⁶ cycles.

**The lives** (`notched_life_ratios`). Each criterion in finite life (§314) is calibrated on
the plain curves, or on the intrinsic strengths of two notches (Basquin's line through them,
slopes 7.9 and 12.4 for the cast iron); the history read is `σ_n(t) A + τ_n(t) T`, `A` and
`T` the tensors that the point reads under a unit nominal tension (or bending) and torsion
of the test's bar, at the length of tension for both loads (`"mode I"`), of each mode for
its own load (`"modes"`), or none, at the root (`"root"`). The utilization of the criterion
at a life `N` of the stresses read at `L(N)` grows with `N` (the limits fall, the reading
nears the root): the life is its one root, found by Brent's method on `log N` for each test.
The plates, tested in tension alone, are judged by the plain curve of their own load ratio
(`"uniaxial"`): the life at which the opening stress read is the plain strength. The tests
that gave the curves or the lengths are not counted. Of the cast iron, the median of the
predicted over the measured lives of the failures and the share within a factor 2 (mode I):

| tests (failures) | Crossland | Dang Van | Findley | Matake |
|---|---|---|---|---|
| sharp, in phase (17) | 1.01 · 71 % | 0.54 · 59 % | 1.02 · 71 % | 1.02 · 71 % |
| blunt, in phase (16) | 1.28 · 69 % | 0.94 · 69 % | 1.09 · 73 % | 1.11 · 69 % |
| sharp, a quarter of a cycle apart (11) | 0.23 · 9 % | 0.79 · 73 % | 0.11 · 0 % | 0.06 · 0 % |
| blunt, 90° and 45° apart (26) | 1.33 · 61 % | 2.20 · 42 % | 0.40 · 27 % | 0.30 · 19 % |
| sharp at 90°, tension at `R = 0.1` (20) | 1.27 · 100 % | 0.44 · 45 % | 0.57 · 70 % | 1.33 · 85 % |
| blunt, tension at `R = 0.5` (8) | 1.21 · 100 % | 0.44 · 0 % | 0.17 · 0 % | 1.30 · 100 % |
| blunt, torsion at `R = 0.1` (8) | 274 (5), 3 beyond | 274 (5), 3 beyond | 0.64 · 62 % | 255 (5), 3 beyond |
| all (103) | 1.20 · 66 % | 0.74 · 48 % | 0.55 · 47 % | 1.11 · 52 % |
| all, read at the root | 0.25 · 17 % | 0.19 · 15 % | 0.07 · 5 % | 0.06 · 17 % |

Read at the length, the tests in phase, sharp and blunt, are found again at medians of 1.01
to 1.28 by Crossland, Findley and Matake; read at the root, every criterion predicts lives 4
to 17 times too short in the median, those of the sharp notches 20 to 300 times. A mean
tension is followed by Crossland and Matake; a mean shear by Findley alone (0.64, and 1.03
at the length of torsion), the criteria of the invariants and Matake's plane in torsion
ignoring it: they let the torsions at `R = 0.1` last 250 to 700 times too long, or beyond
the lives searched, the torsion curve of the cast iron being flat. Out of phase the cast
iron lasts longer than the critical planes predict, nine and eighteen times on the sharp
notch (Findley, Matake): Pedranz et al. found its strength raised by the phase and wrote it
into their criterion as a factor that these criteria lack. The length of each mode for its
own load (`"modes"`) raises the medians of all the tests (Crossland 1.42, Dang Van 1.01,
Findley 0.65, Matake 1.31) and gives Findley's torsions at `R = 0.1` at 1.03. With the line
method (lengths 0.14 mm in tension, 0.25 to 0.27 mm in torsion) the medians are 1.12, 0.66,
0.51 and 1.06.

Of the steel 42CrMo4+QT (Benedetti et al.), the sharp notch in torsion read at the length of
tension predicts the eight failures to last less than 1.3 × 10⁴ cycles, a tenth of the
shortest life of the series and beyond the lives searched: one length for both modes does
not hold for it. Of En3B (Susmel & Taylor 2008), on the contrary, the torsions of the sharp
notch read at the length of tension are found at a median of 0.96 by all four criteria (44 %
within a factor 2, 78 % within 3), as Susmel & Taylor found that one length of tension
serves torsion; the tests of tension and torsion at `R = -1` and 0 are predicted too short,
the more so as the notch is blunt: 0.46 to 0.48 (Crossland, Matake) on the 0.2 mm notch,
0.23 to 0.26 on that of 1.25 mm, 0.14 to 0.27 on the groove of 4 mm, Dang Van lower still
(0.10 to 0.26); read at the root, 0.02 to 0.04. Susmel & Taylor's plates are predicted at a
median of 0.39 (38 % within a factor 2, 66 % within 3: the U-notch and the hole of 3.5 mm at
0.58 and 0.64 in fully reversed tension, the hole of 8 mm at 0.37, the tests at `R = 0.1` at
0.31 to 0.42), their own point method having erred on the safe side alike; at the root, 0.04
in the median and most of them beyond the lives searched. Braun et al.'s U-notched plates of
316L at `R = 0`, of a stress concentration of 1.65 only, are predicted at a median of 2.64
read at the length (3.82 by the line method) and 1.01 read at the root (46 % within a factor
2). Read in the plate of the paper's factors, notched on both edges, they come out at 0.37
and 0.09; held at their ends in grips that do not turn, at 0.05 and 0.02, most of them
shorter than the lives searched at the root.

The plain curve of Ti-6Al-4V is nearly flat (a slope of 50 in tension), so that a tenth on
the stress read is a factor 100 on the life: its lives are mostly predicted shorter than a
tenth of the series' shortest. Its strengths at 2 × 10⁶ cycles (the nominal amplitude that
the point reads as the plain strength at the length of that life) set against those of the
paper's Table 3 (the median of each series, its ranges halved):

| notch, load | read at `L_I` | at `L_III` | at the root | measured |
|---|---|---|---|---|
| sharp `d = 12`, bending | 156 (−7 %) | | 87 (−48 %) | 168 |
| sharp `d = 12`, torsion | 191 (−33 %) | 216 (−25 %) | 140 (−51 %) | 287 |
| blunt `d = 12`, bending | 375 (−26 %) | | 366 (−28 %) | 506 |
| blunt `d = 12`, torsion | 375 (−2 %) | 379 (−2 %) | 369 (−4 %) | 385 |
| sharp `d = 13`, torsion | 186 (−17 %) | 210 (−7 %) | 137 (−39 %) | 226 |

The sharp notch in bending is found within 7 % at the length of tension and the blunt one in
torsion within 2 %; the blunt notch in bending carries the plain limit in tension itself,
507 MPa, which no length of a notch of `K_t` 1.39 reads.

*Checked.* The mesh's volume is that of the half bar, `π ∫ r² dz` (`1e-6`); the axial force,
the torque and the bending moment that the stresses of the net section carry are the nominal
ones (`1e-4`), and the force across a plate's net width; the peaks change by less than
`5e-4` on a mesh twice as fine; three diameters from the notch the stress is the nominal
stress of the outer section (`1e-3`, Saint-Venant's decay); the mean over a ball lies
between the nominal stress and the peak, and below the point's reading at the same reach.
The stress concentration factors of the papers above within 1 % (Meneghetti et al.),
4 % (Susmel & Taylor 2008) and 1.5 % (2007), and Braun et al.'s within 0.5 % on the plate
notched alike on both edges (held or free, the force across its net width the nominal one);
along the bisector a length beyond the ligament reads as the longest that it holds, the
mean of the line method across the whole of Braun et al.'s ligament the nominal stress;
Santus et al.'s lengths of the sharp notch
within 2 % and of the blunt one at `R = -1` within 2.5 %; El Haddad's length of their
threshold; Susmel & Taylor's power laws within 2 % at 10⁴ and 2 × 10⁶ cycles and their
exponent within 0.015. A synthetic series of the cast iron's specimens, its four calibrating
families built on intrinsic curves read at 0.2 mm with scattered lives, and tests of tension
and torsion in phase on the multiaxial notch whose lives Crossland gives at that length: the
lengths found within 5 %, the intrinsic strengths within 2 %, the lives within 2 % at the
length of mode I and of the modes, and lives at the root shorter than a third of them; a
synthetic series of U-notched plates whose lives the plain curve gives at the length of the
published V-notch, found again within `1e-4`. The two sharp notches of the cast iron told
apart by their load ratio; a groove whose arc meets the outer surface.

*Limits.* The dimensions are the nominal ones of the drawings, with the radii measured where
the papers give them; the stresses are the record's nominal ones and the fields elastic, so
that the yield at the roots of the sharp notches at short lives (the cast iron yields at 363
MPa) is not seen. The lengths in finite life are found over the lives that the failures of
both series reach (or that the published curves span) and held beyond them; the intrinsic
strengths of the cast iron are those of the point method, other methods giving others. One
curve per load is a straight line, and where the record lacks a calibrating series, it is
the paper's median curve (Ti-6Al-4V's plain curves, En3B's plain and V-notched ones). The
notched lives of Ti-6Al-4V in the record are those of the initiation of a crack (its
potential drop), its plain ones those of failure. The plates are read in plane stress, Braun
et al.'s with their ends free to turn (their paper's factors, 15 and 13 % higher, are those
of a plate notched on both edges). Along the bisector a length whose reach (`L / 2`, `2 L`)
the ligament does not hold reads as the longest that it holds. The volume method reads
round bars only.
