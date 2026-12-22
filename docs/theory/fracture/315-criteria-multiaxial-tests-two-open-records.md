# 315. The criteria against multiaxial tests of two open records (`validation.multiaxial_fatigue`)

**The records.** The benchmark of COST Action CA23109 (FABER, working group 4.3:
Morettini, Chiocca & Janssens 2026, Zenodo record 23083493, CC BY 4.0): twelve workbooks,
one per material, of 723 tests from their sources, each with the means and amplitudes of
its axial stress, its second normal stress (the hoop stress of an internal pressure) and
its torsion, their phases and frequencies, its life and whether it ran out, its
specimen, plain or notched (`cost_tests`). And the tension–torsion tests compiled by Chen
et al. (2024, Materials Cloud, version 2, CC BY 4.0): 253 under stress control in 8
materials, each a path sampled over its cycle with its life (`chen_tests`). Both are
fetched at run time and checked by the MD5 sums their records publish.

The records were read as published, with these exceptions, each in the module: the
lives and years that a fill of the spreadsheet incremented row after row (one series,
one life); five tests of CX18 at the end of a series of 30NCD16 (moved to CX18, once);
Gough's tests in the workbook of GGG60, whose amplitudes near 550 MPa do not hold
together with the summary's limits of a nodular cast iron (275 and 249 MPa: left out);
Janssens' tests of 316L named non-proportional and recorded in phase (left out); 44
paths of 6082-T6 missing from Chen's archive; the paths of the work roll steel in pure
tension and torsion, triangles that peak at π/2 times the amplitudes their names give,
and one path of 2198-T8 at 327 MPa named 275 (left out of the lives).

**Fatigue limits** (`limit_errors`). A series whose tests all ran out at one life holds
combinations at the fatigue limit; it is calibrated on its own fully reversed tension (or
bending) and torsion, or failing those on its workbook's summary for the same
publication. Ten series in seven materials remain, 107 tests besides those that
calibrate them: 25CrMo4 (Troost et al. 1987, internal pressure with phases), 30NCD16
(Froustey & Lasserre 1989; Lasserre & Froustey 1992), CX18 (1992), 34Cr4 (Heidenreich et
al. 1984; Zenner et al. 1983; Heidenreich 1983), the hard steel of Nishihara & Kawamoto
(1945), S65A (Bomas et al. 2010) and Ti-6Al-4V (Delahay & Palin-Luc 2006). The error
index of a criterion is `I = σ_eq / limit − 1` (Papadopoulos et al. 1997): 0 when it
sees the test at its limit, negative on the unsafe side. None of the series has a
repeated tension, so Sines' criterion is not judged. The mean and the standard deviation
of `I`:

| tests | Crossland | Dang Van | Findley | Matake |
|---|---|---|---|---|
| proportional (43) | −4.6 ± 9.0 % | +3.1 ± 8.8 % | +8.1 ± 9.6 % | +6.9 ± 10.2 % |
| non-proportional (51) | −13.7 ± 12.8 % | −6.6 ± 14.3 % | +8.0 ± 13.9 % | +6.9 ± 17.6 % |
| a mean stress (13) | −22.7 ± 13.6 % | −11.7 ± 9.9 % | −4.2 ± 9.1 % | −11.7 ± 9.9 % |
| Nishihara & Kawamoto (10) | −4.0 ± 5.6 % | −2.8 ± 6.4 % | +2.5 ± 3.5 % | +2.3 ± 6.7 % |

On the classic hard steel the four criteria are within a few per cent, as the
comparative studies found them. Out of phase, the criteria of the deviator's amplitude
(the smallest hypersphere of §85) lose about a tenth on the unsafe side: Crossland down
to −30 % on 30NCD16 at a quarter of a cycle, where the hypersphere's amplitude falls to
the larger of `σ_a/sqrt(3)` and `τ_a`; Findley stays on the safe side.

**Finite lives** (`life_ratios`). Each series of finite lives is calibrated on the median
S–N curves of its own fully reversed tensions and torsions, fitted with their run-outs
(§313); each criterion in finite life (§314) predicts the lives of its other tests, in
cycles of their slowest component. Three alloys of Chen's archive have both curves and
multiaxial tests (2024-T3, 2198-T8 and 7075-T651); 42CrMo4 of the COST record (Benedetti
et al. 2022) has tests with a mean stress. The median of the predicted over the measured
lives of the failures, and the share within a factor 2:

| tests | Crossland | Dang Van | Findley | Matake |
|---|---|---|---|---|
| proportional | 0.82 (75 %, 12) | 0.66 (71 %, 14) | 0.66 (80 %, 15) | 0.66 (87 %, 15) |
| non-proportional | 2.85 (26 %, 27) | 4.41 (20 %, 40) | 1.03 (75 %, 40) | 0.78 (50 %, 40) |
| a mean torsion beyond the yield | 335 (0 %, 9) | 335 (0 %, 9) | 0.07 (0 %, 9) | 321 (0 %, 9) |

Findley's critical plane predicts the non-proportional lives of the aluminium alloys
(median 1.03, 97 % within a factor 3), the criteria of the invariants overestimate them
three to four times: the hypersphere that halves the amplitude of a cycle out of phase
lets them last too long. The tests of 42CrMo4 under a mean torsion of 300 to 370 MPa
with amplitudes of 250 to 300 MPa pass the shear yield: none of the criteria, which judge
an elastic shakedown, holds there (the criteria of the invariants ignore a mean shear,
Findley's normal stress overweights it). Under Crossland's and Dang Van's limits of the
ratio, 7075-T651 (whose torsion curve is the steeper, `t/f` falling from 0.95 at 10³
cycles to 0.43 at 10⁷) has lives outside their span: NaN, not counted.

*Checked* (on small files of the records' forms): the columns read by their heads, the
fills of the spreadsheet, the moved rows read once, the series left out, a byte-order
mark, a path missing and a name a digit short; the common period of two frequencies; a
series built at Crossland's limit found at `I = 0` within `2e-3`, with its own tests or
its summary's limits; the lives of a series built on Crossland's curves found again
within 5 %; the records fetched and checked by their sums.

*Limits.* The stresses are the nominal ones of the plain specimens (the notched series
are left to the critical distances); bending is taken as its surface stress, without its gradient. The fatigue
limits of the summaries are trusted for the four series that lack their own tests. Chen's
lives are counted per path, which the archive gives as one cycle.
