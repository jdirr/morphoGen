# 318. Coupons of an additively manufactured alloy against the struts of its lattices (`validation.am_coupons`)

**The record.** FatigueData-AM2022 (Zhang & Xu 2023) gathers the fatigue tests of
additively manufactured alloys published until the end of 2022, read out of the figures,
tables and texts of their articles by programs and checked by hand: 1,610 S–N datasets
of 459 articles, 15,146 tests. Its workbook (figshare article 22337629, version 2, 7 MB;
the figshare record states no licence, the article that describes it is CC BY 4.0) is
fetched at run time, checked by figshare's MD5 sum and never shipped (`fetch`); it is read
without a spreadsheet library (`tests`): its sheet *S-N*, one row per test (the dataset,
the life, the stress amplitude, a flag of run-out), and its sheet *parameter*, one row per
dataset under two rows of heads read by their names (the article, the material, the
process, the direction of the specimen, the steps of the processing in one text, the type
of test, its temperature, environment, load ratio `R` and control, the specimen and its
`Kt`). The record gives each test by its stress amplitude and converts the largest
stresses that 35 % of its articles give, `σa = σmax (1 − R)/2`; `Test.maximum` gives back
`σmax = 2 σa/(1 − R)`, the stress in which tests at `R = 0.1` are compared.

The record is read as published, with these exceptions and caveats, each in the module.
It means to leave out architectured materials, and holds four studies of them in
Ti-6Al-4V melted by laser, left out (`EXCLUDED`): the gyroid-sheet scaffolds of Kelly et
al. (2021), whose fatigue its abstract reports in compression, recorded as uniaxial tests
of plain specimens; the coupons of Kelly et al. (2019) wrapped in 0.5 mm of diamond cells,
stressed over their outer section and, as all that study, pressed hot (the record gives
them no HIP); the lattices of Dallago et al. (2021) and the thin struts of Murchio et al.
(2021). An entry that an article does not state takes a default (a surface as built, no
heat treatment, a uniaxial test at 25 °C in air, `Kt = 1`): for the selection below, the
surfaces as built were checked in the articles of Le et al. (2020), Segurajauregi et al.
(2021) and Benedetti et al. (2018), the abstract of Bezuidenhout et al. (2020) and a figure
of Le et al. that shows Wycisk et al.'s (2014) and Greitemeier et al.'s (2017) coupons as
built; the articles of Xin et al. (2022), Macallister & Becker (2022), Bhandari & Gaur
(2022) and Lee et al. (2021) could not be read. The JSON form of the record gives the
stresses of one article twice as large as the workbook (doi:10.1016/j.cirp.2022.04.021,
`R = −1`); the two forms hold the same tests otherwise, and the workbook is read. Where
markers overlap in a figure, the record holds fewer tests than the article: 23 for the 29
coupons as built of Le et al. (2020), some of them loaded again after a run-out.

**The selection** (`select`). Ti-6Al-4V melted by laser on a powder bed, every treatment of
the surface `as-built`, no HIP, loaded along its axis (`uniaxial`, resonant machines
included), `R = 0.1`, plain, in air at room temperature: 138 tests of 10 studies, 14 of
them run-outs (193 tests of 12 studies without the exclusions); 121 of the coupons were
built upright.

**The strengths** (`strengths`). The tests of each study (its datasets together) and all of
them pooled are fitted in `σmax` by `fit_sn` (§313), the run-outs kept as right-censored
lives; the median and the characteristic (a survival of 95 % read with a confidence of
75 %) strengths at 10⁶ cycles:

| tests | count | run-outs | median `σmax` | characteristic `σmax` |
|---|---|---|---|---|
| each of the ten studies | 5 to 24 | 0 to 4 | 136 to 429 MPa | 96 to 364 MPa |
| pooled | 138 | 14 | 229 MPa | 108 MPa |

The pooled curve, of slope 4.0 and scatter 0.70 decade of life, is that of a coupon of any
of the studies: its scatter holds their differences. One study's tests all ended before
5 × 10⁴ cycles; its strength at 10⁶ is extrapolated.

**Against the struts** ([the case study](../../case_fatigue.md), §5). A reading `r` of a cycle
(the largest principal stress at its peak, Crossland's or Dang Van's equivalent stress
with the ratio 0.6 of the limits in torsion and in tension) grows in proportion to the
stresses of a cycle scaled together; that of a coupon's cycle, uniaxial from `0.1 σmax`
to `σmax`, is `r₁ σmax`, with `r₁` = 1, 0.282 and 0.325 for the three. A cell of severity
`s` (the 99th percentile of the reading over its struts at its yield stress, in units of
the alloy's yield stress `σY`, section 3 of the case) whose endurance at 10⁶ cycles is a fraction
`E` of its yield stress puts its hot spots at the reading `E s σY`, that of a coupon at
`σmax = E s σY / r₁`; and a coupon of strength `σc` predicts the cell's endurance

$$
E = \frac{r_1\, \sigma_c}{s\, \sigma_Y} .
$$

The endurance of the struts calibrated on the rhombic dodecahedron (`E` = 0.12) is that of
a coupon at `σmax` = 130 MPa by the largest principal stress, 130 MPa by Crossland's
criterion and 137 MPa by Dang Van's: 0.57 to 0.60 of the pooled median, 1.20 to 1.27 times
the characteristic strength. 90 to 92 % of the pooled coupons outlast 10⁶ cycles at that
stress, and the weakest study's median is 136 MPa. From the coupons alone:

| cell | tension: median coupon (characteristic; the studies) | Crossland | Dang Van | tests |
|---|---|---|---|---|
| cubic | 1.14 (0.54; 0.68 to 2.14) | 0.24 | 0.33 | no failure at 0.80 |
| diamond | 0.20 (0.09; 0.12 to 0.37) | 0.19 | 0.19 | below 0.20 |
| rhombic dodecahedron | 0.21 (0.10; 0.13 to 0.40) | 0.21 | 0.20 | 0.12 |

The median coupon puts the cells that bend at a fifth of their yield stress, the rhombic
dodecahedron at 1.7 times its tests, which by tension the coupons of every study
overestimate and the characteristic coupon underestimates, at 0.10. By tension the cubic cell stays above the 0.80
its tests survived with the median coupon and below it, on the safe side, with the
characteristic one; by the readings of shear it falls to a quarter or a third of its
yield stress, against its tests.

*Checked* (on a small workbook of the record's form): the columns read by the starts of
their heads under two rows of heads, the steps of the processing, a range of load ratios
read as unknown, a material named by a number, a test of a dataset of another kind and a
test without its dataset refused; the largest and the mean stresses of a test from its
amplitude; the selection by each of its criteria, and the exclusions by study or by
dataset; the strengths of synthetic coupons of two studies drawn from known lines of
Basquin with their run-outs, found again within 5 % (their slopes within 20 %), the pooled
strength between them, a study of two tests refused with its reason, half of the coupons
outlasting the median strength; the record fetched with its User-Agent, kept when its sum
matches, refused when it does not. On the record itself when the module was written: its
1,610 S–N datasets and 15,146 tests, as its paper gives them.

*Limits.* The surfaces, heat treatments and run-outs are those that the record gives, read
out of figures, and four of the articles could not be read to check them. A study's
coupons share one curve whatever their heat treatments, sizes and directions, and the
pooled curve lumps the differences between the studies into its scatter (no random effect
of the study). The lines of Basquin pass through the knee that some of the curves show
(the run-outs at 5 × 10⁷ cycles of Benedetti et al. 2018). The comparison sets the struts
against the coupons by one number per reading: it cannot separate the thinness, the
direction of building and the nodes of the struts from the reading of the field and from
the alloys of the studies, and the coupons, cycled in tension, say nothing of the cycles in
compression that part the readings on the cubic cell.
