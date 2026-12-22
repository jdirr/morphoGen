# 237. The World-Wide Failure Exercise: its laminae, laminates and cases, and the envelopes of failure (`laminates.wwfe`)

The World-Wide Failure Exercise (WWFE-I) set nineteen theories of the failure of
fibre-reinforced laminates against one another. Its organizers gave every participant the same
data: four unidirectional laminae, six laminates and fourteen cases of loading (Soden,
Hinton & Kaddour 1998). Then they set the predictions against the tests of tubes under
combined loads (Hinton, Kaddour & Soden 2002). `laminates.wwfe` holds the data of the
exercise and traces the envelopes of morphoGen's criteria (§229) for its cases.

**The laminae** (Soden et al. 1998, Table 1) are in the catalog of plies (§229):

| Ply of the catalog | Lamina | `V_f` | `E1`, `E2`, `G12` (GPa) | `ν12` | `Xt`, `Xc`, `Yt`, `Yc`, `S` (MPa) | `α1`, `α2` (10⁻⁶/°C) | Stress-free (°C) |
|---|---|---|---|---|---|---|---|
| `as4_3501_6` | AS4/3501-6 (prepreg) | 0.60 | 126, 11, 6.6 | 0.28 | 1950, 1480, 48, 200, 79 | −1, 26 | 177 |
| `t300_914c` | T300/BSL914C | 0.60 | 138, 11, 5.5 | 0.28 | 1500, 900, 27, 200, 80 | −1, 26 | 120 |
| `e_glass_ly556` | E-glass/LY556 | 0.62 | 53.48, 17.7, 5.83 | 0.278 | 1140, 570, 35, 114, 72 | 8.6, 26.4 | 120 |
| `e_glass_my750` | E-glass/MY750 | 0.60 | 45.6, 16.2, 5.83 | 0.278 | 1280, 800, 40, 145, 73 | 8.6, 26.4 | 120 |

The shear moduli, and `E1` of AS4/3501-6, are the initial moduli of curves that the paper
gives for the nonlinear laminae. The linear theory of the library holds them constant. The
paper gives no densities, so the catalog takes those of the fibres and the epoxies of the
library at the fibre fractions of the table. The plies are as thick as those of the
laminates of the exercise.

**The laminates** (section 3 of the paper; `LAMINATES`), each balanced and symmetric:

| Name | Lamina | Stacking | Thickness |
|---|---|---|---|
| `ud_e_glass_ly556`, `ud_t300_914c`, `ud_e_glass_my750` | each | `0` | 1 mm |
| `90_30` | E-glass/LY556 | `(90/±30)s`, the ±30° plies 82.8 % of it | 2 mm |
| `quasi_isotropic` | AS4/3501-6 | `(90/±45/0)s`, eight plies of 0.1375 mm | 1.1 mm |
| `55` | E-glass/MY750 | `(±55)s` | 1 mm |
| `cross_ply` | E-glass/MY750 | `(0/90)s` | 1.04 mm |
| `45` | E-glass/MY750 | `(±45)s` | 1 mm |

**The cases** (Table 11 of the paper; `CASES`): envelopes in the planes `σy–σx`
(cases 3, 4, 6 and 9), `σx–τxy` (2, 5) and `σy–τxy` (1), and loadings at a fixed ratio
`σy : σx` (7 and 10 at 0 : 1, 8 and 11 at 2 : 1, 12 at 0 : 1, 13 at 1 : 1, 14 at 1 : −1),
whose stress–strain curves the participants predicted. The stresses are those of the
laminate: its resultants over its thickness.

**The envelope.** Along a direction `θ` of a plane of stresses, `(σ_a, σ_b) = (sin θ,
cos θ)`, the laminate is loaded by the resultants `N = h σ`, `h` its thickness. The load
factor `λ` of its first ply failure, or of its last (the plies discounted as they fail,
§229), puts the envelope at `λ (sin θ, cos θ)`. A direction that never fails gives an
infinite radius. The residual stresses of the cure come in through `temperature`.
`cooling` gives the change from the stress-free temperature of the lamina to 20 °C (a
room temperature, which the paper does not state): −157 °C for AS4/3501-6, −100 °C for the
others. A lamina alone is free to shrink, so it holds no residual stress; in the cross-ply,
cooling stretches the 90° plies across their fibres, so they crack sooner.

**Against the experiments.** The paper prints the measured strengths of the cases by which
it ranked the theories (its Tables C1 to C3): 46 final failures, and 9 initial ones (the
first cracks, or the weepage of the unlined tubes). They are `TESTS`. `scores` predicts each
along its own stresses, the final failure by the last ply to fail and the initial one by the
first, and divides the prediction by the measurement, as the exercise did. The shares of
the cases predicted within 10 % and within 50 %:

| Criterion | Final, ±10 % | Final, ±50 % | Initial, ±50 % | Initial, ±50 %, cured |
|---|---|---|---|---|
| maximum stress | 0.39 | 0.83 | 0.67 | 0.11 |
| Tsai-Hill | 0.41 | 0.89 | 0.56 | 0.11 |
| Tsai-Wu | 0.46 | 0.83 | 0.56 | 0.11 |
| Hashin | 0.33 | 0.83 | 0.56 | 0.11 |

(No initial failure is predicted within 10 % by any of them.)

The theories of the exercise (the paper's Tables C1 to C3; grade A within 10 %, B within
50 %) can be scored on the same 46 final failures. Those that predicted all of them place
14 to 24 within 10 % and 29 to 42 within 50 %:
- Puck: 23 and 42;
- Tsai: 19 and 41, or 24 and 41 as revised in the second part of the exercise;
- Zinoviev: 21 and 39.

Tsai-Wu of the library, linear with its plies discounted, places 21 and 38, in the middle
of the exercise. Its theories place 0 to 8 of the 9 initial failures within 50 % (Puck 3,
Tsai 3, Zinoviev 6); the library places 5 or 6, and 1 with the residual stresses of the
cure. The paper concludes that a designer can expect ±50 % at best for initial failure and
for most final failures. It recommends Puck, Zinoviev or the revised Tsai for final
failure, and Puck for initial failure.

By Tsai-Wu, case by case:
- **The laminae** (cases 1 to 3): their uniaxial strengths are the data, so every
  criterion passes through them. Tsai-Wu predicts their combined loads within 4 %, except
  the rise of the shear strength of T300/BSL914C under longitudinal tension (0.71 and
  0.83), which the paper doubts too.
- **The laminates under in-plane loads** (cases 4 to 8): they scatter on both sides of the
  measurements, from 0.52 to 1.89. The biaxial compression of the quasi-isotropic tube
  goes up to 4.03; the paper says the buckling of the tubes lowered their compressions.
  The tension of the quasi-isotropic laminate, uniaxial and biaxial, comes within 11 %
  (cases 6 to 8).
- **The ±55° tubes** (cases 9 to 11): as soon as their matrix cracks, a linear theory
  discounts both plies together. They then carry a load only along the netting ratio
  σy : σx = 2 : 1, where the fibres alone can (case 11, 1.16; the needle of the envelope
  in the figure). The tubes themselves reach 600 to 940 MPa of hoop stress at other ratios
  (case 10, 0.31; case 9 at 3.3 : 1, 0.18), their matrix softening without letting go and
  their fibres turning towards the load. That is what the nonlinear theories of the
  exercise model, and a linear one cannot.
- **The initial failures** come at about half the measured stresses (0.24 to 0.68), the
  ±45° laminate excepted (1.47). With the residual stresses of the cure they come lower
  still. The tests detected cracks by changes of slope and by weepage, later than the
  first crack of a theory.

**The tests themselves.** Soden, Hinton & Kaddour (2002) tabulate the tests behind the
envelopes of cases 1 to 6 and 9: 294 of them, `EXPERIMENTS`, each with its table and row.
Each gives the stresses of a tube at one of three events:
- its final failure (265 tests);
- the leakage of an unlined ±55° tube, by weeping or jetting of oil (22);
- the changes of slope of the quasi-isotropic tubes (7), which only the paper's Fig. 10
  marks, read from it within 10 MPa.

They are as printed, except where the paper contradicts itself:
- rows 1.10 to 1.14 of Table 2, printed negative, are tensions, as its text and its Fig. 2
  have them;
- the mislabelled columns of Table 2 and of the second set of Table 9 are read by their
  words;
- Table 3 is in the axes of its tubes, whose hoop stress is the `σx` of the lamina.

Row 17 of Table 6a stays as printed (605 and 0 MPa), though both papers plot it at
`σx` ≈ 60 MPa. The thick tubes of Table 6c give the stresses at their inner surface, and
the biaxial compressions of cases 4 and 6 buckled, the paper says.

Most ranking strengths are single tests of these tables, within 1 MPa; some are the means of
a few (cases 4, 5 and 9). Others are not tests:
- **The strengths given to the participants:** 35 and −114 MPa across the fibres and
  72 MPa of shear in case 1 (its tests: 40, −132 to −142 and 61 MPa), −900 MPa along the
  fibres in case 2 (−736 to −939 MPa). Nine of the 46 final failures of the ranking are
  such strengths of the laminae, which every criterion meets exactly.
- **Case 6:** its −349 MPa of hoop stress is the mean of the axial compressions of its
  96 mm tubes; its two hoop compressions failed at −404 and −329 MPa.
- **Case 8:** its final 808 MPa is the last reading of the gauges; its two tubes broke at
  857 and 847 MPa (the paper's Table 9).

`scores(criterion, tests=EXPERIMENTS)` predicts each test as it predicts the ranking cases,
the leakages by the first ply failure. The shares within 10 % and 50 %:

| Criterion | Final, ±10 % | Final, ±50 % | Initial or leakage, ±50 % | The same, cured |
|---|---|---|---|---|
| maximum stress | 0.28 | 0.85 | 0.59 | 0.21 |
| Tsai-Hill | 0.23 | 0.85 | 0.59 | 0.10 |
| Tsai-Wu | 0.28 | 0.85 | 0.66 | 0.10 |
| Hashin | 0.23 | 0.78 | 0.59 | 0.10 |

Within 50 %, the tests confirm the ranking: Tsai-Wu places 85 % of them there, against 83 %
of the ranking cases. Within 10 %, it places 28 % of them, against 46 %. The nine strengths
of the laminae make most of the difference: without them, Tsai-Wu places 12 of the 37 other
ranking cases (32 %) within 10 %. The tests scatter as much as that band. Of the 183 final
failures repeated at the same ratio of stresses (57 ratios, within 2°), 78 % lie within
10 % of the mean of their repeats. A grade A, within 10 %, says as much about the tests as
about the theory.

Tsai-Wu, the median ratio by case:
- the laminae: 0.90, 0.95 and 0.99 (cases 1 to 3);
- `(90/±30)s`: 0.97 under in-plane loads (case 4), 0.63 under shear (case 5);
- the quasi-isotropic tubes: 1.01 at final failure, 0.60 at the changes of slope (case 6);
- the ±55° tubes: 0.62 at final failure, 0.50 at leakage (case 9).

`examples/wwfe.py` prints these scores and draws the envelopes of cases 3, 4, 6 and 9 by
Tsai-Wu over these tests ([the page on laminates](../../laminates.md#6-the-world-wide-failure-exercise)).

**Checked** (`tests/test_laminates.py`):
- **The data:** the four laminae of the catalog against Table 1.
- **The laminates:** their thicknesses (1, 2, 1.1, 1, 1.04 and 1 mm); each balanced and
  symmetric; the quasi-isotropic one isotropic in its plane (`A11 = A22`,
  `A66 = (A11 − A12)/2`); the angles of `(90/±30)s`.
- **The cases:** all fourteen.
- **The envelopes:** a lamina's envelopes, by the maximum stress, meet the axes of each
  plane at its strengths (1280, 40, −800 and −145 MPa in `σy–σx`; 1500, 80, −900 and
  −80 in `σx–τxy`; 35, 72, −114 and −72 in `σy–τxy`).
- **The cooling:** −157 and −100 °C; a lamina's envelope unchanged by it; the cross-ply,
  cooled, cracking sooner.
- **The scores:** the ranking cases of the paper, the laminae by the maximum stress at their
  strengths exactly, and the ±55° tubes failing at the netting ratio after their matrix.
- **The tests:** the 294 tests of Soden et al. (2002) by case and stage, each in the plane
  of its case; the rows that the paper mislabels; the ranking strengths of cases 3 and 4
  single tests within 1 MPa, those given to the participants 5 MPa or more from every test;
  a leakage predicted by the first ply failure.
