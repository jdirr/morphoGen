# Verification and validation

A computation earns trust by three answers, given separately. Does the code solve its
equations right? That is **code verification**. How far is this computation from the
exact solution of its equations? That is **solution verification**. Do these equations,
fed with these inputs, describe the material and the test? That is **validation**. The
words are those of the standards of the ASME, V&V 10 for solid mechanics and V&V 20 for
the comparison of simulations with experiments, and of Roache (1998) and Oberkampf and
Roy (2010). This page says where morphoGen answers each question, what its answers cover
and what they leave out.

| Term | The question | In morphoGen |
|---|---|---|
| Code verification | Are the equations solved right? | exact solutions and closed forms in the tests, benchmarks of published reference values, other codes |
| Solution verification | How large is the numerical error of this result? | Richardson's extrapolation and the grid convergence index, the size of the volume element, guaranteed bounds |
| Calibration | Which parameters make the model fit these tests? | the identification of behaviours, fitted laws |
| Validation | Does the model, its inputs from elsewhere, predict these tests? | the comparison of V&V 20, tests held out |
| Uncertainty | How far do uncertain inputs move the result? | sensitivities, the statistics of volume elements, conformal bands |

A calibrated model reproduces the tests it was fitted to; that says little about the
others. A verified code may solve the wrong equations; a validated model holds for the
tests and the quantities it was compared on, and no further.

## Code verification

The [theory notes](theory.md) end their sections with what the tests check (the
paragraphs **Checked**): solutions in closed form solved to the round-off or at their
order of convergence, patch tests, conservation laws closed at every step, derivatives
against finite differences, exports read back and run by the programs that read them.
The tests run them at every change.

Nine benchmarks of published reference values check the analysis of parts from CAD files
on meshes like those of a user ([structures](structures.md#verification)): NAFEMS LE1
and LE10 and Cook's membrane in elasticity, NAFEMS LE11 and T1 in thermal stresses,
NAFEMS T3 and T4 in conduction, the thermal stresses of a thick hollow sphere, and NAFEMS
FV32 in natural frequencies.

```bash
morphogen verify                 # each case against its reference and its tolerance
morphogen verify --convergence   # each on three meshes: Richardson's extrapolation
```

The apparent properties of periodic cells are checked against other codes on
[benchmarks shared with them](benchmarks.md), each case given by its exact geometry, its
references extrapolated from series of meshes and set against the literature.

Inelastic structures are checked against Code_Aster with MFront
(`morphogen.validation.notched_bar`, [theory notes](theory.md) §304,
`examples/notched_bar_code_aster.py`). A notched round bar is solved by both codes on the
same mesh of 6,912 linear tetrahedra, at the same instants, with the same laws: von Mises
elasto-viscoplasticity under two cycles of tension, and the porous plasticity of Gurson,
Tvergaard and Needleman under tension and torsion out of phase. Code_Aster integrates its
points with MFront's own brick, compiled from the source that morphoGen exports, so the
two codes share the discrete equations but not their implementation. Over the whole
histories, the force, the torque and the mean cumulated plastic strain of the notch differ
by about 10⁻¹¹ (relative), and the cumulated plastic strain and the porosity of every point
at every instant by about 10⁻¹² (absolute), the tolerances of their Newton iterations
being 10⁻¹⁰. This is code verification against another code: it tells that the discrete
problem is solved as written, not how far its solution is from that of the continuum.

The laws of laminates, plates, beams and periodic solids are checked against OpenSG, the
code of the Mechanics of Structure Genome (`morphogen.validation.opensg_cases`,
[theory notes](theory.md) §307, `examples/opensg_cases.py`), in two ways. The structure
genomes of its test suite are fetched with the reference values stored beside them and
solved by morphoGen on the same discrete equations: 26 of its 34 cases agree to the eight
digits of the references (OpenSG's scaled differences of `1.3 x 10⁻¹¹` to `3.6 x 10⁻⁸`; the
Timoshenko beam of a honeycomb sandwich of 6,640 triangles `1.4 x 10⁻⁸`, the plate of the
same sandwich `2.3 x 10⁻⁸`), and the eight others differ by their discretizations, each
explained (quadrilaterals and hexahedra cut into triangles and tetrahedra). And
OpenSG itself solves the cell of a plate and the section of a fibre composite that morphoGen
writes, as a solid and as a beam: the same laws to the digits it prints, Timoshenko's beam
and its couplings included, but the transverse shear of the plate, another theory in each
code (0.6 to 0.7 %).

morphoGen's mean-field estimates are checked against those of TFEL/Material, the library
of laws under MFront (`morphogen.validation.tfel_mean_field`, [theory notes](theory.md)
§335, `examples/tfel_mean_field.py`), through the Python bindings of TFEL 5.2: Hill's
polarization tensors of spheroids in a turned crystal of copper agree within `5 x 10⁻⁹`, the
self-consistent estimates of polycrystals of copper, of spherical and elongated grains,
within `1.1 x 10⁻⁸` (TFEL's adaptive integration stops near `10⁻⁹`), and Hashin and
Shtrikman's bounds of isotropic phases, well ordered or not, to round-off. TFEL 5.1.0's
bounds of the shear modulus of phases that are not well ordered are too narrow (fixed in
5.1.1), and it has no polycrystal without a matrix phase: the check asks for TFEL 5.2.

The CI skips the tests that need programs it does not install. A job of their own,
`.github/workflows/programs.yml`, runs them weekly and on demand: it installs MFront,
MGIS, Code_Aster and CalculiX from conda-forge in one environment, checks that morphoGen
finds them (`morphogen doctor`), and runs the MFront behaviours through MGIS, the sources
exported to MFront and compiled for MGIS, Cast3M and Abaqus, the studies of Code_Aster,
the cross-check of the notched bar and the runs of CalculiX; it installs OpenSG with pip in
an environment of its own and runs the structure genomes that morphoGen writes, the cases
of OpenSG's test suite and the cross-check against it, and the cross-check against
TFEL/Material where conda-forge's TFEL is 5.2 or later.

Three public datasets of other groups are fetched at run time and computed again
([benchmarks](benchmarks.md#public-datasets-to-check-morphogen-against)):
- **Mechanical MNIST** (Lejeune 2020): the reaction forces of blocks made of handwritten
  digits, against those of quadratic elements, within 0.09 % on average over 100 samples
  (`examples/mechanical_mnist.py`).
- **The digital rock physics benchmark** (Andrä et al. 2013): its porosities found again, its
  sphere pack identified, and its formation factor set against the codes of the paper
  (`examples/images_to_models.py`, the [tutorial from images to models](tutorial_images.md)).
- **Diggle's heather** (Diggle 1981): the Boolean model of discs of its mosaic found again,
  against Diggle's fit, and rejected by the global envelope test, as Ripley (1988) had argued
  (`examples/heather.py`).

Models and methods were also checked against the literature: the papers of the kirigami of
the Archimedean tilings, the closed forms of stochastic geometry (Chiu et al. 2013), the
Euler characteristic as a test of connectivity (Arns et al. 2001), the tests of the
Boolean model by its capacities (Jeulin 2021, §6.8: 40 Boolean realizations pass them,
hard spheres and packs fail), the random functions of Jeulin (2021), ch. 9–15 (their closed forms against
simulations, the book corrected in exercises 9.15.1 and §13.8, Theorems 15.4–15.5
and §15.9.5) and the tessellations of random functions of ch. 10, the flowers of the tessellations of random functions, their eroded cells in
closed form, the three-phase media of current collectors and the images of thick slices of
Jeulin (2021), the multivariate, Cox, hierarchical, Markov jump and restricted random
functions of Jeulin (2021) against simulations (the hybrid tokens corrected), the point processes, lattice gases and flooding trees of Jeulin (2021),
ch. 5 and 16 (the Strauss intensity against the saddlepoint approximation, the
determinantal pair correlation, the fractal dimension of lattice-gas aggregates, the maxima
of Boolean random functions), the tessellations of Jeulin (2021), ch. 7–8, left out before (the openings of
exact typical Poisson polyhedra against Eq. 7.35, corrected; the started and modified STITs;
the hierarchical mosaic against its covariance), the random sets of Jeulin (2021) left out at first (the three-phase
Gaussian covariances, the hierarchical Boolean model and the aggregates against their
fractions and covariances, the background of rank m in a finite fall), the other Gibbs and determinantal germs of Jeulin (2021), §5.7–5.8 (the
Whittle–Matérn and Cauchy kernels against their spectral densities and simulations; the
saturation, soft-core and multiscale processes against their limits and the saddlepoint
approximation), the variants of the aggregation lattice gas and the coating of
§16.5.5–16.5.6, the random functions of Jeulin (2021) left out at first (mosaic functions
against their bivariate and third-order laws, multivariate functions of own supports,
sequential Cox functions against a closure on pairs, a counterexample to Proposition
13.2), the indentation and roughness transfer of sheets, the mixtures in thick
slices, the two-scale tessellations and the Poisson cluster random set of Jeulin (2021), the STITs started from Voronoi cells and dead leaves against their one-cell
probabilities, the geodesic Laguerre cells against whole searches, and the 98-neighbour
lattice distance (within 4.9 % of the Euclidean length) of Jeulin (2021), the iterated dead leaves of Jeulin (2021) against the law of their
generations (11.22), the composite dead leaves against (11.175), the colour dead leaves
with rates varying in time against (11.36)–(11.37), the aggregates of boxes against
(14.73)–(14.74), the third order of the hierarchical Boolean model, the dead leaves
and sequential models of Jeulin (2021),
ch. 11–12 (the packings of intact grains exact; the pair correlation and the covariances of
rank m corrected against simulations; the first-order theory of ch. 12 and a closure on
pairs), the Boolean models on Poisson varieties, of several components and of Poisson
polyhedra, the random trees and Matérn's hard-core processes of Jeulin (2021) against
realizations, the Turing conditions of the Brusselator and of Maginu's model, stochastic
reconstruction (Yeong & Torquato 1998), the layered fibres of Gaiselmann et al. (2012) and
the law of the geometric tortuosity of Thiedmann et al. (2009), the force-biased packings of
Bezrukov et al. (2002) and the Laguerre models of foams of Redenbach (2009) (the exact
statistics of the cells checked on the cube, the truncated octahedra of the bcc lattice, the
rhombic dodecahedra of the fcc lattice and the moments of Poisson-Voronoi cells), the random tessellations of Jeulin (2021), ch. 7–8 (the
capacity of Cauwe tessellations, Theorems 7.1 and 7.2 of the zones of influence, the STITs
against the mean values of Nagel & Weiss 2008), Fontainebleau
sandstones
and the World-Wide Failure
Exercise, whose 55 ranking cases and 294 tabulated tests score the failure criteria of the
laminates against tests of tubes ([benchmarks](benchmarks.md#checks-against-the-literature)).

## Solution verification

**Meshes.** `grid_convergence` estimates the error of the finest of three meshes from
their values (Roache 1994; Celik et al. 2008): the observed order of convergence, the
extrapolated value and the grid convergence index, a band of relative error of about
95 %. `convergence` refines a case of `morphogen verify` by the factors 1, 1.5 and 2.25
([structures](structures.md#verification)). An observed order far from that of the
elements says that the meshes are not yet in the asymptotic range (the hoop stress of the
sphere, recovered at the nodes of a curved face), or that two errors mix (the steps and
the elements of a transient refined together). Three meshes may give no order at all: the
stress at A of LE11 converges slowly, with a noise of a few tenths of MPa from one mesh to
the next, and its extrapolation fails; a finer computation apart then serves instead.

```python
from morphogen.structures.verification import grid_convergence

# the peak force of the beams of mortar (N) on pixels of 1.25, 0.83 and 0.56 mm
grids = grid_convergence([1.25, 5 / 6, 5 / 9], [1814.2, 1781.1, 1758.4])
print(grids["order"], grids["extrapolated"], grids["gci"])  # 0.93, 1709 N, 3.5 %
```

**The volume element.** The [size of the representative volume](rve.md) comes from the
variance of a property over realizations of several sizes (Kanit et al. 2003), with
confidence intervals for a precision and a number of realizations, and the discrepancy
between boundary conditions. The [dependence on the
mesh](physics.md#8-dependence-on-the-mesh-and-how-to-control-it) is of two kinds: the
error of discretizing smooth problems, which vanishes as the mesh is refined, and the
localization of softening ones, which a length of the model controls.

**Bounds.** An error estimated by extrapolation assumes that the meshes are in the
asymptotic range; a bound assumes nothing of the kind. The apparent conductivity of a
voxel image is the energy of the best trilinear temperature, an upper bound of the
effective conductivity of the voxel medium; `guaranteed_conductivity` pairs it with a
lower bound, the complementary energy of the best flux free of divergence, both
integrated exactly, so that `lower ≤ K* ≤ upper` on any grid and after any number of
iterations ([guaranteed bounds](physics.md#guaranteed-bounds)). Their gap bounds the
error of either, and through the inner and outer media of the voxels they also bound the
finer image, or the model, that the voxels stand for. They exist for conduction and the
other transport properties of a scalar potential, not for elasticity.

## Validation

`morphogen.validation` compares a simulated quantity `S` with the measured `D` in the
terms of V&V 20: the comparison error `E = S − D` and the validation uncertainty
`u_val = √(u_num² + u_input² + u_D²)`, from the numerics (the grid convergence index
read as two standard uncertainties, `numerical_uncertainty`), the inputs (their standard
uncertainties propagated by sensitivities, `input_uncertainty`) and the data (their
scatter over the square root of their number, and the uncertainty of the instrument).
The interval `E ± k u_val` holds the error of the model; when it holds zero, the
comparison does not tell the model's error apart from the uncertainties.

```python
from morphogen.validation import compare, input_uncertainty, numerical_uncertainty

u_num = numerical_uncertainty(grids["gci"], 1758.4)  # the band of the finest grid: 31 N
# the sensitivities of the peak (N per MPa of f_t, per N/mm of G_F), the inputs' uncertainties
u_input = input_uncertainty({"f_t": 253.0, "G_F": 3.1e3}, {"f_t": 0.28, "G_F": 7.7e-3})
result = compare(1758.4, [1827, 1765, 1539, 1559, 1428, 1512], numerical=u_num, inputs=u_input)
print(result.error, result.uncertainty, result.interval(2.0))  # 153 N, 103 N, (-52, 359)
print(result.consistent(2.0))  # True: the interval holds zero
```

The case studies that compare are written so that each step can be checked:

* [Six notched beams of mortar](case_mortar.md): the peak force of three-point bending
  tests against a phase-field cohesive model fed by three readings of the mortar's
  characterization. The reading of one number moves the peak by two thirds, far more than
  the grids; with the beams' own modulus, the peak lies within twice the validation
  uncertainty, and the deflection at the peak, compared in the same way, does not.
* [Mixed-mode cracks in mortar](case_mixed_mode.md): five tests of the same benchmark,
  notched sections driven by the edges that image correlation measured, image after
  image, through tension, shear and rotation. The model over-predicts the peak shear of
  the first propagation by a quarter in the first two tests; three more, compared since,
  give +14, −16 and −15 %, so that the quarter was no bias of the model. Four of the five
  comparisons lie within twice the validation uncertainty, but no single modulus of the mortar
  closes the five errors, and the other uncertainties do not cover what it leaves: something
  that differs from one test to the next is missing from the budget. Its cracks carry no shear once open, so the later steps, where
  the cracks of the block are sheared, are out of its reach.
* [A polyurethane adhesive](case_polyurethane.md): calibration is not validation. Four
  hyperelastic laws fitted to tension curves are scored on the coupons, the strain rates
  and the ranges of strain they were not fitted to (`cross_validate`), and read only up to
  the stretch where they stop rising (`stable_range`): within the range of the fit they
  miss by a few per cent, beyond it by up to 80 %. Yeoh's law, identified from the measured
  fields of a T-shaped specimen, has the shape of the curves of the dumb-bells within 3 %, but
  comes out 1.3 times softer, a gap that the record does not explain. Mooney and Rivlin's law,
  published for it, leaves more than half of the balance of the specimen: the adhesive does not
  follow it. The scale of the images is measured in them, 32.5 µm per pixel for 21 in the table of
  the paper.
* The laws of a real steel strip crossed by a laser weld, from its measured fields
  (`morphogen.validation.welded_sheets`, [theory notes](theory.md) §435; the data of Harte 2020):
  the law of the plate beside the weld is that of the plate alone, tested apart, within 1.5 %; the
  zone softened by the heat has its own; the metal of the weld stays elastic, and the test does not
  give its law.
* Steel sheets with a corrugated track hardened by laser (`morphogen.validation.corrugated_sheets`,
  [theory notes](theory.md) §440; Wang 2022, read off the figures of the thesis): the laws of the
  thesis give the strain maps to about 0.5 % of strain, up to a mean strain of 6 %, but the forces of
  the six samples are 1.15 to 1.22 times the computed ones at 4.5 %. The track alone cannot make up
  for it; a factor common to the two metals does, and its cause is not known.
* The laws of simulated notched sheets, known, from their fields measured through the images of
  virtual cameras (`morphogen.validation.notched_sheets`, [theory notes](theory.md) §404; the
  data of Marek 2026, made with another finite element code): the flow curve of a von Mises steel
  within 0.18 % (0.34 % published by the author of the data for his program), the ten parameters
  of a Yld2000-2d sheet from three tests with its yield stresses within 0.6 % and its Lankford
  coefficients 0.04 to 0.1 too low, and the force of a test held out within 0.26 %.
* [A tailored composite wing box](case_wing_box.md): the bending and the twist of a box
  whose covers couple them, against morphoGen's beam of its cross-section. The test takes
  one of the report's two shear moduli and, through the strains of its root, the size of
  brackets that the report does not give; the bending and the twist of the coupling then
  lie within twice the validation uncertainty (with the smaller brackets), and the twist of
  the torque at the tip a hundred times outside it: an error of the beam's form, whose
  sections keep their shape where those of the open tip do not.
* Bars of ULTEM 9085 printed with air gaps ([theory notes](theory.md) §375): the moduli of the
  sparse bars of Forés-Garriga et al. (2020) from the beads of their toolpaths, the two
  parameters of the beads identified on the solid bars; within 19 % on average, all but one too
  soft, by more than a third for the widest gap lying flat in tension. The width of the bonds
  between the beads, not measured, moves the bars printed upright by 12 to 15 % at the same
  weight, those lying flat by 1 to 12 %; the mean error then is 13 %.
* [Printed polycarbonate](case_printed_polycarbonate.md): the sheets of parallel beads of
  NIST's benchmark AMB2018-03 (Cole et al. 2020). Their porosity alone shapes the beads. With
  the polymer that the test along the beads demands, the moduli at 45 and 90 degrees are
  within one validation uncertainty of the tests (+6 %, −11 %, for tests that scatter by 13
  to 15 %). With the moulded polymer the modulus along the beads is 24 % too high, 3.5
  validation uncertainties: a gap that no shape of pore closes, and that stays unexplained.
* [Printed concrete](case_printed_concrete.md): the interlaboratory study of RILEM TC 304-ADC.
  Two strengths for each mix, of the bulk and of the layer interface, are identified on
  three-point bending; the other tests are predictions. Four-point bending is 13 % too strong
  for cast beams and 10 % across the layers, splitting 42 and 30 %, and most single mixes lie
  outside twice their validation uncertainty. The fracture energies come from the literature;
  the loss of stiffness of the printed specimens is not explained by the pores that their
  density gives.
* [A printed lattice under a falling weight](case_drop_tower.md): the drop-tower tests of Zhai et
  al. (2026) at three speeds. Nothing is fitted on the tests, but the mass and the speeds of the
  weight are inferred, and one of two readings of the polymer is chosen on the paper's own
  computations. The peak forces are 26, 26 and 15 % too high, 1.3, 1.0 and 0.6 times the validation
  uncertainty, most of which is that of the thickness of the ribs, assumed. Their growth with the
  speed, which the buckling of the ribs governs, is within 10 % of the tests.
* [Blocks of printed steel cells](case_steel_blocks.md): the crush of a Schwarz P sheet of 316L (Zhang
  et al. 2027) with no fitted number. At the density weighed, the mean stress is 9 % below the one
  measured; at the density drawn, 45 %. The comparison validates the plateau of one lattice, not
  its hardening, which the computation does not show, nor its modulus, six times the measured one,
  whose strain is likely that of the machine. The mixed blocks are compared with two readings of
  their parts, the sheet free and held on its sides. The layers lie between them; the columns are 3
  to 5 % above the higher one, and whether their struts hold the sheet is not established.
* [Printed bow-tie cells](case_printed_auxetics.md): the Poisson's ratio of the nine auxetic cells
  of Giorleo et al. (2026) from their drawing, without a fitted number, between marks placed as on
  the photographs. 11 of the 12 series of cells of 30 and 40 mm lie within twice their validation
  uncertainty, 3 of the 6 of 20 mm, which widen 1.5 times more than the model on the photograph
  that shows it best. The stiffness with continuous fibres is 16 % too high on average, for a path
  of the filament read on a picture of the article.
* [A closed-cell aluminium foam](case_alsi_foam.md): the stiffness of the cores of three
  plates of an AlSi10Mg foam computed from their scans, between platens as tested, against
  their compression tests and the paper's own computations (Schlüter et al. 2026). The
  plates are 5 mm thick, as cut, the scans' volumes their cores; morphoGen's cores lie 13 %
  below to 23 % above the paper's simulated tests, the tests are 0.95 to 1.91 times
  morphoGen's: the comparison cannot separate the strain of their faces from that of their
  length, or the voxels of the volumes, which have not converged. Whole, from their raw
  scans, the plates are isotropic in their plane within 10 %, where the tests find 32 to
  42 %; the walls of their ends that the platens touch make them read as anisotropic as the
  tests (0.44 to 1.58 over the placings), bracketing two plates of three, not the third.
* [Thin walls built by laser](case_ded_walls.md): the tomographies, toolpaths and process
  logs of thirteen walls of 316L (Gonzalez-Val et al. 2021). What can be predicted is: the
  layer that follows those from which the places of the thermocouples are found (14 to 24 °C
  rms on rises of 83 to 94), and the plate of three builds from a fourth, within 7 °C for two
  and 22 °C too cold for the third. The cracks of six walls and their cost in stiffness are measures
  and computations without a test to set them against: the record has none.
* [Twelve walls welded bead by bead](case_waam_walls.md): two numbers of the heat of a growing
  wall fitted on one wall and judged on the eleven others. The temperatures between the
  layers are predicted within 4 to 15 K on the nine with a dwell; on the two without one the
  first layers warm the plate more than their logged power can, and the error is 48 K. The
  hardness over many thermal cycles is a validation that fails: 49 to 74 HV off by published
  laws, 17 to 25 HV with one grain size fitted on a wall, where the profile measured on that
  wall, copied, is 14 to 23 HV off.
* [Lattices of sintered polyamide 12](case_pa12_lattices.md): one cell at five sizes (Cobian et
  al. 2024). The computed design agrees with the paper's own computation and with the
  largest cell, whose modulus is 101 % of it; the smallest reaches 25 %. The comparison
  therefore validates the model of the cell and rejects the bulk's modulus for thin struts: 230
  tensions of single struts show the same loss.
* [A learned law on the loading paths of others](case_learned_paths.md): the errors of a law on
  the kind of path that trained it do not validate it for another. At 1 % on the random walks of
  Wu et al. (2020), the recurrent law errs by 8 % on cycles within the same strains, and its
  conformal band, exact on the walks, holds one cycle in twenty.
* Multiaxial fatigue against three open records (`morphogen.validation.multiaxial_fatigue`,
  [theory notes](theory.md) §315 and §319): the benchmark of COST CA23109, the
  tension–torsion tests of Chen et al. (2024) and the tubes of 18Ni300 maraging steel built
  by laser powder bed fusion of Karolczuk & Kurek (2025). At the fatigue limit, ten series
  in seven materials, 107 tests: the four criteria within a few per cent on Nishihara and
  Kawamoto's hard steel; out of phase, Crossland's error index −14 ± 13 %, Dang Van's
  −7 ± 14 %, Findley's +8 ± 14 % (the safe side). In finite life, each series calibrated on
  S–N curves fitted to its own tests with their run-outs: out of phase, Findley's median
  ratio of predicted to measured lives 1.03 (three quarters within a factor 2), Crossland's
  2.8 and Dang Van's 4.4; under a mean torsion beyond the yield none of them holds. On the
  additively manufactured steel (313 tests in 22 load paths), in phase the four criteria
  predict 0.58 to 0.82 times the lives; out of phase Findley 0.72 (72 % within a factor 2),
  Crossland 1.8, Dang Van 2.4; a torsion from zero lasts 4.4 times less than the criteria
  of the invariants predict, and the failures beyond 10⁶ cycles last 8 to 20 times longer
  than the criteria predict on straight S–N lines. The records' own errors (rows moved
  between workbooks, phases lost, a corrupt scaling of paths, tests without a crack in a
  record said to run to fracture) are listed and read as documented. The criteria of
  strain, on the 914 tests under strain control of Chen et al. (each material calibrated
  on its own uniaxial and torsion tests, the stresses of a material point of its cyclic
  curve): Smith, Watson and Topper within a factor 2 for 81 % of the proportional tests
  and five to six times too long in torsion and out of phase; Fatemi and Socie and Brown
  and Miller within a factor 2 for about half of the non-proportional tests.
* [The fatigue of titanium lattices](case_fatigue.md#5-the-struts-against-coupons-of-the-alloy)
  against coupons of the alloy as built (`morphogen.validation.am_coupons`,
  [theory notes](theory.md) §318): 138 tests of ten studies of FatigueData-AM2022 at
  R = 0.1, their S–N curves fitted with their run-outs. The endurance of the struts that
  the case calibrates on one lattice is that of a coupon at 130 to 137 MPa, 0.57 to 0.60 of
  the median coupon (229 MPa) and above the characteristic one (108 MPa); from the coupons
  alone, the median coupon puts the rhombic dodecahedron at 0.21 of its yield stress where
  its tests give 0.12, the characteristic coupon at 0.10, and by tension the cubic lattice
  above the 0.80 that its tests survived. The comparison cannot share the loss out between
  the struts, the reading of the field and the alloys of the studies, whose medians part
  by a factor of three; the scaffolds and lattices that the record holds among its coupons
  are left out as documented.
* [The fatigue of printed 316L against its
  diameter](theory.md#389-the-random-fatigue-limit-and-the-fatigue-of-printed-316l-against-its-diameter-homogenizationrandom_fatigue_limit-validationdiameter_fatigue)
  (`morphogen.validation.diameter_fatigue`, [theory notes](theory.md) §389): the published
  analysis of 129 ultrasonic tests at 5.0, 2.5 and 1.5 mm found again by the random fatigue
  limit, 89.2, 99.2 and 121.5 MPa at 10⁸ cycles for 89.5, 98.7 and 123.0 in its table (122.0
  in its abstract). The likelihoods that the authors' calculator shows come out within 0.002
  once the quantiles of the limit and of the error are added as it adds them. Predicted from
  the other groups, the 1.5 mm (median 122 MPa, 104 to 137) are given 104 MPa by the weakest
  link on the areas, 129 by the residual stress on a line calibrated on relieved specimens,
  149 by both, 154 and 164 by the formulas of Smith, Watson and Topper and of Goodman and
  121 by that of Gerber, chosen after them. The size accounts for most of what parts the
  diameters but not for the scatter of the thinnest, and the residual stress of the 2.5 mm,
  which would tell the two explanations apart, was not measured.
* Critical distances against the notched specimens of COST CA23109
  (`morphogen.validation.notched_fatigue`, [theory notes](theory.md) §320 and §321): the
  elastic fields of round bars under tension, torsion and bending and of plates in their
  plane (the force, torque and moment of the net section within `1e-4`, the peaks converged
  within `5e-4`); the stress concentration factors of four papers found again within 1 to
  4 %, the lengths of Santus et al. (2018) within 2 % and the power laws of Susmel & Taylor
  (2007) within 2 %. With the length and the intrinsic strength of the cast iron EN-GJS-600-3
  found from its sharp and blunt notches, its tests of tension and torsion in phase are
  predicted at median ratios of 1.0 to 1.3 by Crossland, Findley and Matake, where the stress
  at the root predicts lives 4 to 17 times too short. In 42CrMo4+QT the length of torsion is
  nearly ten times that of tension; in En3B one length of tension predicts its notched
  torsions (median 0.96), its multiaxial tests and its plates on the safe side (0.14 to 0.48,
  0.39); the notched strengths of Ti-6Al-4V at 2 × 10⁶ cycles lie within 2 to 33 % of the
  paper's, on the safe side.
* The pores of printed Ti-6Al-4V in fatigue (`morphogen.validation.ambench_fatigue`,
  [theory notes](theory.md) §352), the benchmark AMB2025-03 of AM Bench 2025: from the tests of
  the bars whose pores were closed and the scans of four porous bars, the pore that broke each
  ranks 1st, 1st, 1st and 10th of 2,223 to 4,554, their stresses at their lives are predicted
  at +10, −4, +3 and −9 %, and the median S–N curve of the porous bars 6 to 13 % below that of
  NIST (within 4 % from the pores of the fracture surfaces). The answers were known when the
  model was chosen: this is a check, not a blind prediction. Paris' law from the pores alone
  gives lives 38 times too short.
* The tensile anisotropy of printed IN625 (`morphogen.validation.ambench_anisotropy`, [theory
  notes](theory.md) §353), the benchmark AMB2022-04-MaTTO of AM Bench 2022: with one
  resistance calibrated along the build direction, the yield across it is predicted 9 % low.
  Its ratio to that along it is 1.035 by texture and 1.041 with slip resistances that follow
  the size of the grains along each slip direction, for 1.142 measured; the mean of tension and
  compression gives 1.059. The model has no internal stresses, which the difference between
  tension and compression points to. Young's moduli come out 11 to 21 % high.
* Printed IN625 and IN718 on their real grains (`morphogen.validation.ambench_volumes`, [theory
  notes](theory.md) §354), from the volumes of AM Bench: IN625 yields 1.040 ± 0.004 times as
  much across the build direction as along it, IN718 0.962 ± 0.006 times (not tested). Young's
  modulus of IN718 along it comes out at 207 GPa for 123.6 ± 5.9 reported by AMB2025-02, a value
  below the softest direction of the crystal (140 GPa): the curves of the tests bend from the
  first load, from 146 GPa to 110 GPa at 550 MPa, which the model without internal stresses does
  not reproduce. The grains found agree with those that NIST published for 99.6 % of the pairs of
  neighbouring voxels.
* A micro-tensile specimen of printed IN625 (`morphogen.validation.ambench_microtensile`,
  [theory notes](theory.md) §396), the benchmark AMB2022-04-MeTT of AM Bench 2022: with the law
  and the fracture of bars whose section is 80 times larger, its scanned shape and the Taylor
  factors of the grains of its face, over ten random interiors, its strength is found at
  902 ± 3 MPa for 902 measured, at an elongation of 0.195 ± 0.012 for 0.189, and its fracture
  at 0.250 ± 0.012 for 0.242; without the grains, 951 MPa, 0.237 and 0.298. The answers were
  known when the model was made. The place of the neck is not predicted: it goes with the
  grains below the face, which were not measured. Broken by a nonlocal damage calibrated on the
  bars, the specimen parts at 0.255, 0.242 and 0.233 on three meshes, not converged. The width lost at the fracture is 0.34 to
  0.36 for 0.55 to 0.65 measured.
* The stereom of a sea urchin (`morphogen.validation.sea_urchin`, [theory notes](theory.md) §402):
  the three networks of the plate of Jessop et al. (2024) as displaced nodal networks. The
  fractions and the cells of the two ordered ones are those of the paper; the displacements are
  fitted on the order of the scan, and the cell of the disordered one on its surface and widths.
  The surfaces, the widths of the trabeculae and the conductions come out within 12 %, the pores
  4 to 14 % too narrow; the small cubes are more ordered than the scan's, and the disordered
  network has a fifth fewer handles.
* The effective crack energy (`morphogen.fracture.crack_energy`, [theory notes](theory.md) §397):
  layers at any angle, a flat section through a ball and a crack that follows a weak circular
  interface, in closed form; the optimum of small cells by an interior-point solver, held by the
  bounds; a minimal cut on a graph; and published values (Schneider 2020; Ernesti & Schneider
  2021, 2022): sections of fibres (1.025 ± 0.005 for 1.027), polycrystals with a weak plane (1.41
  ± 0.04 in the plane and 5.15 ± 0.15 in space, for 1.42 ± 0.04 and 5.17 read on their figures).
  Pores packed as in the paper, with the gaps seen on its figure, give 0.880 ± 0.009, 0.556 ±
  0.021, 0.406 ± 0.012 and 0.302 ± 0.006 at 5, 25, 40 and 50 %, for one cell each at 0.871, 0.535,
  0.412 and 0.305.
* The front of a crack held by the tough places of its plane (`morphogen.fracture.front` and
  `front_size`, [theory notes](theory.md) §436 and §437): layers, bands and waves of toughness in
  closed form; the front relaxed under a constant load, which passes at 1.006 times the toughness
  found and stops at 0.994; the excess of a wide front in a medium of weak disorder, 0.42 ± 0.03
  times the variance for 0.44 (Démery, Lecomte & Rosso 2014); the exponent of the roughness, 0.39 ±
  0.06 for 0.390 (Rosso & Krauth 2002). The front between two arms: the finite elements of Legrand
  et al. (2011) within 1 %, 2 % for the shortest wave, and ours in three dimensions within 3 %
  (`tests/split_beam.py`). Against the peeling of glass plates across four strips (Patinet et al.
  2013), 8 % on average from the finite elements of the authors, for 37 % with a thick body; the
  toughest strip 14 % too low, beyond the first order. The rectangular obstacles of Gao & Rice
  (1989) in closed form, deep ones within 0.05 % and shallow ones within 1 %. How tough an obstacle
  may be, by fronts of any shape (`tests/any_front.py`, finite perturbations): the same toughness
  within 0.1 % for a row of discs three times as tough as the rest, 1 to 3 % less at six times; from
  some eight times on (thirteen for close discs) the front goes round them, at a K 2 to 4 % above
  those published by Fares (1989) and Bower & Ortiz (1991).
* A front that goes round the tough places and leaves them behind as bridges
  (`morphogen.fracture.front_bridges`, [theory notes](theory.md) §444). The energy release rates of
  a round island and of a straight ligament behind a front, in closed form, within 1.5 and 4 %; the
  loads of a straight front with open strips across its path, in closed form, within 1.5 %; that
  which takes a front past a row of unbreakable discs, by the finite perturbations above, within
  1 %; the energy spent over a period, the mean toughness of the plane, within 1 %. Against the
  curves of Bower & Ortiz (1991): seven rows of bridges, loads 2 to 3 % higher; discs that break in
  their turn, the same loads within 2.5 % with their rule (a bridge breaks at once, by the mean of
  `K` along its edge), 0 to 12 % lower in `K` where the front recedes into the bridge by the energy
  released at each point of its edge.
  Against the loads that Mower & Argon (1995) measured on an epoxy that breaks across rows of
  polymer rods and spheres, nothing fitted: the front goes round them and leaves them whole, as it
  did, and the largest `K` is 4 % above to 14 % below the one measured. Rods that stay bonded hold
  more than this front, since the arms of the specimen stiffen it: finite elements of the beam in
  three dimensions give the loads measured within 6 % until the front has advanced by a diameter.
* The onset of a crack by strength and energy together (`morphogen.fracture.onset`, [theory
  notes](theory.md) §439), nothing fitted: the critical intensities of notches in PMMA within 2 % of
  Leguillon's (2002); 38 tests of notches in seven materials, gathered by Tanné et al. (2018), at
  −2 % on average, 7 % in absolute value and 24 % at the most; plates of PMMA and of polystyrene
  with a hole of 0.5 to 4 mm (Sapora et al. 2018) broken 6 to 11 % too early and within 6 %; 44
  notched beams of PMMA in bending (Dunn et al. 1997), 14 % too low with a sharp root, 4 % with a
  root of the largest radius that they give. Not predicted with the data of their authors: the plates
  with a hole of Li & Zhang (2006), 21 to 37 % too low (1 to 12 % with the toughness of another
  PMMA). The
  finite elements against the closed forms within 0.5 %; the first crack of fourteen porous cells
  at five sizes, against some 300 lines of each and lines from everywhere along the pores: within
  0.5 % of the least load known in 68 cases of 70, 0.9 and 1.9 % above it in the others; that of
  25 bodies with sharp corners at four sizes, against the cracks from every corner in every
  direction: at most 0.6 % above the least load.
* Germs set off by a front (`morphogen.models.triggered`, [theory notes](theory.md) §438): the
  conics of the boundaries, the speeds of regular arrays and the limit of square fronts
  (Hammersley's process) in closed form. The acceleration of the cracks of PMMA by their
  microcracks, up to a factor of two, is that reconstructed by Guerra et al. (2012) within 5 %, all
  the germs being set off at the mean distance measured; their law of the distances, drawn at
  random, gives up to 14 % too much.
* [The grains of printed IN625, grown from the scan](theory.md) (§355): the melt pool of single
  tracks measured by NIST, and no other data, give the columns and the `<100>` texture of the two
  scans of AMB2022-04, but grains a third to twice too wide and about twice too tall. One density
  of nuclei, fitted, brings the six mean intercepts within about a fifth of the measured ones; the
  texture of the X scan stays too weak along the tracks.
* [The stiffness of the sintered polyamide 12 of AM Bench 2018](theory.md) (§356), a negative
  result: with the pores measured by tomography, the modulus across the layers would be 0.86 of
  that in them, for 0.98 measured, and the four bars are 6 to 22 % stiffer than computed: the
  polymer between the pores seems stiffer than the melt-pressed reference, within its spread.
* Cracked cross-ply laminates against the coupons of TU Delft (Li, Benedictus & Zarouchas 2022)
  and a coupon of NASA (`morphogen.validation.ply_cracking`, [theory notes](theory.md) §368 and
  §369). From the density of cracks counted, nothing fitted, the modulus of the six `[0/90₂]s`
  coupons is found within 0.5 to 1.5 points while their cracks multiply, and up to 2.8 points
  too high once they are saturated; 16 of 19 `[0₂/90₄]s` coupons, which delaminate, lie between
  the laminate with its cracks alone and the one delaminated throughout as on its edges, 4 points
  apart. NASA's coupon is 5.3 points softer than its cracks alone make it, its delaminations not
  known. A law of Paris fitted to the counts at two levels of stress predicts those at the
  others within 0.066 and 0.075 cracks per mm for the thick laminate, whose coupons scatter by
  0.04 to 0.07, and 0.175 for the thin one; it does not carry over from one to the other.
* The fatigue indicators of polycrystals against PRISMS-Fatigue
  (`morphogen.validation.prisms_fatigue`, [theory notes](theory.md) §388): its open dataset of
  aluminium 7075-T6, 90 volumes of 29³ voxels cycled at ±0.7 %. From the published slips, the
  ten highest of some 7 400 grains per texture fall on the published figure within 1.2 %, but
  two of the rolled texture (3.6 and 2.7 % above it: equidistant voxels that the rounding of
  the reference splits); the extremes extrapolated to a volume of 41 000 grains hold the
  published highest grain in five intervals of six. Four volumes cycled by the FFT solver, one
  cycle, nothing fitted: the peak and valley stresses within 1 %, the grains ranked as
  published (0.998) with a median ratio of 0.997 to 1.008; the highest grain 1 and 2 % high in two
  volumes and 14 and 22 % low in the two others, probably because the published backstress
  saturates and morphoGen's does not. Computations against computations: no crack, no life.
* [The melt pools of single laser tracks](laser.md#melt-pools-keyholes-and-lack-of-fusion)
  measured by NIST (`morphogen.validation.melt_pools`, [theory notes](theory.md) §370):
  the two numbers of the model fitted on seven settings of IN718 (widths and depths within
  14 %), then six settings of IN625 without a new fit. On the machine whose spot was
  measured the depths are within 14 % and the widths 8 to 29 % too large; on the other the
  depths are 29 to 30 % too small. The lengths are 14 to 54 % too short. The lack of
  fusion, with the pools and the properties of Tang et al. (2017), gives 76 densities of
  the literature to 1.7 points (root mean square).
* [Channels and overhangs as built](printing.md#parts-and-channels-as-built) on four parts
  scanned by NIST (`morphogen.validation.overhangs`, [theory notes](theory.md) §371): the
  law fitted on a channel (8 to 10 µm, root mean square) gives a face at 45° to 13 to 20
  µm of 123 to 173 µm. That face does not tell two of its terms apart, and the outer walls
  do not follow the offset of the channel.
* [Struts as built by powder bed fusion](lattices.md#10-struts-as-built-by-powder-bed-fusion):
  a surface calibrated on single struts, checked on lattices it was not fitted to. With
  the defaults (seed 0, voxels of 0.01 mm), seven octet lattices of Ti-6Al-4V come out
  from 16 % lighter to 11 % denser than measured and 1.04 to 1.95 times stiffer (a dense
  dross of 0.18 mm and no offset: 13 to 38 % denser, 1.7 to 3.5 times stiffer). Given
  their measured density, through the offset of the cores (`offset_for_density`), they
  come out 1.09 to 1.70 times as stiff as tested (the sparsest 2.4 times), 1.07 to 1.52
  times (2.3) with a dense dross of 0.18 mm, and from one seed to the next their moduli
  stay within 4 % of the mean of three. Long waves that give their struts the spread of
  thickness measured on the scans take 11 to 17 % off at the same density, part of the
  gap (1.01 to 1.56 times, the sparsest 2.1); the sparsest comes down to the imperfect
  finite elements of the paper only with its diagonal struts about as thin as the circles
  fitted to their scans, lighter than measured ([theory notes](theory.md) §226).

## Learned models

A learned law ([behaviours](behaviours.md#trusting-a-learned-law)) is calibrated by its
data, and its validation paths flatter it: they chose the parameters kept. `morphogen
learn` holds out `test` paths, which neither the training nor its early stopping see:
their errors estimate those of new paths drawn alike. It holds out `calibration` paths,
which give a conformal band of the stresses: a new path drawn like them lies within it,
at all its points and in all its components, with a chosen probability. The model keeps
the domain of its training strains, and its law counts the points that it evaluates
outside, with a warning, an error or nothing. The break-even count says beyond how many
new paths the model, its data and its training included, costs less than the behaviour
it learned. The test errors and the band hold for paths drawn like the data, by the same
generator: the points of a part follow paths of another kind, which the guard catches
only when they leave the domain.

## What is not done

* The correlations between the uncertainties: V&V 20 weighs them, morphoGen takes the
  inputs, the numerics and the data as independent. When a model takes its inputs from the
  same tests as the data (the modulus of the beams from their slope), this is wrong.
* The uncertainty of the model's form beyond the interval of its error: a validated model
  holds for the quantity, the geometry and the range of the comparison.
* Bayesian calibration, and the propagation of distributions of inputs beyond the first
  order of their sensitivities.
* A hierarchy of validation for parts: the analysis of parts is verified, not validated
  against tests of parts.
* Guaranteed bounds of elastic properties, and of the error of a part's analysis.

## References

* ASME (2009). *Standard for Verification and Validation in Computational Fluid Dynamics
  and Heat Transfer*, V&V 20-2009. American Society of Mechanical Engineers, New York.
* ASME (2019). *Standard for Verification and Validation in Computational Solid
  Mechanics*, V&V 10-2019. American Society of Mechanical Engineers, New York.
* Celik, I. B., Ghia, U., Roache, P. J., Freitas, C. J., Coleman, H., Raad, P. E. (2008).
  Procedure for estimation and reporting of uncertainty due to discretization in CFD
  applications. *J. Fluids Eng.* 130, 078001.
* Oberkampf, W. L., Roy, C. J. (2010). *Verification and Validation in Scientific
  Computing*. Cambridge University Press.
* Roache, P. J. (1994). Perspective: a method for uniform reporting of grid refinement
  studies. *J. Fluids Eng.* 116, 405–413.
* Roache, P. J. (1998). *Verification and Validation in Computational Science and
  Engineering*. Hermosa, Albuquerque.
