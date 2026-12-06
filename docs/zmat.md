# Z-mat in morphoGen

morphoGen reads the material files of Z-mat, the material library of Z-set (ARMINES,
ONERA, Transvalor; *Materials manual*, version 9.1), and translates their behaviours
(`morphogen.homogenization.zmat`):

* a `gen_evp` (or `reduced_plastic`) behaviour of one potential with the von Mises or
  Hill criterion (its coefficients `hill1` ... `hill6`), a Norton flow or time-independent
  plasticity, an isotropic hardening `constant`, `linear`, `nonlinear`, `linear_nonlinear`
  or `nonlinear_sum` and kinematic hardening `linear` or `nonlinear`, on an isotropic
  elasticity, runs on morphoGen's own kernels (finite elements, FFT, GPU), as the
  plasticity of its materials;
* the other `gen_evp` behaviours run as [behaviours of bricks](bricks.md), on the
  compiled kernels of `morphogen.behaviours` (`zmat.zmat_bricks`): several potentials
  (the multi-mechanism models, one mechanism each), Hill's criterion with them, the
  criterion `linear_drucker_prager` (a cone, `K = 1`), the flows `hyperbolic`,
  `sellars_tegart`, `double_norton` (and `flow_sum` of one or two Norton flows),
  `norton_exp`, `strain_hardening` and `modified_visco` (`norton_hardening`), the
  isotropic hardenings `power_law`, `by_point` and `linear_pp` and softening, the
  kinematic hardenings `nonlinear` with its static recovery (`M`, `m`), `nonlinear_phi`
  and `nonlinear_evrad` (Burlet and Cailletaud's), on an isotropic, cubic or anisotropic
  elasticity;
* a `linear_viscoelastic` behaviour (the Prony series of its relaxation functions in
  shear and in bulk: `**G0`, `**G_inf`, `**K0`, `**K_inf`, and a `**shear` or
  `**volumic` term of `tau` and `omega` each) runs as the generalized Maxwell model of
  bricks (`zmat.zmat_prony`, `rheology.Prony`): a branch of the long-term moduli, and a
  branch per term, a spring of the deviator (or of the volume) in series with a dashpot
  of its time (the elasticity `ShearBulk`);
* those that MFront's brick `StandardElastoViscoPlasticity` expresses also become an
  MFront behaviour (with `native: false`, or when a brick is missing), compiled by MFront
  and integrated by MGIS along the loading paths of the volume elements (Linux, or WSL
  on Windows);
* a `porous_plastic` behaviour of one porous potential (`*porous_criterion gurson`,
  `rousselier`, `modified_rousselier` or `elliptic`, a Norton or rate-independent flow, the
  isotropic hardenings of gen_evp, the nucleation `constant`, `gaussian` or `exponential`,
  and with `gurson` and `elliptic` the kinematic hardening of gen_evp: `*kinematic nonlinear`
  with `C` and `D` (Armstrong-Frederick), `*kinematic linear` with `C` (Prager), named `X1`,
  `X2`... when several, four at most, the potential that of `σ - X` as in Besson and
  Guillemer-Neel (2003), the backstresses with their hydrostatic part; Z-set itself was not
  at hand to check its own `porous_plastic` files with backstresses, whose syntax here is
  that of gen_evp; Rousselier's criterion takes none) on an isotropic elasticity runs on
  morphoGen's porous kernels (finite elements, FFT, on the CPU and the GPU), in small or
  finite strains (a modifier such as `lagrange_rotate_no_J` gives
  way to morphoGen's logarithmic strains, which the solver chooses): coefficients as
  numbers, `fs = f`, or tables of the porosity (`C f` followed by rows `value f`: the
  coalescence of Tvergaard and Needleman as the effective porosity `fs` of GTN, Abouaf's
  `C` and `F`), the initial porosity from `*initialize_variable f` (or the option
  `porosity` of the material: `{zmat: {file: powder.mat, porosity: 0.4}}`);
* `linear_elastic` behaviours: any elasticity (isotropic, cubic, orthotropic,
  transverse, anisotropic).

In a configuration, a material is `{zmat: alloy.mat}` (a path relative to the
configuration), or `{zmat: {file: alloy.mat, behaviour: 0, native: false}}` to have
MFront integrate even the behaviours of the native kernels (for the exports to other
codes); `morphogen zmat alloy.mat` shows the translation, `-o laws/` writes the MFront
source, `morphogen zmat --coverage` prints the table below.

The syntaxes of the manual are read: the coefficients on the line of a brick (`*flow norton
K 100. n 5.`), the names of the bricks and of their coefficients that the manual gives
for the same equations (`nonlinear_v2`, `iso_linear`, `armstrong_frederick`, Hill's
`hilla` ... `hillf`), the shear and bulk moduli `G` and `K` of an isotropic elasticity,
the coefficients `c11` ... `c66` of an anisotropic one in the order of Z-set (11, 22, 33,
12, 23, 31: its `c44` is `y1212`), a transversely isotropic one by its engineering
constants or by `c11`, `c12`, `c13`, `c33`, `c55`; an unknown coefficient is an error,
never dropped.

Checks: the native kernels and MFront agree on the same files (Chaboche's viscoplasticity
with two backstresses, Voce and Armstrong-Frederick plasticity: relative gaps below
1e-10; Hill's criterion of distinct coefficients: below 1e-8); Hill's criterion with all
its coefficients 1 is von Mises; its yield stresses in
tension along x and y and in the three shears (distinct coefficients) are the analytical
ones, which fixes the order of the shear components between Z-set (11, 22, 33, 12, 23,
31), TFEL (its Hill tensor: `F (s11 - s22)^2 + G (s22 - s33)^2 + H (s33 - s11)^2 + 2 L
s12^2 + 2 M s13^2 + 2 N s23^2`) and morphoGen (11, 22, 33, 23, 31, 12).

## The conventions of the manual

The bricks follow the equations of the *Z-set Materials manual* (version 9.1, 2020), so
that a behaviour read from a material file integrates as Z-set integrates it:

* the static recovery of a nonlinear kinematic hardening is `dX/dt = (2/3) C dε_p/dt -
  D X dp/dt - C (J(X)/M)^m X / J(X)`, its last term times `C` (`ArmstrongFrederick` with
  `M`, `m`: the recovery of the backstrain `α = (3/2) X / C` at the rate
  `(3/2) <J(X)/M>^m X / J(X)`);
* a table of the hardening (`by_point`, the brick `Table`) is constant after its last
  point;
* `nonlinear_phi` scales the dynamic recovery by `phim + (1 - phim) exp(-omega p)`
  (`NonlinearPhi`); `modified_visco` is the viscosity `K0 + Q (1 - exp(-b p))` of a flow
  `u^n exp(alpha u^(n+1))` (`ModifiedVisco`), `norton_hardening` the same with `alpha =
  0`; `sellars_tegart` and `hyperbolic` are the flow `Garofalo` (the cutoff of `hyperbolic`
  left out);
* `linear_drucker_prager` with `K = 1` is the cone `DruckerPrager` (`alpha = tan(beta) /
  3`, its dilatancy `tan(psi) / 3`), its radius and multiplier scaled by the option of the
  file: `use_sigma_c` (the yield stress in compression, the default here: the manual
  does not say which), `use_sigma_t` or `use_cohesion`; with `K < 1`, or kinematic
  hardening, it is an MFront law;
* the potentials written are named `ep` (a plastic flow) and `ev` (a viscous one), as the
  manual advises, numbered when there are several.

## Material files written

`write_zmat` writes the elastic, von Mises, Hill and porous materials of morphoGen as material
files of Z-mat, which read back as the same materials (the numbers in full, or to the
significant digits asked for): a `linear_elastic` behaviour (isotropic, cubic or
anisotropic elasticity, each component of the stiffness named, `y2323`, `y3131`,
`y1212`...), or a `gen_evp` behaviour of one von Mises potential on an isotropic
elasticity: `*flow norton` (`n`, `K`) or `plasticity`, one isotropic hardening
(`constant`, `linear`, `nonlinear`, `linear_nonlinear`, or `nonlinear_sum` for several
saturating terms; a linear hardening with several terms has no brick and is refused), one
brick per kinematic term (`linear` when `D = 0`, `nonlinear` otherwise, named `X1`,
`X2`... when several), and `**thermal_strain isotropic`. A behaviour identified on the
response of a morphology (`homogenization.identification`) thus goes back
to Z-set; in the interface, the tool "Z-set file of a behaviour" of the tab Solvers &
formats writes the behaviours of the workspace. Porous plasticity is written as a
`porous_plastic` behaviour of one porous potential: `*porous_criterion gurson` (`q1`,
`q2`; `q3 = q1²`, as in Z-mat, otherwise refused) with the table `fs f` of its effective
porosity (Tvergaard and Needleman's coalescence), `rousselier` (or `modified_rousselier`
with `q2`) or `elliptic` (`C`, `F`, numbers or tables of `f`), the flow, the kinematic
terms (the bricks of gen_evp) and `*isotropic_hardening` of the matrix, `*strain_nucleation` (`fn`, `en`, `sn`; `A`; `B`,
`e0`; the threshold `yield`), and the initial porosity in `*initialize_variable f` before
the behaviour (as in the examples of the manual). A behaviour of bricks
(`Material(bricks=...)`, [behaviours of bricks](bricks.md)) of one chain is written as a
`gen_evp` behaviour, one potential per mechanism (`ep` or `ev`, numbered when several)
with the criteria, flows and hardening terms that read back as its bricks (the table of
`zmat.COVERAGE`, `bricks.ZMAT`); a linear viscoelastic behaviour of bricks (springs and
dashpots on isotropic elasticities: Kelvin units, branches side by side) as a
`linear_viscoelastic` behaviour, the Prony series of its relaxation functions computed
exactly (`rheology.prony`: the zeros of the compliance of each chain), its weights `omega`
adding up to one. The resin of the [tutorial](tutorial_resin.md) (Burgers' network)
goes to Z-set this way and reads back with the same creep and relaxation (relative gaps
below 1e-10). Crystal plasticity and MFront behaviours are not written (their MFront
sources are).

## Z-set's simulator and optimizer

The tests of a material point of `morphogen.behaviours` (`Experiment`: tension, cycles,
creep, relaxation, shear, any history) go to Z-set's simulator (`Zrun -S`):
`zmat.zset_simulation(tests, "law.mat")` writes a `****simulate` input, a `***test` per
test, its `**load` the table of its times prescribing `eto` of the component the strain
drives (or `sig` of the one the stress drives) and zero stress on the others. The shears
of Z-set's strains are the components of the tensor: half the engineering shears of
morphoGen, which the files written and read account for. `Experiment.from_csv` reads the
outputs back (`# time eto11 sig11`, the header in a comment), to compare Z-set's
integration with morphoGen's.

`zmat.zset_identification(law, tests, folder, free=[...])` writes the same
identification as `calibrate` for Z-set's optimizer (`Zrun -o optimize`): the material
file with the variables `?R0`, `?C1`... in place of the free parameters
(`law.mat.tmpl`), the file of their starting values, the simulations, the measures
(`<test>.exp`) and `optimize.inp` (`levenberg_marquardt`, `nelder_mead` or `evolution`;
the variables between the bounds of `calibrate`; a comparison `g_file_file` per test,
weighted). A parameter must be one coefficient of the file as it is: those that
Drucker-Prager's angles scale and those of a linear viscoelastic behaviour (its Prony
series) are refused. Z-set's comparison takes the gaps relative to each measured value,
morphoGen's relative to the largest of each test: the optimum may differ a little. In
the command line, `morphogen behaviour fit law.yaml tests... --zset folder` writes it
from the values found; in the interface, the box *a project for Z-set's optimizer* of
*Identification on curves*.

`calibrate` has the optimizers of identification of Z-set: `method="trust_region"` (the
default, a Levenberg-Marquardt method within bounds), `"nelder_mead"` (the simplex) and
`"evolution"` (a differential evolution over the box of the bounds, a global search,
then polished by the trust region).

## Coverage of Z-mat's library

Status: *native* (morphoGen's kernels), *mfront* (translated into an MFront behaviour),
*elsewhere* (morphoGen has it in another form), *user* (an MFront law written by the
user), *no*.

| category | Z-mat | morphoGen | how |
|---|---|---|---|
| model | linear_elastic | native | isotropic, cubic, orthotropic, transverse, anisotropic |
| model | gen_evp | native | one potential of von Mises or Hill (Plasticity); the others as bricks (morphogen.behaviours: several potentials, other flows and hardenings) |
| model | reduced_plastic | native | as gen_evp |
| model | finite_strain crystal (Méric-Cailletaud) | elsewhere | crystal_plasticity, small and finite strains (CrystalPlasticity) |
| model | porous_plastic (one porous potential) | native | PorousPlasticity: small and finite strains, the CPU and the GPU |
| porous_criterion | gurson, rousselier, modified_rousselier, elliptic | native | GTN (q3 = q1², fs = f or a table: coalescence), Rousselier, Abouaf's elliptic (C, F tables of f) |
| porous_criterion | cam_clay, fkm, zhang_niemi, elliptic_aniso, elliptic_fiber | no |  |
| kinematic (porous_plastic) | linear, nonlinear | native | gurson and elliptic: the potential of σ - X (Besson & Guillemer-Neel 2003), four at most; not rousselier |
| strain_nucleation | constant, gaussian, exponential (yield) | native | Chu-Needleman; not crack_like, porosity_yield |
| porous_plastic | several porous potentials, Hf, Hp, *shear_anisotropy hill, broken_behavior, adiabatic_heating | no |  |
| model | damage elasticity, aniso_damage | user | an MFront law |
| model | hyper_elastic (Mooney, Ogden, Arruda-Boyce, neo-Hookean) | user | an MFront law; morphoGen's finite strains: Hencky's elasticity |
| model | linear_viscoelastic | native | the generalized Maxwell model of bricks (ShearBulk, Kelvin; Prony, prony): read, and written for the linear viscoelastic behaviours of bricks (springs and dashpots of isotropic elasticities) |
| model | viscoelastic_spectral | user | an MFront law |
| model | needleman, crisfield, chaboche, generalized debonding | elsewhere | cohesive zone elements (morphogen.fracture.cohesive) |
| model | diffusion, coefficient_diffusion | elsewhere | coupling.diffusion (transient) |
| elasticity | isotropic, cubic, orthotropic, transverse, anisotropic | native | young and poisson or G (mu) and K (kappa); y1111... or c11... in Z-set's order (c44 is y1212); transverse by El, Et, nult, nutt, Glt (or the old glt) or by c11, c12, c13, c33, c55; crystals turned by the orientations of their grains |
| elasticity | coefficients depending on the temperature | no |  |
| thermal_strain | isotropic | native | expansion (crystals: anisotropic); a constant secant alpha, so that ref_temperature changes no increment |
| criterion | mises | native |  |
| criterion | hill | native | hill1 ... hill6 (components 11, 22, 33, 12, 23, 31); Hill (F, G, H, L, M, N) for MFront with the models that need it |
| criterion | tresca | user | MFront's Hosford criterion with a large exponent |
| criterion | linear_drucker_prager | native | K = 1 (a cone), without kinematic hardening: the brick DruckerPrager, its radius and multiplier scaled by the option (use_sigma_c, the default here, use_sigma_t, use_cohesion); written with use_sigma_c |
| criterion | linear_drucker_prager with K < 1, cast_iron, karafillis_boyce, nouailhas, 2M1C | user | an MFront law |
| flow | plasticity | native | rate-independent |
| flow | norton | native | dp/dt = <f/K>^n (n >= 1; MFront otherwise) |
| flow | hyperbolic, sellars_tegart, double_norton, norton_exp, strain_hardening, modified_visco (norton_hardening), flow_sum of one or two Norton flows | native | bricks Garofalo (the cutoff of hyperbolic left out), DoubleNorton, NortonExp, StrainHardening, ModifiedVisco (morphogen.behaviours); MFront's user-defined viscoplastic flows with native=False |
| flow | gsell, function, inv_exp, interface_control, flow_sum_inv, exponential_crystal | user | UserDefinedViscoplasticity of MFront's brick |
| isotropic | constant, linear, nonlinear, linear_nonlinear, nonlinear_sum | native | Plasticity: three saturating terms at most, without softening; the bricks Linear and Voce otherwise (softening allowed) |
| isotropic | power_law | native | the brick Power (Swift) |
| isotropic | by_point, linear_pp | native | the brick Table: straight lines between the points, constant after the last one (as Z-set's tables) |
| isotropic | iso_table (tables of the temperature), nonlinear_v1, nonlinear_recovery, function | user | an MFront law |
| kinematic | linear, nonlinear | native | Prager, Armstrong-Frederick (four at most) |
| kinematic | nonlinear with a static recovery (M, m), nonlinear_ai, armstrong_frederick | native | the brick ArmstrongFrederick, the same convention: dX/dt = - C (J(X)/M)^m X/J(X) |
| kinematic | nonlinear_evrad, nonlinear_phi | native | the bricks BurletCailletaud, NonlinearPhi |
| kinematic | ziegler, aniso_nonlinear, nonlinear_with_crit | user | an MFront law |
| potential | several gen_evp potentials | native | the mechanisms of a chain of bricks (multi-mechanism models); MFront with native=False |
| potential | interactions between potentials | no |  |
| modifier | lagrange_rotate, lagrange_polar (finite strains) | elsewhere | finite strains: logarithmic strains (Hencky) of the loading paths |
| modifier | plane_stress | no | morphoGen's volume elements are 3D |
| simulation | ****simulate (material point, mixed loading tables) | native | the tests of morphogen.behaviours (Experiment: a component driven, the others free of stress) and the loading paths of simulate_point; written by zset_simulation, its outputs (.test, # time eto11 sig11) read by Experiment.from_csv |
| optimization | ****optimize levenberg_marquardt, nelder_mead, evolution | native | calibrate (method trust_region, nelder_mead, evolution) and discover (the bricks themselves); homogenization.identification for volume elements; written for Z-set by zset_identification (a template with ?variables, ***values, g_file_file) |
| optimization | augmented_lagrangian, sqp, ***constraint, ***function | no | bounds of the parameters only |
