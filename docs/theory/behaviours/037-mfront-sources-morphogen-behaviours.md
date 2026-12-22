# 37. MFront sources of morphoGen's behaviours (`io.mfront`)

**What is written.** `morphogen.io.mfront` writes the nonlinear materials of morphoGen as
MFront behaviours, for the codes that integrate MFront behaviours through its interfaces:
AMITEX_FFTP and Cast3M (`umat`), Abaqus (`abaqus`), Code_Aster, and MGIS (`generic`, as
morphoGen itself, §36). The values of the material are constants of the source.

* Von Mises elasto-(visco)plasticity: the brick `StandardElastoViscoPlasticity` of MFront,
  with Hooke's law, the Norton flow of the von Mises criterion (`Plastic`, rate
  independent, without viscosity), a `Linear` isotropic hardening ($R_0$, $H$) and a
  `Voce` term ($R_0 = 0$, $R_\infty = Q$, $b$) for each nonlinear term, an
  `Armstrong-Frederick` term ($C$, $D$) or a `Prager` term ($D = 0$) for each kinematic
  term: the conventions of §31 ($X = \tfrac23 C a$, $\dot a = \dot\varepsilon_p - D a\,\dot
  p$) are those of the brick. In finite strains, `@StrainMeasure Hencky`: the space of the
  logarithmic strain of §33.
* Porous plasticity (§49), the criterion of Gurson–Tvergaard–Needleman: the same brick
  with its porous criterion `GursonTvergaardNeedleman1982` (a Hill matrix: TFEL 5.2's
  `GeneralisedGursonTvergaardNeedleman`, §334) ($q_1$, $q_2$, $q_3$), the
  hardening and the flows of von Mises (`Plastic`, `Norton`), and the porosity in its
  implicit system (`porosity_evolution` with the `standard implicit scheme`, not its
  staggered one; $\theta = 1$). The residuals of the brick are then those of morphoGen's
  backward Euler: $\Delta\varepsilon_e - \Delta\varepsilon + (1 - f)\,\Delta p\,
  \partial\sigma_*/\partial\sigma$ (the plastic strain normal to the potential, its
  multiplier $(1 - f)\Delta p$ that of the equivalence of the plastic works for a criterion
  homogeneous of degree 1), the flow rule, and $\Delta f - (1 - f)\,\mathrm{tr}
  \Delta\varepsilon_p - \Delta f_n$, all at the end of the step; MFront's matrix stress
  solves the same potential, $x = 1/\sigma_*$ in $\Sigma_{eq}^2 x^2 + 2 q_1 f^*
  \cosh(\tfrac32 q_2 \Sigma_m x) - 1 - q_3 f^{*2} = 0$. The effective porosity is $f$
  ($f_c = 1$, beyond any porosity) or Tvergaard and Needleman's coalescence: MFront's
  $f^* = f_c + \delta\,(f - f_c)$ beyond $f_c$, $\delta = (f_u - f_c)/(f_r - f_c)$, reaches
  the ultimate porosity $f_u = (q_1 - \sqrt{q_1^2 - q_3})/q_3$ at $f_r$; $f_u = 1/q_1$, and
  $f_r = f_F$, when $q_3 = q_1^2$, otherwise $f_r$ is the porosity of morphoGen's slope
  $(1/q_1 - f_c)/(f_F - f_c)$ ($q_3 > q_1^2$, no ultimate porosity: morphoGen's kernel,
  below). The
  constant nucleation from $p = 0$ is MFront's power law of exponent 0 (`PowerLaw
  (strain)`, $f_n (p/e_n - 1)^0$ beyond $e_n = 10^{-200}$, integrated from $\max(p, e_n)$:
  $f_n e_n$ short of $A\,\Delta p$, its maximum nucleated porosity 1). The brick's porosity
  is a state variable whose initial value the solvers give: the source sets it to $f_0$
  while $p = 0$ (before the matrix flows the porosity is $f_0$, the elastic contribution
  to its growth being off), so that the natural state of its internal variables is zero,
  as for morphoGen's other exports: the elastic strain, $f$, $p$, the rupture of the brick
  and, with a nucleation, the nucleated porosity (9 or 10 variables). Its bounds differ
  from morphoGen's: the brick keeps its porosity below 0.985 of its upper bound ($1$, or
  $f_r$) and breaks the material (zero stress) beyond 0.984 of it, morphoGen keeps $f^*$
  below $0.995/q_1$; both where the material has lost nearly all its strength. Not the
  brick's, each for its reason (their sources hold morphoGen's kernel, below; only an
  anisotropic expansion is refused): Rousselier's criterion (MFront's
  `RousselierTanguyBesson2002`, $\Sigma_{eq}/((1 - f)\sigma_*) + \tfrac23 D_R f
  \exp(\tfrac32 q_R \Sigma_m/((1 - f)\sigma_*)) = 1$, puts the matrix stress in place of
  morphoGen's constant $\sigma_1$: homogeneous of degree 1, it is not §49's), the elliptic
  one (no such criterion in the brick), Chu and Needleman's Gaussian nucleation (MFront
  integrates the Gaussian exactly over a step, $\tfrac12 f_N(\mathrm{erf}((p + \Delta p -
  \varepsilon_N)/(\sqrt2 s_N)) - \mathrm{erf}((p - \varepsilon_N)/(\sqrt2 s_N)))$, morphoGen
  by backward Euler, $A(p + \Delta p)\,\Delta p$), the exponential one (none), a threshold
  of the nucleation (the power law integrates from its threshold), the other tables of
  the effective porosity, the kinematic hardening of §49 (MFront 5.1's brick: "kinematic
  hardening rules are not supported when coupled with a porosity evolution"). Compiled
  and integrated by MGIS
  along triaxial paths of the six components that grow the porosity (from 0.01 to 0.055
  in small strains, to 0.13 in finite strains), the laws follow the native kernels within
  10⁻¹⁰ of the stress scale (7·10⁻¹¹ rate-independent with Voce terms, 5·10⁻¹¹ Norton,
  7·10⁻¹¹ with the coalescence, 2·10⁻¹¹ with the nucleation, 5·10⁻¹¹ expanding, 3 to
  5·10⁻¹¹ in finite strains; 2 to 7·10⁻¹¹ for the cases of the tests): the equations are
  the same, only the tolerances of the two Newton methods differ. The AMITEX and Abaqus
  inputs take the porous phases; called as AMITEX (umat) and Abaqus (abaqus) call them,
  with the internal variables of MFront's examples starting at zero, a viscous GTN with
  the coalescence and the nucleation follows the kernel within 5·10⁻¹¹ (7·10⁻¹¹ expanding,
  in Abaqus).

  The porous plasticities that the brick does not match hold morphoGen's own integration
  of a point, as the crystals of finite strains: the C port of the kernels
  (`behaviours.cu`, that of the GPU, which `tests/test_gpu.py` compares with the Numba
  kernels point by point) compiled as host C++ in the source, its `porous_update` called
  with the row of parameters of the porous point and its internal variables, so that the
  law is morphoGen's by construction. A behaviour of the `Default` DSL: the strain
  $\varepsilon + \Delta\varepsilon$, in TFEL's components ($\sqrt2$ times the shears, 12,
  13, 23), is turned to morphoGen's (engineering shears, 23, 31, 12), the stress and the
  consistent tangent of the kernel back to TFEL's ($\sqrt2$ for each shear index); in
  finite strains `@StrainMeasure Hencky`, the update in the space of the logarithmic
  strain as in §33 (the stress conjugate to it and its tangent, which MFront turns to the
  Cauchy stress and the operator of the interface). The thermal strain is morphoGen's,
  $\alpha(T + \Delta T - 293.15)$ (logarithmic in finite strains), in the source, so that
  the abaqus interface takes these laws expanding in finite strains too. Their auxiliary
  state variables: the elastic strain (small strains), the internal variables of the
  kernel (`MorphogenState`: 10, and 6 per backstress), the cumulated plastic strain and
  the porosity (18 or 12 without backstresses); their natural state, zero, is the porosity
  $f_0$. Compiled and integrated by MGIS along the triaxial paths, which grow the porosity
  from 0.01 to 0.06–0.14 (from 0.05 to 0.09–0.15, elliptic), Rousselier's criterion with
  the Gaussian nucleation and, viscous, with the exponential one, both from thresholds,
  the elliptic criterion (tables of the porosity) with Armstrong–Frederick and Prager
  backstresses, GTN with a table of $f^*$, a threshold of the constant nucleation and a
  backstress, and with the coalescence of $q_3 > q_1^2$ and two backstresses, expanding,
  in small and finite strains, follow the native kernel to the roundoff: within
  9·10⁻¹⁶ of the stress scale in small strains, 2 to 6·10⁻¹⁴ through MFront's logarithmic
  strain, and with the same Newton iterations (42 to 45) in a tension whose free
  components need the tangent (10⁻¹³). Called as AMITEX (umat) and Abaqus (abaqus,
  expanding too) call them, Rousselier's criterion and GTN with a table of $f^*$ follow it
  within 9·10⁻¹⁶.
* Méric–Cailletaud crystal plasticity, in small strains: an implicit scheme of the
  equations of §32, written out. The unknowns are the elastic strain and the slips, the
  residuals $\Delta\varepsilon_e - \Delta\varepsilon + \sum_s \Delta\gamma_s m_s$ and
  $\Delta\gamma_s - \Delta t\,\langle(|\tau_s - x_s| - r_s)/K_s\rangle^{n_s}\,
  \mathrm{sign}(\tau_s - x_s)$, with $x_s = C_s(\alpha_s + \Delta\gamma_s)/(1 +
  D_s|\Delta\gamma_s|)$ and $r_s = \tau_{0,s} + Q_s\sum_r h_{sr}(1 - e^{-b_s(v_r +
  |\Delta\gamma_r|)})$; Newton's method with its Jacobian by finite differences, to
  $10^{-13}$; then $\alpha_s$, the cumulated slips $v_s$ and $p$ ($\Delta p =
  \sqrt{\tfrac23\,\Delta\varepsilon_p:\Delta\varepsilon_p}$). The elasticity of the crystal
  is the nine orthotropic constants of its stiffness in its axes, from its compliance $S$
  (morphoGen's Voigt order): $E_i = 1/S_{ii}$, $\nu_{12} = -S_{21}E_1$, $\nu_{23} =
  -S_{32}E_2$, $\nu_{13} = -S_{31}E_1$, $G_{23} = 1/S_{44}$, $G_{13} = 1/S_{55}$, $G_{12} =
  1/S_{66}$, given in MFront's order ($E_1$, $E_2$, $E_3$, $\nu_{12}$, $\nu_{23}$,
  $\nu_{13}$, $G_{12}$, $G_{23}$, $G_{13}$); a stiffness that couples normal and shear
  components is refused. The slip systems are morphoGen's, as their Schmid tensors $m_s
  = \mathrm{sym}(l_s\otimes n_s)$ written in TFEL's components (11, 22, 33, then $\sqrt2$
  times 12, 13, 23: §36), so that the families, the order of the systems, their
  parameters and the interaction matrix are morphoGen's whatever MFront's own
  crystallography, and $\tau_s = \sigma : m_s$ is the scalar product of the vectors of
  $\sigma$ and $m_s$. The behaviour is orthotropic: the solver turns it to the axes of
  each grain.

* Méric–Cailletaud crystal plasticity in finite strains: morphoGen's own integration of
  a point (`cp_finite`, §33: the slips solved with the exponential map to second order,
  the substeps, $P$ and its consistent derivative $\partial P/\partial F$), wrapped in a
  behaviour of the `DefaultFiniteStrain` DSL. The C port of the kernels for the GPU
  (§35) is compiled for the host: its functions inline, its constants `constexpr` in the
  namespace of the behaviour (as macros they would reach the headers of TFEL, whose
  enumerations use some of their names), the constants of the material (the slip systems
  in the axes of the crystal, the parameters of each system, the interaction matrix, the
  stiffness) written after it. The internal variables of the kernel are an array of
  auxiliary state variables (and the cumulated plastic strain, a variable of its own);
  the Cauchy stress, $P F^T/J$, goes to MFront, and the tangent is $\partial P/\partial
  F$ (`DPK1_DF`) of the kernel. MFront's brick of finite strain single crystals updates
  $F_e$ with $I - \sum_s\Delta\gamma_s N_s$ renormalized by the cube root of its
  determinant, which differs from §33 at the second order of the slips: hence the kernel.
* Elasticity in finite strains, for the exports of finite strains: Hencky's (§33), the
  stress conjugate to the logarithmic strain linear in it (`@StrainMeasure Hencky`),
  with the Lamé coefficients or the nine orthotropic constants in the axes of the
  crystal.
* Learned laws (§57; `learning/mfront.py`): a material whose `learned` names a trained
  model, its trained parameters constants of the source (their shortest decimal forms,
  which read back to the bit) and the forward pass of the model and its consistent
  tangent morphoGen's C++ port of the models (`learning/learned.cpp`, line by line from
  their NumPy and Numba functions: the perceptron, the input-convex potential and its
  Hessian, the gated recurrent unit, the Newton solve of the incremental potential of the
  standard model and its Schur complement), in a behaviour of the `Default` DSL. In small
  strains, the law of the strain. In finite strains, a law of the logarithmic strain with
  `@StrainMeasure Hencky`, whose strain is $\tfrac12\ln C$ and whose stress is the $T$
  conjugate to it: the very $T$ of the model, and its tangent $\partial T/\partial H$,
  which MFront turns to the Cauchy stress and to the operator of the interface; a law of
  the Green–Lagrange strain with `@StrainMeasure GreenLagrange` ($E$, $S$, $\partial
  S/\partial E$). The state of the recurrent network and the internal variables of the
  standard model are an array of auxiliary state variables (`LearnedState`, zero at the
  natural state); the strain at the start of a step, an input of the recurrent network,
  is MFront's `eto`, the strain that morphoGen's learned points keep. The thermal strain
  is morphoGen's, $\alpha\,(T - 293.15)$ with $\alpha$ the expansion tensor in the axes of
  the material (shear components too), taken out of the strain the model sees at the end
  and at the start of the step; in finite strains out of $\tfrac12\ln C$, the split of the
  Hencky points of the learned laws (§57). A law in the axes of its material (`oriented`,
  the default) is orthotropic (`@OrthotropicBehaviour`; `@AbaqusOrthotropyManagementPolicy
  MFront` in finite strains): the solver gives it the strain in the axes of each grain, as
  for the crystals; a law in the axes of the sample is isotropic. Components: TFEL's (11,
  22, 33, then $\sqrt2$ times 12, 13, 23) in the behaviour, morphoGen's Voigt order (11,
  22, 33, 23, 31, 12, engineering shears of the strains) in the model and its port, as in
  the sources of the porous kernel: $e_{V_i} = c_i\,\varepsilon_i$, $\sigma_i = c_i\,
  s_{V_i}$, $D_{ij} = c_i c_j K_{V_i V_j}$ with $V = (0, 1, 2, 5, 4, 3)$ and $c = (1, 1, 1,
  \sqrt2, \sqrt2, \sqrt2)$. The tangents of the potential and of the standard model are
  declared symmetric (`@ProvidesSymmetricTangentOperator`), those of the perceptron and
  of the recurrent network not (`@ProvidesTangentOperator`). A step of the standard model
  that stops without converging keeps the last iterate, as morphoGen's points do; a
  stress or a tangent that is not finite fails the integration. Refused: a law of the
  Green–Lagrange strain that expands, in finite strains (its split of the Hencky points,
  $E_m = (\exp(2 H_m) - I)/2$, is not written: train the law of the logarithmic strain),
  and a law in the axes of the sample with an anisotropic expansion (the orientations of
  the grains would turn the expansion, not the law). The command `morphogen mfront`, the
  AMITEX exports and the Abaqus inputs take the learned phases as the others.

  Compiled and integrated by MGIS, the four models (small networks, their parameters
  moved off their start, set up on the orthotropic crystal of §57, whose three shear
  moduli 60, 40 and 20 GPa differ) follow morphoGen's integration of the same laws at a
  material point along paths of the six components to the round-off: $4.5\cdot10^{-17}$
  to $5.6\cdot10^{-16}$ of the stress scale in small strains, $4.8\cdot10^{-15}$ to
  $1.9\cdot10^{-14}$ through MFront's Hencky strain and $9\cdot10^{-16}$ to
  $6.2\cdot10^{-15}$ through its Green–Lagrange strain, heated (by 60 K in small strains,
  600 K in finite strains: $\alpha\Delta T$ up to 1.8 %) and turned by (30°, 50°, 70°). In
  tensions whose free components need the tangent, the potential and the standard model
  take the same Newton iterations as morphoGen's points (their stresses within
  $3\cdot10^{-16}$ to $2.8\cdot10^{-13}$). The tangents of the compiled laws, from states
  of the models off zero and heated, are the central differences of their stresses in
  MGIS's components ($\partial\sigma/\partial\varepsilon$; $\partial P/\partial F$ in
  finite strains) to $2.6\cdot10^{-12}$ to $1.3\cdot10^{-10}$; those of these perceptrons
  and recurrent networks are far from symmetric (7 to 33 % of their largest entries), so
  that Newton's method with their symmetric part, which MGIS through morphoGen gave its
  solvers, did not solve their free components; MGIS through morphoGen now passes the
  tangents that are not declared symmetric whole (§36), and the tensions of the four
  models at a material point take the iterations of morphoGen's own learned points, as
  on voxels beside a stiff phase (with GMRES, the perceptron and the recurrent network;
  their symmetric parts, forced, take more iterations or fail). The shear order: the linear law of the
  crystal (the perceptron's network silenced, its linear term fitted) answers TFEL's
  slots 12, 13 and 23 with $2G_{12}$, $2G_{13}$ and $2G_{23}$ (40, 80 and 120 GPa: the
  $\sqrt2$ of both components), the other shear entries zero, and turned, the shears
  23, 31 and 12 of the sample give the stresses of morphoGen's turned law. Called as
  AMITEX (umat: the coefficients and the axes of each zone of a polycrystal, the numbers
  of coefficients and internal variables of MFront's example of Cast3M) and Abaqus
  (abaqus: the `*ORIENTATION` of the sections; in finite strains the axes of the
  orthotropic laws in their first six state variables) call them, the learned phases of
  the exports give morphoGen's curves: $2.6\cdot10^{-16}$ to $1.2\cdot10^{-15}$ (umat) and
  1.5 to $4\cdot10^{-13}$ (abaqus, whose input writes the axes with twelve digits) in
  small strains, $1.7\cdot10^{-15}$ to $8.8\cdot10^{-15}$ and up to $9\cdot10^{-13}$ in
  finite strains (`tests/test_learning_mfront.py`).

**Thermal expansion** is exported in small strains: `thermal_expansion` of the Hooke
potential of the brick (von Mises; Hill's criterion also takes three principal values in
the axes of the sample, which MFront then restricts to three dimensions), and
`@ComputeThermalExpansion` of the crystals (one coefficient, or three principal values
in the axes of the crystal, which the orientations of the grains turn as they turn
morphoGen's tensor); a tensor with shear components in those axes is refused. Its two
reference temperatures (of the expansion and of the initial geometry) are MFront's
defaults, 293.15 K, the natural temperature of morphoGen's MFront behaviours, to which
MGIS adds the change of temperature of the paths: MFront's `α (T - 293.15)` is then
morphoGen's `α ΔT`. Compiled and integrated by MGIS, a viscoplastic von Mises cycle, Hill's
criterion with an orthotropic expansion along the six components of a path, and a cubic
crystal with an orthotropic expansion in two orientations follow the native kernels
within 10⁻⁸ while the temperature changes (by up to 100 K: a thermal stress `E α ΔT` of
tens of MPa). In finite strains the coefficients differ: MFront's is a mean one, its
Hencky brick stretching by `1 + α ΔT` (with F held, its thermal stress is that of
`ln(1 + α ΔT)` to eight digits), morphoGen's that of the logarithmic strain `α ΔT`. The
brick gets the mean coefficient whose stretch is `exp(α ΔT)`, `(exp(α θ) - 1) / θ` with
`θ = T - 293.15`, written by its series (five terms, without the singularity at θ = 0):
von Mises and Hill with an orthotropic expansion then follow the finite kernels within
10⁻¹¹ along a tension and a shear over 600 K. The crystals and Hencky's elasticity of
finite strains, whose sources hold morphoGen's own kernels, compute its logarithmic
thermal strain `α ΔT` themselves: a turned crystal and Hencky's elasticity, isotropic and
cubic, follow the kernels within 10⁻⁸ over 600 K. The Abaqus inputs start their nodes
at 293.15 K when a material expands (`*INITIAL CONDITIONS, TYPE=TEMPERATURE` on the
node set `ALL_NODES`; Abaqus starts them at 0 otherwise), so that their steps give
absolute temperatures, 293.15 K plus morphoGen's change of temperature: the MFront
laws count their expansion from there, `*EXPANSION` from the initial temperature:
CalculiX, its step at 393.15 K, gives an isotropic grain and a turned anisotropic one,
each with its expansion (three principal values in the axes of the crystal), the
stresses of morphoGen for a homogeneous strain and a heating of 100 K (to its printed
digits, 10⁻⁵).
Called as Abaqus calls them (TEMP from 293.15 K, and DTEMP), von Mises, a turned
crystal and Hill's criterion, each expanding, follow the kernels within 10⁻⁸ along the
six components of a path whose temperature changes by 60 K; in finite strains, Hencky's
elasticity (isotropic: 4·10⁻¹⁵; cubic, turned: 2·10⁻¹²) and a turned crystal (6·10⁻¹¹)
over 600 K. MFront's abaqus interface has no stress-free expansion in finite strains
(its handler of the expansion is null there: the law fails at the first increment,
PNEWDT < 1, even at a constant temperature), so the inputs refuse the brick's expanding
laws of finite strains (von Mises, Hill, GTN); morphoGen's own sources (the crystals,
Hencky's elasticity, the porous kernels, the learned laws) subtract their thermal strain
themselves and are not concerned. From TFEL 5.2 on, a user's law of finite strains that
declares a stress-free expansion (`mfront-query --compute-stress-free-expansion`, §36) is
refused as well; with TFEL 5.1 it cannot be told. The AMITEX_FFTP exports refuse every expanding
phase written as an MFront law: their loadings carry no change of temperature.

**State variables.** The elastic strain (6), then the back strains of the kinematic terms
(6 each) and the cumulated plastic strain (von Mises), or the slips, the cumulated slips
and the kinematic variables of the systems and the cumulated plastic strain (crystals):
$7 + 6k$ and $7 + 3N$ internal variables, as the interfaces `umat` and `abaqus` count
them in three dimensions; in finite strains, those of the kernel and $p$ (crystals),
none (elasticity). The learned laws: the state of the recurrent network (`hidden`
values) or the internal variables of the standard model (`internal`), none for the
perceptron and the potential, in small and finite strains.

**Agreement.** Compiled with the `generic` interface and integrated through MGIS (§36),
against morphoGen's kernels along the same paths (the largest differences of the
stresses, relative to the largest stress):

| Behaviour | Differences |
|---|---|
| von Mises, viscous, two Voce and two kinematic terms: cyclic tension with shear / tension to 30 % then shear (logarithmic space) | 1.9·10⁻¹¹ / 5.2·10⁻¹³ |
| von Mises, rate-independent, Voce and Armstrong–Frederick terms (the same paths) | 1.8·10⁻¹¹ / 2.8·10⁻¹² |
| von Mises, perfect plasticity (the same paths) | 2.4·10⁻¹² / 4.1·10⁻¹² |
| octahedral systems, Franciosi's interactions, three orientations | 2.6·10⁻¹⁰, 1.1·10⁻¹⁰, 5.5·10⁻¹¹ |
| octahedral and cube systems with their own parameters, three orientations | 3.2·10⁻¹⁰, 2.4·10⁻¹⁰, 3.0·10⁻¹⁰ |
| {110} and {112} systems of bcc crystals (24), isotropic elasticity, three orientations | 8.5·10⁻¹⁰, 9.1·10⁻¹¹, 2.5·10⁻¹⁰ |

The paths take the same steps, except one that the MFront scheme of the 24 bcc systems
divided once (its flow rule is written as rates, which morphoGen's kernel avoids, §32);
the curves agree at the times of both.

**AMITEX.** The nonlinear materials of an AMITEX export are these MFront behaviours,
compiled by the script of the export with the `umat` interface, the interface of Cast3M
that AMITEX calls (the library `mfront/src/libUmatBehaviour.so`, the laws
`umat<behaviour>`). Their coefficients are those that this interface imposes in three
dimensions: YOUN, NU, RHO, ALPH (isotropic behaviours), or the nine orthotropic constants,
the axes V1, V2 of the material (the first two rows of the rotation of each grain, a
value per zone, as the N1, N2 of `elasaniso`), RHO and ALP1, ALP2, ALP3 (orthotropic
behaviours); no thermal expansion, internal variables zero at the start. MFront's
example of Cast3M (`castem/<behaviour>.dgibi`) confirms the numbers of coefficients and of
internal variables. Called as AMITEX calls the laws of this interface (the components in
AMITEX's order xx, yy, zz, xy, xz, yz with engineering shear strains, the coefficients of
the material file, `DROT` the identity), an orthotropic elasticity with three distinct
shear moduli gives morphoGen's turned stiffness ($6\cdot10^{-16}$), and the exported
crystal morphoGen's kernel along a path of the six strain components ($10^{-10}$ at
three orientations). AMITEX itself was not run. The unit strains of the apparent
stiffness are not exported with nonlinear materials, whose runs follow loading paths.

In finite strains, the crystal of morphoGen's kernel in an MFront source gives the curves
of the kernel: $2.5\cdot10^{-12}$ to $4.4\cdot10^{-12}$ along a path of the six components
of the gradient, $2.2\cdot10^{-12}$ to $1.6\cdot10^{-10}$ in a tension whose other
components are free (octahedral systems with Franciosi's interactions; octahedral and
cube systems; two orientations), with the same Newton iterations of the material point,
which the consistent tangent of the source gives.

**The user's MFront laws.** A material with its own MFront behaviour (its `mfront` key)
goes to AMITEX and Abaqus inputs too: its source, compiled with the interface of the code
(MGIS describes it: its symmetry, its material properties in the order of their
declaration, its internal state variables), its parameters in `<behaviour>-parameters.txt`
in the directory of the runs (which the compiled code reads). For AMITEX (`umat`), the
coefficients that the interface imposes come first: the elastic constants of the material,
its density, no thermal expansion, unless the behaviour has material properties of their
glossary names (`YoungModulus`, ...), which the interface merges into them; then the other
material properties of the behaviour; at least one internal variable. For Abaqus, the
material properties of the behaviour are the constants (one at least), its internal
variables `*DEPVAR` (none without them), and a material per phase,
`ABAQUSBEHAVIOUR_<B>_3D_PHASE<p>` (the dispatcher ignores what follows the hypothesis; the
name of the behaviour has no underscore). Behaviours of the kinematics of the export
given by their source (in finite strains, written in the deformation gradient or with
Hencky's or Green–Lagrange's strain measure), without external state variables but the
temperature. MFront's examples (of Cast3M and
Abaqus) confirm the numbers of coefficients and internal variables of an isotropic law
without material properties, an orthotropic crystal and a law whose moduli have glossary
names with a material property of its own; called as AMITEX and Abaqus call them (each
zone, the axes of the orientations), the laws give morphoGen's integration of the same laws
through MGIS, a parameter of the crystal changed by its file.

**Abaqus.** The Abaqus inputs of conforming meshes and of voxel meshes (`.inp`, read by
CalculiX too) define the materials of the phases. The elastic ones: `*ELASTIC` (isotropic: $E$, $\nu$;
crystals: the 21 constants of `TYPE=ANISOTROPIC` in the axes of the crystal, D1111,
D1122, D2222, D1133, D2233, D3333, D1112, D2212, D3312, D1212, D1113, D2213, D3313,
D1213, D1313, D1123, D2223, D3323, D1223, D1323, D2323: Abaqus's components 11, 22, 33,
12, 13, 23 and engineering shear strains, from morphoGen's 11, 22, 33, 23, 31, 12),
`*EXPANSION` and `*DENSITY` (when a material expands, the nodes start at 293.15 K and the
steps give absolute temperatures: see the thermal expansion of the MFront sources). The
nonlinear ones are these MFront behaviours, compiled with
the `abaqus` interface (their sources in `<stem>_mfront`, the command in the header of the
input): a behaviour `B` is the material `ABAQUSBEHAVIOUR_B_3D`, that the dispatcher of
MFront (its `umat.cpp`) splits at its underscores into the library
`libABAQUSBEHAVIOUR.so` and the function `B_3D`, so that the names of the behaviours have
none; with `*DEPVAR` (the internal variables above) and `*USER MATERIAL, CONSTANTS=1`, a
zero, because the interface asks one constant of laws without material properties (the
values are in the source). The sections of the grains of polycrystals carry their
`*ORIENTATION` (rectangular, the axes [100] and [010] of the crystal, the first two rows of
its rotation), in whose axes Abaqus gives the strains to the laws and the elastic
constants apply.

The voxel meshes of polycrystals (the labels of their grains and the orientations of
these) have a section per grain, with its orientation. CalculiX (2.17), under a homogeneous
strain of a box of tetrahedra in two grains and of voxels (8 integration points each) in
two grains, gives the stresses of morphoGen in both: an isotropic grain, and a grain of 21
distinct
anisotropic constants turned by its orientation (CalculiX prints its stresses in the axes
of the orientation; turned back to the axes of the sample, they agree to the digits it
prints, $10^{-6}$). Called as Abaqus calls the laws of the `abaqus` interface (the
components 11, 22, 33, 12, 13, 23 in the axes of the orientation of the section, with
engineering shear strains, the constant and the internal variables of the input), the
MFront laws of an input give morphoGen's curves along a path of the six strain components:
$1.3\cdot10^{-12}$ (von Mises), $8.4\cdot10^{-11}$ and $3.2\cdot10^{-11}$ (a crystal with
Franciosi's interactions, two orientations). Abaqus itself was not run.

**Finite strains.** The AMITEX exports and the Abaqus inputs of finite strains
(`kinematics="finite"`; in a run, the kinematics of its paths) take every phase but
the voids as an MFront law of finite strains: Hencky's elasticity for the elastic
ones (the native laws of AMITEX and `*ELASTIC` are other elasticities in finite
strains), von Mises in the space of the logarithmic strain, crystals by morphoGen's
kernel, the user's laws of finite strains. AMITEX: `Small_Perturbations` false, the
loadings of the paths the nine components of the displacement gradient and of the
nominal stress (morphoGen's gradient is upper triangular: the lower triangle is
prescribed zero); its laws receive the deformation gradients at the start and the end
of each increment (`DFGRD0`, `DFGRD1`) and return the Cauchy stress. The `umat`
interface handles the strain measures of the laws by functions of its own:
`umat<behaviour>_malls` computes the logarithmic strain of the laws of Hencky's measure
from the gradients and converts the stress conjugate to it (`_frst`: Green–Lagrange's
strain), while the laws written in the deformation gradient (the crystals) are
`umat<behaviour>`. Abaqus (steps with `NLGEOM=YES`): MFront's abaqus interface takes
the orthotropic laws of finite strains only with their axes in their first six state
variables (`@AbaqusOrthotropyManagementPolicy MFront`, which morphoGen's sources
declare for the abaqus interface alone and the user's orthotropic laws must declare)
and the deformation gradients in the axes of the sample: the sections of the laws of
finite strains have no orientation, and `*INITIAL CONDITIONS, TYPE=SOLUTION` gives each
grain the axes [100] and [010] of its crystal (the first two rows of its rotation),
then zeros: as many values for every set, the largest number of state variables of
the input, seven on the line of the set and eight on each following line, as Abaqus
reads them. Called as AMITEX calls them (NDI 2, the gradients in Fortran's order, the
coefficients and the axes of each zone) and as Abaqus calls them (NDI 3, JSTEP(3) = 1,
the state variables of the initial conditions), along a path of the six components of
the gradient whose principal axes turn, the laws give morphoGen's Cauchy stress:
$3.5\cdot10^{-15}$ (Hencky, isotropic), $2.4\cdot10^{-14}$ to $2.7\cdot10^{-14}$ (Hencky,
a cubic crystal in three grains), $1.1\cdot10^{-13}$ (von Mises, two Voce and two
kinematic terms) and $2.2\cdot10^{-12}$ to $3.9\cdot10^{-12}$ (crystal plasticity, three
grains) through `umat`; the same through `abaqus`, up to $2.9\cdot10^{-11}$ for the
turned crystals, whose axes the input writes with twelve digits. MFront computes the
logarithmic strain of these interfaces in a setting it calls Eulerian, built on the
eigenvectors of $C$: von Mises with kinematic hardening pulled to 30 % then sheared
follows the curves of §33 to $3.3\cdot10^{-13}$. The user's laws (von Mises in Hencky's
space, Saint-Venant–Kirchhoff's elasticity written in the deformation gradient with its
moduli as material properties, an orthotropic Hencky elasticity with three distinct
shear moduli) give their integration through MGIS: $1.7\cdot10^{-16}$ to
$8.5\cdot10^{-13}$. AMITEX and Abaqus themselves were not run.
