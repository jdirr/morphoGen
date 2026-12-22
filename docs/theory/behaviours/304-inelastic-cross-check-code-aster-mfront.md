# 304. An inelastic cross-check against Code_Aster and MFront: a notched round bar (`validation.notched_bar`)

The linear studies of Code_Aster check morphoGen's elastic and thermal finite elements to
the round-off (§111). This section checks the inelastic solver of bodies the same way: the
bulk of the crack solvers (`fracture.cohesive`, `fracture.bulk`, §46 and §51) without
interface elements. Code_Aster (EDF) solves the same discrete problem, and MFront's brick
`StandardElastoViscoPlasticity` (Helfer et al. 2015) integrates its points, compiled from
the source that morphoGen exports (`io.mfront`, §37). The elements, the assembly, Newton's
method and the integration of the laws are then implemented twice, independently, so the
two histories should agree to the tolerances of the iterations. This is code verification
by comparison with another code (ASME 2019; Oberkampf & Roy 2010). It checks that the
discrete problem is solved as written, not that the discretization converges.

**The bar.** A round bar of radius `R = 5` mm and length `L = 30` mm along `x`. A circular
groove of radius `ρ = 4` mm at mid-length leaves a root radius `r0 = 3` mm. Its centre lies
`c = r0 + ρ = 7` mm from the axis, so the radius of the bar is

    r(x) = c - sqrt(ρ² - s²)  for |s| < a,   r(x) = R  elsewhere,   s = x - L/2,

with `a = sqrt(ρ² - (c - R)²) = sqrt(12)` mm, the half width of the groove at the surface.
The volume `V = π ∫ r² dx` has a closed form (`exact_volume`):

    V = π [R² (L - 2a) + 2a (c² + ρ²) - 2a³/3 - 2c (a sqrt(ρ² - a²) + ρ² asin(a/ρ))]
      = 2098.107 mm³.

**The mesh** (`notched_bar_mesh`) is structured and deterministic, and needs no mesher:
- The unit disk is cut into `n` rings: the centre, then `6j` nodes on the circle of radius
  `j/n`, and the `6 (2j - 1)` triangles of its six sectors between the rings `j - 1` and `j`.
- The disk is scaled to `r(x_k)` at `m + 1` stations `x_k = L/2 (1 + sinh(β ξ_k)/sinh β)`,
  `ξ_k` evenly spaced on `[-1, 1]` (`β = 2`: the stations closer at the root). `m` is even,
  so the root section is a station.
- Each prism between two stations is cut into three tetrahedra by the diagonals of its
  quadrilateral sides. With the corners `a < b < c` of its triangle numbered in the disk,
  they are `(a_k, b_k, c_k, c_{k+1})`, `(a_k, b_k, b_{k+1}, c_{k+1})` and `(a_k, a_{k+1},
  b_{k+1}, c_{k+1})`: each side gets the diagonal from its corner of lower number at the
  lower station, which depends on the side alone, so neighbouring prisms share it.
- The odd layers take the corners in decreasing order. A mesh of one slant couples the
  tension with a twist: under the cyclic tension below, a torque of 200 N mm, 3 % of the
  elastic limit of the root in torsion. Alternate slants cancel it to the round-off.
- The sides of the prisms are planar trapezoids, so the mesh fills the polygonal body
  exactly: its volume is `A_n ∫ s(x)² dx`, `A_n = 3n sin(π/(3n))` the area of the outer
  polygon of the unit disk and `s` the radius interpolated linearly between the stations
  (Simpson's rule is then exact).
- The groups: the nodes of the end `x = 0` (clamped) and of the end `x = L` (moved), and
  the elements of the two layers on either side of the root section (the notch).

The default, `n = 4` and `m = 24`, has 6,912 tetrahedra and 1,525 nodes, an element of
about 0.75 mm at the root.

**The discrete problem.** In each linear tetrahedron the strain `ε_e = B_e u_e` is
uniform, so one point integrates it. At each instant `t_n` the displacement solves

    Σ_e V_e B_eᵀ σ_e(ε_e(u), α_e,n-1, Δt_n) = 0   (the free degrees of freedom),

with `u = 0` on the end `x = 0` and, on the end `x = L`, the rigid motion of infinitesimal
kinematics `u_x = d(t)`, `u_y = -θ(t) z`, `u_z = θ(t) y` (a rotation `θ` about the axis).
The internal variables `α_e` are integrated by backward Euler over each step, from those
of the last converged step. Newton's method uses the consistent tangents. The reactions
on the moving end are the internal forces of its nodes: the force `F = Σ f_x` and the
torque `M = Σ (y f_z - z f_y)`.

**The laws** (MPa, s):
- *Cyclic case*: von Mises elasto-viscoplasticity, `E = 200,000`, `ν = 0.3`. The yield
  function is `σ_eq - R(p)`, with linear hardening `R = R0 + H p` (`R0 = 300`, `H = 2,000`).
  Norton's flow `ṗ = <(σ_eq - R)/K>^N` (`K = 150`, `N = 5`) drives `ε̇p = 3/2 ṗ s/σ_eq`.
- *Case of tension and torsion*: rate-independent porous plasticity (§49) with the criterion
  of Gurson, Tvergaard and Needleman (Gurson 1977; Tvergaard 1981; Tvergaard & Needleman
  1984): `(Σ_eq/σ*)² + 2 q1 f* cosh(3 q2 Σ_m/(2σ*)) - 1 - q1² f*² = 0`, `σ* = R(p)` the
  stress of the matrix (`R0 = 300`, `H = 1,500`), `q1 = 1.5`, `q2 = 1`. The plastic strain
  `ε̇p = (1 - f) ṗ ∂σ*/∂σ` grows the porosity, `ḟ = (1 - f) tr ε̇p + A ṗ`, from `f0 = 0.02`,
  with a constant nucleation `A = 0.04` (Chu & Needleman 1980) from the onset of flow.
  The effective porosity `f*` is Tvergaard and Needleman's coalescence from `fc = 0.1` to
  `fF = 0.25`; the porosity stays below `fc`, so the coalescence is written but not reached.

Both are laws that `io.mfront` writes as MFront's own brick (`mfront_brick`), with its
`Norton` or `Plastic` flow, its `GursonTvergaardNeedleman1982` criterion, its porosity in
the implicit system (`standard implicit scheme`) and its `PowerLaw (strain)` nucleation of
exponent 0 (§37). Code_Aster therefore integrates them with MFront's implementation, not
with morphoGen's kernels.

**The loadings** (`cases`), `φ = 2π t/T`:
- *Cyclic*: `d = d0 sin φ`, `d0 = 0.06` mm, no rotation; two cycles over 80 s, 40 steps a
  cycle.
- *Tension and torsion*: `d = d0 (1 - cos φ)/2`, `d0 = 0.1` mm, and `θ = θ0 sin φ`, `θ0 =
  0.03` rad, a quarter of a cycle out of phase: the twist peaks at half the tension and
  reverses while the bar is pulled. One cycle in 60 steps.

The amplitudes bring the root far into plasticity, with a cumulated plastic strain up to
0.069 and 0.114. They grow the voids by up to 70 %: `f` reaches 0.034 where the mean stress
pulls, and falls to 0.018 where it pushes. They stay short of the coalescence and of any
rupture, and of any loss of ellipticity. The acoustic tensor `n · C_t · n` of the
consistent tangents (symmetrized) stays positive definite at every yielding point and
step: its smallest eigenvalue, over 40,000 directions `n`, is 4.3 % (cyclic) and 0.30 %
(porous) of the elastic one.

**morphoGen** (`run_morphogen`) solves the bar by `CohesiveProblem` with no interface
element and `bulk="points"` (one point per tetrahedron: §51). Newton's method of each step
starts from the elastic predictor: the increment of the prescribed displacements is spread
over the body by the elastic stiffness, factorized once, as Code_Aster's
`PREDICTION='ELASTIQUE'`. Starting from the displacement of the previous step instead, the
elements along the moving end take the whole increment and flow far beyond the solution.
In the porous case, the iterations then stall at the 26th step, as the twist unloads
while the tension still grows. That step is divided, and the run goes on in half steps: 95
steps instead of 60. The predictor changes where the iterations start, not their solution.
The iterations stop at a residual of `10⁻¹⁰` of the internal forces. The reactions and the
internal variables of each converged step are recorded.

**Code_Aster** (`write_aster_study`, `run_aster_study`) solves the same problem:
- *Mesh and model.* The same mesh (`LIRE_MAILLAGE`, its format) and `MODELISATION='3D'` on
  `TETRA4`, one Gauss point.
- *Law.* The source written by `write_mfront`, compiled in the job by `CREA_LIB_MFRONT`
  (`mfront --build --interface=generic`, MGIS) and used as `RELATION='MFRONT'`. Code_Aster
  asks an MFront behaviour for one material property at least, so the source leaves the
  Young's modulus and Poisson's ratio of the brick to it (`elastic_properties`:
  `YoungModulus`, `PoissonRatio`, given as `MFRONT=_F(LISTE_COEF=(E, ν))`).
- *Temperature.* The reference temperature of the exports, 293.15 K (`AFFE_VARC`).
- *Loading.* The instants of morphoGen's steps (`DEFI_LIST_REEL`, every digit). The end
  displacements are `DDL_IMPO`: a unit `DX` and the fields `-Z` and `Y` (`AFFE_CHAR_MECA_F`),
  times `d(t)` and `θ(t)` tabulated at the instants (`DEFI_FONCTION`, `FONC_MULT`).
- *Solution.* `STAT_NON_LINE` with MFront's consistent tangent, not symmetrized
  (`SYME_MATR_TANG='NON'`), the elastic prediction and `RESI_GLOB_RELA = 10⁻¹⁰`. Floating
  point exceptions are not trapped while it runs: MFront's iterations on the matrix stress
  of the porous criterion may overflow on their way (`cosh` of a large argument), which the
  brick handles, but which Code_Aster's traps abort.
- *Results.* The reactions `REAC_NODA` (`CALC_CHAMP`), their resultant and its moment
  about the axis on the moving end (`POST_RELEVE_T`). The mean cumulated plastic strain of
  the notch (`POST_ELEM`, `INTEGRALE` over the volume of its elements, divided by it). The
  cumulated plastic strain and the porosity of every point at every instant (`VARI_ELGA`),
  written by the command file as arrays of NumPy. Their columns come from MGIS
  (`getVariableOffset` of `EquivalentPlasticStrain`, `EquivalentViscoplasticStrain` and
  `Porosity` in the compiled library), not from Code_Aster's names, which are cut to 16
  letters.
- *Natural state.* The porosity of the export is `f0` until the matrix flows: the source
  sets it while `p = 0`, so its natural state is zero (§37). The zero of Code_Aster's
  initial state is therefore read as `f0`.

**What is compared** (`compare_histories`, `validation.comparison.trajectory_errors`).
Over all the steps `n`:
- the force, the torque (where the end turns) and the mean cumulated plastic strain of
  the notch, each relative to the largest magnitude of morphoGen's: `max_n |Q_n - Q*_n| /
  max_n |Q*_n|`;
- the cumulated plastic strain and the porosity, the largest absolute difference over all
  the points and all the instants.

Without twist the torque of both codes is zero to the round-off, about 10⁻¹¹ N mm, so its
relative difference means nothing: it is checked against `10⁻¹² F R` instead.

**Checked.**
- *Mesh.* The volume of the mesh equals that of its polygonal body within `2·10⁻¹⁶`. Its
  gap to `V` shrinks at about second order: −6.2 %, −0.94 % and −0.27 % for `(n, m) = (2, 8)`,
  `(4, 16)` and `(8, 32)`; −1.37 % for the default. The polygons lie inside the circles,
  while the chords lie outside the groove. The closed form of `V` agrees with a quadrature
  of `π r²` within `10⁻¹¹`. The mesh is conforming: every face is shared by two elements
  or lies on the surface, and their count is that of the ends and of the lateral surface.
- *Elastic steps.* Below the yield stress, morphoGen's force and torque are those of linear
  elasticity on the same mesh within `2·10⁻¹⁴` at every step. There is no plastic strain,
  the porosity stays `f0`, and without twist the torque is `3·10⁻¹³` N mm.
- *The two codes*, on the default mesh (Code_Aster 18.1.17 and MFront 5.1.0 of
  conda-forge):

| | cyclic (80 steps) | tension and torsion (60 steps) |
|---|---|---|
| largest force, torque | 15.79 kN, 0 | 12.41 kN, 13.72 kN mm |
| largest `p` (notch mean at the end) | 0.0686 (0.0525) | 0.1139 (0.0771) |
| force | 2.0 x 10⁻¹² | 8.7 x 10⁻¹² |
| torque | ≤ 1.2 x 10⁻¹¹ N mm in both | 1.3 x 10⁻¹¹ |
| mean `p` of the notch | 4.0 x 10⁻¹³ | 5.0 x 10⁻¹² |
| `p` of the points (absolute) | 2.0 x 10⁻¹³ | 1.1 x 10⁻¹² |
| `f` of the points (absolute) | | 2.7 x 10⁻¹³ |
| Newton iterations: morphoGen, Code_Aster | 311, 287 | 330, 327 |
| run time: morphoGen, Code_Aster | 26 to 35 s, 89 to 107 s | 31 to 39 s (73 s beside a build of the docs), 103 to 109 s |

The run times were measured in the container of the tests (4 cores) over three runs, with
other jobs running. Code_Aster's include the compilation of the law by MFront (6 to 7 s).
Its integrations of the points took 41 and 50 s, the factorizations of MUMPS 21 and 25 s.

*Tolerances.* The test asserts `10⁻⁸` on every difference. Both codes stop their
iterations at a relative residual of `10⁻¹⁰`, which leaves a relative error of each step of
that order times the ratio of the elastic to the tangent stiffness. The internal variables
carry it along the 60 to 80 steps. The MFront brick (`@Epsilon 10⁻¹⁴`) and morphoGen's
kernels integrate the points far more tightly. The measured differences are a thousand
times smaller still, since both iterations converge quadratically past the tolerance:
Code_Aster's converged steps end at relative residuals of `10⁻¹⁵` to `10⁻¹⁰`, most of them
below `10⁻¹²`. A difference in the equations shows far above the bound: 60 steps against
morphoGen's 95 half steps of the same porous case change the last force by 1.5 %.

*The scheduled job.* The workflow `programs.yml` of the repository runs this check weekly,
on a fresh environment of conda-forge: code-aster 18.1.17 (nompi), mfront 5.1.0, mgis 3.1
and calculix 2.24. It also runs the other tests that the CI skips for want of these
programs (MFront behaviours through MGIS and the sources exported to MFront, the studies
of Code_Aster, CalculiX).
- *The exports to the porous kernels.* Running these tests found that the sources of
  morphoGen's own porous kernels (§37) no longer compiled: their call of `porous_update` lacked the
  argument that symmetrizes the tangent. They now pass it, as the behaviour declares a
  symmetric tangent.
- *TFEL 5.1.0.* The `tfel-config` of conda-forge's build prints its compiler flags with
  NUL bytes after its prefix, which cut off the `-std=c++20` of the makefiles that MFront
  writes, so their `-ansi` wins. The job sets `CXXFLAGS="-O2 -std=c++20"`, which MFront
  places after `-ansi`.

Sources: EDF, *code_aster* 18.1.17 (conda-forge), the catalogues of `CREA_LIB_MFRONT`,
`DEFI_MATERIAU` (`MFRONT`), `STAT_NON_LINE` (`COMPORTEMENT`, `RELATION='MFRONT'`,
`SYME_MATR_TANG`, `NEWTON`, `CONVERGENCE`), `POST_RELEVE_T`, `POST_ELEM` and of its Python
objects (`getField`, `toSimpleFieldOnCells`, `disable_fpe`), `run_aster` (the files of the
export); T. Helfer et al., *MFront* 5.1 (TFEL), its brick `StandardElastoViscoPlasticity`
and MGIS 3.1 (Helfer et al. 2020).
