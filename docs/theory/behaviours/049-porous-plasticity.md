# 49. Porous plasticity: Gurson-Tvergaard-Needleman, Rousselier, compaction (`homogenization.porous`)

*The model* (the `porous_plastic` behaviour of Z-mat; Besson, Cailletaud, Chaboche &
Forest 2010). The matrix, the real material, has the flow stress `σ*` defined from the
macroscopic stress and the porosity `f` by a potential `φ(σ, σ*, f) = 0`, a function of
the mean stress `Σm` and of the von Mises stress `Σeq` (of Hill's equivalent stress for a
Hill matrix: §334):

* Gurson-Tvergaard-Needleman: `(Σeq / σ*)² + 2 q1 f* cosh(3 q2 Σm / 2σ*) - 1 - q3 f*² = 0`,
  solved for `σ*` by a scalar Newton iteration (the potential decreases with `σ*`;
  bracketed from the `σ*` of the current point at the points of the line search); the
  effective porosity `f*` a piecewise linear function of `f` (Tvergaard and Needleman's
  coalescence: `f*` grows with the slope `(1/q1 - fc) / (fF - fc)` beyond `fc`), kept below
  `0.995 / q1`, where the surface has nearly vanished (a broken point keeps a residual
  strength of the order of a percent); its hydrostatic yield is `Σm = 2 σ* / (3 q2) acosh((1 +
  q3 f²) / (2 q1 f))`;
* Rousselier (Rousselier 1987; the modified criterion of Z-mat, `q2`): `σ* = Σeq / (1 - f)
  + D σ1 f exp(q2 Σm / ((1 - f) σ1))`, explicit, which grows the voids in pure shear, with
  a vertex on the hydrostatic axis;
* elliptic: `σ*² = C(f) Σeq² + F(f) I1²` (Abouaf 1985 and Abouaf, Chenot, Raisson & Bauduin
  1988 for the hot isostatic pressing of powders; Green 1972; Shima & Oyane 1976), `C` and
  `F` tables of the porosity (`C = 1`, `F = 0` for the dense matrix).

The overstress `σ* - R(p)` of the matrix flows by Norton's law, `ṗ = <(σ* - R) / K>^N`, or
plastically, `σ* = R(p)`, `R = R0 + H p + Σ Q (1 - exp(-b p))`; the plastic strain is normal
to the potential, `ε̇p = Λ̇ ∂σ*/∂σ`, at the rate of the equivalence of the plastic works,
`(1 - f) σ* ṗ = σ : ε̇p`. The porosity is the growth porosity of an incompressible matrix,
`ḟg = (1 - f) tr ε̇p`, plus the nucleated one, `ḟn = A(p) ṗ` (constant, the Gaussian of Chu
& Needleman 1980, `A = fN / (sN sqrt(2π)) exp(-((p - εN)/sN)² / 2)`, or exponential, none
below a threshold of `p`). At `f = 0` the three criteria are von Mises.

*Kinematic hardening* (Besson & Guillemer-Neel 2003, their extension of the Gurson and
Green models; Besson, Cailletaud, Chaboche & Forest 2010, chap. 7), for GTN and the
elliptic criterion, the potentials homogeneous of degree 1 in the stress. The potential is
that of the relative stress `σ - X`, `X = Σ X_i`, with the Armstrong-Frederick terms
`Ẋ_i = 2/3 C_i ε̇p - D_i X_i ṗ` (`D_i = 0`: Prager) of the matrix strain rate `ṗ`; the
plastic strain is normal to the potential at `σ - X` and the work equivalence is that of
the relative stress, `(1 - f) σ* ṗ = (σ - X) : ε̇p` (`Λ̇ = (1 - f) ṗ`). As `tr ε̇p = ḟg / (1 -
f)` is not zero, the backstresses have a hydrostatic part, `tr Ẋ_i = 2/3 C_i tr ε̇p - D_i tr
X_i ṗ`, and the mean stress of the potential is `Σm - tr X / 3`: the voids grown under a
hydrostatic tension move the surface towards the tensile mean stresses, which harden it
there and make a compressive mean stress yield earlier (a hydrostatic Bauschinger effect),
as the deviatoric part moves it along the deviator like that of the von Mises points. At
`f = 0` without nucleation the model is von Mises's with the same kinematic terms.
Rousselier's potential, whose exponential term has the constant stress `σ1` (not
homogeneous), takes none (refused). MFront 5.1's brick refuses kinematic hardening rules
with a porosity evolution ("not supported when coupled with a porosity evolution"): the
MFront export refuses these laws.

*Integration* (Aravas 1987). The trial stress of the elastic predictor is corrected along
its invariants, `Σm = Σm_tr - K Δεv` and `Σeq = Σeq_tr - 3 μ Δεq`, the deviator keeping the
direction `n` of the trial one (isotropic potentials), with `Δεp = Δεv / 3 I + Δεq n`: four
unknowns (`Δεv`, `Δεq`, `Δp` or the viscous stress over `K`, `f`) solve the normality
`Δεv ∂σ*/∂Σeq = Δεq ∂σ*/∂Σm`, the flow, the equivalence of the works and the porosity.
Newton's method takes the analytical Jacobian of the four equations with a line
search: the normality needs the second derivatives of `σ*`, which for GTN come from the
implicit function theorem on its potential `Φ(Σeq, Σm, σ*, f*) = 0` (`σ*_ab = -(Φ_ab +
Φ_aσ σ*_b + Φ_bσ σ*_a + Φ_σσ σ*_a σ*_b) / Φ_σ`), in closed form for Rousselier's and the
elliptic criteria, with the slopes of the tables of `f*`, `C` and `F`, of the hardening
and of the nucleation; the consistent tangent solves the same Jacobian with the
derivatives of the equations by the trial invariants. The iteration starts from the
cutting-plane step `Λ = (σ* - R) / (K S_m² + 3 μ S_q² + R' dp/dΛ)` (`S_m`, `S_q` the
derivatives of `σ*` at the trial stress): the radial estimate of von Mises overshoots the
hydrostatic correction of a steep GTN surface by a factor of two at high triaxiality and
stalls Newton's method. The equations are scaled by the stresses of the trial state, not
by `σ*`, whose exponential term of Rousselier reached 1.7·10¹⁰ for a trial mean stress of
4 GPa (a step of 1 % of finite strain) and spoiled the finite differences that the
Jacobian took then.
The porosity stays non negative and falls by at most 90 % per iteration: as `F(f)`
vanishes the elliptic surface grows without bound, and full density is approached, not
passed. At Rousselier's vertex the normality gives way to `Σeq = 0`. The consistent
tangent comes from the sensitivities of the solution to the trial invariants (`dσ = dΣm I +
2/3 dΣeq n + 2 μ Σeq / Σeq_tr (dε_dev - 2/3 (n : dε_dev) n)`), symmetrized as that of the
von Mises points where the laws of a volume element are all symmetric: the porosity makes
it slightly unsymmetric (10⁻⁵ to 4·10⁻³ of its norm), so that porous points keep their
full tangents by default (§31).
With backstresses the implicit Armstrong-Frederick terms, `X_i = θ_i (X_i,n + 2/3 C_i Δεp)`,
`θ_i = 1 / (1 + D_i Δp)`, keep the update scalar: the relative stress is the relative trial
stress `σ_tr - Σ θ_i X_i,n` (its deviator `ξ*`, von Mises stress `J*`, mean stress `m*`)
corrected along its invariants with the moduli `3 μ + c` and `K + 2c/9` (`c = Σ θ_i C_i`),
`Σeq = J* - (3 μ + c) Δεq`, `Σm = m* - (K + 2c/9) Δεv`, its deviator in the direction `n =
3/2 ξ* / J*`, which `Δp` alone sets. The four unknowns and equations stay; their invariants
depend on `Δp` too, through `dJ*/dΔp = n : Σ D_i θ_i² X_i,n`, `dm*/dΔp = Σ D_i θ_i² tr X_i,n
/ 3` and `dc/dΔp = -Σ D_i θ_i² C_i`, in the analytical Jacobian. In the tangent the trial
invariant of the deviator is `J*` (`dJ* = n : ds_tr`), the deviator `s = s_tr - 2 μ Δεq n`,
and the direction turns with the increment, `dn = 3/(2 J*) (dξ* - 2/3 (n : dξ*) n)`, `dξ* =
ds_tr + Σ D_i θ_i² X_i,n dΔp`. The backstresses are internal variables of the points, 6 each
after the matrix stress, with their hydrostatic parts; the CUDA port carries them.
In finite strains the update works in the space of the logarithmic strain (section on
finite strains), where the plastic volume change is `ln J_p`. The FFT solvers on the GPU
(§35) integrate the porous points with a CUDA port of the same update, its inner
iteration of `σ*` and its analytical Jacobian included.

*Dense points and the cavitation of a nearly dense matrix.* A dense point (`f = 0`) whose
potential has no mean stress at `f = 0` (GTN, Rousselier's, the elliptic one with `F(0) =
0`: von Mises's) stays dense unless pores nucleate in the step: its volume change and its
porosity are held at zero, and the flow and the work equivalence solve `Δεq` and `Δp`. The
four equations at `f = 0` have that solution too, but the derivatives of `σ*` by `f` there
are huge (`q1 σ* cosh(3 q2 Σm / 2σ*)`), and the roundoff of the volume change left a
porosity of 10⁻²⁶ that grew as voids do, at GTN's relative rate `ḟ / f = 3/2 q1 q2
sinh(3 q2 Σm / 2σ*) σ* / Σeq ε̇q` (10⁴ to 2·10⁵ times `ε̇q` at a mean stress of 6 to 8
`σ*`), until it cavitated and no step converged. A nearly dense matrix does cavitate. GTN's
surface caps the mean stress at `2 σ* / (3 q2) acosh((1 + q3 f*²) / (2 q1 f*))`, which falls
with the porosity by about `2 σ* / (3 q2 f)`; below `f ≈ 2 σ* / (3 q2 K)` (8·10⁻⁴ for `σ* =
200` MPa and `K = 167` GPa) it falls faster than the elastic relief `K Δεv` of the volume
change of the voids can follow, and under a held strain no rate of flow keeps the point on
its surface: a snap-back, GTN's form of the cavitation instability of voids in
elastic–plastic solids (Huang, Hutchinson & Tvergaard 1991). The backward Euler step still
has a solution, the porosity jumping within the step to above that value at a lower mean
stress, but Newton's method from the porosity at the start of the step goes away from it:
the residual of the porosity first moves away from zero as the porosity grows. Where
Newton's method on the four equations fails, the porosity at the end of the step is
bracketed: `g(f)`, the residual of the porosity once the three other equations are solved
at a held porosity `f`, is negative at the porosity of the start of the step where the
voids grow and positive beyond the jump; `f` is multiplied by 8 (from 10⁻⁶ at least, up to
0.99) until `g` turns positive, then the root of `g` is sought by Illinois' regula falsi,
each solve started from the solution at the end of the bracket nearer the root (along
the path of the checks, the step of the jump alone, with 10 to 14 such solves). The
consistent tangent is that
of the four equations at the solution, with a negative eigenvalue: the point softens.
Rousselier's exponential term cavitates likewise. A step whose porosity falls (compaction)
is not bracketed. MFront's brick (§37; TFEL 5.1.0 and 5.2.0) integrates the dense point of
GTN along the path of the checks below, but not that of `f0 = 10⁻⁶`.

*Checks.* GTN yields under a hydrostatic stress at the closed form within 10⁻¹² and
softens as its voids grow; dense (`f = 0`), the three criteria give the von Mises
response of the same hardening and Norton flow (within 10⁻⁷ of the yield stress); the
growth porosity follows `(1 - f) Δtr εp` at every step within 10⁻¹²; in pure shear GTN
grows no void and the nucleated porosity is that of the integral of Chu and Needleman's
Gaussian within 1 %; the isostatic compaction of the elliptic criterion stays on its
surface, `3 sqrt(F(f)) |Σm| = R0`, along the densification within 10⁻⁸ (the mean Kirchhoff
stress in finite strains), and die compaction densifies at a smaller lateral stress; the
tangents are those of central differences within 10⁻⁸ (small strains) and 10⁻⁸ to 10⁻⁹
(`dP/dF`); the Jacobian of the equations and their derivatives by the trial invariants
are those of central differences within 10⁻⁵ (each criterion, the nucleations,
Norton's flow, Rousselier's vertex); a superposed rotation of `F` turns `P` within
10⁻¹⁵ and leaves the internal variables within 10⁻¹³; a material point of GTN with the coalescence of a table goes down
to a vanishing stress without dividing a step. Along a triaxial strain path whose mean
stress reaches 8.3 GPa in the dense matrix (that of the MFront exports, all six components
held), the dense points of GTN, Rousselier's criterion and the elliptic one, and of GTN
with a nucleation whose threshold `p` does not reach, keep no porosity at all and the
stresses of the von Mises points within 10⁻¹² of the largest (before, GTN's failed at `t =
3.6`). With `f0` from 10⁻⁸ to 10⁻⁴, GTN and Rousselier's criterion cavitate without
dividing a step; from `f0 ≤ 10⁻⁶` the porosity jumps in one step from below 10⁻⁵ to 3 to
10·10⁻³ as the mean stress falls by 30 to 60 % (GTN at `f0 = 10⁻⁶`, steps of 0.5: from
1250 to 852 MPa); the porosity at the end, 0.0452 (GTN) and 0.0444 (Rousselier), moves by
less than 5·10⁻⁴ of itself from 20 to 200 steps a segment, and by less than `f0` + 10⁻³ of
itself from `f0 = 10⁻⁸`. At the step of the jump the porosity grows by `(1 - f) Δtr εp`
within 10⁻¹², and the tangent is that of central differences within 10⁻⁶ (6.5·10⁻¹⁰
measured), its symmetric part with a negative eigenvalue (-8.2·10⁴ MPa: the point
softens). The C port (§35, and the MFront sources of the
porous plasticities outside MFront's brick, §37), built for the host, gives the points of
the Numba kernel along that path at each step within 10⁻¹² (the same bits on x86-64 with
GCC), cavitation and dense points included. In the volume elements (finite elements,
FFT) each porous phase reports its mean porosity, and the element fields their porosity.
With kinematic terms: dense, GTN and the elliptic criterion are the von Mises kernel of the
same Armstrong-Frederick terms along a turning cycle (stresses within 8·10⁻¹³ of `R0`,
backstresses 1.4·10⁻¹³ of `R0`, plastic strains 7·10⁻¹⁵, tangents 4·10⁻¹³ of `E`); with
`f0 = 0.01` the reverse yield of a tension-compression cycle comes at 153 MPa after a
forward stress of 438 MPa, 438 MPa for the isotropic hardening of the same saturation;
under a hydrostatic strain Prager's backstress has the mean `2/9 C tr εp` (10⁻¹²), the
mean stress yields on the shifted surface (`Σm - tr X / 3` at GTN's hydrostatic yield of
the current porosity within 10⁻¹⁵) and hardens (953 MPa against 728 MPa softening without
it), the porosity grows less (0.0162 against 0.0175); the tangents are the central
differences within 2·10⁻⁹ along paths that turn and grow (GTN) or close (elliptic) the
voids, `dP/dF` within 10⁻⁵, the Jacobian and its trial derivatives (`m*`, `J*`) within
10⁻⁵; the GPU gives the points of the CPU to round-off (§35).

*Z-mat* (`homogenization.zmat`): `***behavior porous_plastic [modifier]` with one
`**porous_potential` (`*porous_criterion gurson`, `rousselier`, `modified_rousselier`,
`elliptic`; `*flow`; `*isotropic_hardening`; `*strain_nucleation`), its coefficients
numbers, `fs = f`, or tables of the porosity (`C f` then rows `value f`), the initial
porosity from `*initialize_variable f`, the kinematic hardening of GTN and the elliptic
criterion with the bricks of `gen_evp` (`*kinematic nonlinear` `C` `D`, `*kinematic linear`
`C`, named `X1`, `X2`...; Z-set itself was not at hand: the syntax is that of `gen_evp`).
Not yet: Hill's shear anisotropy, several potentials and their interactions (`Hf`, `Hp`),
the broken behaviour, crack-like nucleation, the other criteria (Cam clay,
Fleck-Kuhn-McMeeking, Zhang-Niemi). The MFront export (§37) takes all the porous
plasticities: GTN with MFront's brick where it is morphoGen's, the others (Rousselier's
and the elliptic criteria, the Gaussian and exponential nucleations, the thresholds of the
nucleation, kinematic hardening) with morphoGen's porous update in the source (the CUDA
port of the GPU, compiled as host C++).
