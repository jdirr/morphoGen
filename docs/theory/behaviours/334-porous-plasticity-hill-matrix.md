# 334. Porous plasticity of a Hill matrix (`homogenization.porous`)

**The potential.** The matrix of the porous potentials of GTN and of compaction (§49) may
follow Hill's quadratic criterion (§54): `porous_plasticity: {..., hill: {11: …, 22: …,
12: …}}`, the coefficients of `Plasticity` (Z-set's `hill1` … `hill6`), 1 where not given.
The potential takes Hill's equivalent stress in place of von Mises's,

$$
\Sigma_{eq} = \sqrt{\tfrac32\, s : M : s} = \sqrt{\sigma \cdot A\, \sigma}, \qquad
A = \tfrac32\, P M P,
$$

(Mandel's notation, $P$ the deviatoric projector, $M$ the diagonal of the coefficients),
the mean stress unchanged: $\phi(\Sigma_{eq}, \Sigma_m, \sigma^*, f) = 0$ as before. This
is the generalised criterion that TFEL 5.2 added to MFront's brick
(`GeneralisedGursonTvergaardNeedleman`, its `equivalent_stress` any criterion of the brick
with a deviatoric normal), and with GTN and $q_2 = 2/h$ the criterion of Benzerga & Besson
(2001) for spherical voids in a Hill matrix, $h$ the factor of the anisotropy of the matrix
(`anisotropy_factor`: $h = 2\sqrt{(F+G+H) / (5 (FG + GH + HF)) + \tfrac{3}{10} (1/L + 1/M +
1/N)}$ of TFEL's coefficients, 2 for von Mises), established for loadings along the axes
of orthotropy. The coefficients all 1 give von Mises's matrix; at $f = 0$ the matrix is
Hill's plasticity of §54.

**The update.** The deviatoric flow of a Hill matrix is no longer along the trial deviator,
and the return along the invariants of §49 (four scalars, the direction of the trial
stress kept) gives way to the closest point projection. Backward Euler solves, for the
plastic strain increment $\Delta\varepsilon^p$ (6 components), $z$ ($\Delta p$, or the
viscous stress $(\Delta p / \Delta t)^{1/N}$) and $f$,

$$
\Delta\varepsilon^p - (1 - f)\, \Delta p\, \frac{\partial \sigma^*}{\partial \sigma} = 0, \quad
\sigma^* - R(p) - K z = 0, \quad
f - f_n - (1 - f)\, \mathrm{tr}\, \Delta\varepsilon^p - A(p)\, \Delta p = 0,
$$

with $\sigma = \sigma_{tr} - \mathbb{C} : \Delta\varepsilon^p$; the first holds both the
normality and the equivalence of the plastic works, $(1 - f)\, \sigma^*\, \Delta p =
\sigma : \Delta\varepsilon^p$, since the potentials are homogeneous of degree 1 in the
stress. With $\sigma^*_q$, $\sigma^*_m$, $\sigma^*_f$ and their second derivatives (those of
§49, by the implicit function theorem for GTN), $n = A\sigma / \Sigma_{eq}$ and $I$ the
identity,

$$
\frac{\partial \sigma^*}{\partial \sigma} = \sigma^*_q\, n + \frac{\sigma^*_m}{3} I, \qquad
\frac{\partial^2 \sigma^*}{\partial \sigma^2} = \sigma^*_{qq}\, n \otimes n
+ \frac{\sigma^*_{qm}}{3} (n \otimes I + I \otimes n) + \frac{\sigma^*_{mm}}{9} I \otimes I
+ \frac{\sigma^*_q}{\Sigma_{eq}} (A - n \otimes n),
$$

the analytical Jacobian of the eight equations. Newton's method starts from the
cutting-plane step along the gradient at the trial stress, $\Delta p_0 = (\sigma^*_{tr} -
R) / ((1 - f) \nabla\sigma^* : \mathbb{C} : \nabla\sigma^* + R')$, with a backtracking line
search on the scaled residuals and the porosity falling by at most 90 % per iteration (as
in §49). The consistent tangent follows from the Jacobian at convergence (Simo & Taylor
1985): the derivatives of the residuals with respect to the strain,
$(-(1 - f) \Delta p\, \partial^2\sigma^*/\partial\sigma^2 : \mathbb{C},\ \nabla\sigma^* :
\mathbb{C},\ 0)$, solved with it give $d\Delta\varepsilon^p / d\varepsilon$ and
$d\sigma/d\varepsilon = \mathbb{C} - \mathbb{C} : d\Delta\varepsilon^p/d\varepsilon$, not
symmetric. At a hydrostatic stress the potentials of GTN and of compaction, even in
$\Sigma_{eq}$, have no deviatoric gradient: $\sigma^*_q / \Sigma_{eq}$ stays finite and
$\Sigma_{eq}$ is bounded below by $10^{-14}$ of the stresses of the step. The points keep
the internal variables of §49 (the plastic strain, $p$, the growth and the nucleated
porosity, $\sigma^*$), so that the solvers, the outputs and finite strains (the update in
the logarithmic space, §33) take them unchanged: the six coefficients sit in the slots of
the kinematic terms of the row of parameters, which a Hill matrix excludes, behind a
negative count of those terms.
Dense points and the cavitation of a nearly dense matrix are those of §49: a dense point
whose potential has no mean stress at $f = 0$ stays dense unless pores nucleate in the
step, its porosity held at zero (the six flows and the flow of the matrix solved, its
growth not counted: the trace of $\Delta\varepsilon^p$ of the deviatoric normal is only
roundoff); where Newton's method fails, the porosity at the end of the step is bracketed,
the seven other equations solved at a held porosity and the root of the residual of the
porosity sought by Illinois' regula falsi (`_hill_solve`, `_hill_bracket`).

**Limits.** Rousselier's potential, linear in $\Sigma_{eq}$, has a vertex at a hydrostatic
stress that this projection does not follow, and refuses a Hill matrix, as kinematic
hardening does. The GPU (§35), whose CUDA port is the update of the isotropic potentials,
refuses the points of a Hill matrix (device `cpu`), and so do Z-mat's files (`write_zmat`).
The MFront sources (§37) write a GTN of a Hill matrix as the brick's
`GeneralisedGursonTvergaardNeedleman` of TFEL 5.2, its equivalent stress the criterion
`Hill` with TFEL's coefficients, in an orthotropic behaviour in the axes of the sample, the
state variables of the brick; outside the brick (the elliptic criterion, the nucleations
and effective porosities that the brick does not match) the source is refused, morphoGen's
own kernel being that of the isotropic potentials.

**Checks.** The coefficients all 1 give the update of the isotropic potentials (GTN,
compaction, viscous GTN) along a triaxial path with shears: the stresses, internal
variables and tangents within $10^{-10}$; at $f = 0$ the plasticity of §54 of the same
coefficients along a path of the six components within $2.3 \times 10^{-14}$. The tangent,
whole, equals the central differences of the stress within $10^{-9}$ along a triaxial path
that grows the porosity, for GTN with Tvergaard & Needleman's coalescence and a constant
nucleation, for viscous GTN and for the elliptic criterion. Homogeneous voxels and
elements follow their material point in small and finite strains; tensions along 1 and 2
differ by 11 %. Against TFEL 5.2's brick, compiled from morphoGen's source and integrated
by MGIS along the triaxial paths of §37, the stresses agree within $6.3 \times 10^{-11}$
of the largest (coalescence and nucleation), $7.5 \times 10^{-11}$ (viscous) and $7.8
\times 10^{-12}$ in the logarithmic space of finite strains; at $f = 0$ the brick's
generalised criterion is its Hill criterion within $4 \times 10^{-16}$. Along the
triaxial path of §49 (a mean stress of 8.3 GPa in a dense matrix), dense GTN and elliptic
matrices keep no porosity at all and the stresses of Hill's plasticity within $10^{-11}$
of the largest ($6.2 \times 10^{-13}$ measured; before, the roundoff of GTN's volume change
grew into a cavitation and failed at $t = 4.0$, at 12.5 with the coefficients all 1); with
$f_0$ from $10^{-8}$ to $10^{-4}$, GTN cavitates without dividing a step, its porosity
jumping in one step from below $10^{-5}$ to $3.3$ to $3.9 \times 10^{-3}$ (from $f_0 \le
10^{-6}$) as the mean stress falls by 32 to 42 %; the porosity at the end, 0.0452, moves
by less than $4 \times 10^{-4}$ of itself from 20 to 200 steps a segment, and the
coefficients all 1 give the path of the isotropic kernel within $10^{-12}$ (porosity) and
$10^{-10}$ (stresses); at the step of the jump the porosity grows by $(1 - f)\, \Delta
\mathrm{tr}\, \varepsilon^p$ within $10^{-12}$ and the tangent is that of central
differences within $10^{-6}$ ($1.2 \times 10^{-9}$ measured), its symmetric part with a
negative eigenvalue.
