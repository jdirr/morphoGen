# 329. Paths controlled by the energy they dissipate (`fracture.control`)

A solid that softens has no equilibrium beyond the peak of its force under prescribed
forces, nor beyond a point where its displacement turns back (a snap-back) under prescribed
displacements. The arc length of Riks (1979; §234) follows such points when the whole
structure is nonlinear, but a crack is nonlinear at a few points only, and the hyperplane
of Riks then hardly constrains the solution; the indirect displacement control of de Borst
(1987) needs the degrees of freedom of the process zone, chosen in advance. Gutiérrez
(2004) constrains instead the energy that a step dissipates, which grows monotonically
along the path whatever the load and the displacement do (Remmers 2006, §5.5; Verhoosel,
Remmers & Gutiérrez 2009; May, Vignollet & de Borst 2016). morphoGen's cohesive problems
passed their snap-backs only by the viscous regularization of Gao & Bower (§46), which
raises the peak (§84: 385 without it, 443 for `ζ = 0.001`, 562 for `0.005`).

**The constraint.** At equilibrium the internal forces `f` balance the external ones, the
reactions of the prescribed displacements and the loads. A solid whose bulk is elastic and
whose damage unloads along secants to the origin stores `V = ½ u · f`. The external work
of a step from `(u₀, f₀)` to `(u, f)` is, by the trapezoidal rule, `½ (f₀ + f) · (u − u₀)`,
so the step dissipates

$$\Delta\tau = \tfrac12 (f_0 + f)\cdot(u - u_0) - \tfrac12 (u\cdot f - u_0\cdot f_0) =
\tfrac12\,(f_0\cdot u - u_0\cdot f),$$

the area swept between the two states in the plane of the load and the displacement. Under
prescribed forces `f = λ f̂` it is Gutiérrez's `½ (λ₀ Δu − Δλ u₀) · f̂` (Remmers' equation
5.47, May et al.'s 21); under prescribed displacements `u_D = λ û`, `½ (Δλ û · r₀ − λ₀ û ·
Δr)`; the expression holds for any loading, the prescribed values functions of the load
factor and dead loads together. A step is the equilibrium of the free degrees of freedom
together with `φ = ½ (f₀ · u − u₀ · f) − Δτ = 0`, the load factor `λ` an unknown, `u_D =
u_D(λ)` and `f` on the free dofs the loads `F(λ)`. Newton's method solves the bordered
system

$$\begin{bmatrix} K_{ff} & g\\ c_f^T & c_\lambda\end{bmatrix}
\begin{bmatrix}\delta u_f\\ \delta\lambda\end{bmatrix} = -\begin{bmatrix} r\\ \varphi
\end{bmatrix},\qquad g = K_{fD}\,u_D' - F_f',\quad c_f = \tfrac12 f_{0,f} - \tfrac12
K_{Df}^T u_{0,D},$$

$$c_\lambda = \tfrac12 f_{0,D}\cdot u_D' - \tfrac12 u_{0,f}\cdot F_f' - \tfrac12 u_{0,D}\cdot
K_{DD}\,u_D',$$

(`'` the derivatives by `λ`, by central differences of the loading) by two solutions with
`K_ff` factorized once (the bordering algorithm), `δλ = −(φ + c_f · a)/(c_λ + c_f · b)`, `a
= −K_ff⁻¹ r`, `b = −K_ff⁻¹ g`, with a backtracking line search on both residuals. The
predictor is the last step, scaled by the ratio of the energies.

**The steps** (`DissipationControl`). A path starts under the control of its
displacements and switches once a step dissipates more than `switch` (Remmers' `τ_init`),
or once a step fails under the displacements three times in a row (a snap-back, four
hand-overs at most between two converged steps); the
first `Δτ` is what the switching step dissipated, or `step`. Each next one is `Δτ 0.5^((k −
k_opt)/4)` after `k` Newton iterations (Riks' optimum `k_opt = 5`; Remmers' equation 5.51),
within `[min_step, max_step]`; `α G_c ℓ`, Remmers' equation 5.52, keeps the front of a
cohesive zone within an element a step. A step that fails is tried again at half its
`Δτ`. Once the solid is broken, or while it unloads or reloads elastically, no step of
positive `Δτ` exists, and Newton's method may meet the constraint on a step that damages
nothing, or that leaps (the forces nearly zero, `f₀ · u` reaches `2Δτ` by a jump of `u`):
a step that grows no history or leaps (its load factor moved by more than four steps of
the displacements and half its value) is refused, its `Δτ` divided by 4, and after three
such the control goes back to the displacements (Verhoosel et al. 2009), to the final load factor; the path ends
once the load factor reaches it (the last step may pass it). `result.control` marks the
steps (0 or 1) and `result.dissipated` holds the energy of each.

**Sections in bending** (`BendingSpecimen.run(control=...)`). The phase-field cohesive zone
model of §220 is solved by alternate minimization. Singh, Verhoosel, de Borst & van
Brummelen (2016) control such paths by the length of the cracks, `Γ(d)`, the load an
unknown; morphoGen controls them by the energy of the cracks, `∫ G_c γ(d) dA` (§220), which
grows with them. In a step the energy must reach `E₀ + Δτ`. At each alternation the
displacement of a unit deflection at the damage of the alternation is solved (the problem
at fixed damage is linear: its strains scale as the deflection, the history it adds, the
Rankine measure, as its square), then the deflection at which the damage that minimizes
the energy at the history of that deflection has the energy `E₀ + Δτ`: the energy of the
cracks grows with the deflection, so this is a bracketed root (Brent), from zero (the
damage of the step before, `E₀ − (E₀ + Δτ) < 0`) to a deflection doubled until it passes;
then that damage, until the damage moves less than `staggered_tol`. The steps follow the
alternations about `control.iterations`. When no deflection reaches the target (nothing
more breaks), the path goes back under the deflection.

**Checks.** (i) The expression of the dissipation equals Gutiérrez's under forces and
displacements, and vanishes between two states of one elastic solid. (ii) A bar of two
blocks of 2 × 2 × 2 (`E = 1000`, free to contract) bonded by a brittle interface (`N = 5`,
`G_c = 0.005`): its compliance `L/E = 0.004` exceeds that of the softening, `(δ_f −
δ₀)/N = 3.9·10⁻⁴`, so the path snaps back; under the displacements Newton's method fails at
the peak; under the dissipation the path comes back to 0.10 (bilinear) and 0.14
(exponential) of the displacement of its peak in about 130 and 115 steps, every state on the closed form `U = t L/E + δ(t)` of the law within `5·10⁻⁶` of the
displacement of the peak (bilinear) and `10⁻⁴` (exponential), the peak `N A = 20` within
0.2 %, and the energy dissipated `G_c A` within 0.05 % (bilinear) and 1 % (the
exponential law's tail, cut when the force vanishes and crossed in longer steps). (iii) The double cantilever beam of
§46 (60 × 2, arms of 4, precrack 20, `G_Ic = 0.5`, `T = 5`), which needed a viscosity of
`10⁻³` under the displacements, runs without it in 121 steps (15 s): its peak within 1.3 %
of the corrected beam theory, the loads of the propagation within 7.5 % (12 % with the
viscosity) and the crack lengths within 1.5 (2.5); the opening comes back a little as each
row of elements breaks. (iv) A beam of 8 × 40 notched to a quarter of its depth, in
three-point bending over 32, of a brittle solid (`E = 450`, `f_t = 1`, `G_c = 0.004`:
Irwin's length 1.8), pixels of 0.5: under steps of the deflection its force falls from its
peak to under a third in one step (the energy of the cracks then exceeds the work of the
force: the jump releases energy that no step accounts for); under the energy of the cracks
its deflection comes back from 0.0496 at the peak to 0.0397, and the peak, 0.817 in steps
of `Δτ ≤ 10⁻³`, 0.817 in steps of `5·10⁻⁴` and 0.820 in steps of `2.5·10⁻⁴`, converges to
that of fine steps of the deflection (0.820, steps of 0.001), which the coarse steps
missed (0.689).

*Limits.* The expression measures the dissipation of solids that unload along secants:
under control the bulk must be elastic and the laws without friction or viscosity; the
expression of Verhoosel et al. (2009) for large rotations is implemented for systems that
give their dissipative forces (§333), theirs for plasticity is not. The
periodic cells of §84 keep their viscosity: their path solver (§31) is not under this
control. The bordered system needs `K_ff` regular: a step that lands on a turning point of
the displacements is divided. The phase-field model of the sections is driven by the
Rankine measure, not by the elastic energy: the work of the force differs from the energy
of the cracks there, so the energy of the cracks, not the external work, is the control.
Each alternation of a controlled step of a section costs several minimizations of the
damage (the root): 0.3 s a step on 1,280 pixels, three to four times a step under the
deflection.
