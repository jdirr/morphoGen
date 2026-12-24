# 31. Nonlinear behaviours along loading paths: the periodic element

**Behaviour** (`homogenization.behaviours`; Lemaitre & Chaboche 1990). A phase may yield:
von Mises elasto-(visco)plasticity in small strains, with isotropic elasticity
$\sigma = C : (\varepsilon - \varepsilon_{th} - \varepsilon_p)$,

$$f = J(\sigma - X) - R(p) - R_0,\qquad R(p) = H p + \sum_i Q_i\,(1 - e^{-b_i p}),\qquad
X = \sum_k X_k,\quad \dot X_k = \tfrac23 C_k\,\dot\varepsilon_p - D_k X_k\,\dot p,$$

with $J(a) = \sqrt{\tfrac32\,a' : a'}$, the flow $\dot\varepsilon_p = \dot p\,n$,
$n = \tfrac32 (s - X)/J(\sigma - X)$, and Norton's viscous flow $\dot p = \langle f/K
\rangle^N$, or the consistency condition $f = 0$ without viscosity (rate-independent
plasticity). $D_k = 0$ gives Prager's linear kinematic hardening, $D_k > 0$
Armstrong–Frederick's.

**Implicit integration.** Over a step $\Delta t$, backward Euler gives the backstresses
$X_k = \theta_k (X_k^n + \tfrac23 C_k\,\Delta p\,n)$ with $\theta_k = 1/(1 + D_k\Delta p)$,
and the relative stress $s - X$ is parallel to $\xi^* = s^{tr} - \sum_k \theta_k X_k^n$
($s^{tr}$: the deviator of the elastic trial stress). The update reduces to one scalar
equation for $\Delta p$:

$$\varphi(\Delta p) = J(\xi^*) - \Big(3\mu + \sum_k \theta_k C_k\Big)\Delta p - R(p_n +
\Delta p) - R_0 - K\,(\Delta p / \Delta t)^{1/N} = 0,$$

decreasing in $\Delta p$ (Armstrong–Frederick backstresses stay below $C_k/D_k$). It is
solved by Newton's method safeguarded by bisection: in $\Delta p$ for plasticity, and in
$y = (\Delta p/\Delta t)^{1/N} \in [0, f^{tr}/K]$ for viscoplasticity, where it is smooth
at $\Delta p = 0$. Its linearization gives the consistent tangent (Simo & Taylor 1985):

$$d\Delta p = \frac{2\mu}{h}\,n : d\varepsilon,\qquad h = 3\mu + \sum_k C_k\theta_k^2 + R'
- n : \sum_k D_k\theta_k^2 X_k^n + \frac{K}{N \Delta t}\,y^{1-N},$$

$$d\sigma = C : d\varepsilon - 2\mu\,(d\Delta p\,n + \Delta p\,dn),\quad
dn = \frac{3}{2J^*}\Big(d\xi^* - \tfrac23 (n : d\xi^*)\,n\Big),\quad
d\xi^* = 2\mu\,d\varepsilon' + \sum_k D_k\theta_k^2 X_k^n\,d\Delta p.$$

The last term makes the tangent unsymmetric (by about 1 % of its largest entries once
the backstresses have grown): the volume elements keep it whole (below). Under
proportional loading the scheme is exact for linear hardening and for the saturation of
the isotropic hardening (the yield condition
holds at the end of each step); it is of first order in the step for the
Armstrong–Frederick hardening and the viscous relaxation: the increments of a path set
the accuracy.

**The periodic element** (`homogenization.nonlinear`). The unknowns of a step are the
fluctuation $w$ of $u = E\,x + w$ (periodic, or zero on the boundary under KUBC) and the
components $E_U$ of the macroscopic strain prescribed as stresses: the macroscopic
degrees of freedom of the periodic element (§25). Their equations are the equilibrium
$R_w = \int_\Omega B^T\sigma = 0$ and the macroscopic stress
$R_E = \int_\Omega \sigma\,dV - V\,\Sigma_U = 0$ ($V$: the volume of the box, voids
included); the reactions of the prescribed components are $V\Sigma$. Newton's method
solves the linearized system

$$\begin{pmatrix} K_{ww} & K_{wE} \\ K_{Ew} & K_{EE}\end{pmatrix}
\begin{pmatrix} \delta w \\ \delta E_U\end{pmatrix} = -\begin{pmatrix} R_w \\ R_E\end{pmatrix},
\quad K_{ww} = \int B^T C_t B,\ K_{wE} = \int B^T C_t,\ K_{EE} = \int C_t,$$

by condensation of the macroscopic block: with $Y = K_{ww}^{-1} K_{wE}$ (one solve per
unknown component) and $y_0 = -K_{ww}^{-1} R_w$,

$$\big(K_{EE} - K_{Ew} Y\big)\,\delta E_U = -R_E - K_{Ew}\,y_0,\qquad \delta w = y_0 - Y\,\delta E_U.$$

$K_{EE} - K_{Ew}Y$ is $V$ times the macroscopic tangent operator. For linear behaviours
one iteration reaches the solution of the condensation of §25. With symmetric point
tangents $K_{Ew} = K_{wE}^T$; with full ones (below) $K_{Ew}\,v = \int C_t : B\,v\,dV$ is
the integral of the stress increments of each vector $v$ ($y_0$ and the columns of $Y$:
a product by the tangents of the points each, without a solve).

**Solution.** The tangent is assembled at each iteration and reduced by the periodic
links (or the kinematic conditions); it is solved by sparse LU (small systems) or by
conjugate gradients preconditioned by algebraic multigrid, whose hierarchy is built
once per step. With LU the iterations are exact Newton iterations. With multigrid,
$Y$ is computed again (from its previous value) at the start of a step only when the
previous step needed more than three iterations or was divided, and at the third
iteration of a step: the macroscopic unknowns are otherwise corrected by a quasi-Newton
iteration, whose block $S = K_{EE} - K_{Ew}Y$ is updated by the secants of the
corrections (below). The equilibrium is solved inexactly (Eisenstat & Walker 1996), to the
relative residual $\eta = \min(10^{-2}, \max(\rho, 0.1\,\mathrm{tol}/\rho))$, $\rho$
being the relative residual of the iteration. A step converges when $\|R_w\|$ is below
`tolerance` (default $10^{-6}$) times the norm of the nodal forces of the integration
points before they cancel, and each component of $R_E$ below `tolerance` times
$\int|\sigma|\,dV + V|\Sigma|$. A step that does not converge (or whose local
integration fails) is divided by two, at most `max_cuts` times, and grows back after
two converged steps; within a segment of the path, the steps before a step predict it
(below). Each Newton correction is followed by a backtracking line search: the
correction is halved (at most six times) until the merit
$\|R_w\|^2/f^2 + \|R_E\|^2/s^2$ (the residuals relative to their scales) decreases. Strongly
nonlinear behaviours (crystal plasticity with large Norton exponents, the onset of
plastic flow) would otherwise make the full corrections diverge. A material point
(`simulate_point`) has one more resort, for the brittle point that opens at once, by tens of
times its strain, and for the soft metal whose temperature turns back with its load, in finite
strains: the step that its divisions do not solve is followed as the flow of a viscous point,
$(K + m\,C)\,\delta E = -R_E$ with the elastic stiffness $C$ and $m = 1$ at first, then divided
by two at each iteration (pseudo-transient continuation, Kelley & Keyes 1998). On a composite of elastic spheres (25 %) in a viscoplastic matrix (71,263
tetrahedra, 36,254 unknowns), a tension to 2 % in 20 steps then takes 3 or 4 iterations
per step and 61 s on four cores, four times less than exact Newton iterations with
multigrid (251 s), for the same curve.

**The prediction of a step, the secant of the condensed block.** The Newton iterations
of a step start from a prediction of its unknowns $(w, E_U)$. With the increments
$\Delta_n$, $\Delta_{n-1}$ of the last two converged steps of the segment, of durations
$\Delta t_n$, $\Delta t_{n-1}$, the increment over the step $\Delta t$ is predicted as

$$\Delta = \frac{\Delta t}{\Delta t_n}\,\Delta_n
+ \frac{\Delta t\,(\Delta t + \Delta t_n)}{\Delta t_n + \Delta t_{n-1}}
\Big(\frac{\Delta_n}{\Delta t_n} - \frac{\Delta_{n-1}}{\Delta t_{n-1}}\Big):$$

the rate of the last step (first order), and the change of the rates of the last two
steps, which are those of their middles (second order: the unknowns extrapolated as a
parabola through the ends of the two steps, exactly for unequal steps). The second
term is kept where it would have predicted the last step clearly better — an error
below half that of the first order, itself below half of the increments, the errors of
the fluctuation and of the macroscopic unknowns each relative to its increment
(`nonlinear._second_order`; `prediction = 1` on a solver keeps the first order). In a
steady plastic flow the first residual of a step is then three to four times smaller,
and two corrections reach the tolerance where three were needed. A response that turns
— the onset of yield, a crack that starts, a contact that closes, twins that start — is
predicted at the first order: the second one overshoots, and steps are divided (18
divided steps for 13 on the cleavage of a polycrystal where the second order was taken
whenever it had been the closer of the two, a divided step where the grains of the
template `homogenization_grain_fracture` debond).

The block $S$ of the macroscopic unknowns kept with $Y$ is that of the tangents of an
earlier linearization: a few steps after it was computed, the macroscopic unknowns
converge by a factor 4 to 10 per iteration where the equilibrium gains a factor 100.
It is updated by the secant of each correction that has brought the merit below
$10^{-2}$ of what it was (a correction of the converging iteration, which its
linearization describes): with $s = \delta E_U$ the step of the macroscopic unknowns
and $y$ the change of their condensed residual $R_E + K_{Ew}\,y_0$ from this correction
to the next, the BFGS update

$$S \leftarrow S - \frac{S s\,s^T S}{s^T S s} + \frac{y\,y^T}{y^T s}$$

of a symmetric block (Nocedal & Wright 2006), with Powell's damping (1978): $y$ is mixed with $Ss$ where
$y^T s$ is not between a fifth of and five times $s^T S s$, so that $S$ stays positive
definite and one update changes it by a bounded factor; Broyden's update (1965)
$S \leftarrow S + (y - Ss)\,s^T/s^T s$ of a block that is not symmetric, its change
bounded likewise. No secant is taken across two steps, nor from a correction that
converges poorly: in the step where the twins of the template `homogenization_twinning`
start, an update taken far from the solution raised the condition number of the block
from 53 to 410, and the step was divided.

Newton and linear iterations of the templates, before and after (the same curves to the
tolerance of the equilibria, $10^{-6}$, where no step is divided):

| Template | Newton iterations | Linear iterations | Divided steps |
|---|---|---|---|
| `homogenization_crystal_plasticity` (finite elements) | 200 → 170 | 5,510 → 3,905 | 0 |
| `homogenization_viscoplastic` (finite elements) | 79 → 69 | 2,225 → 1,899 | 0 |
| `homogenization_ductile_damage` | 133 → 120 | 12,059 → 9,352 | 0 |
| `homogenization_crystal_plasticity_fft` | 149 → 129 | 3,535 → 2,678 | 0 |
| `homogenization_slip_cleavage` | 479 → 436 | 22,128 → 19,584 | 34 → 26 |
| `homogenization_twinning`, `homogenization_detwinning` | 133 → 131, 173 → 174 | 8,996 → 9,009, 9,000 → 9,014 | 0 |
| `homogenization_cleavage`, `homogenization_crack_closure` | 288 → 305, 302 → 301 | 21,576 → 21,796, 10,631 → 10,503 | 13, 9 |
| `homogenization_cleavage_band`, `homogenization_grain_fracture` | 341, 81 | 13,812 → 13,804 | 0 |

What does not shorten these iterations, measured on the polycrystal of
`homogenization_crystal_plasticity_fft` (6 linear iterations per solve in its elastic
steps, 21 in its plastic flow): a reference medium of the Fourier preconditioner that
follows the mean tangent (isotropic or not: 3,816 and 3,572 iterations for 3,535 — the
iterations are those of the contrast between grains that flow along different
directions, not of a mean stiffness that a homogeneous medium could follow); full
tangents with GMRES, or the full integration of the voxels (the same residuals at each
correction: the symmetrization and the F-bar terms are not what limits Newton's
iteration); the condensation computed again at every correction; a copy of the
tangents in single precision for the Krylov iterations (the application of the tangent
is not bound by the memory on four threads).

**Symmetric and full tangents** (`tangent`). The consistent tangents are symmetric to
round-off (below $10^{-13}$ of their largest entries) for elasticity, von Mises and Hill
plasticity without Armstrong–Frederick terms (isotropic and Prager hardening, Norton's
flow), crystal plasticity in small strains without isotropic hardening (the slips of its
active systems then solve a symmetric system, once scaled by the slopes of their flow
rules), the learned potentials and standard models (§57) and the MFront
behaviours that declare `@ProvidesSymmetricTangentOperator` (§36). The others are not:
the Armstrong–Frederick hardening ($1.5\cdot10^{-2}$ once the backstresses have grown:
they turn the direction of flow), the isotropic hardening of slip systems
($5\cdot10^{-4}$, the latent hardening of one system by the slip of another) and the
multiplicative crystal plasticity of finite strains ($10^{-3}$), porous plasticity
($4\cdot10^{-3}$ for GTN, $2\cdot10^{-2}$ for Rousselier: the porosity grows with the
volumetric flow), the learned perceptrons and recurrent networks (7 to 33 %) and the
MFront behaviours that do not declare a symmetric tangent. By default (`tangent: auto`)
a volume element whose laws are all symmetric keeps their symmetrized tangents and the
conjugate gradients, unchanged to the bit; as soon as one law is not, every point keeps
its full tangent (the kernels of the CPU and of the GPU skip their symmetrization, MGIS's
tangents come whole), and the Krylov solvers (voxels; finite elements with multigrid)
measure its asymmetry at each linearization, $a_g = \|C_g - C_g^T\|/\|C_g\|$ for the
block-diagonal operator $C_g$ of the tangents of the points of each phase $g$,

$$a_g^2 = \frac{\sum_{p\in g} w_p\,\|C_p - C_p^T\|^2}{\sum_{p\in g} w_p\,\|C_p\|^2},\qquad
a = \max_g a_g\qquad
\text{(Frobenius norms, } w_p \text{ the weights of the points)}:$$

where $a$ is below $2\cdot10^{-2}$ (`nonlinear.ASYMMETRY`, below) they symmetrize the
tangents for the conjugate gradients (to the bit those of `tangent: symmetric` in small
strains); above it $K_{Ew}$ is computed as above and the corrections are solved by GMRES
with deflated restarts and the preconditioners of the conjugate gradients, recycling
their space from a solve to the next (§34). By finite elements,
sparse LU factorizes the full tangent as it is (exact Newton iterations, whatever $a$),
and GMRES on large systems is preconditioned by the multigrid of its symmetric part. The
outputs report the largest $a$ and the linearizations solved with the full tangents
(`asymmetry`, `full_tangents`). `tangent: symmetric` forces the
symmetrized tangents (and conjugate gradients, MINRES after a direction of negative
curvature), `tangent: full` the full ones. The stability analyses of
`path_bifurcation` (§45) keep the symmetrized tangents: they follow the eigenvalues of
the symmetric part. At a material point Newton's method solves the dense $6\times6$
system with the exact tangents of the laws that are not symmetric (and of the learned
and MFront laws), the same `tangent` option forcing either.

Where the tangent is far from symmetric the full one is decisive. A small recurrent
network (6 states, trained 20 epochs on 8 random walks of von Mises data) beside 25 % of
stiff voxels ($4^3$), a tension to 0.4 % and back to 0.1 % with free lateral stresses,
takes 47 Newton iterations and 819 linear ones with its full tangent, 148 and 2,631 with
its symmetric part (a perceptron of 6 units: 43 and 757 against 124 and 2,561), for the
same curve to $10^{-6}$; on a homogeneous image, and by finite elements beside an
elastic phase, its symmetric part does not converge (a step divided six times on the
image, ten by finite elements) where the full tangent converges without a division (on
the image, along its material point to $7\cdot10^{-7}$). With exact
Newton iterations the full tangents of crystals with a strong latent hardening (Franciosi's
interactions, the collinear one 12.3; $Q = 100$ MPa, $b = 50$, nearly rate-independent)
along a biaxial path that turns (11 then 22, the other stresses free) take a third fewer
iterations: 44 and 47 against 72 and 79 at material points of two orientations, 35
against 51 by finite elements for a single crystal and 53 against 64 for two grains (LU),
for the same curves to $10^{-6}$. On voxels, where the macroscopic unknowns are corrected
by quasi-Newton iterations and the equilibrium inexactly (to $\eta \ge 3\cdot10^{-4}$),
the small asymmetries of morphoGen's own laws do not change the Newton iterations at the
default tolerance (a polycrystal with slip hardening, GTN and Armstrong–Frederick
composites, Rousselier at a high triaxiality: 30, 40, 37 and 89 against 30, 41, 37 and 87
on $8^3$ voxels), for the same curves to $10^{-8}$; GMRES then takes about as many
products by the tangent as the conjugate gradients (0.93 to 0.96 times), but on softening
points (§34).

**The threshold of `auto`.** Along these paths $a$ stays below $1.6\cdot10^{-2}$ for
morphoGen's own laws ($1.2\cdot10^{-4}$ for the slip hardening, $3.9\cdot10^{-3}$ for the
plastic phase of the Armstrong–Frederick composite, $4.6\cdot10^{-3}$ for GTN,
$6.2\cdot10^{-3}$ for Rousselier, $1.6\cdot10^{-2}$ for the strong latent hardening above
on $8^3$ voxels of 4 grains; over the whole volume elements of the composites
$1.8\cdot10^{-3}$, $2.8\cdot10^{-3}$ and $3.7\cdot10^{-3}$), whose full tangents never save
Newton iterations on voxels (the latent hardening: 153 iterations and 11 divided steps
against 126 and 6; the softening GTN composite of §34: 61 against 50, on another
solution), and reaches 0.21 for the learned perceptrons and recurrent networks beside
stiff voxels (0.14 to 0.21 over the whole), whose full tangents take a third of the
iterations (47 against 148, 43 against 124; 48 against 152 on $8^3$ voxels). Diluted
among von Mises voxels (the law it learned) and 25 % of stiff ones, the recurrent network
keeps fewer iterations with its full tangent down to the smallest fraction tried: 47 or
48 against 74, 66, 63 and 61 at 7, 3.5, 1.6 and 0.6 % of the voxels, where the asymmetry
of the whole volume element falls to $4.5\cdot10^{-2}$, $3.1\cdot10^{-2}$,
$2.1\cdot10^{-2}$ and $1.3\cdot10^{-2}$ and would symmetrize it below about 1.5 % of the
volume (a quarter more iterations), while that of its phase stays 0.21: `auto` keeps its
full tangents at every fraction (48 Newton iterations at 1.6 and 0.6 %; one voxel of
$5^3$, 0.8 %: 43 against 60, the whole at $1.5\cdot10^{-2}$). The threshold
$2\cdot10^{-2}$ lies above all of morphoGen's laws and below the learned ones. Point by
point,
$\|C_p - C_p^T\|/\|C_p\|$ does not separate them: it reaches 0.14 at GTN points near their
softening and 0.18 for the crystals with the strong latent hardening, points whose
tangents are soft, against 0.20 to 0.35 for the learned laws. Computing $Y$ again at
every Newton iteration of the full tangents (the exact Schur complement of the
macroscopic block) saves 18 to 30 % of their Newton iterations on voxels (the learned
networks 47, 43 and 48 to 35, the Armstrong–Frederick composite 37 to 27, GTN 40 to 33,
the slip hardening 30 to 21, the latent hardening 153 to 121 with 9 divided steps
instead of 11) for 36 to 91 % more products by the tangent (the solves of the columns of
$K_{wE}$) and more time in every case: $Y$ keeps the refreshes above.

**Validation.** The material point (`simulate_point`) follows the closed forms of
uniaxial tension: linear isotropic and kinematic hardening to $10^{-15}$, Voce's
saturation to $10^{-10}$, Norton's creep to $10^{-4}$, and the Armstrong–Frederick
hardening at first order in the step. The consistent tangent matches finite differences
to $10^{-4}$. A homogeneous volume element follows its material point (4- and 10-node
elements, periodic and kinematic conditions) along a cyclic path mixing a strain, a
shear stress and a change of temperature, to $2\cdot10^{-6}$ of the stresses; with
linear behaviours one iteration gives the condensed solution to $10^{-14}$. A periodic
laminate of an elasto-viscoplastic and an elastic layer follows the exact laminate
response (uniform fields in each layer: equal in-plane strains, equal out-of-plane
stresses) to $2\cdot10^{-6}$ of the stresses. Elastic spheres (20 %) in a viscoplastic
aluminium matrix (template `homogenization_viscoplastic`) relax by 3.6 % in 100 s at
2 % strain, and the matrix yields again in reverse during the unloading.
