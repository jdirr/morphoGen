# 32. Crystal plasticity (`homogenization.crystal`)

**Slip systems.** A crystal slips on the systems $s$ of its lattice, of plane normal
$n^s$ and slip direction $l^s$ (unit, orthogonal), given in the axes of the crystal and
turned into those of the sample by its orientation ($v_{sample} = g^T v_{crystal}$,
$\mathrm{crystal} = g\,\mathrm{sample}$, Bunge angles), like its elasticity:

| family | planes, directions | systems |
| --- | --- | --- |
| `octahedral` | $\{111\}\langle 110\rangle$ (face-centred cubic) | 12 |
| `cube` | $\{100\}\langle 110\rangle$ (cube slip of nickel-base superalloys) | 6 |
| `bcc110` | $\{110\}\langle 111\rangle$ (body-centred cubic) | 12 |
| `bcc112` | $\{112\}\langle 111\rangle$ (body-centred cubic) | 12 |

**Behaviour** (Méric & Cailletaud 1991; Méric, Poubanne & Cailletaud 1991). The resolved
shear stress $\tau^s = \sigma : m^s$, $m^s = \mathrm{sym}(l^s\otimes n^s)$, drives the
viscoplastic slip

$$\dot\gamma^s = \Big\langle \frac{|\tau^s - x^s| - r^s}{K} \Big\rangle^n
\mathrm{sign}(\tau^s - x^s),$$

with the kinematic hardening of each system $x^s = C\alpha^s$,
$\dot\alpha^s = \dot\gamma^s - D\,\alpha^s|\dot\gamma^s|$, and the isotropic hardening

$$r^s = \tau_0 + Q\sum_r h_{sr}\big(1 - e^{-b\,v^r}\big),\qquad \dot v^r = |\dot\gamma^r|,$$

coupling the systems by the interaction matrix $h$. The parameters $\tau_0, Q, b, C, D,
K, n$ belong to the families. $h$ is uniform (Taylor hardening) by default, or
$[h_{self}, h_{latent}]$, or a full matrix; for the octahedral systems, six coefficients
classify the pairs (Franciosi, Berveiller & Zaoui 1980): self, coplanar (same plane),
collinear (same direction), Hirth locks (orthogonal directions), and, for the other
pairs, a glissile junction when the junction $b^s \pm b^r$ lies in one of the two planes,
a Lomer lock otherwise. Each system has 2 coplanar, 1 collinear, 2 Hirth, 4 glissile and
2 Lomer interactions. In small strains, $\dot\varepsilon_p = \sum_s \dot\gamma^s m^s$
and $\sigma = C : (\varepsilon - \varepsilon_{th} - \varepsilon_p)$ (finite strains:
§33).

**Implicit integration.** Backward Euler over a step gives
$\alpha^s = (\alpha^s_n + \Delta\gamma^s)/(1 + D|\Delta\gamma^s|)$,
$v^s = v^s_n + |\Delta\gamma^s|$ and, in small strains,
$\tau^s = \tau^s_{tr} - \sum_r (m^s : C : m^r)\,\Delta\gamma^r$. The flow rule written as
rates, $\Delta\gamma^s - \Delta t\,\phi^s = 0$, makes Newton's method stall when the
elastic trial overstress is large: $\phi$ is a steep power, its Jacobian spans tens of
orders of magnitude, and each iteration reduces the overstress by a factor $1 - 1/n$ at
best. It is written instead as stresses, for the active systems
($\Delta\gamma^s = \mathrm{sign}^s\,\delta^s$, $\delta^s > 0$):

$$R^s(\delta) = \mathrm{sign}^s\,(\tau^s - x^s) - r^s - K\,(\delta^s/\Delta t)^{1/n} = 0.$$

For a single system $R^s$ is convex and decreasing in $\delta^s$, its slope infinite at
$\delta^s = 0$: Newton's method from below converges monotonically, the first
iterations multiplying $\delta^s$ by large factors, however large the overstress. The
active set starts from the systems whose slips over the step would exceed
$10^{-15}$ (overstress above $K\,(10^{-15}/\Delta t)^{1/n}$), each from a slip that
relaxes a tenth of its overstress at most; a system brought down to that floor by a
negative residual leaves the set, and inactive systems whose overstress exceeds it join
it, until the set is stable. A backtracking line search keeps the residual decreasing
(a decrease of a slip is limited to a factor $10^{-3}$). The slips of the previous Newton
iterate of the global problem, or of the previous step scaled by the ratio of the
steps, start the iteration, which restarts from zero if it fails. When it still fails —
many redundant systems loaded at once by a large overstress make the Jacobian nearly
singular — the step is divided into 4, then 16 and 64 substeps along which the strain
(the gradient in finite strains) varies linearly, each from the slips of the previous
one: the strain of the end of each step is an internal variable. The exponentials
$e^{-b\,v^r}$ of the isotropic hardening and of its derivative depend on the system $r$
and on the $b$ of the family of $s$: they are computed once per family at each
evaluation (12 instead of 144 for the octahedral systems), which makes the integration
of a point 1.4 to 1.7 times faster with the same results to the bit.

**The cost of a point.** What a point does not need is not computed, with the same
results to the bit. A point whose systems all stay below their thresholds is evaluated
once, without derivatives: the derivatives of the resolved stresses are computed with
active systems only, with respect to the slips of these systems, and with respect to
that of an inactive one where it starts. In small strains they are the constants
$-m^s : C : m^r$, kept with the Schmid tensors of the grain, themselves kept from a
point to the next of the same grain; the resolved stresses are summed over the systems
that slip. The hardening is summed over the systems that have slipped, and a cleavage
plane that has not opened has no exponential (§87). The correction that the line search
accepts is evaluated with its derivatives: it is the next iterate, which is not
evaluated again. The slips below which the systems do not start are kept for a time
step.

The work arrays of the kernels — of every law of the points (§31) — are allocated for
each chunk of points (64 points or more, 128 chunks at most) before the parallel loop
over the chunks, which then holds them as plain memory. Rows of arrays allocated inside
the loop are objects whose references the compiled code counts, atomically, each time
that a kernel takes one: a third to a half of the time of a crystal point, whose
kernels take some forty rows at each evaluation of its slips.

Evaluations of the points taken from runs of the templates, replayed on one thread
(medians of the time per point, before and after; the stresses, the tangents and the
internal variables are the same to the bit):

| Points | Before | After | Ratio |
|---|---|---|---|
| iron polycrystal that cleaves (21 systems; 88 % of the points stay elastic) | 7.4 µs | 2.6 µs | 2.8 |
| the same with a softer slip, first iterate of a step (90 % of the points flow) | 26.4 µs | 10.8 µs | 2.4 |
| twins of magnesium (18 systems; all the points flow) | 15.8 µs | 8.7 µs | 1.8 |
| nickel polycrystal in finite strains (12 systems; all the points flow) | 21.5 µs | 7.7 µs | 2.8 |
| von Mises, small strains | 0.5 µs | 0.3 µs | 1.7 |
| Hill's criterion, small strains | 3.2 µs | 2.4 µs | 1.3 |
| GTN, finite strains | 8.0 µs | 6.4 µs | 1.25 |

On four threads, the template `homogenization_crystal_plasticity_fft` runs in 148 s
for 210 s (the integration of its points: 64 s for 123 s), `homogenization_cleavage` in
36 s for 49 s, `homogenization_slip_cleavage` in 35 s for 60 s,
`homogenization_twinning` in 46 s for 58 s, with the same curves to the last digit.

**Consistent tangent.** The linearization of $R(\delta, \varepsilon) = 0$ on the active
systems gives $d\delta = -J^{-1}\,\mathrm{sign}\,(C : m) : d\varepsilon$, $J =
\partial R/\partial\delta$, and

$$d\sigma = C : d\varepsilon - \sum_s (C : m^s)\,\mathrm{sign}^s\,d\delta^s,$$

(the tangent of the last substep after substepping), whose symmetric part serves the
conjugate gradients where the laws of a volume element are all symmetric, the whole one
GMRES otherwise (§31: isotropic hardening makes it unsymmetric). It matches finite
differences to $10^{-8}$ (small strains) and $3\cdot10^{-8}$ (finite
strains).

**Validation.** A single crystal pulled along $[001]$ flows with $N = 8$ equally active
systems of Schmid factor $m = 1/\sqrt6$, along $[111]$ with 6 of factor $0.272$: at the
strain rate $\dot\varepsilon$, without hardening, the flow stress is $(\tau_0 +
K\,(\dot\varepsilon/(N m))^{1/n})/m$, recovered to $10^{-6}$. One step of 3 % uniaxial
strain, far beyond the elastic limit with nearly all the systems loaded, is integrated
(with substeps if need be). A
homogeneous single crystal element follows its material point (small and finite
strains, 4- and 10-node elements, periodic and kinematic conditions, a cyclic path with
a shear stress and a change of temperature) to $2\cdot10^{-6}$ of the stresses. The flow
stress of a polycrystal with random orientations lies between the estimates of Sachs
(Schmid factor 1/2) and Taylor (factor 3.06). The template
`homogenization_crystal_plasticity` (12 grains, 2,384 quadratic tetrahedra, 9,542
unknowns) is pulled to 10 % in finite strains in 67 steps without division, 2.5
iterations per step, in about 20 s on four cores. Its steps of 0.025 % resolve
the elastic-plastic transition: the curve gives the modulus (212 GPa) and the 0.2 %
offset yield stress (313 MPa). With 40 equal steps of 0.25 %, the first step straddles
the yield (its secant modulus is 112 GPa) and the stress of the transition is too low,
by 9 MPa (2.6 %) at 0.5 % (an offset yield stress of 301 MPa with the right modulus);
the difference vanishes by 5 %, and the stress at 10 % is the same to $10^{-4}$.
