# 217. The cut sheet as a geometrically exact Kirchhoff-Love shell (`kirigami.shell`)

**The shell.** The plate of §215 keeps only the leading order of the rotations: its strain
`sym ∇u + ½ ∇w ⊗ ∇w` and its curvature `∇∇w` are those of small slopes, and the pitch,
roll and yaw of multi-cut actuators reach tens of degrees. The shell follows the point
`X = (x, y, 0)` of the flat sheet to `φ = X + u`, the three components of `u` on quadratic
Lagrange elements; its membrane strain is the Green-Lagrange strain of the surface and its
bending strain is measured with the unit normal of the deformed surface (Hanakata 2026,
Sec. IV C),

$$E = \tfrac12\left(\nabla\varphi^{\mathsf T}\nabla\varphi - I\right),\qquad
K_{\alpha\beta} = \varphi_{,\alpha\beta}\cdot n,\qquad
n = \frac{\varphi_{,1}\times\varphi_{,2}}{|\varphi_{,1}\times\varphi_{,2}|},$$

with the energy of the plate, `½ ∫ N:E dA + ½ ∫ M:K dA`, `N` and `M` the plane-stress laws
of §215 (St Venant-Kirchhoff), or the neo-Hookean membrane of §216 with `C = ∇φᵀ∇φ`. A
rigid rotation changes neither `E` nor `K`: the energy is the same in any orientation.

**The interior penalty.** The second derivatives of `φ` are taken in each triangle,
whose slopes jump across its edges. Across an interior edge of normal `ν`, from the
triangle `T⁻` to `T⁺`, the surface kinks by

$$\theta = [\![\partial_\nu\varphi]\!]\cdot\bar n
= \tfrac12\left(\partial_\nu\varphi^{+}\cdot n^{-} - \partial_\nu\varphi^{-}\cdot n^{+}\right),$$

the jump of the tangent vector along `ν` projected on the mean `n̄ = ½(n⁺ + n⁻)` of the
two normals (`∂_ν φ · n = 0` on each side), and the C0 interior penalty method (Engel et
al. 2002; Brenner & Sung 2005) adds to the energy

$$\sum_e \int_e \left(\langle M_{\nu\nu}\rangle\,\theta + \frac{\alpha D}{2 h_e}\,\theta^2\right) ds,$$

`⟨M_νν⟩` the mean of `ν · M ν` on the two sides, `h_e` the mean diameter (longest side) of
the two triangles and `α = 10`. The first term is what the integration by parts of the
bending energy leaves on the edges: it makes the method consistent, the solution of the
continuous problem (`θ = 0`) satisfying the discrete one; the second makes it stable. In
the flat limit `θ = ⟦∂_ν w⟧` and the bending is that of the interior penalty method of
the plate. The lips of the cuts are boundaries of the mesh, where no penalty acts: the
sheet folds freely there. The clamped ends hold their rotation by Nitsche's terms of the
same form (Nitsche 1971), `− M_νν θ + α D θ² / 2h_e` with `θ = (∂_ν φ − ν) · n = − ν · n`
along the outward normal `ν` of the end. Gauss's rule of three points on the edges, of six points
(degree 4) in the triangles.

**Exact derivatives.** With `m = a₁ × a₂` (`a_α = φ,α`), `j = |m|`, `n = m/j` and
`P = I − n ⊗ n`, `dn = P dm / j` and `dm = da₁ × a₂ + a₁ × da₂`; for a fixed vector `v`,

$$\frac{\partial^2 (v\cdot n)}{\partial m\,\partial m}
= \frac{-(v\otimes n + n\otimes v) - (v\cdot n)\,I + 3\,(v\cdot n)\,n\otimes n}{j^2},$$

to which the bilinear map `m(a₁, a₂)` adds `−[g]×` between `a₁` and `a₂` (`g = Pv/j`).
The curvature `K_k = H_k · n` (`H` the second derivatives of `φ`), the moment `M_νν = h ·
n` on an edge (`h = Σ e_k H_k`, `e` from `ν` and `D`) and the kink are all products `v · n`
of this kind, so that the energy, its gradient (the internal forces) and its Hessian (the
tangent stiffness) are exact: at each point of integration, with respect to its local
variables (the derivatives `d_α = a_α − e_α` of the displacement and the second
derivatives; on the edges, those of the two sides, their moments condensed to `h`), mapped
to the nodes of the triangles. The strain is taken from the derivatives of the
displacement, `E₁₁ = d₁,ₓ + ½ |d₁|²`, `2E₁₂ = d₁,ᵧ + d₂,ₓ + d₁ · d₂`, free of the
cancellations of `a · a − 1`: the residual then falls to `10⁻¹²` of the reactions.

**The path.** About the flat state the Hessian of the shell's bending is that of the
plate's interior penalty, so that its linear analyses (§215) are the plate's with that
bending. Past the threshold, a transverse load `η K_b φ` (`η = 10⁻³ h`, the load that
would bend the unstressed sheet by `η φ`) breaks the symmetry, as in the paper; the
expansion of Koiter is the first guess past the threshold and scales the next, then a
secant predictor. Newton's method minimizes the potential `Π − f · u`: a step must lower it
(Armijo's condition, within the round-off of the energy), otherwise it is halved. A merit
of the residual alone halved the steps of a stiff membrane on a soft plate that lowered
the energy, and took twice as many iterations.

**Modes, stretches and folds of a path.** Where several buckling modes are nearly equal,
the first is not always the branch sought, and a path can be seeded by another mode or by
several (`mode`): the transverse load is in the shape of their sum, scaled to a largest
deflection of one, the steps start from the lowest of their thresholds, and the first
guess is the expansion of Koiter of that mode (`c`, `a₄` and `u₂` computed with it).
Nearly equal modes that stand on separate parts of the sheet, such as the two rows of a
supercell, must all be seeded: a part that the load leaves out stays on its flat path
past its threshold, where that path is no longer stable. A path also stops at
displacements asked for (`at`), to compare with published values without interpolating.
At a fold of the path, where the sheet snaps, a load step fails however it is halved, and
halving alone creeps toward the fold by ever smaller steps: once a step has been halved
three times, Newton's steps are damped in the manner of Levenberg (1944) and Marquardt
(1963), `(K + λ D) Δx = −r` with `D` the diagonal of `K`, `λ` raised tenfold from `10⁻⁶`
until the potential falls (at most `10³`) and lowered tenfold after each step, a descent
that slides into the next minimum, the last iterations undamped; and after a step that
needed it, the whole next step is tried again so, with ten times as many iterations, for
the sheet to complete its snap. Paths that converge without it are unchanged.

**Probes.** The position of a point of the flat sheet in a state is the quadratic
interpolation of `φ` in its triangle; a segment between two points gives the tilt of the
part out of the plane, its rotation in the plane and the lift of its middle.

**Checked** (`tests/test_kirigami_shell.py`): the forces and the stiffness against
central differences of the energy (`10⁻⁶`, both laws, with the edges and the clamped
ends), the stiffness symmetric; the energy of a bent and twisted sheet unchanged by a
rotation of 70° about an oblique axis (`10⁻¹²`), its forces turned with it; a strip rolled
into half a cylinder: the bending energy `D L W / 2R²` (`10⁻⁴`), its stretching (the
interpolation of the cylinder) vanishing as `h⁴`; the single cut on the mesh of the first
row of Table VIII of the paper (`h_cut` 0.8 mm, `h_far` 6 mm): `Δ_c` 2.934 µm and `F_c`
0.3663 N against 2.928 µm and 0.3655 N (2.919 µm against 2.914 µm at 0.5 and 4 mm), and
a penalty doubled or quadrupled stiffening it (+0.4 % and +1.1 %; the paper, +0.3 % and
+0.8 %); a strip of 100 × 4 mm with `ν = 0` (a beam) compressed between pinned or clamped
ends to a shortening of 30 %, turning by up to 65°: Euler's elastica, `δ/L = k/K(k)` at
`Δ/L = 2(1 − E(k)/K(k))` and the load `(2K/π)²` of Euler's (within 0.13 % and 0.02 %; the
difference is the compression of the strip, which the elastica leaves out); the tilt,
rotation and positions of a sheet tilted and turned rigidly, exact; the single cut of the
paper stretched to 0.5 mm: its deflection that of the paper's shell (Table IX, within
0.7 %; slow); stretched to 10 mm on the same mesh (`examples/kirigami_shell.py`), within
0.5 % of the paper's shell up to 1.9 mm, 4 % at 5.4 mm and 3 % at 10 mm (0.4 %, 3.1 % and
1.9 % on the paper's mesh size, `h_cut` 0.5 mm and `h_far` 4 mm), where the plate deflects
60 % more (the paper's two runs: 38 % less for the shell), and two parallel cuts lifting
the strip between them by 2.63 and 2.31 mm (the paper: 2.65 and 2.34 mm). The paths stop
where asked and start from the threshold of the mode they are seeded by, or the lowest of
several; the first mode of the concave pitch cell pitches its ribbon and that of the
convex cell lifts it, its pitch second, 6 % higher. The multi-cut actuators of the paper
(`examples/kirigami_actuators.py`, [kirigami.md](../../kirigami.md) §7): the concave pitch
cell turning by 37.2°, 62.1° and 68.3° at `Δ/L` = 0.01, 0.03 and 0.05 (the paper: 37°,
61°, 67°), the work of its stretch up to 0.055 288 N mm (291 N mm); the roll cell, its
halves rolling by 53.9° and 52.5° at 0.15 (54° and 53°); the chain of three pitch cells,
seeded by its third mode, its ribbons turning the same way by 52.4°, 52.0° and 52.5° at
0.03 (51°, 54°, 51°) and by 67.5° to 68.4° at 0.06 (66° to 68°); the yaw cell yawing by
2.7° at 0.07 (3.0°) until it snaps at 0.084 and its leaf tumbles out of its plane; the
supercell deploying its roll cells first, stretched by 8.70 mm at `Δ = 8.7 mm` while its
pitch cells are by 0.003 mm (8.7 mm and below 0.01 mm), its roll cells turning by 68.2° at
0.1 (67°) and its pitch cells, under a force per row 20 % below the paper's at 0.071, by
26.5° (36° to 37°); the convex cell, level as in the paper up to 0.022, pitches past
0.026, the lowest eigenvalue of the tangent stiffness of its level path having fallen to a
third of its value at 0.013 by 0.0255.
