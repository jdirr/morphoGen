# 234. Panels in large deflections, and the arc-length method (`shells.panel`, `shells.continuation`)

**The strains of von Kármán.** Past its buckling, the deflection of a panel stretches its
middle plane: the membrane strains

$$e_{11} = u_{1,1} + \tfrac12 w_{,1}^2 + w_{0,1} w_{,1}, \quad e_{22} = u_{2,2} +
\tfrac12 w_{,2}^2 + w_{0,2} w_{,2}, \quad \gamma_{12} = u_{1,2} + u_{2,1} + w_{,1} w_{,2} +
w_{0,1} w_{,2} + w_{,1} w_{0,2},$$

`w₀` an initial deflection free of stress (an imperfection: an amplitude of the first
buckling mode, a function, or coefficients), the rest as in §233. Their variation is
linear in the slopes of the deflection, so the residual `r(c, λ) = ∫ Bᵀ(c) N − λ f` (the
lifts and the resultants held flat in `N`) and the tangent `K_T = ∫ Bᵀ C B + ∫ ∇w·N∇w` are
assembled at the points of the quadrature from the derivatives of the fields (the
*atoms*: 12 with the shear, 9 without), each pair of them a product of two matrices of
the functions of one field, weighted by its entry of `Bᵀ C B` at each point.

**The arc-length method.** Load control stops at the first limit point, displacement
control where a displacement turns back. With the factor `λ` an unknown too, each step
of length `Δs` goes along the tangent, `K_T t = q` (`q = −∂r/∂λ`), `Δx = Δλ t`,
`Δλ = ±Δs/√(t·t + ψ²)`, its sign that of the product of `t` with the previous step (so
that the path goes on through limit points, Crisfield 1981), then corrects on the
hyperplane normal to that predictor (Riks 1979):

$$K_T\,a = -r, \quad K_T\,b = q, \quad \delta\lambda = -\frac{\Delta x_p\cdot a}{\Delta x_p
\cdot b + \psi^2 \Delta\lambda_p}, \quad \delta x = a + \delta\lambda\, b,$$

`ψ = 0` measuring the steps by the displacements alone (the cylindrical arc length). A
step converges when `|r| ≤ 10⁻⁶ |q| max(|λ|, λ₀)` — or when its last correction is below
`10⁻⁷` of the step: the springs of the supports of §235 leave the residual a floor of
round-off far above that tolerance while the corrections still converge — and fails when
its corrections grow; a failed step, or one that doubles back on the path (its increment
against the previous one), is cut in half, up to eight times. The next length follows the
iterations of the last, `Δs √(6/n)`, between a quarter and twice. A path stops at the
factor asked (the step that passes it solved again there by Newton's method at that
factor), at a condition on its states, or after a number of steps.

**Checked** (`tests/test_shells_panel.py`). A square plate simply supported, shortened,
its four edges kept straight (Marguerre 1937): the one-term solution `w = f sin(πx/a)
sin(πy/a)` with the stress function `E f²/32 (cos 2πx/a + cos 2πy/a)` satisfies the
straightness of all four edges, and is exact at the bifurcation; past it, `σ = σ_cr + E f²
π²/(8a²)` and the shortening `Δ/a = σ/E + f²π²/(8a²)` give `P/P_cr = (1 + Δ/Δ_cr)/2`, half the
stiffness. The path from an imperfection of 0.001 h follows `P = E h Δ` before buckling
within `10⁻³`, and after it, at 1.2 and 1.5 times the critical shortening, Marguerre's force
within 0.3 % and his deflection at the centre within 1.5 %. A tow-steered panel flat on its
bottom face, clamped and held, under pressure: its deflection rises monotonically and
less than linearly (the membrane stiffening).
