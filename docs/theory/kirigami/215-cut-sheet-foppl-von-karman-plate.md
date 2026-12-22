# 215. The cut sheet as a Föppl-von Kármán plate: buckling, Koiter's expansion and the path (`kirigami.plate`)

**The plate.** The in-plane displacement `u` and the deflection `w` of the sheet, of
stretching rigidity `Y = Eh` and bending rigidity `D = Eh³/12(1 − ν²)`, have the energy

$$\Pi = \frac12\int N:\varepsilon\,dA + \frac12\int M:\kappa\,dA,\qquad
\varepsilon = \operatorname{sym}\nabla u + \tfrac12\nabla w\otimes\nabla w,\quad
\kappa = \nabla\nabla w,$$

`N = Y/(1 − ν²) [(1 − ν) ε + ν tr ε I]`, `M = D [(1 − ν) κ + ν tr κ I]` (plane stress).
`u` is approximated by quadratic Lagrange elements (the vertices and the middles of the
edges), `w` by Morley's element (Morley 1968): a quadratic on each triangle, its values at
the vertices and its slopes along the normals of the edges at their middles shared by the
neighbours, so that the slope is continuous across an edge in the mean and the bending
energy is the sum of the energies of the triangles, `κ` constant on each, with no
penalty of the jumps of the slope. On a lip of a cut, whose nodes the mesh duplicates, the
two sides have their own values and slopes: the sheet folds freely there. The membrane
terms are integrated by the 6-point rule of degree 4, exact for the quartic integrand of
the energy. The ends of the `clamped` mode hold their normal slopes at zero (the Morley
dofs of the edges of the ends): no rotation, exactly. The pull is the virtual work of the
internal forces `r(x)` against the field `(x/L, 0)` of the quadratic nodes, `F = r · v`,
which equals the reaction on the end at equilibrium.

**The steps of a run** (Hanakata 2026, Sec. IV E). (1) The linear plane-stress problem for
`Δ = 1`: the displacement `û`, the membrane forces `N̂`, the stiffness `k = F(û)`. (2) The
linear buckling: the smallest `Δ` of

$$K_b\,\varphi = \Delta\,(-K_g(\hat N))\,\varphi,\qquad
\varphi^{\mathsf T}K_g(\hat N)\,\psi = \int \nabla\varphi\cdot\hat N\,\nabla\psi\,dA,$$

solved as the largest `μ = 1/Δ` of `(−K_g) φ = μ K_b φ` (Lanczos, the factor of `K_b`
inverting it), its free dofs those that the mode leaves free; the threshold `Δ_c`, the
critical force `F_c = k Δ_c`, the ratios of the next thresholds; the mode scaled to a
largest value 1 at the vertices, upwards. (3) Koiter's expansion (Koiter 1945): with `w =
δ φ` and `u = Δ û + δ² u₂`, the energy about the flat state is

$$\Pi(\delta) = \Pi_0(\Delta) + \tfrac12\,\delta^2\,(K_b - \Delta\,G) + \tfrac12\,a_4\,\delta^4,\qquad
a_4 = \min_{u_2}\int \varepsilon_2 : \mathbb C : \varepsilon_2\,dA,\quad
\varepsilon_2 = \operatorname{sym}\nabla u_2 + \tfrac12\nabla\varphi\otimes\nabla\varphi,$$

`K_b = φᵀK_bφ`, `G = φᵀ(−K_g)φ = K_b/Δ_c`, `u₂` vanishing where the displacement is
prescribed; its stationary points past the threshold are

$$\delta_0^2 = c\,h^2\left(\frac{\Delta}{\Delta_c} - 1\right),\qquad c = \frac{K_b}{2\,a_4\,h^2},$$

and for a cut of length `b` across a sheet of width `W`, `(δ₀/b)² = β₁ (Δ − Δ_c)/W`, `β₁ =
c h² W/(b² Δ_c)`. (4) The path: Newton's method on the dofs of `u` and `w` together, the
tangent `K_t = ∫ Bᵀ C B + ∫ ∇ᵀ N ∇ + K_b` exact, the mode as an imperfection `w₀ = 10⁻³ h
φ` (its strain and curvature subtracted), a first step at `Δ_c/2`, then geometric steps
from `1.05 Δ_c`, the expansion `(Δ û + δ₀² u₂, w₀ + δ₀ φ)` as the first guess past the
threshold and a secant predictor beyond; a Newton step that does not lower the residual
is halved (line search), a load step that does not converge is halved.

The paper discretizes `w` by quadratic Lagrange elements with an interior penalty of the
jumps of the slope (`α = 10`) and holds the rotation of the ends by Nitsche's terms;
Morley's element needs neither, and converges from below (a softer plate): the threshold
of the single cut, 2.874 µm on the mesh of the benchmark (`h_cut` 0.8 mm, `h_far` 6 mm),
rises to 2.892, 2.897 and 2.900 µm as the far field is refined to 3, 2 and 1 mm (`h_cut`
0.4 mm at the last), while refining the cut alone moves it by `10⁻⁴` (the paper: 2.908
µm, converged). The plate holds for moderate rotations; the large rotations of multi-cut
actuators need the geometrically exact Kirchhoff-Love shell of §217.

**Checked** (`tests/test_kirigami_plate.py`): a strip of 100 × 4 mm pushed between rollers
(pinned ends) buckles at Euler's `Δ_c = π²h²/12L` (1 %, the free sides letting it bend as a beam)
and four times it between clamped ends, with the coefficients `c` = 1/3 and 4/3 of the
elastica (`δ₀² = (4L/π²)(Δ − Δ_c)` for both, 1 %), its path past the threshold on the
expansion (3 %) and its force on a plateau; a sheet pulled between rollers has the
stiffness `EhW/L` and the uniform forces `Eh/L` to `10⁻⁹`; a simply supported square
plate under equal biaxial compression buckles at `ε_c = 2π²D(1 − ν)/(a² Eh)` (0.5 %, from
below), its second mode the double `(1, 2)`, `(2, 1)` at 5/2 of the first; the forces are
the gradient of the energy and the tangent the gradient of the forces, with an
imperfection, against central differences (`10⁻⁶`); the single cut of the paper (182 ×
100 mm, PET, `b` = 80 mm, clamped; slow): `k/(EhW/L)` 0.511 (0.51), `Δ_c` 2.874 µm
(2.908), `F_c` 0.3588 N (0.3624), the second threshold 1.586 times the first (1.60), `c`
7.96 (7.2 to 8.1), `β₁` 0.698 (0.70), the largest deflection 0.677, 1.598 and 2.506 mm at
`Δ` = 0.0117, 0.0447 and 0.1 mm (Table IX, plate: 0.674, 1.595, 2.476), all within 2 %.
