# 46. Cohesive zone elements (`fracture.cohesive`)

*Laws.* The separation `δ = u⁺ - u⁻` of the two sides of an interface (normal `n` from side
`-` to side `+`, `δ_n = δ · n`, `δ_s = δ - δ_n n`) gives the traction per unit area of the
reference interface. The bilinear mixed-mode law (Camanho & Dávila 2002; Turon et al.
2006) has a penalty `K`, onset tractions `N`, `S` and fracture energies `G_Ic`, `G_IIc`:
with `λ = sqrt(<δ_n>² + |δ_s|²)` and the mixity `B = |δ_s|² / λ²`, the separations of onset
and failure follow the criterion of Benzeggagh & Kenane, `λ0² = δn0² + (δs0² - δn0²) B^η`,
`λf = (δn0 δnf + (δs0 δsf - δn0 δnf) B^η) / λ0`, and the damage `d = λf (λ - λ0) / (λ (λf -
λ0))` keeps its largest value; `t = (1 - d) K δ`, but `t_n = K δ_n` in compression. The
work of a separation at a fixed mixity is then `G_Ic + (G_IIc - G_Ic) B^η` (checked at 1e-4
for B = 0, 0.3, 1). The exponential law of Ortiz & Pandolfi (1999) uses the effective
opening `δ = sqrt(<δ_n>² + β² |δ_s|²)` and the envelope `e σc (δ/δc) exp(-δ/δc)` (`G_c = e σc
δc`), unloading along the secant to the origin; its history is the largest opening.

*Elements.* The interface elements join the faces of two linear tetrahedra (six nodes,
three Gauss points on the mid-surface). In small strains their frame is that of the
reference faces and their tangent `Bᵀ D B`, `D` the derivative of the law (by central
differences, from the history of the start of the step: the consistent tangent of the
implicit update). In finite strains the frame is that of the current mid-surface `x̄ = X +
(u⁻ + u⁺)/2` and the tangent the derivative of the forces of the element by central
differences, which includes the rotation of the frame: an opened interface turned rigidly
keeps its forces turned with it (checked to 1e-9), which the small strain element does not.
The bulk is linear elastic in small strains, a compressible neo-Hookean solid in finite
strains (`P = μ (F - F^-T) + λ ln J F^-T`, total Lagrangian), with tetrahedra of 4 or 10
nodes.

*Elements of six nodes a side.* Between two 10-node tetrahedra (section 76) the interface
elements take the six nodes of each face: the separation is `δ(ξ) = Σ N_a(ξ) (u_a⁺ - u_a⁻)`
with the functions of the quadratic triangle, as the displacements of the two sides. The
tractions are integrated at the six points of the rule of degree 4 of the triangle
(Dunavant 1985): the three-point rule, enough for the area, would leave openings without
traction, since three points hold nine of the eighteen components of the separation. The
normal, the tangents and the area element are those of each point, `a = ∂x/∂ξ`, `b =
∂x/∂η`, `n = a × b / |a × b|`, `dA = |a × b| dξ dη`: the faces may be curved, as those of
the meshes whose nodes lie on the interfaces of the phases. A mesh of 10-node elements
is opened by its corners (the insertion below), and the mid-edge nodes of the two lips
are made again where they were. Checked (`tests/test_cohesive.py`): a bar without
Poisson's effect debonds with the loads of the 4-node elements at every step, in small
and finite strains (homogeneous fields are in both spaces); the interface elements of a
sphere meshed with elements of its radius have its area within 0.03 % on the curved
faces and 6 % less on the flat ones, and a rigid translation `δ` of the sphere in its
matrix, through an interface of stiffness `K`, takes the force `K δ` times that area to
round-off. The behaviours of the points (section 51) keep 4-node elements.

*Insertion.* The faces to open (between phases, or chosen by their centroids) are split by
duplicating their nodes: around each node, the elements are grouped by the faces through
that node by which they stay connected (union-find), and each group gets a copy, so that
an open crack keeps its front closed and an inclusion is detached all around.

*Solution.* The prescribed displacements grow with a load factor; Newton's method (sparse
direct solves, a backtracking line search) is restarted with half the step when it fails.
Softening interfaces have limit points where an element fails at once, beyond which no
equilibrium neighbours the current one under the prescribed displacements; the viscous
regularization of Gao & Bower (2004), the load factor as time, `d = (d_n + Δt/ζ d∞) / (1 +
Δt/ζ)`, lets the step divisions pass them (the damage being slowed, the tangent stays
positive), the solution tending to the rate-independent one with `ζ`.

*Calibration and checks.* The cohesive zone is `l_cz = M E G / T²` long (`M` = 1 after
Hillerborg, 9π/32 after Rice; Turon et al. 2007), and three elements in it need `T =
sqrt(9π E G / (32 N_e l_e))`. The double cantilever beam is compared with the corrected
beam theory (Williams 1989; Linke & Lammering 2023): `P = 3 E I d / (2 (a + χ h)³)` with `a =
a0` until the crack grows, then `a = (9 d² E I / (4 w G))^(1/4) - χ h`, `χ = sqrt(E / (11 S) (3 -
2 (Γ / (1 + Γ))²))`, `Γ = 1.18 E / S`. Checked: a bar debonds at `N A` with the work `G_Ic
A` in small and finite strains; a beam of 60 × 2 with arms of 4 (six tetrahedra per voxel
of 1, `E = 1000`, `G_Ic = 0.5`, `T = 5`: a cohesive zone of 20 elements) reaches the peak
load of the beam theory within 1 %, and its loads and crack lengths during the propagation
within 8 % and 1.5 (the coarse linear tetrahedra are 17 % too stiff in bending). With
10-node tetrahedra twice as large (two across each arm, as many nodes), the loads of the
propagation are within 3 % and the crack lengths within 0.4; the 4-node elements of that
size, which do not bend, are 16 % above the peak load and 24 % off along the propagation.
