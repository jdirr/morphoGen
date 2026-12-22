# 235. Layered shells in three dimensions, of variable kinematics (`shells.solid`, `shells.surfaces`, `shells.materials`)

Oliveri and Weaver (2027) analyse shells of variable stiffness and thickness, curved and
not orthogonal, through finite rotations, by one element of Ritz whose displacement has
an order of its own for each component and each direction: the first order of shear
deformation, a third order, or three dimensions, in one formulation, with the strains of
Green and Lagrange and supports by penalty.

**The volume.** A reference surface `r(ξ₁, ξ₂)`, `ξ ∈ [−1, 1]²` (§236), its unit normal
`n̂ = r,₁ × r,₂ / |r,₁ × r,₂|`, and the thickness `t(ξ₁, ξ₂) = Σ t_l` of the stack of its
layers (each of its material, its angle and its thickness, numbers, functions of the
points of the surface or of its parameters) make the volume

$$R(\xi) = r(\xi_1, \xi_2) + \tfrac12\,t(\xi_1, \xi_2)\,(\xi_3 + \bar\xi_3)\,\hat n(\xi_1,
\xi_2),$$

`ξ̄₃` the offset of the reference surface: 0 at the middle of the stack, 1 at its bottom
face, −1 at its top. The layer `l` fills `ξ₃ ∈ [−1 + 2 Σ_{m<l} t_m/t, −1 + 2 Σ_{m≤l} t_m/t]`.
The covariant basis `G_α = r,α + ½(ξ₃ + ξ̄₃)(t,α n̂ + t n̂,α)`, `G₃ = ½ t n̂`, with `n̂,α = (I −
n̂n̂ᵀ)(r,₁α × r,₂ + r,₁ × r,₂α)/|r,₁ × r,₂|`, makes the Jacobian `J = [G₁ G₂ G₃]`, its
determinant the measure of the volume and its inverse `∂ξ/∂X` (its rows the contravariant
`Gʲ`); the thickness is differentiated by central differences (one-sided at the edges).

**The displacement** is `d = Σ_τ e_τ u_τ`, its components along the orthonormal frame of
the reference surface, `e₁ = r,₁/|r,₁|`, `e₃ = n̂`, `e₂ = e₃ × e₁` (or along the axes), each

$$u_\tau = \sum_{i \le I_\tau} \sum_{j \le J_\tau} \sum_{k} P_i(\xi_1)\,P_j(\xi_2)\,c_k(\xi_3)\,
C_{\tau ijk},$$

the orders `(I_τ, J_τ, K_τ)` the rows of the matrix `R` of the paper; through the thickness,
`c_k = P_k(ξ₃)`, `k ≤ K_τ`, over the whole stack (the expansion of the paper), or for layers
in fixed proportions, piecewise: the hats of the `L + 1` interfaces, linear in each layer,
and the bubbles `P_k(ζ) − P_{k−2}(ζ)` (`2 ≤ k ≤ K`) of each, `ζ ∈ [−1, 1]` its own coordinate,
continuous across the interfaces with their slopes free (the zigzag of a thick laminate).
The paper expands the covariant components `d·G_τ`; the components on the frame of the
surface span the same space as the orders grow, and their gradient

$$H = \frac{\partial d}{\partial X} = \sum_\tau \Big[u_\tau\,(e_{\tau,1}\otimes G^1 +
e_{\tau,2} \otimes G^2) + \sum_j u_{\tau,j}\, e_\tau \otimes G^j\Big]$$

needs only the second derivatives of the surface (the paper's, its third) and stays
continuous where the thickness has a kink. `H` is linear in the twelve *atoms* `u_τ`,
`u_τ,j` at each point: `h = L a` (`L`, 9 × 12).

**The strains and the material.** `E = ½(H + Hᵀ + HᵀH)`, in Voigt's order `(11, 22, 33,
23, 31, 12)` with engineering shears: `E = (M₀ + ½ M₁(h)) h`, `δE = (M₀ + M₁(h)) δh`, `M₁`
linear in `h`. Each layer is linear elastic in its axes, `S = C E`: `m₃` normal to the
surface `ξ₃ = const` through the point (`G₁ × G₂`), `m₁` turned by the angle of the layer
about `m₃` from the projection of the reference direction, `C = M C' Mᵀ` (Bond). With the
normal displacement uniform through the thickness (`K₃ = 0`) its strain is zero and the
full law would lock: the layer is then in plane stress in its axes (`σ₃₃ = 0` condensed
out), and with the first order (`K₁ = K₂ = 1`) its transverse shear moduli are corrected
by 5/6, as the paper does.

**The energies, by sum factorization.** The internal forces `f = ∫ Bᵀ S` (`B = (M₀ +
M₁)L`) and the tangent

$$K_T = \int L^\mathsf T \left[(M_0 + M_1)^\mathsf T C\,(M_0 + M_1) + S \otimes I_3\right] L
\;\mathrm dV$$

are, at each point, matrices `P(q)` of the atoms; the quadrature is a tensor grid of `n₁ ×
n₂` points of the surface (the intervals split at its breaks and at those of the fields)
and, at each, `n₃` points per layer. A block of `K` between the components `τ` and `σ` is
then

$$K^{\tau\sigma}_{(ijk)(lmn)} = \sum_{\alpha\beta}\sum_{q_1 q_2 q_3} P^{\tau\sigma}_{\alpha
\beta}(q)\, A^\alpha_i A^\beta_l(q_1)\, B^\alpha_j B^\beta_m(q_2)\, C^\alpha_k C^\beta_n(q),$$

contracted one direction after the other — through the thickness, then along `ξ₂`, the
pairs of atoms grouped by their derivative along `ξ₁` before the last contraction, a
product of matrices — so that its cost is that of the square of the unknowns times `n₁`,
not times all the points (the paper's integrals are those of Gauss too). The forces and
the fields at the points are contracted the same way.

**Supports and loads.** A support holds components of the displacement (Cartesian, or
on the frame of the surface) on the face of an edge, on a line of it at a given `ξ₃` (a
hinge on the middle surface) or at a point, by springs of the stiffness `ω` per unit area
(`S E / ℓ`), per unit length (`S E`) or at a point (`S E ℓ`), `S = 10⁵` and `E` the largest
Young's modulus of the layers, `ℓ` the geometric mean of the mean thickness and of the size
of the surface (Yuan & Dickinson 1992; the paper finds `S ≥ 10⁴` enough and `10⁸` too
stiff): `R = ∫ ω Φᵀ Π Φ`, `Π` the projector on the components held, its symmetric
positive semi-definite matrix keeping the symmetry of the stiffness; a prescribed
displacement `d̃` (per unit load factor) adds `λ ∫ ω Φᵀ Π d̃`. Along a path their forces are
computed from the gaps at their points, `∫ ω Φᵀ Π (d − λ d̃)`: the product `R c` of the
stiff matrix by the coefficients would lose the precision that the gaps keep. Loads are
dead: tractions on the faces (a pressure along the normal of the undeformed surface),
forces per unit length on lines, at points and per unit volume.

**The analyses.** Linear statics, `(K + R) c = F`; linear buckling, the factors of `(K +
R + λ K_G) φ = 0`, `K_G = ∫ Lᵀ(S₀ ⊗ I)L` of the stresses `S₀` of the linear state under the
loads; vibrations, `(K + R) φ = ω² M φ`, `M = ∫ ρ Σ_τ u_τ²` (the frame is orthonormal); the
path in finite rotations by the arc-length method of §234, `r = f(c) + R c − λ F`.

**Checked** (`tests/test_shells_solid.py`). On a plane and on a cylinder, two layers
turned by 30 and −20 degrees and different orders for each component, the internal forces
are the derivative of the energy of Green and Lagrange and the tangent that of the forces
(central differences, `10⁻⁷`). A block pulled by a uniform traction has its strain and the
contraction of Poisson exact to the penalty (`10⁻⁵`). Pagano's exact solution (1970) of a
simply supported cross-ply `[0/90/0]` under a sinusoidal pressure, `a/h = 4`, computed by
its state space (`s′ = A s` in each layer, a matrix exponential, its bottom free and its
top loaded), gives 0.801 and −0.755 for `σ̄x` at the faces, 0.256 for `τ̄xz`, 2.006 for
the deflection, his values; the kinematics of the layers (cubic in each) give them within
0.5 % (the deflection within `2·10⁻⁵`), one expansion of the seventh order through the
stack within 6 % (the zigzag of the displacement escapes it, as Carrera's equivalent
single layers). A cantilever strip buckles at `π² EI/(4L²)` and `9 π² EI/(4L²)` and
vibrates at `1.8751² √(EI/(ρ A L⁴))` within `2·10⁻³`. Under a dead force at its end,
`P L²/EI` up to 3 (its tip turned by 56 degrees), its path follows the elastica (shooting
of `θ″ + k cos θ = 0`) within `10⁻³`; with the normal displacement uniform through the
thickness the normals cannot turn rigidly and the strip is stiffer (the observation of
the paper).
