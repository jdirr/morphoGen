# 48. Mixed-mode cracks in 3D, in small and finite strains (`fracture.mixed`)

*Cracks and meshes.* A planar crack (section 47), or a kinked one: a straight front along
an axis `t`, its path in the planes normal to the front a polyline from the mouth (on the
boundary) to the front, `φ` the signed distance to the polyline (its first and last
segments extended), `ψ` the distance beyond the front along the last segment; it grows by
a new segment at the angle of kinking. MMG meshes the body conforming to the path (the
level set `φ`); the nodes of the crack surface within half an edge of the front are then
moved onto it within the surface, unless an element around them would keep less than
20 % of its volume, a triangle of the surface less than 20 % of its area, or a node of a
face of the box would leave it. The opened faces then end on the front, which lies along
edges; otherwise the faces opened by the sign of `ψ`
at their centroids make a zigzag that lengthens or shortens the crack locally by a
fraction of an element: `G` scattered by ±7 % between nearly identical kinked cracks on
meshes of 0.75 (±0.7 % with the front on the edges).

*The body.* Linear elasticity in small strains; in finite strains the compressible
neo-Hookean solid `W = μ/2 (I1 - 3) - μ ln J + λ/2 (ln J)²` (total Lagrangian, the solver
of section 46), loaded by prescribed displacements (a value per node allowed) and dead
loads; the lips free or in frictionless contact (a penalty `t_n = K min(δ_n, 0)` on
interface elements of the lips, in the current frame in finite strains).

*G-θ* (Destuynder & Djaoua 1981; the domain form of Li, Shih & Needleman 1985). For a
virtual advance `θ` of the front, tangent to the lips and zero on the loaded boundary, the
energy-momentum tensor `Σ = Hᵀ P - W I` (`H` the displacement gradient, `P` the first
Piola-Kirchhoff stress, both of the reference configuration; Eshelby 1975) is free of
divergence in a homogeneous hyperelastic body, and `∫ Σ : ∇θ dV = ∫ G θ · d ds`: exact in
finite strains, Rice's J-integral in small strains. `θ = q(r) w(s) d`, `q` 1 within `r_in`
of the front (an element: the discrete front lies in it), linear to 0 at `r_out` (four
elements), within the reach of the lips: `r_out` at most the distance to the mouth or to
the last kink (beyond it `θ` would cross the lips of the previous segment, whose term `∫ W
θ · N dS` the integral misses). The weights `w` are 1 (the mean of `G`) or the hat
functions of stations along the front: `∫ G φ_k ds = Σ_l G_l ∫ φ_k φ_l ds`, a system with
the mass matrix of the front, gives `G(s)` (stations at least two elements apart; closer,
the hats resolve the zigzag of the elements). `Hᵀ P` rather than `Fᵀ P`: they differ by
`∫ P : ∇θ`, zero in equilibrium if `θ` vanishes on the loaded boundary, but not where the
front ends on a face with a component of the displacement held (antiplane slabs). Checks
on the edge crack of 4.5 in the plate of 16 × 32 (`ν = 0`, voxel meshes): `K_I` 0.85, 0.95,
0.98 of the handbook value of Tada, Paris and Irwin with elements of 1, 0.5 and 0.25,
less than 1 % from the domain, `G` within 3.3 % of the compliance of the advance of the
front (`-dΠ/dA` at fixed forces); antiplane shear (the in-plane displacements held, which
the antiplane field satisfies exactly): `G` within 5 % of the solution of the strip, `K_III
= τ sqrt(π a) sqrt(2W/(π a) tan(π a / 2W))`, `K_III` within 0.9 %, uniform along the front.

*Interaction integrals* (Yau, Wang & Corten 1980; Moran & Shih 1987). With the same `θ`, the
cross term of the energy-momentum tensors of the body and of an auxiliary field, `M = ∫
(σ_ij u'_i,k + σ'_ij u_i,k - σ'_ij ε_ij δ_kj) θ_k,j dV`, the asymptotic field of a unit
factor of mode I or II (plane strain, Williams) or III (antiplane) in the axes `(d, n, t)`
of the front, gives `K_I = E' M_I / 2`, `K_II = E' M_II / 2`, `K_III = μ M_III` (`E' = E / (1 -
ν²)`, the isotropic elasticity of the material at the front); the auxiliary gradients by
central differences of the analytic displacements at the centroids (on their side of the
crack), their stresses by Hooke's law. Two corrections of the discrete integral: the mean
rotation of the domain is removed from the displacement gradient (it adds nothing to the
continuous integral, but the auxiliary stress is not in discrete equilibrium: the rigid
rotation set by the supports gave `K_II = 3·10⁻⁴ K_I` in pure mode I); lips in contact
carry tractions, whose work in the auxiliary fields, `∫ t · (∇u' θ) dS` over the lips
(three points per face), is subtracted. Frictionless, it concerns the mode I only, which
lips closed at the front do not have: `K_I ≥ 0` (the singular integrand of the lips near
the front is the least accurate part). The factors are those of the interaction
integrals; `G` of the G-θ method is shared in the proportions `K_I² / E'`, `K_II² / E'`,
`K_III² / 2μ` (in small strains it converges with their sum: 1 % apart with elements of
0.5). The fit of the jumps of the lips by `sqrt(r)` was left: on linear tetrahedra it
underestimates the factors by 10 to 16 %, unequally between the modes (the share of
`G_II` 8 % low, not converging), against 0.5 to 2 % for the interaction integrals. Along a
curved front the auxiliary fields, those of a straight front in the turning axes of the
nearest point of the front, are neither compatible nor balanced (the radial displacements
of a ring stretch it: strains of the order of `r / R` of the singular ones), and the
divergence of the cross tensor is added, `∫ (σ_ij (u'_i,kj - ε'_ij,k) + σ'_ij,j u_i,k) θ_k
dV` (Gosz & Moran 2002; the derivatives of the auxiliary fields by central differences),
zero along a straight front, where it is skipped: on a penny crack of radius 1 in shear
(meshes of 0.25, domains of 0.35 to 1), `K_II` went from 0.60-0.79 of the solution of
Kassir & Sih, varying with the domain, to 1.01-1.03, and `K_I`, `K_III` are within
1.01-1.06 (the gradients of the auxiliary displacements along the turning axes,
compatible but further from balance, gave worse factors). Behind the front the auxiliary
fields of an element are those of its side of the crack, the angle continued across the
plane of the crack: a step of the differences across the plane, from an element flat
along the lips (a centroid 3.5·10⁻⁴ from the plane, for steps of 5·10⁻⁴), differenced the
two sides of the auxiliary displacement and gave `K_II = +2.0` instead of -0.4 on one of
the meshes of a kinked crack (the path then zigzagged), and the lips moved by the mesh
put some centroids across the plane. Checks:
in-plane shear of the plate (pure mode II by antisymmetry) within 1.2 % of the energy;
tension and shear superposed, the factors add up exactly and `G` within 10⁻³ of the sum of
the energies of the modes, shared within 0.5 % (I) and 2 % (II); compression and shear
with contact, the lips do not interpenetrate and the factors are those of the shear alone
within 1 %.

*Finite strains.* The modes do not separate in finite strains (the near-tip fields differ
from those of linear elasticity): the interaction integrals take the stress and the
displacement gradient turned back by the rotation `R` of the polar decomposition of the
mean deformation gradient around the front, `Rᵀ P` and `Rᵀ F - I`, an estimate of the
mixity of the remote field, objective by construction (`R' = Q R` under a superposed
rotation `Q`). Checks on the plate pulled by clamped grips (`ν = 0.3`): `G` that of small
strains at small loads (0.1 %), 8 % lower at a nominal strain of 5 % and there within 1.8 %
of the energy of the body (the agreement of small strains); under a superposed rotation
of the grips (20° or 35°), the deformation turned within 10⁻⁶, `G` and `K_I` equal within
10⁻⁶, `K_II` and `K_III` below 10⁻⁵ `K_I`, while small strains give a `G` off by orders of
magnitude.

*Kinking and propagation.* The direction of the largest hoop stress `σ_θθ ∝ cos(θ/2) (K_I
cos²(θ/2) - 3/2 K_II sin θ)` (Erdogan & Sih 1963), `θ = 2 atan((K_I - sqrt(K_I² + 8 K_II²)) /
(4 K_II))` towards the normal `n` (-70.5° in pure mode II); mode III, which twists the
front into facets, is not represented: the path is extruded along the front. Each step
meshes the body again for the kinked crack, solves it and advances the front by an
increment in that direction, the cycles by Paris' law with `ΔK = sqrt(E' G)`. Checks: the
edge crack in tension and shear (`τ / σ = 0.7`) kinks at -41°, after which `K_II / K_I`
falls from 0.52 to -0.1 (0.40 without the kink); the path then turns towards the normal
of the largest principal stress (-27°): -41°, -32°, -28°; `G` of the kinked crack within
2 % of `Σ K² / E'` and within 5 % of the energies of the body for the crack shorter and
longer by an element, each meshed for itself (on one mesh, whose front zigzags for the
other lengths, the differences scatter by 5 to 10 %).

Not yet: fronts that twist (the facets of mode III) or curve (other than circles),
friction on the lips, anisotropic materials at the front (the auxiliary fields of Stroh).
Plasticity at the front: section 51.
