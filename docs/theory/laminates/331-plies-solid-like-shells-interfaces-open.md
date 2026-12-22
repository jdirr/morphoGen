# 331. Plies as solid-like shells and the interfaces that open between them (`laminates.delamination`)

The laminates of §229 are plates of the classical theory: nothing opens between their
plies. A delamination needs the plies as bodies of their own, joined by interfaces that
can open. Remmers (2006, §3 and appendix B; Remmers, Wells and de Borst 2003) uses for
them the solid-like shell of Parisch (1995): a shell whose nodes sit on its faces, so that
sublaminates stack node on node and interface elements join them.

**The element.** Eight nodes, four on the bottom face of a sublaminate and four on its top
face (counter-clockwise seen from above), three displacements a node, and four internal
parameters `w_c` of a stretch through the thickness at the corners of the mid-surface.
With the bilinear functions `N_c(ξ, η)`, the mid-surface `x₀ = Σ N_c (x_b + x_t)/2` and the
director `d = Σ N_c (x_t − x_b)/2` (`X₀`, `D` in the reference), a point at `ζ ∈ [−1, 1]`
through the thickness has the base vectors

$$g_\alpha = x_{0,\alpha} + \zeta\, d_{,\alpha},\qquad g_3 = d\,(1 - 2\zeta w),\qquad w =
\textstyle\sum_c N_c w_c,$$

those of the displacement `u₀ + ζ u₁ + (1 − ζ²) w (D + u₁)` (Remmers' equations 3.4–3.6)
less the derivatives of the stretch and the terms of higher order in `ζ` (equation 3.15);
`G_α = X₀,α + ζ D,α`, `G₃ = D`. The Green–Lagrange strain has the covariant components
`E_ij = ½ (g_i · g_j − G_i · G_j)` (morphoGen keeps the products whole where Remmers
drops their terms in `ζ²`), and in the orthonormal frame `l_a` of the plies (`l₃` the
normal, `l₁` the reference direction of the laminate projected on the shell) the components
`E_ab = (G^i · l_a) E_ij (G^j · l_b)`, `G^i` the contravariant basis. The quadratic
stretch lets the thickness strain vary linearly through the thickness, so that bending
meets no Poisson (thickness) locking. The transverse shears are assumed natural strains
(Bathe and Dvorkin 1986; Remmers' appendix B.4): their part constant through the
thickness, `½ (x₀,α · d − X₀,α · D)`, is interpolated from the middles of the edges, `E₁₃`
from `(0, ±1)` along `η` and `E₂₃` from `(±1, 0)` along `ξ`, which frees thin shells from
shear locking (Remmers' equation B.14 pairs the points the other way and his B.20 as here;
the test of a thin strip decides: with B.20 it does not lock). Each ply has its range of
`ζ` and its 3D stiffness, transversely isotropic about its fibres (`E₃ = E₂`, `ν₁₃ = ν₁₂`,
`ν₂₃ = E₂/(2 G₂₃) − 1`), turned by its angle; `S = C : E` (small strains, large
rotations), 2 × 2 points in the plane and two through each ply (identical plies one after
the other merged). The forces are the derivatives of the energy `∫ ½ E : C : E dV` and the
tangent is exact, `∫ Bᵀ C B dV` and `∫ S^{ij} ∂²E_ij dV` (the second derivatives of `g₃`
couple the stretches to the director); the stretches are unknowns of the system (four per
element).

**The interfaces** join the top face of a sublaminate to the bottom face of the next one:
elements of four node pairs, the separation `x⁺ − x⁻` read in the frame of the current
mid-surface of the pair (`n = t₁ × t₂`, `s₁` along `t₁`), turned into tractions by the
laws of §46 and §330, integrated at the corners (Newton–Cotes: stiff sound interfaces
without oscillating tractions; Schellekens and de Borst 1993) or at 2 × 2 Gauss points;
the tangent neglects the turning of the frame (Remmers' equation 3.70). The lips of a
precrack only meet in compression, by a penalty smoothed over a hundredth of the onset
opening of the law (`−K (g − δn)²/(4g)` for `|δn| < g`), a tenth of the penalty of the law
by default: stiff against the transverse stiffness of the arms (`E₂/h`), not as stiff as a
sound interface, whose penalty made Newton's iterates bounce between touching and open
lips.

**The plate** (`LaminatePlate`): a rectangle of plies `(ply, angle)` from the bottom up, cut
into sublaminates at the interfaces that may delaminate, each with its own sheets of
nodes, `nx × ny` elements (or the coordinates of their nodes), elements through each
sublaminate, the interfaces bonded where a function of the centres says so. Its path is
followed by `fracture.control.follow_path`, the solver of §329 for any system (forces,
tangent, commit of its state), which starts each step under prescribed values from the
converged state moved along its tangent (a prescribed node moved alone distorts the
elements next to it: the end-notched flexure needed 13 to 16 Newton iterations a step
without it, 3 to 4 with it).

**Checks.** The forces of an element of two plies (0° and 45°), distorted, are the
derivatives of its energy (`2·10⁻¹⁰`), its tangent that of its forces (`8·10⁻¹¹`) and
symmetric; a finite rotation (0.7 and 0.4 rad) and a translation store `3·10⁻²⁷`. A strip
10 × 1 × 0.1 (one element through it) clamped and loaded at its end deflects 0.987, 0.992
and 0.993 times Euler–Bernoulli's `P L³/(3 E I)` on 10, 20 and 40 elements: no shear
locking at a slenderness of 100.
