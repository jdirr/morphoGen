# 105. Unions of balls and of discs, measured exactly (`morphology.balls`)

The four Minkowski functionals of the union `U` of the balls `B_i = B(c_i, R_i)` — the
volume `V`, the surface `S`, the integral of mean curvature `M = ∫ H dS` (`H` the mean of
the principal curvatures: `4πR` for a ball, §39) and the Euler characteristic `χ` — are
computed without a grid and without sampling, from the power diagram of the centres
weighted by `w_i = R_i²`: the cell `P_i` holds the points of smallest power `|x − c_i|² −
w_i`. A point of the sphere `i` in its cell is inside no other ball (its power to them is
not smaller, zero), so that the part of the union in `P_i` is `B_i ∩ P_i` and that of its
boundary `∂B_i ∩ P_i` (Edelsbrunner 1995):

* `V = Σ_i |B_i ∩ P_i|`. The cell is cut into the pyramids of apex `c_i` over its faces
  (signed: a face seen from the outside of the cell counts negatively, which holds when
  `c_i` lies outside its cell). The plane of a face `F` at the signed height `h` from `c_i`
  cuts the ball in the disc `D` of radius `a = √(R² − h²)` about the foot of `c_i`; the
  ball cuts the pyramid over `F` in the cone over `F ∩ D` and the sector of the ball over
  `F ∖ D`: `|h| |F ∩ D|/3 + R³ Ω(F ∖ D)/3`, with `Ω` the solid angles of the plane figures
  seen from `c_i`. The polygon of the face (the orthocentres of the tetrahedra around the
  edge `(i, j)` of the triangulation, in order about their centroid) is cut into the
  triangles of a fan from the foot, each cut by the circle into triangles (solid angle of
  Van Oosterom & Strackee 1983, `tan(Ω/2) = |a·(b × c)| / (abc + (a·b)c + (a·c)b + (b·c)a)`)
  and circular sectors (`Δθ (1 − |h|/R)`).
* `S = Σ_i R_i² Ω_i`, `Ω_i = Σ_F ± Ω(F ∖ D)` the solid angle of the sphere in its cell.
* `M = Σ_i S_i/R_i − ½ Σ_{ij} γ_ij ℓ_ij`: the spherical parts, and the circles where two
  spheres meet on the boundary, of the exposed lengths `ℓ_ij` and the angles `γ_ij` between
  the normals of the two spheres there, `cos γ = (R_i² + R_j² − d²)/(2R_iR_j)`: an edge
  counts half its length times its exterior angle, negative at a reentrant edge
  (§39 for the cube: `3πa`). Such a circle lies in the common face `F_ij` of the cells, and
  its part on the boundary is its part in that face: the circle less the arcs that the
  half-planes of the edges of the polygon leave out.
* `χ = #vertices − #edges + #triangles − #tetrahedra` of the dual complex `K` of the
  union, the simplices of the regular triangulation whose balls have a common point in the
  intersection of their cells: by the nerve theorem the union has the homotopy type of
  `K`. A simplex is in `K` if its orthocentre `z` (the point of its affine hull at the same
  power `ρ²` from its vertices, `2 e_k·(z − c_a) = |e_k|² + w_a − w_k`) has `ρ² <= 0` and
  is *unattached* (no vertex of a coface closer in power to it), or if it is a face of a
  simplex in `K` (the alpha complex at `α = 0`, Edelsbrunner & Mücke 1994).

The regular triangulation is the lower convex hull of the centres lifted to `(c_i,
|c_i|² − w_i)` (Qhull through SciPy; flat simplices of its rim left out). A union in
space is bounded by eight points far away, of a negative weight, which bound the cells
without touching the balls. On the torus of a periodic box the balls are repeated across
the faces within a margin (images of several periods if the cells are large), the balls
of the box measured in their cells, each circle half from each of its two balls, and the
simplices of `K` whose barycentre lies in the box counted once. The margin is checked: no
ball beyond it can be closer in power to the orthocentre of a tetrahedron of a ball of the
box (or of barycentre in the box) than its vertices, `reach² − w_max >= ρ²` with `reach`
the distance of the orthocentre to the outside of the margin; it is doubled until none
can. The section of a union of spheres by a plane is a union of discs (`section_discs`:
the spheres the plane cuts, of radii `√(R² − d²)`, the nearest image along the normal in
a periodic box), measured in the same way in two dimensions (the regular triangulation
the lower hull of the lifted centres in three dimensions): the area `Σ |D_i ∩ P_i|` (the
fan from `c_i` cut by its circle), the perimeter `Σ R_i θ_i` (the angle of the circle in
the cell), `χ = #vertices − #edges + #triangles`; a disc covered by the others has no
cell and no part.

Densities against the theory. For a Boolean model of spheres, Miles' formulae (§39) give
the four densities; for a stationary isotropic medium the sections give the volume, `A_A
= V_V`, `L_A = (π/4) S_V` and `χ_A = M_V/2π` (Crofton). The density of the Euler
characteristic, a difference of nearly equal terms that the voxels bias (§39: "not a
check of the estimator"), is checked here against the formula itself.

Checked (`tests/test_morphology_exact.py`): one ball (`10⁻¹²`); two balls of radii 1 and
0.7, centres 1.2 apart, against the volume of their lens, the areas of their caps and `M`
of the caps and the circle (`10⁻¹⁰`); a ring of three balls `χ = 0` (a tunnel), the same
filled by their triple overlap `χ = 1`, a shell of 200 balls about a cavity `χ = 2`;
forty random balls, `dV/dt = S` along the radii `R_i + t` (`10⁻⁶`; for a union the
second derivative is not `2M`, which holds for sets of positive reach), the volume
against 400,000 points; a ball across a corner of a periodic box counted once, a row of
balls across the box `χ = 0`; one disc, two discs (their lens), a ring of 24 discs `χ =
0`, sixty random discs, `dA/dt = L` (`10⁻⁶`) and the area against 10⁶ points; the discs of
a section against the membership of the points of its plane. Eight realizations of
Boolean spheres (radius 1, fraction 0.5, cube of 16, 687 spheres each, in 0.6 s): the
fraction, `S_V`, `M_V` and `χ_V` within four standard errors of their mean from Miles'
formulae (`χ_V = −0.0536 ± 0.0021` for `−0.0525`; at 0.2, `0.0147 ± 0.0008` for
`0.0161`), and 48 sections give `L_A = (π/4) S_V` within 3 % and `χ_A = M_V/2π` within four
standard errors. Against the voxel estimates of §39 on 64³ voxels of a realization of the
cube of 12 (fraction 0.3): `S_V` 0.7422 exact, 0.7104 from the voxels (Miles: 0.7490 in
law), `M_V` 0.4772 and 0.4193 (0.5018), `χ` −5 and −25.
