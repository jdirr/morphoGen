# 97. Grains with subgrains, or filled with another structure (`models.nested_grains`)

The model `nested_grains` nests the structure of a model (`inner`) in the grains of a
tessellation (`grains`: Voronoi or Laguerre, §4, isotropic or not, with its phases,
the orientations of its crystals and its grain-boundary phase).

**The frame of each grain.** The grain `i`, of germ `c_i` and crystal `g_i` (`crystal = g
sample`, §92), sees a point `x` of its cell at the point

```
q = g_i (x − c_i) + s_i
```

of the inner realization, `s_i` a shift uniform in the box (`turned`, the default), or at
`q = x` (one realization in the axes of the sample, cut by the grains). Of the periodic
images of a point, the one in the whole cell of its grain is the image nearest to the
germ, in the power distance of the cells (`|x + kL − c_i|² − w_i`, the weight the same for
every image): `x − c_i` is the shortest periodic image, whatever the shape of the cell, and
the pattern is continuous inside the grains that wrap around the faces of the box. All the
grains see one realization of the inner model in a periodic box (the domain), at shifts
drawn independently: the patterns of two grains are independent as long as the grains are
small compared with the box. With the crystal, the pattern turns: the layers of a
laminate normal to the axis z of the inner model lie normal to `g_iᵀ e_z`, the axis c of
the crystal (the third row of `g_i`); grains without orientations are turned at random.

**Subgrains.** An inner tessellation of germs `y_j` (weights `w_j`) divides the grains.
The germs of grain `i` are the `y_j` that it sees in its cell, `c_i + g_iᵀ (y_j − s_i)` in
the cell of `i` about `c_i` (all the periodic images of the box within the reach of the
cell, the farthest of its vertices from its germ); each point `x` of the grain belongs to
the subgrain of its germ `j` that minimizes

```
|M (q − y_j)|² − w_j,
```

`M` the inverse of the map of an anisotropic inner tessellation (identity otherwise): the
power cells of its germs restricted to the grain. Each subgrain of a Voronoi (or packed
Laguerre) tessellation holds its germ, and the sub-boundaries stop at the grain
boundaries, as the walls of dislocations that recovery builds within each grain
(Humphreys & Hatherly 2004); a grain that sees no germ is a single subgrain. On average
a grain of volume `V` sees `λ_inner V` germs (each point of the cell sees a point of the
box uniform in it), so that the grains hold `λ_inner / λ_grains` germs each; without the
turns, each germ of the inner tessellation belongs to the grain it falls in, once.

**Orientations of the subgrains.** The crystal of a subgrain is that of its grain turned
by an angle `t` drawn from `misorientation` about a uniformly random axis `u`,

```
g_s = g_i ΔR(u, t),
```

so that its disorientation from its grain is `t` (below 45° for cubic crystals and 30°
for hexagonal ones, where no symmetry brings the crystals closer). Two subgrains of one
grain, turned by `t_a` and `t_b` about independent axes, are turned from each other by
`ΔR_b ΔR_aᵀ`, whose angle `ψ` follows from the product of the unit quaternions
`(cos(t/2), sin(t/2) u)`:

```
cos(ψ/2) = cos(t_a/2) cos(t_b/2) + sin(t_a/2) sin(t_b/2) u_a·u_b,
```

and `u_a·u_b`, the cosine of the angle of two independent uniform directions, is uniform on
`[−1, 1]`: `cos(ψ/2)` is uniform between `cos((t_a + t_b)/2)` and `cos((t_a − t_b)/2)`.
Its law and moments, averaged over the two misorientations by quadrature
(`subgrain_disorientation_cdf`, `subgrain_disorientation_moments`), follow from the
primitives of `acos u` and `acos² u`, `u acos u − √(1 − u²)` and `u acos² u − 2√(1 − u²)
acos u − 2u`:

```
E[ψ | t_a, t_b]  = 2 [F₁(cos((t_a − t_b)/2)) − F₁(cos((t_a + t_b)/2))] / (cos((t_a − t_b)/2) − cos((t_a + t_b)/2)),
E[ψ² | t_a, t_b] = 4 [F₂(...) − F₂(...)] / (...).
```

For a constant angle `t` (small), `ψ/2t` has the density `2x` on `[0, 1]`: `ψ` is `4t/3` on
average, at most `2t`. The disorientations across the grain boundaries keep those of the
grains (Mackenzie's law for random orientations, §92), so that the histogram of the
disorientations of the boundaries of a polycrystal with subgrains has a peak of low angles
beside Mackenzie's.

**Filled grains.** Any other inner model fills the grains of the phases `filled_phases`
(all those of the cells by default; the grain-boundary phase is not filled): its phase 1
becomes the phase `inner_phase` of the grains, its phase 0 leaves them as they are. Each
point of a grain sees a point of the inner realization uniform in its box (the shift), or
any fixed point (without turns): the fraction of the inner phase is

```
p_inner = f p,     p_k = f_k (1 − p) (filled cells of phase k),     p_k = f_k (the others),
```

`f_k` the fractions of the phases of the cells (their probabilities, §4), `f` that of the
filled ones and `p` the volume fraction of the inner model (when its theory gives it; not
with a grain-boundary phase, whose fraction has no closed form). The labels are those of the grains, with their orientations. The function of the inner
phase at any point is the union over the filled grains `B` of the inner structure that `B`
sees, cut by its cell:

```
F(x) = min_B max(c_B(x), φ(q_B(x))),     c_B(x) = max_f (n_f · y − o_f + τ/2),
```

`φ` the function of the phase 1 of the inner structure (`q_B = g_B (x − c_B) + s_B`, a
rigid motion of `x`: distances are kept), `c_B` the largest signed distance from the point
`y` (`x`, or its preimage by an anisotropic tessellation, at its periodic image nearest to
the germ of `B`) to the planes `n_f · y = o_f` of the faces that `B` shares with other
cells, shifted by half the thickness `τ` of a grain-boundary phase: exact inside the
convex cell, a lower bound of the distance outside, of slope one. `F` is continuous across
the faces of the grains, where the patterns of two grains meet (the function of the point
seen by its own grain alone would jump there, and the adaptive mesh refine along every
face). Two grains `A`, `B` that share a face would leave `F` zero on it wherever both see
the inner phase (each `c` vanishes on the boundary of its cell: a seam that the adaptive
mesh takes for a thin feature); without a grain-boundary phase, a bridge over each such
face,

```
max(|n · y − o| − e, a(y), b(y), φ(q_A), φ(q_B)),
```

`n · y = o` the plane of the face, `e` the reach of the functions, `a` and `b` the largest
signed distances to the planes of the other faces of the two cells (the bridge lies in
their union), negative only where the inner structures seen by both grains are, enters
the minimum: the signs stay those of the phases, and the seams are gone but along the
edges of the faces. A filled phase `k` of the grains, of function `G_k`, is
`max(G_k, −F)`, the other phases `G_k`. The grids take these values at the centres of their voxels (the signed
distances of the voxels of each phase remain for the inner structures whose functions are
those of grids only); the functions of the subgrains are those of the grains (the
subgrains keep their phases).

**Exact meshes.** The subgrains are convex: the cell of a subgrain is the set of the points
of its grain nearer to its germ `y_j` than to the other germs `y_k` of the grain, in the
power distance `|M (q − y)|² − w` of the inner tessellation (`M` the inverse of the map of
an anisotropic one), and

```
|M (q − y_j)|² − w_j ≤ |M (q − y_k)|² − w_k   ⇔   2 Mᵀ M (y_k − y_j) · q ≤ P_k − P_j,
```

`P = |M y|² − w`, is a half-space in `q`, hence in `x` (`q = g (x − c − t) + s` is affine,
`t` the periodic image of the grain that holds the point): normal `gᵀ a`, `a = 2 Mᵀ M
(y_k − y_j)`. Each piece of the cell of a grain in the box (`Tessellation.cell_complex`,
mapped by an anisotropic tessellation; `t` from the centre of the piece) is cut by these
planes, one subgrain at a time (Sutherland–Hodgman on its faces, the section as a new
face): the subgrains of the grain partition it exactly. A grain-boundary phase of
thickness `τ` is where the distance to the faces that a cell shares with others is below
`τ/2`, the distance to the nearest of their planes inside a convex cell: the cell shrunk
by `τ/2` (its planes shifted inwards) and the slabs between, the slab of the face `f`
beyond its shifted plane and within those of the faces before it — convex pieces, disjoint,
cut in turn by the planes of the subgrains. The pieces partition the box; the faces of two
grains are cut differently by their subgrains, and the route of the convex pieces
(`mesh.exact.polyhedral_mesh`) overlays them on their plane, inserts the vertices that end
on the edges of a facet (T-junctions) and meshes the complex with MMG, keeping the facets:
every element lies in one subgrain, with its crystal. Filled grains take the route of the
level sets with the functions above; each element takes the grain of the centre of its
tetrahedron (`point_cells`): the interfaces of the phases are exact, the faces between two
grains of one phase are not followed.

*Limits.* Filled grains on the route of the level sets are exact but slow where the
inner phase meets the faces of the grains at sharp edges, which the adaptive mesh
follows within the Hausdorff distance by refining along them: 8 lamellar colonies of
the unit cube (lamellae 0.06 thick, 0.12 apart) at size 0.2 make 646,000 elements, the
laminate alone 100,000; the edges could be followed as those of the unions of spheres
(`implicit_pieces`). The grid route is faster but loses the lamellae thinner than its
spacing (`mesh: {method: grid}`).

**Verification** (`tests/test_nested_grains.py`).

| Check | Reference | Result |
|---|---|---|
| subgrains of 12 grains (240 inner germs), turned and not | each label inside the grain of its parent; each germ in its subgrain; 400 points against the nearest germ of their grain found by brute force in the axes of the sample; 240 germs exactly without turns, within 4√240 with them | exact |
| laths (an inner tessellation stretched 3 times) and anisotropic grains of a window | the labels refine the grains | exact |
| misorientations of a uniform law (1° to 4°), constant (2.5°), none | the disorientation of each subgrain from its grain the drawn angle; Kolmogorov–Smirnov | 10⁻⁶ degrees; p > 10⁻³ |
| the angle between two subgrains: 4,000 products of random rotations; the neighbouring subgrains of the grains of a 40³ image | the law of `ψ` (Kolmogorov–Smirnov), its mean within 4 standard errors (pairs that share subgrains: a tenth of them independent); `4t/3` for a constant `t`; none above `2 t_max`; the boundaries of the grains above 20° (median) | p > 10⁻³; as stated |
| a laminate turned in 10 grains (72³ voxels) | the principal axis of the gradients of the image in each grain (six of them at least, wrapped ones included) along the axis c of its crystal | absolute cosines above 0.97 |
| Boolean spheres (p = 0.2) in the grains of phase 1 of a two-phase mosaic | no sphere in the grains of phase 0; the fraction within the filled grains `p`, three realizations | 4 standard deviations (the integral range of the spheres) |
| a gyroid cut by the grains without turns | the image that of the grains and of the gyroid combined; the signs of the functions of the phases those of the image | exact |
| labels on a grid shifted by whole voxels; configuration and JSON round trips; partial volumes | the image rolled; the same labels, orientations and phases | exact |
| copper polycrystals with subgrains by FFT (24³) | the bulk modulus `(C₁₁ + 2C₁₂)/3`; not turned, the shear modulus of the grains alone; turned by 0.01°, within 10⁻⁴ of it | 10⁻⁶, 10⁻⁹, 10⁻⁴ |
| the exact cells of the subgrains (turned and not; a grain-boundary phase; laths in a window; turned anisotropic grains of a window, Laguerre subgrains) | the pieces partition the box; 6,000 points each in a piece of its subgrain (`cell_of`) and of its phase (`phases_at`); the volume of each subgrain against the fraction of the points in it (Poisson) | 1e-9; exact; within 4.5 standard deviations |
| the exact mesh of 12 grains of copper with subgrains (size 0.2) | every element in the subgrain and phase of its centre; the volume of each subgrain that of its pieces; the crystals of the elements; matching periodic faces; the bulk modulus by finite elements `(C₁₁ + 2C₁₂)/3` | exact; 1e-12; exact; 1e-6 |
| filled grains (spheres in the grains of one phase of a mosaic) | the signs of the functions of the phases at 20,000 points; no jump at a step of 1e-6 (across the faces of the grains); the grids the values at the centres of their voxels | exact; slope at most one (two for the mosaic's own functions); 1e-6 |
| lamellar colonies (4 grains, slow) | the exact mesh: the phases of the elements those of their centres, the volumes of the phases those of a voxel image (64³), the grains and crystals of the elements | 99 % of the volume; 0.01; exact |
