# 277. Boolean models in the cells of a tessellation, of aggregates, of randomized polyhedra, and of several components on varieties (`models.hierarchical_boolean`, `models.aggregates`, `models.polyhedra`, `models.multi_boolean`)

**In the cells of a tessellation** (`hierarchical_boolean`; Jeulin 2021, exercise 6.15.2,
p. 215–218). In each cell `C_i` of a random tessellation an independent Boolean model of
spheres `A_i` is implanted at an intensity `Y_i` drawn per cell, a fraction `occupancy` of the
cells holding one: `A = ∪_i (A_i ∩ C_i)`, clusters of grains at the scale of the cells. With
`Φ(s) = 1 - p + p E[exp(-s Y)]`, the fraction is `1 - Φ(E V)` and the covariance of the
complement `Q(h) = r(h) Φ(E μ(A' ∪ A'_h)) + (1 - r(h)) Φ(E V)²`, `r(h)` the probability that
two points lie in one cell (Poisson planes, STIT, Cauwe and Voronoi tessellations, through
`superposed_tessellation`). The realization draws the germs at the largest intensity and
keeps each one in each cell its sphere meets with the probability `Y_i / Y_max`.

**Aggregates** (`boolean_aggregates`; §14.2.5, p. 517–519). The grains of the Boolean model
are aggregates: balls cut out of independent realizations of a stationary random set (`cut`:
`P(K ⊂ A') = P(K ⊂ A) P(K ⊂ B)`, (14.28); `E μ(A') = p E V(B)` and `K_A'(h) = C(h) K_B(h)`,
(14.29)), or the spheres of a Boolean model whose germs fall in a ball (`germs`: `E μ(A' ⊕
B_r) = ∫ (1 - exp(-θ μ(B' ∩ B(x, r + r')))) dx`, (14.33), an integral of lenses). Exercise
14.3.1 is the same construction for rectangles in the plane.

**Poisson polyhedra of random intensities** (`boolean_polyhedra`, `chord_law`; (14.25),
p. 516): each polyhedron is drawn at its own chord intensity λ, so that `E V = (6/π) E[λ⁻³]`,
`E S = (24/π) E[λ⁻²]`, `E M = 3π E[λ⁻¹]` and `K(h) = E[(6/(πλ³)) exp(-λh)]`.

**Several components on Poisson varieties** (`multi_boolean`, `variety: planes | lines`;
§6.14.5, Theorem 6.12, p. 213–214): each isotropic Poisson plane (line) carries concentric
slabs (coaxial cylinders), one per component, of independent radii: coated strata and fibres.
The multivariate capacity (6.63) is that of one Boolean variety; `Q_ij(h) = q_i q_j exp(θ ∫
K_ij(ω, h·u(ω)))` (6.64), `K_ij` the overlap of the segments `[-R_i, R_i]` and `[-R_j, R_j] +
|h| c` (planes, `c` uniform) or the lens of the discs of the sections (lines). The phases are
those of `multi_boolean`: phase `i` the component `i` out of those before it.

**Checked** (`tests/test_random_sets_extra.py`): realizations against the fractions and
covariances of the four (within their standard errors); the hierarchical model with one
intensity against the Boolean model's fraction and `r C_B + (1 - r) p²`; the aggregates of one
central sphere against the Boolean model of spheres; one component on a variety against
`boolean_varieties`; a constant law of λ against the fixed intensity; the mean volume of
sampled typical polyhedra against `(6/π) E[λ⁻³]`; the point queries, voxels and round trips.
