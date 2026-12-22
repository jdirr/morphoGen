# 93. Scale-rich networks (`scale_rich_network`)

The scale-rich metamaterials of Both, Chen, Gao,
Mooij, Charara, Wadhwa, Portela & Barabási (2026), whose ligaments span orders of
magnitude in thickness, length and connectivity within one sample.

**Growth** (`models.scale_rich.grow`). The ligament `t = 1, 2, ..., T` is `λ_t = λ_0
t^−α` thick. It nucleates at a point drawn uniformly in the voids, along an angle `θ_t`,
and grows both ways until it meets a face of another ligament or the boundary of the
box. As in the reference implementation of the authors, the voids are convex cells
(first the rectangle of the box) bounded by the faces of the ligaments and of the box:
the ligament is the strip of width `λ_t` along its line clipped by the void of its
nucleation point, which it splits into two convex voids (Sutherland–Hodgman, the faces
of the edges carried along). Ligaments and voids partition the box exactly, without
overlap: the relative density `1 − Σ(void areas)/A` is exact. A ligament fits when its
void holds the points at `(λ_t + ε)/2` on either side of its nucleation point (`ε`,
`min_spacing`); after `max_attempts` nucleation points in a row where it does not fit,
the network is jammed and stops. The point is drawn uniformly in the box until it falls
in a void (located in a grid of buckets of the voids): the law of a void drawn in
proportion to its area, then a point uniform in it, as the authors draw it. Each
ligament draws from its own seed (`SeedSequence(entropy, spawn_key=(t,))`), so that its
draws do not depend on those before it: a realization changes with `λ_0` only where a
nucleation point or an end falls near a moved side. The relative density of 500
ligaments then jumps once above `5·10⁻⁴` over 60 steps of `4·10⁻⁴` in `λ_0` (12 times,
by up to 0.015, when the void is drawn by the cumulated areas of the voids), and a
`volume_fraction` is reached on each realization by regula falsi (Illinois) from the
estimate below, to `2·10⁻⁴` (the side of a jump nearer the target kept: within `1.5·10⁻³`
on every realization of the tests). The length of a ligament is that of its centre line
in its void; the neighbours of its ends are the ligaments (or the box) whose faces they
lie on. With a `frame`, the network grows within a frame of that thickness, which is
phase 1 too: the sample then tiles a periodic medium (FFT, Bloch waves).

**Topology of the thin network.** With `λ → 0` the network is a tessellation of the box
whose vertices are T-junctions: `V = 2N + 4` (the ends and the corners of the box),
`E = 3N + 4` (each end splits the edge it lands on) and `F = N + 2` faces (Euler), `N +
1` voids. Each end is a corner of the two voids beside it, so that the voids have `(4N +
4)/(N + 1) = 4` vertices on average, exactly (as the T-tessellations of STIT, Nagel &
Weiss 2005); a thick ligament that covers a corner of its void removes it. As roads in
the dual graphs of road networks (Rosvall et al. 2005), the ligaments are the nodes and
their junctions the links: the degrees sum to `2(2N − n_b)` (`n_b` ends on the
boundary), a mean degree that tends to 4.

**First length.** The first ligament is the chord through a uniform point of the box
along a uniform direction: a point `x` and an angle `θ` give the line `G` through `x`,
and `dx dθ = dp dθ ds` (`p` the offset of the line, `s` the abscissa along it), so that
`E[l_0] = ∫ l² dG / (π A)`. In an `a x b` rectangle, along `θ` with `tan θ ≤ b/a`, the
chord is a trapezoid in `p`: `a / cos θ` high, ramps `a sin θ` wide on either side of a
plateau `b cos θ − a sin θ` wide, `∫ l² dp = (a²/cos²θ)(b cos θ − a sin θ / 3)`, and
symmetrically beyond. With `d = √(a² + b²)` (`first_length`):

    l_0 = (2/π) (a asinh(b/a) + b asinh(a/b) − (a²(d − a) + b²(d − b)) / (3ab))

0.946402 for the square (Kellerer 1971; the `ℓ_0` of the paper). Checked against the
integral of `l²` over the lines (Gauss–Kronrod in `θ`, exact in `p`) to `10⁻⁷` and the
first ligaments of 4,000 realizations.

**Lengths.** After `t − 1` ligaments, `t` voids share the box; the ligament `t` splits
one in proportion to its area, so that its length scales as `√(A/t)`: `E[l_t] ≈ c
√(A/t)`. The constant is measured (`LENGTH_CONSTANT`): `c` = 1.1663 and 1.1658
(standard errors 0.0004) over the ligaments `t ≥ 2000` of 120 realizations of 20,000 in
a square and in a 2 x 1 rectangle, the same in both; the first ligaments are shorter
(`E[l_t] √t` = 0.946, 1.05, 1.09, 1.12 at `t` = 1, 2, 3, 5). Both et al. take `ℓ_0`
for every ligament, 19 % short of `c`.

**Relative density.** To first order (thin ligaments, `S` from `length_sum`):

    ρ_1 = Σ λ_t E[l_t] / A = (λ_0 / √A) S,   S = l_0/√A + c Σ_{t=2..T} t^−(α+1/2)

which converges when `T → ∞` for `α > 1/2` (`ζ(α + 1/2)`: the tunable-density phase of
the paper). The ligaments fill the voids: a ligament splits a void of area `A_v/t`
(`A_v` the area of the voids), `dA_v/dt = −λ_t c √(A_v/t)`, so that `√(A_v/A) = 1 −
ρ_1/2` and

    ρ = ρ_1 (1 − ρ_1/4)   (density_estimate),   λ_0 = 2√A (1 − √(1 − ρ)) / S

the second the initial thickness of a density (`thickness_estimate`, the start of the
solution on each realization). Checked against the mean of 10 realizations: within 3.5 %
from `ρ` = 0.02 to 0.96 (`α` from 0 to 0.9, `T` = 500 and 5,000; the transient of the
first lengths); 0.409 at `(α, λ_0, T) = (0.5, 0.06, 500)` for 0.407 ± 0.004 (the sample
of the paper at 40 %), where the first order alone gives 0.462, and the first order with
`ℓ_0` for `c` (the paper) 0.386: its two errors partly cancel. With a frame, the network
fills the rectangle within it and the densities count the frame.

**Jamming.** The voids vanish at `ρ_1 = 2`: the network of `T` ligaments jams above
`λ_0* = 2√A / S` (`jamming_thickness`), an endless growth above `2√A / (l_0/√A + c(ζ(α +
1/2) − 1))` for `α > 1/2` (`endless_jamming_thickness`: the boundary of the phase
diagram of the paper, which writes it with `ζ(2α)` and `ℓ_0`). Checked on 3 or 4
realizations each: at `0.7 λ_0*` none jams (`α` = 0.3, 0.5, 0.9 and 1; `T` from 1,000 to
30,000; at `0.75 λ_0*` for `α` = 0 and 0.5), from `λ_0*` on nearly all do, at relative
densities between 0.93 and 1 (the last voids too narrow for the ligaments, not empty).

**Laws.** The thicknesses `λ_0 t^−α` of uniform ranks `t` have the density `P(λ) ∝
λ^−(1 + 1/α)` on `[λ_T, λ_0]`, exactly. The lengths decay as `t^−1/2`: the tail `P(l) ∝
l^−3`; a ligament is met by the later ligaments in proportion to its length (spatial
preferential attachment): `P(k) ∝ k^−3` (Both et al., their fits 3 and 2.9). Measured by
maximum likelihood above the lower bound of least Kolmogorov–Smirnov distance
(`analysis.power_laws.power_law_tail`, Clauset, Shalizi & Newman 2009; the discrete law
`k^−a/ζ(a, k_min)` for the degrees) on 3 x 30,000 ligaments: lengths 2.95 to 3.01,
degrees 2.82 to 3.00, at `α` = 0.3, 0.5 and 0.9.

**Orientations and nucleation.** Uniform (`θ = π u`), drawn among `angles` (aligned
networks), or polarized by a `pole` for the `polarized_fraction` first ligaments: along
the direction of the pole turned by `pole_angle` (0 radial, 90° tangential); a normal
spread `angle_spread` about the angles given or polarized. A ligament fits less often
across a narrow void: the angles of thick ligaments in the elongated voids of an
aligned network spread more than the law drawn (12° for 10° at `λ_0 = 0.01`; thin ones
follow it). The nucleation density is linear along an axis of the plane, or along the
distance to the pole (`radial_gradient`), by rejection; the laws of the density hold for
uniform orientations and nucleation only.

**Anisotropy.** The orientation tensor `M = Σ A_t d_t ⊗ d_t / Σ A_t` (`A_t` the area of
the ligament, `d_t` its direction) gives the geometric anisotropy `η_G = μ_1/μ_2` of its
eigenvalues (`geometric_anisotropy`); the directional modulus `E(θ) = 1/(nn : S : nn)`
of a stiffness (`homogenization.postprocess.directional_modulus`, plane strain: `S` the
inverse of its in-plane block, prisms across the plane) its elastic anisotropy `η_E =
E_min/E_max`. Over 12 realizations of 500 ligaments at `ρ` = 0.4 in a frame of 0.006
(320² pixels, voxel finite elements under periodic conditions,
`examples/scale_rich_networks.py`), `η_E` follows `η_G` (correlation 0.92) and its mean
falls from 0.56 at `α` = 0 to 0.20 at 0.9, as in Fig. 2b–c of the paper.

The samples are not periodic: their ligaments end on the faces of the box. Without a
frame, periodic conditions leave the thick ligaments of large `α` unbound (`E_min`
vanishes at `α` = 0.9). With a frame, they give the anisotropy of the kinematic
conditions of the paper (KUBC on the four edges of the plane, plane strain, computed by
an independent code on the same pixels, scikit-fem's bilinear quadrilaterals): mean
`η_E` 0.56 and 0.57 at `α` = 0, 0.20 and 0.20 at 0.9 over three realizations; not their
stiffness, the edges loading the thick ligaments directly under KUBC (`E_max/ρE_s` 0.60
to 0.64 at `α` = 0.9, 0.23 to 0.33 periodic with the frame), as expected of samples far
from a representative volume element. Under KUBC, `E_max/ρE_s` grows from 0.20–0.24 at
`α` = 0 to 0.60–0.66 at 0.9 while `E_min/ρE_s` stays near 0.1, the trends of Fig. 2c, its
largest value close to theirs (0.68); their least value is about twice ours (0.22), and
their networks of `α` near 0 nearly isotropic (`η_E` about 0.85) where ours are not (0.48
to 0.63), at 320² and 640² pixels alike (0.535 and 0.514, 0.546 and 0.540): a difference
not explained here (their meshes of quadratic triangles, a minimum spacing `ε`, details
of their samples). The kinematic conditions of conforming meshes prescribe the affine
displacement on every face of the box, the faces of the slab too: for prisms through a
thin slab they make the whole network deform affinely (`η_E` 0.92 and 0.93 at `α` = 0
and 0.9 for realizations of 150 ligaments whose anisotropies are 0.38 and 0.15 under
KUBC on the edges): plane problems want the kinematic conditions on the edges of the
plane only.

## 93.1 Scale-rich networks in three dimensions (`dimension: 3`)

Three-dimensional networks: the planar model only extruded a network of the
plane. The paper extends its growth to space "by iteratively adding non-crossing plates
or beams" (Fig. 6a(v)–(vi); its supplementary information, S2.5–S2.7 and S3.13):
`models.scale_rich_3d`, `element: plates` or `beams`.

**Plates** (`grow_plates`). The plate `t`, `λ_t = λ_0 t^−α` thick, nucleates at a point
drawn uniformly in the voids with a normal `n_t` (uniform on the sphere, or drawn from a
law), and grows in its plane until it meets other plates or the box. The voids are convex
polyhedra (first the box), each face a convex polygon counter-clockwise about its outward
unit normal, with the plane that bears it and the label of the plate (or the box) beyond.
The plate is the slab `|n_t · x − c_t| ≤ λ_t/2` clipped by the void of its nucleation
point, which it splits into two convex voids: each face is clipped by Sutherland–Hodgman
and the section of the polyhedron by the plane closes the part, its vertices ordered by
their angles about the normal (`clip_polyhedron`, `section`; volumes by the cones of the
faces from a vertex). Plates and voids partition the box exactly (to `10⁻¹²` after
thousands of cuts) and every void is a closed cell. The *rim* of a plate is the section
of its void by its mid-plane: its area is the area of the plate, and its edges lie on the
faces of the plates (or the box) on which the plate ends, its neighbours; the degree of a
plate counts the plates it ends on and those that end on it. A plate fits when its void
holds the points `p ± (λ_t + ε)/2 n_t`; the point is located in a grid of buckets of the
voids, each plate draws from its own seeds (points `spawn_key=(t,)`, normals `(t, 1)`),
and the density is solved on each realization as in the plane. 5,000 plates grow in 1.3
s, 20,000 in 5 s.

**Topology.** A plate splits each face of its void that its mid-plane crosses (one per
edge of its rim) and adds a face to each half, so that `N` thin plates make `N + 1` voids
of `2 + k̄` faces on average, `k̄` the mean number of edges of the rims (the 4 vertices
of the voids of the plane, where `k = 2`): measured 4.58 and 6.58 faces (10,000 thin
plates, twice); the mean degree 8.6 (26 % of the plates on the box).

**First area.** The first plate is the section of the box by the plane through a uniform
point along a uniform normal: `E[a_0] = ∫ A² dE / (4π V)` over the planes `E = (n, p)`.
As `A(n, p) = ∫ δ(n·x − p) dx` over the box, `∫ A² dp dn = ∫∫ dx dy ∫_S² δ(n·(x − y)) dn
= 2π ∫∫ dx dy / |x − y|`, so that

    a_0 = V E[1/|X − Y|] / 2

half the volume times the mean inverse distance of two uniform points (in the plane the
same argument gives `l_0 = A E[1/|X − Y|] / π`, Kellerer's value). In an `a x b x c` box
`E[1/r] = (8/V²) ∫ (a − x)(b − y)(c − z)/r` over `[0, a] x [0, b] x [0, c]`: in closed
form over `z` and the radius of polar coordinates in `(x, y)`, the angle by Gauss–Legendre
on either side of the diagonal (`mean_inverse_distance`, `first_area`). 1.8823126 for the
unit cube (the closed form of Bailey, Borwein & Crandall 2007, to `10⁻¹²`), `a_0` =
0.941156: the sections of 200,000 random planes give 0.9419 ± 0.0006, and 1.4338 ±
0.0017 in a 2 x 1 x 1 box for 1.4316.

**Areas.** After `t − 1` plates, `t` voids share the box and the plate `t` splits one in
proportion to its volume: its area scales as `(V/t)^(2/3)`, `E[a_t] ≈ c_3 (V/t)^(2/3)`.
The constant is measured (`AREA_CONSTANT`): `c_3` = 1.2363 ± 0.0005 and 1.2349 ± 0.0007
over the plates `t ≥ 2000` of 120 and 60 realizations of 20,000 in a cube and in a 2 x 1
x 1 box, the same in both; the first plates are smaller (`E[a_t] (t/V)^(2/3)` = 0.94,
1.08, 1.13 at `t` = 1, 2, 3), and from `t` = 10 on about the limit.

**Relative density.** To first order (`area_sum`):

    ρ_1 = Σ λ_t E[a_t] / V = (λ_0 / V^(1/3)) S,   S = a_0/V^(2/3) + c_3 Σ_{t=2..T} t^−(α+2/3)

which converges for `α > 1/3` (`ζ(α + 2/3)`). A plate splits a void of volume `V_v/t`:
`dV_v/dt = −λ_t c_3 (V_v/t)^(2/3)`, so that `(V_v/V)^(1/3) = 1 − ρ_1/3` and

    ρ = 1 − (1 − ρ_1/3)³   (density_estimate(ρ_1, 3)),   λ_0 = 3 V^(1/3) (1 − (1 − ρ)^(1/3)) / S

(in `d` dimensions `ρ = 1 − (1 − ρ_1/d)^d`: `ρ_1 (1 − ρ_1/4)` in the plane). Checked
against the mean of 16 realizations of 500 plates: within 3.7 % from `ρ` = 0.1 to 0.97
(`α` = 0 and 0.3; 0.0970 for 0.0967, 0.5037 for 0.4880, 0.9669 for 0.9630 at `α` = 0).

**Jamming.** The voids vanish at `ρ_1 = 3`: `T` plates jam above `λ_0* = 3 V^(1/3) / S`,
an endless growth above `3 V^(1/3) / (a_0/V^(2/3) + c_3 (ζ(α + 2/3) − 1))` for `α > 1/3`
(the supplementary information writes its phase boundary with `ζ(3α)`, at odds with its
own `⟨A_t⟩ ~ t^−(α+2/3)`). At `ρ_1` = 2.5 and `α` = 0, the 16 realizations jam, at `ρ` =
0.977.

**Laws.** The thicknesses as in the plane. The areas decay as `t^−2/3`: `P(a) ∝ a^−5/2`;
a plate is met by the later plates in proportion to its area, `k_i ∝ (t/i)^(2/3)`:
`P(k) ∝ k^−5/2` (the supplementary information, S2.6–S2.7: 2.5; in `d` dimensions both
`(2d − 1)/(d − 1)`, 3 in the plane). Measured as in the plane: areas 2.50, 2.49 and 2.48,
degrees 2.56, 2.56 and 2.53 (10,000 thin plates, 10,000 plates of `λ_0` = 0.01, 30,000
thin plates; `α` = 0.5).

**Anisotropy of plates.** The paper finds the elastic anisotropy of its plates growing
with `α`, as in the plane (S3.13: quadratic tetrahedra under "3D affine boundary
conditions"). Checked by an independent code: kinematic uniform conditions on the six
faces of the cube, trilinear hexahedra on 40³ voxels of partial volumes (4³ sub-voxels;
the modulus of an element in proportion to its fraction of solid, so that a plate thinner
than a voxel keeps its membrane stiffness `E_s λ`; the material held by the faces of the
box), conjugate gradients preconditioned by smoothed aggregation, and `E(n)` over 4,000
directions (`homogenization.postprocess.spatial_modulus`, `sphere_directions`). For 300
plates at `ρ` = 0.3, three realizations each, `η_E` falls from 0.71–0.75 at `α` = 0 to
0.65–0.70, 0.55–0.60 and 0.44–0.50 at 0.3, 0.6 and 0.9 (means 0.73, 0.67, 0.57, 0.47),
following `η_G` (from 0.49–0.55 to 0.10–0.17; correlation 0.97), while `E_max/ρE_s` rises
from 0.72–0.75 to 0.87–0.91 and `E_min/ρE_s` falls from 0.51–0.55 to 0.40–0.45: the
trends of Fig. 2c of the paper in the plane, the least modulus four to five times that of
the plane (closed cells: the plates stretch). Binary voxels at this resolution break the plates of
`α` = 0, 0.6 voxel thick, into staircases joined by their edges: `E_max/ρE_s` 0.50 and
`η_E` 0.60–0.67 there.

**Orientations and nucleation.** The normals are uniform, drawn from an orientation law
(`orientation`: `{type: aligned, direction: [0, 0, 1]}` stacks layers, `{type: planar,
normal: [0, 0, 1]}` makes every plate vertical, through the height of the box: the network
of the plane extruded), or polarized by a `pole`: at the angle `β` = `pole_angle` to the
direction `r` of the pole, at a uniform azimuth (`n · r = sin β`: `β` = 0 plates through
the direction of the pole, 90° shells about it); `angle_spread` tilts them by a normal law
of that deviation along two axes. Gradients of nucleation along any axis or the distance to
the pole. The fabric tensor of the normals `N = Σ V_t n_t ⊗ n_t / Σ V_t` (`V_t` the volume
of the plate) gives `η_G = μ_min/μ_max`.

**Beams** (`grow_beams`). The beam `t`, a cylinder of diameter `λ_t` with round ends,
nucleates at a point of the voids where the ball of radius `(λ_t + ε)/2` clears the beams
and the box (a point in a beam is drawn again; one too close is a failed attempt), along
an axis `d_t`, and grows both ways: its axis stops where it reaches the surface of a beam
(a T-junction, the round end half in it), or at its closest approach to a beam it passes
within contact, `r_j + r_t` (a lateral junction), or at the box (`beam_stop`: the closest
approach of two segments, Ericson 2005, then a bisection of the convex distance along the
axis). The axis of a beam never enters an earlier beam, and a beam overlaps the earlier
beams near its ends only, by at most its radius; its links are the beams it touches (the
beams that stop its ends, and those its end meets in a corner beside them). Beams do not
split space: their voids are one open cell. Their relative density is the volume of their
union in the box, round ends and junctions included (`volume_fraction`), estimated on the
2^20 points of a scrambled Sobol set of a fixed seed: within 1.5·10⁻⁴ of 2^22 points over
eight networks (5.8·10⁻⁴ with 2^18), so that a `volume_fraction` is solved as for plates.
The cylinders on the axes, `Σ π r_t² l_t / V` (`cylinder_fraction`, the beams of the mean
field below), differ from it by a few percent: 1.7 % and 2.7 % less at `α` = 0 (`ρ` = 0.15
and 0.3: the round ends at the junctions of equal beams), 0.2 % at 0.3, 8 % more at 0.9
(the parts of the fat first beams beyond the box). 20,000 beams grow in 8 s (every pair of
beams tested).

**Beams: mean field.** A beam `t` is stopped by a beam `j` when its axis passes within `r_j +
r_t` of the axis of `j`: the capsule of that radius about `j` has the mean cross-section
`σ_j = (π/2)(r_j + r_t) l_j + π (r_j + r_t)²` (Cauchy: a quarter of its surface), and each
half of the axis runs `min(X, D)`, `X` exponential of rate `h_t = Σ_j σ_j / V`, `D` the
distance to the box along it. Then `l_t = 2 E[(1 − e^{−h_t D}) / h_t]` and `ρ = Σ π r_t²
l_t / V` (`beam_density_estimate`, `D` drawn once in the box; `beam_thickness_estimate`
inverts it). Checked against the cylinders of the mean of 12 realizations of 500 beams:
within 5 % up to
`ρ` = 0.2 (`α` from 0 to 0.9, 20 cases), 13 % short at `ρ` = 0.36 (`α` = 0), and the
realizations jam near `ρ` = 0.46 (`α` = 0, uniform thickness 0.1), which the mean field
ignores. Unlike plates, thin beams never meet: the lengths depend on `λ_0`, `l_t ∝
(Σ_{j<t} λ_j)^−1/2` in an unbounded medium, `t^−(1−α)/2`, and the tails of the lengths
and degrees on `α` and on the box (on 20,000 beams, lengths 3.2 and degrees 2.9 at `α` =
0; degrees 2.8 to 2.9 at `α` = 0.3 and 0.5, the early beams spanning the box): they are
measured (`statistics`), not predicted.

**Anisotropy of beams.** Under the same kinematic conditions (48³ voxels of partial
volumes), 300 beams whose cylinders fill 0.15 of the cube (0.140 to 0.152 of the voxels),
three realizations each: `η_E` falls from 0.64–0.79 at `α` = 0 to 0.57–0.64, 0.24–0.38
and 0.16–0.19 at 0.3, 0.6 and 0.9 (means 0.72, 0.60, 0.30, 0.18), following `η_G` (from
0.74–0.80 to 0.04–0.11; correlation 0.98), while `E_max/ρE_s` rises from 0.24–0.26 to
0.68–0.72 and `E_min/ρE_s` falls from 0.17–0.20 to 0.11–0.13: the trend of the plates and
of the paper, stronger, as the few fat first beams of large `α` carry the load along
their axes and the rest bend.
