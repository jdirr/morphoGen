# 96. Woven textile composites (`woven_textile`)

Yarns (tows) of fibres woven into a fabric and impregnated by a matrix: the geometric
idealization of textile composites of Lomov, Huysmans & Verpoest (2001) and Sherburn
(2007), after the plain weave of Kuhn & Charalambides
(1999) and, for the 3D weaves, the review of Ansar, Xinwei & Chouwei (2011).

**Paths.** The warp yarns run along the first axis of the plane of the fabric (`x` in its
own axes), the weft yarns along the second (`y`), the stacking axis is the third (`z`);
`axis` maps them onto those of the sample. The centreline of a yarn lies in a vertical
plane; its stations are its crossings with the yarns of the other direction, `s` apart
(the spacing of those yarns), each at a level `z_k`. From a station to the next the path
is level over the share `1 − τ` of the spacing about the stations (`τ`, `transition`) and
passes from `z_k` to `z_(k+1)` over the share `τ` in the middle by a half cosine

    z(s) = z_k + (z_(k+1) − z_k) (1 − cos(π (s − s_0) / L)) / 2,   L = τ s,

whose arc length is, with `A = π Δz / (2L)` and `E` the complete elliptic integral of
the second kind,

    ∫_0^L √(1 + A² sin²(π u / L)) du = (2L / π) E(−A²).

The crimp of a yarn is its arc length over its straight length, minus 1 (Peirce 1937).
The binders of the orthogonal weaves go through the thickness in the gap `g = s − w_f`
between the weft columns (`w_f`: the mean width of the wefts): from a level to the other
by an arc of radius `ρ`, a line and an arc back, horizontal at both ends; the angle `θ`
of the line solves `2ρ + (|Δz| − 2ρ) cos θ = g sin θ`, the line is `(|Δz| − 2ρ(1 − cos θ))
/ sin θ` long and the rise `2ρθ` plus that; with `ρ = g/2` the line is vertical, `|Δz| −
g` long.

**Sections and frames.** At each node of the polyline of a centreline (a segment per
level piece, `samples` per change of level) the tangent `t`, the width axis `n` (the
horizontal normal to the plane of the path, `e_z × e_travel`) and the thickness axis `b =
t × n` (up in the plane of the path). The section, in the plane normal to `t`, of half
width `a` along `n` and half thickness `c` along `b`: an ellipse `(u/a)² + (v/c)² ≤ 1`
(area `π a c`), a power ellipse `|u/a|^q + |v/c|^q ≤ 1` (`q ≥ 1`; area `4 a c Γ(1 +
1/q)² / Γ(1 + 2/q)`) or a lens, the intersection of two discs of radius `R = (a² + c²) /
(2c)` whose centres are `R − c` from the middle along `b` (area `2(R² acos(1 − c/R) − (R −
c) a)`, two circular segments; `c ≤ a`). A section swept along a curve whose radius of
curvature exceeds the extent of the section in its plane, its centroid on the curve,
fills the area of the section times the length of the curve (the second theorem of
Pappus–Guldin): the volume of a yarn is `π a c` (or the area of its section) times its
arc length. On the polyline, the closest point `Q` of the centreline to a point `x` (on
the segment of the yarn closest to it) and the frame there, interpolated between the ends
of the segment, give the coordinates `u = (x − Q)·n`, `v = (x − Q)·b` of `x` in the
section; the gap left on the convex side of a joint and the overlap on its concave side
cancel to first order in the turning angle of the joint for a section symmetric about its
axes, so that the volume of the polyline sweep is the area times the length of the
polyline (checked by Monte Carlo against the exact volume within its standard error).

**The partition of the yarns.** The function of a yarn at `x` is about the signed
distance to its surface: `(γ − 1)/|∇γ|` for the ellipse and the power ellipse (`γ`, the
gauge of the section, homogeneous of degree 1, so that `(γ − 1)/|∇γ|` is exact on the
boundary and along the axes, and has a slope at most 1 along the rays from the axis), the
larger of the signed distances to the two discs for the lens (exact inside). The
idealized paths and sections may interpenetrate near the crossings (a sinusoidal warp
passes under a weft of elliptic section without overlap near the crossing as long as
`h π² / s² ≤ c_f / a_f²`, `h` its amplitude: wide flat yarns do overlap): a point inside
several yarns belongs to the one it is deeper in, the smallest function. With `D_p` the
smallest function of the yarns of the phase `p` and the matrix the region where no yarn
is (the constant 0 in the comparison), the implicit functions of the phases are

    φ_0 = −min_p D_p,    φ_p = D_p − min(0, min_(q ≠ p) D_q),

negative in their phase, zero on their interfaces (between two yarns of different phases
where they are as deep in both), of slope at most 2 there. The summary of a realization
gives the share of the volume of the yarns where two of them overlap,
`Σ_k V_k f_k / (2 Σ_k V_k)`, `f_k` the share of the points drawn uniformly in the yarn
`k` (along its segments by their lengths, then in its section) that another yarn holds:
the fraction of the yarns is their nominal fraction times one minus it.

**2D weaves.** The interlacing matrix `W` of one repeat gives the warp `i` above the weft
`j` where `W[i mod R_y, j mod R_x]`: plain `W = (i + j) mod 2 = 0`; twill of `n` over and
`m` under, `(j − i) mod (n + m) < n`; satin of `H` harnesses at the move `s` (coprime with
`H`, `1 < s < H − 1`), the warp under the weft `s i mod H` only; basket of `k`, the plain
weave of groups of `k`. At a crossing the centrelines of the warp and of the weft are
`c_w + c_f` apart about the mid-plane of the ply (their sections touch), at `±(c_w + c_f)
/ 2`: a ply is `t_w + t_f` thick. The plies are stacked with `ply_gap` of resin between
them, each shifted by `ply_shift` spacings from the one below (or at random over the
repeat).

**3D weaves.** `N` layers of straight warps (`layers`) between `N + 1` layers of straight
wefts, the pitch of the layers `t_w + t_f`, and binders along the warps, in columns
midway between those of the warps, adjacent binders out of phase: `orthogonal`, over the
top layer of wefts and under the bottom one, through the thickness in the gaps between
the weft columns; `layer_to_layer` angle interlock, a binder per warp layer `l`, over a
weft of the layer `l + 1` and under one of the layer `l`, all the binders of a column in
phase; `through_thickness` angle interlock, down one layer at each weft column from the
top to the bottom and back (a repeat of `2(N + 1)` weft columns). The fabric is `N (t_w +
t_f) + t_f + 2 t_b` thick. The binders of the angle interlocks pass from one slot to the
next by half cosines over the spacing.

**Orientations.** Each segment of a yarn is a label; its material axes are the rows of
`g = (n, b, t)` (the axis 3 along its chord, the axis 1 across the width of its yarn), its
Bunge angles those of `g` (`crystal = g sample`): a transversely isotropic tow given in its
own axes (`hexagonal: [c11, c12, c13, c33, c44]`, the fibres along 3) is turned along the
path of its yarn by the solvers that take grains and orientations. The matrix has the last
label and zero angles.

**Conforming meshes.** A textile gives the functions of its phases at any point
(`phase_level_sets_at`, about the signed distances to the surfaces of the sections, of
slope at most 2: `lipschitz`), and its segments at any point (`label_of`). Its
conforming meshes are those of the adaptive route of §94 (`exact_route`: `level_set`):
an octree refined where the linear interpolation of the functions of the phases departs
from them by more than the Hausdorff distance $h_d$ (down to `min_size`), cut by MMG
phase by phase (the warps, the wefts, then the binders out of what the others leave, the
lines where three phases meet kept), remeshed once, the nodes of the interfaces
projected onto the zero level sets; the faces of a periodic box match. Every point of
the meshed interfaces is within $h_d$ of the exact surfaces, so that the volume of a
phase departs from its exact volume by at most $h_d$ times the area of its interfaces
(checked against Monte Carlo); the chords of the curved sections cut inside them, the
volumes of the yarns short by a fraction of order $h_d$ over their half thicknesses.
Each element takes the label of the segment at its centroid (`mesh.cell`) and the
orientations of the labels (`mesh.orientations`); an element whose centroid falls on the
other side of an interface (within $h_d$ of it) takes the label of the nearest element
of its phase. The finite elements turn the material of each element by the orientation
of its label (the grains of polycrystal meshes alike): on one mesh, transversely
isotropic tows turned by the orientations of their segments give the stiffness of the
same tows given in the axes of the sample to 10⁻⁸ (straight warps and wefts, the
binders of resin), and the FFT stiffness on 40 × 40 × 28 voxels within 6 % (an
orthogonal weave of round tows on 34,000 elements). The level set sampled on a
background grid, the route that the textiles took before, loses the tows thinner than
a few spacings of its grid (−41 % of their volume for tows 0.3 thick at the spacing of
0.3 of a mesh of size 0.6).

**Theory.** The nominal fraction of each family over a periodic box is the mean area of
its sections times the arc lengths of its yarns over the volume (overlaps counted twice;
for the lens, the mean of the area over the laws of the widths and thicknesses); the
crimps, those of the paths of one repeat; the thickness of the fabric; with the fraction
`v_y` of the fibres in the yarns, the fibre volume fraction `v_y` times the fraction of
the yarns.
