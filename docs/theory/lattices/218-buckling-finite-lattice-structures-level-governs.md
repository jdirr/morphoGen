# 218. The buckling of finite lattice structures, and the level that governs each mode (`lattices.buckling`, `lattices.hierarchy`)

§137 finds the level of an infinite periodic hierarchy that buckles first, over the Bloch
waves of its cells. A finite structure adds its buckling as a whole, as a column, and its
boundaries, where the plates that load it constrain its struts and where its modes may
gather. The frame of all its struts answers both, and each of its modes is given to a
level of the structure and placed in it.

**The frame.** The struts of a structure of §209 (or of any frame: nodes, struts, radii,
bores of tubes and materials) are cut into `elements` two-node Timoshenko beams of
circular section, with Cowper's coefficient of a solid or a tube (§137), their ends
stiffened at the joints as in §209 (*penalized*: the radius `1.5 r`; *rigid*: `10 r`, a
bending stiffness `10⁴` times that of the strut; *none*). Rigid nodes are eliminated, `u =
T q`: a slave moves by `u_m + θ_m × (x − x_m)` and turns by `θ_m` with its master, a chain
of slaves resolved to its last master. They make the plates of a column (`with_plates`:
the nodes of each end face welded to a master at its centre) and the joints of the
hierarchical structures below.

**Buckling.** The static analysis under the conditions of §209 (`column_conditions`: the
plates held and loaded along the axis, the ends clamped, pinned or free, under a unit
load, so that the factors are the critical loads) gives the axial force `N` of each beam,
and the critical factors `λ` of the loads solve

$$\left(K_e + \lambda\,K_g(N)\right)\varphi = 0$$

on the free degrees of freedom, `K_g` the consistent geometric stiffness of §45 (Friedman
& Kosmatka 1993), which tends to Engesser's load `P_E/(1 + P_E/κGA)` as the beams refine.
Up to 1500 free degrees of freedom the problem is solved densely. Beyond, the identical
struts of a lattice make clusters of nearly equal factors, which the shift and invert of
the buckling mode resolves (Grimes, Lewis & Simon 1994). A few steps of Lanczos on `K_e⁻¹
K_g` estimate its largest eigenvalue `μ₁ = 1/λ₁` by a Ritz value `μ ≤ μ₁`, so that the
shift `σ = 0.95/μ` lies below the least factor, and the factors next to it are those of
the largest eigenvalues `λ/(λ − σ)` of `(K_e + σ K_g)⁻¹ K_e`, the shift lowered again
below any factor found under it. Both start from the vector of a seeded generator, so
that a frame gives the same modes from one run to the next (in a cluster, the same
combination of them). The factorizations order the symmetric matrices by the minimum
degree of `A + Aᵀ` and keep their pivots on the diagonal, which keeps that ordering (the
partial pivoting of SuperLU, which the rotations of the nodes drive off the diagonal,
multiplies the fill by a hundred on these frames); the static one is reused by the
Lanczos steps.
The analysis is linear, on the perfect structure: the imperfections that lower the
critical loads, plasticity and the path after buckling are not modelled.

**The level of a mode.** The levels of a structure are those of its members, coarsest
first: the structure as a whole (its ends: its end faces), the members of each level of a
hierarchy (each made of the struts of the levels below), and its struts. In a mode (the
translations `u` and rotations `θ` of the nodes of the beams), a member of length `L`
along `e` would, straight, follow its ends `a` and `b`: at the abscissa `s ∈ [0, 1]` along
it and the offset `r` from its axis,

$$c(s, r) = (1 - s)\,t_a + s\,t_b + \left(\frac{e \times (t_b - t_a)}{L} + \left((1 - s)\,w_a
+ s\,w_b\right) e\right) \times r,$$

`t` the mean translation of the nodes of an end and `w` its twist about `e` (the rotation
of its nodes about the axis for a face, their rotation `θ·e` for a node). Its score is the
slope of its bow,

$$\psi = \max_{\text{its nodes}} \frac{|u - c|}{L},$$

comparable from one level to the next. A member is measured at the ends of the members
of the next level that it holds (the nodes of the lattice for the structure, all the
nodes of its beams for a strut), so that the bow of those between their ends is theirs,
not its own: a pure local mode leaves the nodes of the lattice where a straight column
carries them, and a pure global mode bends a strut of length `ℓ` only as the column bends
it, the slope of its bow `π²ℓ/8L` times that of the column (pinned). The level whose members
bow the most, `ψ_k = max ψ` over its members, governs the mode: the structure (global
buckling), the members of a level of the hierarchy, or the struts (local buckling).
`ψ_k² / Σ_j ψ_j²` are the shares of the levels; a second level holding a share of at
least 0.25 is coupled with the first, as near the transition from local to global
buckling, where the two modes interact (Thompson & Hunt 1973). The modes whose factors
lie within 0.5 % of each other make a cluster (the modes of identical struts, or of a
symmetric structure): any of their combinations is a mode, and their weights below are
summed, each normalized.

**Where it lies.** The weight of a member of the governing level is `ψ²` in a local
mode; that of a strut in a global mode is the elastic energy `½ φᵀ K_e φ` of its beams,
which places the mode along the axis only (the bending of a column stores its energy at
its lateral faces whatever its mode). Boundary layers one cell thick line the ends of the
structure and its lateral faces, the depth of a point below them measured from the
boundary of the convex hull of its section. In a region whose members are the share `f`
of those of the level and hold the share `s` of the weight, the mode is localized when

$$s \ge 0.6,\qquad \frac{s - f}{1 - f} \ge 0.5\qquad (f < 0.9):$$

most of the weight, and at least halfway from the share of the members to all of it.
The regions are taken in order: the *edges* (the rims of the end faces, near the ends
and at the lateral faces at once), the *ends*, the lateral *faces*; otherwise the mode
lies *inside* the structure when the span along the axis that holds 90 % of its weight
is shorter than half its length, *throughout* it beyond, and in its *core* when the
lateral faces hold at most half the share of their members.

**Hierarchical structures.** Their levels come with their frame. `nested_lattice`
replaces each strut of a structure by a lattice beam (`LatticeBeam`: a family, its cells
along it and across, the radius of its struts in cells), a prism of cells of size `a =
L/(n + 2 g m)` centred on the strut (`n` cells along it, `m` across, a gap of `g m` cells
at each end), its end faces welded to the nodes the strut joined; the struts of the
structure become the members of a level (`level-0 struts`), their ends at its nodes, and
a nested lattice of nested lattices adds a level. `fractal_column` builds the frame of
generation `G` of the hierarchical lattices of Rayneau-Kirkhope, Mao & Farr (2012)
(§29; `models.hierarchical`), tube by tube, its levels the frames of each generation.

**Observed** (`examples/lattice_column_buckling.py`; octet cells of 5 mm, struts of 0.2
mm radius, Ti-6Al-4V of 113.8 GPa, penalized joints, between plates). Columns of 2 × 2 × n
cells, pinned, buckle locally, their struts at 6943 N (n = 2) to 6851 N (n = 6), then
globally from n = 8 (6448 N), at 1824 N and 838 N for n = 16 and 24: the global loads
fall as `1/L²` (that of n = 20 1.3 % under that of n = 24 times `(24/20)²`, for the shear
of the lattice), and the short columns sit on the plateau of their struts. A wide column
of 4 × 4 × 4 cells, clamped, buckles locally at the rims of its end faces (22 993 N),
where the plates constrain the lattice: its strut that bows the most carries 1.86 times
the median compression of the inner cells. One of bcc cells (struts of 0.25 mm radius)
buckles inside it, from 0.31 to 0.69 of its length, in its core (2862 N). An octet column
of 1 × 1 × 4 cells whose struts are lattice beams buckles as a whole for octet beams of 4
cells and struts of 0.05 of a cell (245 N, a share of 0.93), at its lattice beams between
its nodes for cubic beams of 5 cells, soft in shear (174 N, 0.86), and at the struts of
its lattice beams near both its ends for octet beams of struts of 0.025 of a cell (27 N):
the level that governs follows the design.

**Checked** (`tests/test_lattice_buckling.py`): the matrices of the beams are those of
`space_beam_matrices` (1e-12), with and without shear; Euler's columns, pinned,
cantilever and clamped (`1`, `1/4` and `4` times `π²EI/L²`, 1e-3 with 8 beams), each of
multiplicity 2 (its two planes of bending), and Engesser's load of a column soft in shear
(1e-4 with 48 beams; Haringx's is 0.4 % above); a column of four struts buckles globally
at Euler's load (1e-4); a short cubic column buckles locally, and a long bcc one globally
in its two planes, throughout; thinner struts in the bottom cells of an octet column put
its first mode near its bottom end, in its middle cells inside it, and a weak layer of
struts half as thick localizes the global mode of a cubic column inside it; between
plates, the struts at the rims of the end faces of a wide octet column buckle first,
those of the core of a bcc one; the plates move as rigid bodies; the sparse solver gives
the same modes from one run to the next; the factors are positive and ascending, the
modes normalized, their reports, table, file and drawing; the fractal
frames are those of `models.hierarchical` tube by tube, their levels counted (for `G = 2`,
18 frames of the first generation of 36 tubes each), the edges of the end tetrahedra of a
frame of generation 1 twice as compressed as its lateral edges, and buckling first; a
nested bcc column, its level-0 struts governing its first mode and the structure its
second.
