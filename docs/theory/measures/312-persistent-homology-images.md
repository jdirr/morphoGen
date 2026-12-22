# 312. Persistent homology of images: the components, tunnels and cavities of sublevel sets (`analysis.persistence`)

The Betti numbers and the Euler characteristic of a phase (§39) describe one set. Persistent
homology follows the topology of a whole family of sets, the sublevel sets `{f ≤ t}` of a
field as `t` rises: each component, tunnel or cavity is born at the level where it appears
and dies at the level where it merges into an older one or is filled, and the pairs
`(birth, death)` of each dimension make its persistence diagram (Edelsbrunner, Letscher &
Zomorodian 2002; Zomorodian & Carlsson 2005). Its features of long lifetime are those of
the geometry; those of short lifetime, its noise.

**The complex.** The voxels are the vertices of a cubical complex, their pairs of face
neighbours its edges, their 2 × 2 and 2 × 2 × 2 blocks its squares and cubes, each cell
entering at the largest value of its voxels (the lower-star filtration of what Kaji, Sudo
& Ahara 2020 call the V-construction; cubical data: Wagner, Chen & Vuçini 2012). The complex at level
`t` is that of `euler_characteristic` and `betti_numbers` for the set `{f ≤ t}`: 6-connected,
its complement 26-connected. The grid wraps around the periodic axes: the periodic box is
the 3-torus, of Betti numbers (1, 3, 3, 1), and a slab periodic in its plane a thickened
2-torus, (1, 2, 1). The cells of a dimension enter in the order of their values, then of
their numbers; a face before its cofaces at equal values.

**The pairs.** Each cell either creates a class of its dimension (it is positive) or kills
one of the dimension below (negative), the youngest of those its boundary can kill; a pair
is a negative cell with the positive cell of the class it kills, born at the value of the
latter and dying at its own. Positive cells left unpaired make the classes that never die
(death ∞). The Betti number `b_k(t)` counts the pairs of dimension `k` born at or below `t`
that die above it, and

$$\chi(\{f \le t\}) = \sum_k (-1)^k\, b_k(t) = V - E + S - C,$$

the vertices, edges, squares and cubes present at `t`. Pairs of zero length are left out.

**The algorithm** (`morphogen.kernels.persistence`). The components are paired by a
union-find over the edges in increasing order: an edge that joins two components kills
the younger, whose oldest voxel is its birth (the elder rule). The top dimension (cavities
of a volume, tunnels of a plane) uses duality: the anti-transpose of a boundary matrix
has the same persistence pairs (de Silva, Morozov & Vejdemo-Johansson 2011), and that of a
closed cubical complex is the boundary matrix of its dual, a cube becoming a vertex and a
square an edge, in the reversed order. The cavities are thus paired by a union-find over
the cubes, joined by the squares in decreasing order, each component led by its largest
cube; when a square joins two components, the one led by the smaller cube dies there. A
box is closed by one more cell outside it, bounded by its faces across its non-periodic
axes (a cycle, so that the boundary of the boundary vanishes) and entering last: it kills
nothing, every cavity of the box being filled within it. The tunnels of a volume are paired
by the reduction of the boundaries of the squares in increasing order over Z/2, a column
added to an earlier one while their lowest edges coincide, the lowest edge of a reduced
column being the birth of the tunnel the square kills; the squares that the dual paired
with a cube are positive, their columns would reduce to zero and are left out (clearing:
Chen & Kerber 2011). Edges that are neither negative nor lowest, and squares that are
positive and unpaired, give the tunnels and cavities that never die (periodic axes). The
union-finds are nearly linear; most columns reduce at once.

**The signed distance of a phase** `X`: `d(x) = −dist(x, Xᶜ)` in `X` and `dist(x, X)` out of it,
between the centres of the voxels (the exact Euclidean distance transform, through the
faces of a periodic image by wrapping half the box). Its sublevel sets below zero are the
erosions of `X` by balls, above zero its dilations. A grain is born at minus the radius of
the largest ball inside it and dies at minus the radius of the neck that joins it to a
larger grain, or, apart from it, at half their gap; the dilations of grains close loops
around the channels between them (tunnels) and enclose pores (cavities), which they fill
at the radius of the largest ball inside them (Delgado-Friedrichs, Robins & Sheppard
2015; Herring, Robins & Sheppard 2019).

**Vectors.** The Betti and Euler curves; the persistence landscape `λ_j(t)`, the `j`-th
largest of the tents `max(0, min(t − b, d − t))` of the pairs (Bubenik 2015); the
persistence image, the pairs at `(b, ℓ)`, `ℓ = d − b` their lifetime, weighted by the ramp
`min(1, ℓ/ℓ_max)` and spread by Gaussians of width `σ`, integrated over its pixels
(Adams et al. 2017); the total persistence `Σ ℓᵖ` and the persistent entropy
`−Σ (ℓ_i/L) ln(ℓ_i/L)`, `L = Σ ℓ_i` (Chintakunta et al. 2015).

**Distances.** The `p`-Wasserstein distance between two diagrams is the cheapest matching of
their points with each other or with the diagonal,

$$W_p = \Big(\min_{\eta} \sum_x \lVert x - \eta(x) \rVert_\infty^p\Big)^{1/p},$$

a point matched to the diagonal costing half its lifetime; the bottleneck distance is
`W_∞`. The classes that never die are matched among themselves by their births in order.
`wasserstein` solves the assignment on the `(n + m)²` matrix of the points and the copies
of the diagonal (Jonker–Volgenant, by SciPy); `bottleneck` searches the costs, each tried
by a maximum matching of the pairs no dearer (Hopcroft–Karp). Stability: for two fields on
the same grid, `d_B(Dgm_k f, Dgm_k g) ≤ ‖f − g‖_∞` (Cohen-Steiner, Edelsbrunner & Harer
2007).

**The measure** `persistence` (configuration files, `morphogen analyze --measure`, the
interface): the signed distance of phase 1; for each dimension below that of the image,
the pairs that last longer than a voxel, their number per unit volume, their mean and
longest lifetimes and their persistent entropy.

**Checked** (`tests/test_persistence.py`): diagrams of a line computed by hand, and of the
same line closed into a circle, whose last edge makes a loop that never dies; at every value
of random fields in planes and volumes, periodic or not, the alternating sum of the Betti
numbers equal to the Euler characteristic of the sublevel set (`euler_characteristic`, and
`V − E + S` in a periodic plane), and in a box the Betti numbers equal to those of
`betti_numbers`; a hollow sphere (1, 0, 1), a solid torus (1, 1, 0), a hollow torus
(1, 2, 1), the periodic box (1, 3, 3, 1), a slab periodic in its plane (1, 2, 1) and the
periodic plane (1, 2, 1); two balls of radius 6, 4 voxels apart: born at `−3√3` (the
centre's distance to the nearest voxel outside) and merged at half their gap, 2; a
spherical pore of radius 5 filled at its radius; eight balls on the corners of a cube: as
they dilate, seven components die at half their gap, the twelve edges of the cube close
`12 − 8 + 1 = 5` tunnels and its faces one cavity; the bottleneck distance between a field
and the field plus noise at most the largest noise, in every dimension, below the
Wasserstein distance; distances computed by hand; a landscape, a Betti curve, the mass
of a persistence image, the entropy of equal lifetimes; the measure of the registry; the
diagrams of GUDHI 3.13 (`CubicalComplex` and `PeriodicCubicalComplex` built on the
vertices) on random fields of two and three dimensions, periodic along any axes, the
same to the last digit.

**Observed** (4 vCPUs): Gaussian noise on 64³ voxels, in a box: 37 980 pairs of components,
47 953 of tunnels and 8 776 of cavities in 0.8 s, and periodic in 1.0 s, where GUDHI takes
1.9 s for the same diagrams; on 128³ voxels, periodic, 299 723, 393 953 and 77 655 pairs in
9.0 s and 1.3 GB at the peak (about 510 bytes per voxel: the values, ranks and cofaces of
the cells and the reduced columns); Boolean spheres of radius 4 at 20 % on 64³ voxels
filtered by their signed distance in 1.5 s, the distance transform included.
