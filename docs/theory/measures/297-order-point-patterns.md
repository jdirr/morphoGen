# 297. The order of point patterns: bond orientations, Voronoi areas, peaks of g(r), Steinhardt's order and the nearest tiling (`analysis.order`)

Lin et al. (2026) describe the superlattices that patchy tiles assemble by three descriptors
of the centres of the tiles: the laws of their bond-orientational order (BO), of the areas
of their Voronoi cells (VC) and the peaks of their radial distribution (RDF).
`analysis.order` computes these descriptors in a periodic rectangle, together with the
tilings they are meant to recognize, built exactly, and Steinhardt's order of spheres in
space.

**Bonds.** The neighbours of a point are its `count` nearest, those within `r_max`, or
those whose Voronoi cells share an edge (a facet in 3D) with its own. Voronoi bonds are
weighted by the length `ℓ_ij` of that edge (the area `a_ij` of that facet). In a periodic
box the diagram is that of the points and of their images in a band of width `w` around the
box (three mean spacings to start). The cell of a point `p` is exact when, for every vertex
`v` of it, the disc of centre `v` and radius `|v − p|`, empty of points, lies in the band;
`w` is doubled until it does. Every bond carries the vector `r_ij` from the point to its
neighbour (the nearest image).

**Bond-orientational order of the plane** (Nelson & Halperin 1979). The local order of
symmetry `k` is

$$\psi_k(i) = \frac{\sum_j w_{ij}\, e^{\mathrm{i} k \theta_{ij}}}{\sum_j w_{ij}},$$

`θ_ij` the angle of `r_ij` to the x axis, `w_ij = 1` or `ℓ_ij` (Mickel et al. 2013). Its
global forms are `|⟨ψ_k⟩|` and `⟨|ψ_k|⟩`. Over the `k` nearest neighbours (the default, as
in freud's `Hexatic`, which Lin et al. used):
- `|ψ_k| = 1` where those neighbours lie `2π/k` apart: squares (`k = 4`), triangles (6),
  the honeycomb (3);
- for Poisson points, the directions of the neighbours are independent and uniform, so
  `E|ψ_k|² = 1/k`;
- `|ψ_k|` is unchanged by rotations, reflections and changes of scale.

BO is the laws of `|ψ_k|` for `k = 2..8` in 20 bins on `[0, 1]`: 140 values. On ideal
tilings the `k` nearest neighbours are often tied (a kagome vertex has four at the same
distance, of which `|ψ_3|` takes three), and the choice changes `|ψ_k|`. With
`ties="average"` every choice among the tied neighbours counts with the same weight (up to
2000 choices per point, drawn at random beyond): the law that the slightest disorder,
breaking the ties at random, gives. Values are rounded to ten decimals before binning, so
that exact values on the edges of the bins (0.5, 0.25) fall on the same side whatever the
rounding of their computation.

**Voronoi cells.** Each Voronoi edge bisects its bond at right angles, so the cell of a
point is the union of the triangles (pyramids in 3D) that its edges make with it:

$$A_i = \sum_j \tfrac12\, \ell_{ij}\, \tfrac12 |r_{ij}|, \qquad
V_i = \sum_j \tfrac13\, a_{ij}\, \tfrac12 |r_{ij}|.$$

VC is the law of `A_i / (π m²/4)`, `m` the median distance to the nearest neighbour, in 35
bins on `[1, 3]`, normalized over the values inside the range (as Lin et al.); the scale can
also be the mean area.

**Peaks of g(r).** `analysis.radial_distribution` now counts pairs of the plane in rings
(`π Δ(r²)`). `rdf_peaks` finds the peaks of `g` above 1 (bins of a quarter of `m` by
default, up to half the box) and returns the positions of the 2nd to the 10th over that of
the first, then their heights over its height: 18 values, zeros where peaks are missing.
Lin et al. further divide the positions by 9. The positions are the centres of their bins.

**Steinhardt's order of spheres** (Steinhardt, Nelson & Ronchetti 1983). Over the bonds of
a point, with the spherical harmonics `Y_lm`,

$$q_{lm}(i) = \frac{\sum_j w_{ij} Y_{lm}(\hat r_{ij})}{\sum_j w_{ij}},\qquad
q_l = \Big(\frac{4\pi}{2l+1}\sum_m |q_{lm}|^2\Big)^{1/2},\qquad
\hat w_l = \frac{\sum_{m_1+m_2+m_3=0} \begin{pmatrix} l & l & l\\ m_1 & m_2 & m_3\end{pmatrix}
q_{lm_1} q_{lm_2} q_{lm_3}}{\big(\sum_m |q_{lm}|^2\big)^{3/2}}.$$

The 3j symbols come from Racah's formula, in exact rational arithmetic for the sum. Further
forms:
- `q̄_l` and `w̄_l` (Lechner & Dellago 2008) use `q̄_lm(i)`, the mean of `q_lm` over the
  point and its neighbours, which separates fcc, hcp, bcc and liquids better;
- the global `Q_l` uses `q_lm` averaged over all the bonds;
- weighted by the Voronoi facets, these are the Minkowski structure metrics of Mickel et
  al. (2013).

`solid_particles` marks the points in crystals as ten Wolde, Ruiz-Montero & Frenkel (1996)
do: at least 7 bonds whose normalized `q_6` vectors overlap by more than 0.7.

**Reference tilings.** These are the vertices of the tilings, in periodic rectangles
holding whole cells, the nearest vertices one `edge` apart:
- the eleven Archimedean tilings, in the cells of `kirigami.archimedean`;
- the **Pythagorean** tiling: squares of sides 1 and `r = p/q`, its vertices the corners of
  the small squares, on the square lattice of vectors `(r, −1)` and `(1, r)`. The square of
  side `(p² + q²)/q` holds `p² + q²` periods;
- the **gyrated truncated hexagonal** target of Lin et al.: pairs of unit triangles, one up
  and one down, their bases on one line and one unit apart, on a triangular lattice of
  spacing `√13`, turned so that its first vector lies along x. Each vertex has three
  neighbours at a unit distance;
- the **gyrated hexagonal** target: the corners and edge midpoints of triangles of side 2,
  on a triangular lattice of spacing `√7`.

With the proportions of Lin et al. (triangles of half the side of the hexagons), every
vertex of the gyrated hexagonal target has four triangles and a hexagon around it. It is the
snub hexagonal tiling `3⁴.6` (or its mirror image), with the same descriptors to the last
digit; `nearest_tiling` leaves it out of its default list (`DISTINCT_TILINGS`). Lin et al.
took finite patches of these tilings in a periodic box that does not fit them. Here the
targets are exact: one cell repeated to about 400 vertices, every vertex alike.

**The nearest tiling.** `nearest_tiling` returns the reference whose descriptors (BO and VC
by default, free of scale and orientation; references with `ties="average"`) are nearest to
those of the points. The default distance (`descriptor_distance`) is the sum, over the laws
(the seven orders of BO, and VC), of their Wasserstein distances `∫|F_a − F_b|` (`F` the
cumulative laws, in units of `|ψ|` and of the scaled areas). The Euclidean distance of the
vectors, the loss of Lin et al., is an option. A slight disorder spreads a law over the next
bins: this moves the Wasserstein distance a little, but the Euclidean distance as much as a
law elsewhere. Two tilings whose vertices have Voronoi cells of the same area (`3.3.4.3.4`
and `3.3.3.4.4`: three triangles and two squares at each vertex) differ only by their BO.

`correlation_ratio` is Lin et al.'s eq. 10: the share of the variance of descriptors that a
grouping explains, `η² = 1 − Σ_i |y_i − ȳ_g(i)|² / Σ_i |y_i − ȳ|²`.

**Checked** (`tests/test_order.py`).
- `|ψ_4|`, `|ψ_6|`, `|ψ_3|` equal 1 at every vertex of the square, triangular and
  honeycomb tilings. Weighted by the Voronoi edges, `|ψ_6| = 1` on the triangular one.
- Poisson points (20 000 in a periodic square): `k E|ψ_k|²` = 0.994, 0.998, 1.002 and
  1.013 for `k` = 2, 4, 6, 8; the test allows 4 %.
- Two of the four tied nearest neighbours of a square lattice, ties averaged:
  `|ψ_2| = 1` with weight 1/3 (opposite neighbours), 0 with 2/3.
- BO, VC and RDF of 400 random points are unchanged by a change of scale (to 10⁻¹⁴), BO
  and VC by an exchange of the axes.
- The Voronoi areas of random points sum to the box, in 2D and in 3D. Every vertex of each
  reference has the same cell, of area (unit edge):

  | tiling | area | tiling | area |
  |---|---|---|---|
  | `3⁶` | `√3/2` = 0.866025 | `3.4.6.4` | 1.077350 |
  | `4⁴` | 1 | `3.6.3.6` | `2/√3` = 1.154701 |
  | `6³` | `3√3/4` = 1.299038 | `3.12.12` | 2.010363 |
  | `3⁴.6`, gyrated hexagonal | 1.010363 | `4.6.12` | 1.616025 |
  | `3³.4²`, `3².4.3.4` | `√3/4 + 1/2` = 0.933013 | `4.8.8` | 1.457107 |
  | Pythagorean (1 and 2) | 5/4 | gyrated truncated hexagonal | 1.876388 |

  The cells of fcc are a quarter of the cubic cell.
- `3³.4²` and `3².4.3.4` have the same VC; their BO are 2.88 apart. The gyrated hexagonal
  target and `3⁴.6` have the same BO and VC; the 13 other references are at least 2.19
  apart.
- The peaks of `g` of the triangular lattice lie at `√3`, 2, `√7` and 3 times the first,
  within a bin.
- `(2 2 2; 0 0 0) = −√(2/35)`, `(1 1 0; 1 −1 0) = 1/√3`, and
  `Σ_{m1, m2} (l l l; m1 m2 −m1−m2)² = 1` for `l` = 4, 6, 8.
- Steinhardt's order of crystals and of the icosahedron, to 2·10⁻⁵ at every point, with
  `q̄_6 = q_6` and `Q_6 = q_6`: the values of Steinhardt et al. (1983), bcc over its 14
  nearest neighbours; over its 8 nearest, the values computed here:

  | | neighbours | `q_4` | `q_6` | `ŵ_4` | `ŵ_6` |
  |---|---|---|---|---|---|
  | fcc | 12 | 0.19094 | 0.57452 | −0.15932 | −0.01316 |
  | hcp | 12 | 0.09722 | 0.48476 | 0.13410 | −0.01244 |
  | bcc | 14 | 0.03637 | 0.51069 | 0.15932 | 0.01316 |
  | bcc | 8 | 0.50918 | 0.62854 | −0.15932 | 0.01316 |
  | sc | 6 | 0.76376 | 0.35355 | 0.15932 | 0.01316 |
  | icosahedron | 12 | 0 | 0.66332 | | −0.16975 |

  Weighted by the Voronoi facets, fcc keeps its values (its 12 facets are equal).
- `solid_particles`: fcc disordered by 2 % of its edge is all solid; Poisson points none.
- morphoGen's packings of 500 equal spheres, the fraction of solid spheres (neighbours
  within 1.4 diameters), four realizations each:

  | packing | fraction | growth rate | solid |
  |---|---|---|---|
  | Lubachevsky–Stillinger | 0.55–0.63 | 0.1 (jams before 0.62), 0.01 | 0 to 0.02 |
  | Lubachevsky–Stillinger | 0.58 | 0.001 | 0 to 0.07 |
  | Lubachevsky–Stillinger | 0.60 | 0.001 | 0.01, 0.85, 0.02, 0.01 |
  | Lubachevsky–Stillinger | 0.62 | 0.001 | 0.04, 0, 0.28, 0.03 |
  | Lubachevsky–Stillinger | 0.63 | 0.001 | 0.13, 0.04, 0.06, 0.20 |
  | force-biased (reached 0.602) | | | 0 |

  Packings grown fast stay amorphous. Slowly grown, crystals nucleate in some realizations,
  one of them 85 % solid at 0.60: the slow growth gives the spheres time to order, as for
  the hard-sphere fluid, which freezes from 0.494 (Hoover & Ree 1968). The test checks a fast packing at 0.58
  (under 5 % solid).
- `nearest_tiling` recovers each of the 13 distinct references from a copy rescaled by 1.7,
  its axes exchanged and its vertices moved at random by 2 % of the edge. Three disordered
  copies of each, at larger disorder:

  | disorder (of the edge) | 2 % | 5 % | 8 % | 12 % |
  |---|---|---|---|---|
  | Wasserstein (default) | 39/39 | 36/39 | 31/39 | 9/39 |
  | Euclidean | 39/39 | 26/39 | 19/39 | 10/39 |

- The descriptors of 400 points take 0.05 s (BO, VC and RDF).
