# 227. Poisson mosaics in any dimension: hyperplanes, their cells and their phases (`models.poisson_mosaic`, `kernels.hyperplanes`)

The cells of a Poisson process of hyperplanes, each of a phase drawn independently, make
Matheron's (1975) mosaic: the simplest random partition of space after the Voronoi
tessellation, whose covariance is exactly exponential (a Debye medium) and whose
characteristics are known in closed form in any dimension. `poisson_mosaic` generates it in
the boxes of space, `Hyperplanes` and the functions of `models.poisson_mosaic` in any
dimension.

**The hyperplanes.** A hyperplane `{x: u · x = t}` of `ℝⁿ` has a unit normal `u` and an
offset `t`; a stationary Poisson process of them is a Poisson process of the pairs `(u, t)`
of intensity `γ dt φ(du)` on the half sphere times `ℝ`, `φ` the law of the normals and `γ`
the intensity: the `(n − 1)`-volume of the hyperplanes per unit volume (`S_V` in space,
`L_A` in the plane), since `∫ |H(u, t) ∩ K| dt = |K|`. The hyperplanes of normal `u` that hit
a segment `[x, x + h]` are those whose offset lies between `u · x` and `u · (x + h)`: their
number is Poisson, of mean `λ(h) |h|` with

$$\lambda(v) = \gamma\,\mathbb E_\varphi|u\cdot v|,\qquad
c_n = \mathbb E|u\cdot v| = \frac{2\kappa_{n-1}}{n\kappa_n} =
\frac{\Gamma(n/2)}{\sqrt\pi\,\Gamma((n+1)/2)}$$

for isotropic normals (`κ_n` the volume of the unit ball; `c₂ = 2/π`, `c₃ = 1/2`): the
relation `P_L = c_n S_V` of stereology. The hyperplanes hitting a convex body `K` number
`γ` times its mean width in the direction of the normals.

**Cells, faces and vertices.** In general position, `n` hyperplanes meet at a vertex; the
vertices have the intensity

$$N_V = \frac{\gamma^n}{n!}\,\mathbb E\,|\det(u_1,\dots,u_n)|,\qquad
\mathbb E\,|[u_1,\dots,u_k]| = \prod_{i=1}^{k-1}
\frac{\Gamma(n/2)\,\Gamma((n-i+1)/2)}{\Gamma((n+1)/2)\,\Gamma((n-i)/2)},$$

the second the mean volume spanned by `k` isotropic unit vectors (the product of the mean
distances of a unit vector to subspaces of dimensions `1` to `k − 1`; `π/4` for two vectors
of space, `π/8` for three), so that `N_V = κ_n (λ/2)ⁿ` with `λ = c_n γ` for isotropic
normals (Miles 1964, 1972): `γ²/π` in the plane, `π γ³/48` in space. Every hyperplane
tessellation in general position has as many cells as vertices per unit volume, `C(n, k)
N_V` faces of dimension `k`, and its typical cell has `2^{n−k} C(n, k)` faces of dimension
`k` on average (Schneider & Weil 2008, Thm. 10.3.1): 4 sides in the plane; 8 vertices, 12
edges and 6 faces in space, as a cube, whatever the law of the normals. The typical cell
has the mean volume `1/N_V` and the mean surface `2γ/N_V`; the edges have the length
density `L_V = γ²/2 · E|u₁ × u₂|`, `πγ²/8` isotropic. The cell holding a given point
(the zero cell, volume-weighted) has the mean volume

$$\mathbb E V_0 = \int_{\mathbb R^n} e^{-\lambda(h)|h|}\,dh =
(n-1)!\int_{S^{n-1}}\lambda(v)^{-n}\,dv = \frac{n!\,\kappa_n}{\lambda^n}\ \text{isotropic},$$

`8π/λ³` in space, `2π/λ²` in the plane: the integral range of the mosaic.

**Cells meeting a box.** A cell meets a box `B` once for itself, and each intersection of
`k` hyperplanes that meets `B` adds one (a hyperplane adds as many cells as its own
arrangement in the box has): the number of cells in `B` is `Σ_k` the number of such
`(n − k)`-flats. For fixed normals, the flat `{u_i · x = t_i}` meets `B` when `(t_i)` lies
in the image of `B` by `x ↦ (u_i · x)`, a zonotope of volume `Σ_{|A| = k} Π_{a∈A} L_a
|det(u_i · e_a)|`, so that

$$\mathbb E\,N(B) = \sum_{k=0}^n \frac{\gamma^k}{k!}\sum_{|A|=k}\prod_{a\in A}L_a\;
\mathbb E\,|\det(u_i\cdot e_a)_{i\le k,\,a\in A}|,$$

the mean minor being `E|[u₁..u_k]| κ_k κ_{n−k} / (C(n, k) κ_n)` for isotropic normals
(the cosine between a random `k`-subspace and a fixed one, by the formula of Kubota): in
space `1 + γ(a + b + c)/2 + πγ²(ab + bc + ca)/16 + πγ³abc/48`; for the planes normal to
the axes, `Π_a (1 + γ w_a L_a)`. A realization counts its cells exactly in two ways, which
the tests compare: the flats that meet the open box (a hyperplane by its support, `n`
hyperplanes by their point, `n − 1` by clipping their line, the others by linear
programming); and the lowest vertices of the cells, the part of a cell in the box being a
convex polytope whose lowest point along a generic direction `w` is a vertex where `n` of
the hyperplanes and of the faces of the box meet: the vertex is the lowest point of the
cell on the sides of its hyperplanes whose normals hold `w` in their cone (`w = Σ μ_a a_a`,
`μ_a > 0`), and of none when a face of the box would need a negative coefficient. The keys
of these cells, sorted, number the cells of the box: the label of a cell is the rank of its
key, the same on every grid.

**The mosaic.** Each cell is of phase `k` with the probability `p_k`, independently. Two
points lie in the same cell when no hyperplane separates them:

$$C_k(h) = p_k^2 + p_k(1 - p_k)\,e^{-\lambda(h)|h|},$$

an exponential covariance whose integral range is `E V_0`. A facet separates cells of the
phases `k` and `l` with the probability `2 p_k p_l`: the boundary of phase `k` has the
specific surface `2 p_k (1 − p_k) γ`. Along a line, the hyperplanes make a Poisson process
of intensity `λ` and its intervals are each of phase `k` with the probability `p_k`: the
chords of phase `k` are exponential of mean `1/(λ(1 − p_k))`, and a segment of length `l`
lies in it with the probability `p_k e^{−λ(1 − p_k) l}` (its lineal path function), so that
the Choquet capacity of segments is `1 − (1 − p_k) e^{−λ p_k l}`. Three points `x, y, z` are
separated by the hyperplanes of three kinds, those that separate one of them from the two
others, Poisson of means `μ_x = (λ_xy + λ_xz − λ_yz)/2` and the like (`λ_xy` the mean
number hitting `[x, y]`): the points lie in 1, 2 or 3 cells as no kind, one or several are
present, and `P(x, y, z ∈ phase k) = E[p_k^N]`.

**Euler characteristics.** A face of dimension `j` borders `2^{n−j}` cells (general
position) and belongs to the union of the closed cells of phase `k` unless they are all of
other phases; adding `(−1)^j` times the faces of each dimension,

$$\chi_V = -N_V\sum_{j=0}^n(-1)^j\binom n j\,q^{2^{n-j}},\qquad q = 1 - p_k,$$

`N_V p q` runs per unit length on a line, `−N_A (q⁴ − 2q² + q)` in the plane. Two cells of
the phase that meet only along an edge or at a vertex are joined in this union of closed
cells; in its interior they are joined only through their faces, as the 6-connected voxels
of `euler_characteristic`. The complement of the interior is the union of the closed
cells of the other phases, of the same formula with `q = p_k`, and in odd dimension the
complement of a set has its Euler characteristic (Alexander duality): the interior has
`χ_V` with `q = p_k` in space (`euler_density_open_k` of the theory, the closed union
`euler_density_k`). The voxels of an isotropic mosaic join the cells that meet along an edge
in either way, by the angles of the planes, at any resolution: the Euler characteristics of
its images are not those of either union. Those of the cuboids of planes normal to the axes
of the voxels are.

**Walls.** Walls of thickness `t` along the hyperplanes are a Boolean model of slabs: a
point is in no wall with the probability `e^{−γt}`, and the walls have the specific surface
`2γ e^{−γt}`. Two points `x` and `x + h` are in no wall and not separated when no
hyperplane meets the union of the intervals of offsets of their slabs nor the interval
between them, which those slabs leave of the length `max(|u · h| − t, 0)`:

$$C_k(h) = e^{-\gamma t - \gamma\,\mathbb E\min(t,\,|u\cdot h|)}\Big(p_k^2 + p_k(1-p_k)\,
e^{-\gamma\,\mathbb E\max(|u\cdot h| - t,\,0)}\Big),$$

with `|u · v|` uniform on `[0, 1]` for isotropic normals in space (Archimedes), so that the
means are `|h|/2` and 0 for `|h| ≤ t`, `t − t²/(2|h|)` and `(|h| − t)²/(2|h|)` beyond; the
walls `1 − 2e^{−γt} + e^{−γt − γ E min(t, |u·h|)}`.

**Realizations.** The hyperplanes that hit a ball about the box (dilated by `2/γ`) are
drawn: their number Poisson of mean `2γρ`, `ρ` its radius, the offsets uniform in
`[−ρ, ρ]` about its centre, the normals from their law; each has a random 64-bit key. The
key of a cell is the exclusive or of the keys of the hyperplanes on whose positive side it
lies (`kernels.hyperplanes`): crossing a hyperplane flips its bit, every point of a cell has
the same key, and two cells of `c` share theirs with the probability `O(c²/2⁶⁴)`. The phase
of a cell is drawn from its key alone, by the mixer of Steele, Lea & Flood (2014) and the
cumulated probabilities, so that any point, alone or among the voxels of any grid, gets the
phase of its cell. Infinite hyperplanes do not wrap around a periodic box, but those normal
to its axes do (`axes`: Poisson cuboids, columns or layers): each family is periodic, its
keys of zero exclusive or, so that the key of a cell is the same on both sides of each face
of the box, and its cells are the products of the intervals of the families. Voxels are
evaluated by blocks of 8³, the hyperplanes that miss a block counted once for all its
voxels.

**Implicit functions.** The function of phase `k` is the signed distance to its boundary:
minus the distance to the nearest cell of another phase in a cell of phase `k`, the distance
to the nearest cell of phase `k` elsewhere. The point `y` of a cell nearest to `x` is in the
relative interior of one of its faces, the intersection of `c` hyperplanes (a facet, an
edge, a vertex), and `y` is the foot of `x` on it, at the distance `√(d · G⁻¹ d)`, `d` the
signed distances to the `c` hyperplanes and `G` the Gram matrix of their normals. The
distance from `x` to the cells of a phase is the least of these distances over the faces of
the hyperplanes within the band and the `2^c` cells about each foot, whose keys are that of
`x` with the bits of the hyperplanes crossed on the way to the foot flipped, then any of the
`c` bits of the face. Within the band the function is exact, of slope 1, and its zero set
the interfaces; with walls, the cells of a phase lose the slabs (`max(φ_k, −φ_w)`) and the
walls are `|d| − t/2`, `d` the distance to the nearest hyperplane.

**Checked** (`tests/test_poisson_mosaic.py`, and the tests of every model,
`tests/test_models_base.py`, `tests/test_implicit.py`, `tests/test_sections.py`): `κ_n`,
`c_n`, `E|[u₁..u_k]|` (`π/4`, `π/8`) and `N_V = κ_n(λ/2)ⁿ` in two to five dimensions, the
mean minors against a Monte Carlo mean of 200 000 draws in four dimensions (1 %); the mean
numbers of cells of realizations in boxes of one to four dimensions within four standard
errors of the closed form, which matches `1 + γ(a+b+c)/2 + …` in space and the product of
the axes; the two exact counts of the cells of a box equal in one to four dimensions, every
point of the box in a listed cell; seven cells of three lines in a square, by their keys;
the Euler density of a line (runs) and of the plane, the covariance at 0 and infinity, the
three-point probability of three aligned points and of a point; on images of one, two and
three dimensions, the fraction (0.03), the covariance along an axis (0.03) and the entries
into the phase between neighbouring points, `p q (1 − e^{−λh})` (6 %), whose `λ` gives the
mean chord (8 %); the closed and open Euler characteristics of the phases of Poisson cuboids
on the torus of their cells, against the formula with `q = 1 − p` and `q = p` (four
standard errors); the theory of the model (`N_V`, `λ`, `E V_0`, `L_V`, `S_V`, the mean
chord), the mean number of cells of its realizations (5 %), their fraction (0.04) and the
interfaces between neighbouring voxels (5 %); the walls of Poisson cuboids: their fraction
`1 − e^{−γt}`, the covariances of the cells and of the walls along an axis within four
standard errors over 12 realizations, the chord intensity `γ/3` along an axis; the periodic
families of zero exclusive or, the same key and phase on both faces of the box and its
translates, columns of as many cells as the products of the planes; the functions of the
phases of the sign of the phase at 4000 points, at least the distance to the nearest plane,
exactly minus and plus the distance to the facet across the nearest plane when a cell of
another phase is there (10⁻⁹), of slope 1 between points 0.05 apart, and on a grid equal to
those at the points of its voxels (10⁻⁵); through a vertex: the coordinate hyperplanes of
the plane and of space whose negative orthant alone has its phase, its function at a point
of the positive orthant its norm (10⁻¹²); planar normals: prisms along their normal,
infinite cells refused for a number of cells; the round trips of the model and its
realizations, and the errors of its parameters.

The closed forms of the plane and of space agree with Chiu et al. (2013): the hyperplanes
hitting a segment (their Eqs. 9.64 and 9.76), the intensities of the faces and the faces of
the typical cell (9.67, 9.79–9.86, Tables 9.1 and 9.3), the zero cell (9.69), and the
covariance, specific surface, integral range and mean chord of the coloured mosaic
(6.51–6.55, 6.69). The book gives neither the cell intensity of higher dimensions nor the
Euler characteristic of a phase, which are checked here by simulation only.
