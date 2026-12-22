# 14. Cellular automata (`automata`)

A binary automaton updates the state $s_i \in \{0, 1\}$ of the cells of a periodic or
fixed lattice from the number $n_i$ of neighbours in state 1. Neighbourhoods of radius
$r$: von Neumann ($|d|_1 \le r$, 6 cells for $r = 1$), Moore ($|d|_\infty \le r$, 26),
edges (Moore cells with $|d|_1 \le 2r$, 18) and Euclidean ($|d|_2 \le r$); planar
automata use the cells of one plane.

* **Life-like rules** `B.../S...`: birth when $s_i = 0$ and $n_i \in B$, survival when
  $s_i = 1$ and $n_i \in S$ (Conway's Life is B3/S23; `clouds` is B13–14,17–19/S13–26,
  Bays 1987).
* **Majority** over the neighbourhood and the cell. **Annealing** (Vichniac 1984): the
  outcome of the two votes next to a tie is inverted, which destroys the flat
  interfaces that block plain majority; interfaces then move with their mean curvature
  and domains coarsen into bicontinuous patterns. In B/S notation (Moore), annealing is
  B13,15–26/S12,14–26.
* **Conserved majority**: the $\lfloor f N \rceil$ cells of highest $n_i + s_i$ (ties
  broken at random) take state 1, so the volume fraction is exact at every step.
* **Activator–inhibitor** (Young 1984): the score of a cell is the number of active
  cells within the activation radius $r_1$ (itself included) minus $w$ times the active
  cells at distances in $(r_1, r_2]$; positive scores activate, negative ones
  deactivate. With the balanced weight $w = |B_{r_1}| / |B_{r_2} \setminus B_{r_1}|$, a
  uniform state is steady and patterns of wavelength between $r_2$ and $2 r_2$ appear
  (measured: 7.1 cells for $r_2 = 5$, 9.8 for $r_2 = 7$). Scores are computed by FFT
  convolution.
* **Updates**: synchronous; asynchronous, each cell being updated with probability
  $\alpha$ (Fatès 2014), which removes the period-2 oscillations of synchronous
  majority; sequential, over sublattices of non-neighbouring cells (2 colours for von
  Neumann neighbourhoods, 8 for Moore, 4 in 2D).

**Unbiased windows.** After $t$ steps, a cell depends only on the cells within the
light cone of radius $r t$. A non-periodic domain is the centre of a periodic lattice
enlarged by $\min(32, \lceil r t \rceil)$ cells on each side: its statistics are those
of the stationary automaton (to the light-cone cut-off).

**Other lattices** (`lattice`; `automata.tilings`). The automata also run on the cells
of tilings: triangles (3 edge and 12 vertex neighbours), hexagons (6), the thick and thin
rhombi of Penrose's quasi-periodic tiling (4 edge, 7 to 11 vertex neighbours), the
squares and 45° rhombi of the octagonal Ammann–Beenker tiling (4 edge, 8 to 12 vertex
neighbours), the prisms that stack the planar tilings in 3D (hexagonal prisms: 8 face
and 20 vertex neighbours; triangular prisms: 5 and 38), the Voronoi cells of the BCC and
FCC lattices: truncated octahedra (14 faces: 8 hexagons towards the nearest neighbours at
$a\sqrt3/2$, 6 squares towards the second ones at $a$; every edge and vertex is shared by
face neighbours only) and rhombic dodecahedra (12 faces; 18 vertex neighbours, the 6
second neighbours meeting at the fourfold vertices), and the prolate and oblate golden
rhombohedra of the icosahedral quasi-periodic tiling (6 face, 15 to 28 edge and 23 to 48
vertex neighbours, 39 on average). Every cell has the area $h^2$ or the volume $h^3$ of
the square or cube of edge $h$ = `cell_size` (quasi-periodic tiles on average: edge
$\ell = h\,[(\tau\sin 72° + \sin 36°)/(1 + \tau)]^{-1/2} = 1.110\,h$ for Penrose rhombi,
$h\,[(1 + \sqrt2)/2]^{1/2} = 1.099\,h$ for Ammann–Beenker tiles, $1.155\,h$ for
rhombohedra), prisms are $h$ high, and periodic tilings are fitted to the box by an affine
scaling of whole unit cells, like the square grid. Neighbourhoods become graph balls: von Neumann,
edges and Moore are the cells within $\lfloor r \rfloor$ steps across faces (edges in
2D), edges or vertices (on the square grid, exactly the $L^1$, edge and $L^\infty$
balls), Euclidean the cells whose centres lie within $r h$; they are CSR lists, and
counts sparse sums. The rules generalize as follows.

* **Life-like rules** count neighbours in state 1: the sets $B$ and $S$ are parameters
  of each lattice (Conway's B3/S23 has no counterpart on hexagons); `fit_rule`, the
  Design tool and `morphogen fit-rule --tiling` search them on any lattice (configurations
  of quasi-periodic tilings on non-periodic domains).
* **Majority and annealing** vote over the $n + 1$ cells of the neighbourhood and the
  cell, as fractions; when $n$ is odd (triangles across their edges, some Penrose
  rhombi), the cell's own vote counts twice, so that ties keep its state, and the twist
  inverts the two totals next to the tie as before.
* **Conserved majority** ranks the cells by the local fraction $(n_i + s_i)/(N_i + 1)$
  of phase 1 when neighbourhood sizes $N_i$ vary (by $n_i + s_i$ otherwise).
* **Probabilistic rules** keep probabilities indexed by counts.
* **Activator–inhibitor** discs and rings are Euclidean over the cell centres, the
  balanced weight $|D_{r_1}| / |D_{r_2} \setminus D_{r_1}|$ being computed cell by cell
  when the discs vary (Penrose).
* **Sequential updates** take the colour classes of a greedy colouring of the
  neighbourhood graph (any radius).

On the square tiling, the CSR engine reproduces the grid automaton to the bit (the
square grid itself keeps its code and its realizations). From one seed, the rule
"any neighbour gives birth" grows the ball of the lattice: hexagons of $3t(t+1) + 1$
cells on the hexagonal lattice, convex hexagons of sides $t$ and $t + 1$ on the
triangular lattice (vertex neighbours), cuboctahedra on the FCC lattice (1, 13, 55, 147
cells) and rhombic dodecahedra on the BCC lattice (1, 15, 65, 175). Realizations
(`TilingField`) are rasterized at any resolution, each voxel taking the state of the
cell containing its centre (partial volumes by supersampling), so that every analysis
and solver applies: periodic tilings are affine images of reference tilings that are
the Voronoi tessellations of their centres (the triangles are the Voronoi cells of the
honeycomb of their centroids), in which a point lies in the cell of its nearest centre;
rhombi are tested among the nearest centres, rhombohedra by the coordinates of the point
along their edges (in $[0, 1]$) among the 16 nearest centres, then among all the centres
closer than the circumradius ($1.192\,\ell$, half the long diagonal of the prolate cell)
for the points left. The rasterized cells measure their areas within 4–8 % at 16 pixels
per cell size, their volumes within 5–10 % at 10 voxels (bcc, fcc, prisms; rhombohedra
2 %), the totals exactly.

**Penrose tilings** by de Bruijn's (1981) pentagrid: the lines
$x \cdot e_j + \gamma_j \in \mathbb Z$, $e_j = (\cos\frac{2\pi j}{5}, \sin\frac{2\pi j}{5})$,
$\sum_j \gamma_j = 0$, split the plane into meshes; the mesh of $x$ maps to the vertex
$\sum_j K_j e_j$, $K_j = \lceil x \cdot e_j + \gamma_j \rceil$, and the intersection of
lines of the families $r < s$ to the rhombus of edges $e_r, e_s$, thick (72°) when
$s - r \in \{1, 4\}$, thin (36°) otherwise. Since $\sum_j (x \cdot e_j)\, e_j =
\tfrac52 x$, the tiling is the pentagrid scaled by 5/2, displaced by at most
$\sum_j (1 + |\gamma_j|)$ edges, which bounds the lines to generate. Random offsets
(uniform, centred) draw random patches of the same local isomorphism class. Measured on
an 80 × 80 patch: thick and thin rhombi in the ratio $\tau$ to 0.3 %, the vertex
indices $\sum_j K_j \in \{1, 2, 3, 4\}$, and exactly de Bruijn's eight vertex stars
(angles around the vertex in units of 36°: (3,3,4), (1,2,1,3,3), (2,4,4), (2,2,2,4),
(1,1,2,1,1,2,2), (1,1,2,2,2,2) and twice (2,2,2,2,2), the stars S and S5 told apart by
the folded index $\min(k, 5 - k)$) with the frequencies $\tau^{-2}$, $\tau^{-3}$,
$\tau^{-4}$, $\tau^{-5}$, $\tau^{-6}$, $\tau^{-7}$, $\tau^{-5}/\sqrt5$ and
$\tau^{-7}/\sqrt5$ to 2 %; offsets summing to 1/2 give 22 kinds (generalized Penrose
tilings). The tiling has no period: only non-periodic domains, cut from a larger patch
(the light cone) whose edge cells have fewer neighbours, or its periodic approximants
(below) for periodic domains. The two tilings below share the
construction (`_dual_cells`: one cell per intersection of $d$ hyperplanes, whose corners,
vectors of $\mathbb Z^n$, identify the shared vertices without tolerance) and these
domains. Their tile frequencies are measured with a smooth window (weights
$\prod_a \cos^2(\pi x_a/2L)$ over a cube of half-side $L$), whose discrepancy is far
smaller than a sharp window's: on planar patches of 80 × 80 tiles, ratios within
$10^{-4}$ instead of 1–2.5 %.

**Ammann–Beenker tilings** (Beenker 1982; Ammann et al. 1992) by the same dual method
on four grids, $e_j$ at angles $j\pi/4$, $j = 0..3$ ($\sum_j (x \cdot e_j)\, e_j = 2x$):
the intersection of lines of the families $r < s$ gives a square when $s - r = 2$, a 45°
rhombus otherwise. It is the cut-and-project set of $\mathbb Z^4$ (Gähler & Rhyner
1986): the vertices $\sum_j K_j e_j$ have the internal coordinates $\sum_j K_j e_j^\perp$,
$e_j^\perp$ at angles $3j\pi/4$, dense in the regular octagon $W$ of unit edge (the
zonogon of the $e_j^\perp$, shifted by $\sum_j \gamma_j e_j^\perp$: any regular offsets give
the same local isomorphism class, without the index of the Penrose tilings). The lattice
has the covolume 4 in $\mathbb R^2 \times \mathbb R^2$, so that vertices and tiles have
the density $|W|/4 = (1 + \sqrt2)/2$ per squared edge, the tiles of edges $e_r, e_s$ the
density of the area of the complementary pair $e_t^\perp, e_u^\perp$ over 4: squares (area 1)
and rhombi ($1/\sqrt2$) in the ratio $1 : \sqrt2$, covering equal areas. An edge joins two
vertices whose internal coordinates differ by an $e_j^\perp$ ($W \cap (W - e_j^\perp)$ is the
zonogon of the other three vectors), so the vertex star of a vertex is set by its
internal position: the 64 lines bounding the 8 translates $W \pm e_j^\perp$ cut $W$ into 81
convex pieces, which give exactly six stars, one per coordination number from 3 to 8
(angles around the vertex in units of 45°): (2,3,3), (1,2,3,2), (1,2,1,2,2),
(1,1,1,2,1,2), (1,1,1,1,1,1,2) and (1,1,1,1,1,1,1,1), of frequencies $\lambda^{-1}$,
$2\lambda^{-2}$, $2\lambda^{-3}$, $2\lambda^{-4}$, $\lambda^{-5}$ and $\lambda^{-4}$, the areas of their
regions over $|W| = 2(1 + \sqrt2)$ ($\lambda = 1 + \sqrt2$, the silver mean; computed exactly
in $\mathbb Q(\sqrt2)$, and in Baake & Grimm 2013). Measured on an 80 × 80 patch
(6,749 tiles, 6,542 inner vertices): exactly these six stars, at these frequencies
within 3.5 %; rhombi and squares in the ratio $\sqrt2$, and their areas equal, within
0.012 % (smooth window); the tiles clipped to the box sum to its area within
$4\cdot10^{-14}$ (no gap or overlap, also on 100 × 100 and 160 × 160 patches), and the
patch is a disc ($V - E + F = 1$). The Penrose rhombi remain the first quasi-periodic
tiling for de Bruijn's eight stars and their index; the Ammann–Beenker tiling adds the
eightfold symmetry and squares.

**Icosahedral tilings** (golden rhombohedra; Kramer & Neri 1984; Socolar & Steinhardt
1986) by the dual method on six grids of planes $x \cdot e_j + \gamma_j \in \mathbb Z$
normal to the fivefold axes $e_j$ of the icosahedron, $(0, \pm 1, \tau)/|\cdot|$ and
their cyclic permutations ($\sum_j (x \cdot e_j)\, e_j = 2x$): the intersection of
planes of the families $r < s < t$ gives the rhombohedron of edges $e_r, e_s, e_t$,
prolate (volume $V_P = 2[\tau/(5\sqrt5)]^{1/2}\ell^3 = 0.7608\,\ell^3$) when the product of
the cosines $\pm 1/\sqrt5$ between its edges is positive, oblate ($V_O = V_P/\tau =
0.4702\,\ell^3$) otherwise, ten triples of each; all its faces are golden rhombi of area
$(2/\sqrt5)\,\ell^2$. Four planes through one point (a singular grid) are refused. It is
the cut-and-project set of $\mathbb Z^6$ whose window is the rhombic triacontahedron,
of volume $10(V_P + V_O)$ for unit edges; the lattice has the covolume 8, and the cells
of the triple $rst$ have the density of the projected volume of the complementary
triple, so that vertices and cells have the same density $10(V_P + V_O)/8 =
1.539\,\ell^{-3}$: $V = C$, $F = 3C$ (six faces, each shared by two cells) and, by Euler's
relation $V - E + F - C = 0$ per unit volume, $E = 3C$. Prolate and oblate cells number
in the ratio $\tau$ (their volumes $\tau^2$), of mean volume $(\tau V_P + V_O)/(1 + \tau) =
h^3$. Measured on a $32^3$ patch (41,230 cells): every random point (4,000) of the inner
box in exactly one cell (no gap or overlap); every face shared by one or two cells, the
inner ones by two, 6 face neighbours inside; $V - E + F - C = 1$ (a ball); with the
smooth window, $V/C = 1.0000$, $E/C = 2.9998$, $F/C = 2.9999$, the mean volume
$1.000\,h^3$, and prolate/oblate $= \tau$ within 0.7 % (within 0.04 % on $56^3$ patches,
197,000 cells built in 2.6 s; 1–2.5 % with sharp windows). The light cone of 30 steps
around an $8^3$ window is a patch of $72^3$ cell sizes: 412,000 cells, built in 5 s.

*Vertex stars* (`Tiling.vertex_stars`, `ICOSAHEDRAL_STARS`, `window_stars`). The star of
a vertex is the set of the rhombohedra around it: their corners at the vertex
triangulate the sphere of directions, with a point for each of its $Z$ edges and a
triangle for each of its $2Z - 4$ cells. A kind is given by the numbers of cells that
meet the vertex by a tip of a prolate rhombohedron (the corner of its three acute
angles), by another of its corners, by a tip of an oblate one (three obtuse angles) and
by another of its corners, and by the numbers of cells around each edge, sorted. These
tell apart the stars up to the 120 symmetries of the icosahedron (checked against the
smallest of the 120 images of each star), where the directions of the edges alone give
9 kinds. In the cut-and-project of $\mathbb Z^6$ a rhombohedron is a cell when its eight
corners fall in the window $W$, so that the star of a vertex depends only on its image
$x_\perp$ in the perpendicular space: the cell of edges $s_a e_a, s_b e_b, s_c e_c$
($s = \pm 1$) is there when $x_\perp + \sum_{k \in S} s_k e_k^\perp \in W$ for the eight
subsets $S$ of its edges (the axes $e_j^\perp$ are the conjugates of the $e_j$, $\tau \to
-1/\tau$: their cosines have the opposite signs), and the frequency of a star is the
share of $W$ where the images of its vertices fall. `window_stars` measures these shares
on points drawn in $W$ — a construction independent of the dual grids. It finds 24
stars (Henley 1986 enumerates the local environments of this tiling), whose shares on
$3\cdot10^7$ points are within 1.7 standard deviations ($10^{-5}$ to $8\cdot10^{-5}$) of
these expressions of the golden mean (`ICOSAHEDRAL_STARS`; corners: prolate tips, other
prolate corners, oblate tips, other oblate corners):

| Z | corners | cells around the edges | frequency | |
|---|---|---|---|---|
| 4 | 0, 2, 2, 0 | 3 3 3 3 | $\tau^{-3}$ | 0.23607 |
| 5 | 0, 4, 1, 1 | 3 3 4 4 4 | $\tau^{-3}$ | 0.23607 |
| 6 | 0, 6, 0, 2 | 3 3 4 4 5 5 | $\tau^{-3}$ | 0.23607 |
| 6 | 1, 3, 1, 3 | 3 3 4 4 5 5 | $\tau^{-6}$ | 0.05573 |
| 7 | 1, 5, 0, 4 | 3 3 4 4 5 5 6 | $\tau^{-6}$ | 0.05573 |
| 8 | 2, 4, 0, 6 | 3 3 4 4 5 5 5 7 | $2\tau^{-7}$ | 0.06888 |
| 9 | 3, 3, 0, 8 | 3 3 3 4 5 5 5 6 8 | $2\tau^{-9}$ | 0.02631 |
| 9 | 5, 3, 0, 6 | 3 4 4 4 4 5 5 6 7 | $\tau^{-9} + \tau^{-12}$ | 0.01626 |
| 10 | 4, 2, 0, 10 | 3 3 3 3 5 5 5 5 7 9 | $2\tau^{-12}$ | 0.00621 |
| 10 | 6, 2, 0, 8 | 3 3 4 4 4 5 5 5 7 8 | $\tau^{-12} + \tau^{-15}$ | 0.00384 |
| 10 | 8, 2, 0, 6 | 4 4 4 4 4 4 5 5 7 7 | $\tau^{-12}$ | 0.00311 |
| 12 | 6, 0, 0, 14 | 3 3 3 3 3 3 5 5 7 7 8 10 | $\tau^{-12} + \tau^{-15}$ | 0.00384 |
| 12 | 8, 0, 0, 12 | 3 3 3 3 3 4 5 6 6 7 7 10 | $\tau^{-12}$ | 0.00311 |
| 12 | 8, 0, 0, 12 | 3 3 3 3 4 4 4 5 7 7 8 9 | $\tau^{-12} - \tau^{-15}$ | 0.00237 |
| 12 | 10, 0, 0, 10 | 3 3 3 3 3 5 6 6 6 6 6 10 | $\tau^{-12}$ | 0.00311 |
| 12 | 10, 0, 0, 10 | 3 3 3 4 4 4 4 6 6 7 7 9 | $\tau^{-12}$ | 0.00311 |
| 12 | 10, 0, 0, 10 | 3 3 4 4 4 4 4 4 7 7 8 8 | $2\tau^{-12} + \tau^{-15}$ | 0.00694 |
| 12 | 12, 0, 0, 8 | 3 3 3 4 4 5 5 6 6 6 6 9 | $\tau^{-15}$ | 0.00073 |
| 12 | 12, 0, 0, 8 | 3 4 4 4 4 4 4 5 6 7 7 8 | $\tau^{-12} + \tau^{-15}$ | 0.00384 |
| 12 | 14, 0, 0, 6 | 3 4 4 4 4 5 5 5 6 6 6 8 | $\tau^{-12} - \tau^{-15}$ | 0.00237 |
| 12 | 14, 0, 0, 6 | 4 4 4 4 4 4 5 5 5 7 7 7 | $2\tau^{-12}$ | 0.00621 |
| 12 | 16, 0, 0, 4 | 4 4 4 4 5 5 5 5 5 6 6 7 | $\tau^{-12} + \tau^{-15}$ | 0.00384 |
| 12 | 18, 0, 0, 2 | 4 4 5 5 5 5 5 5 5 5 6 6 | $\tau^{-12}$ | 0.00311 |
| 12 | 20, 0, 0, 0 | 5 5 5 5 5 5 5 5 5 5 5 5 | $\tau^{-9}$ | 0.01316 |

The expressions satisfy exactly, in $\mathbb Z[\tau]$, the identities of the tiling: they
sum to 1; the mean coordination is 6 ($E = 3V$); a vertex has $2/\tau$ prolate tips,
$6/\tau$ other prolate corners, $2/\tau^2$ oblate tips and $6/\tau^2$ other oblate corners
(as many cells as vertices, prolate and oblate in the ratio $\tau$, two tips for six
other corners). The vertices of twelve edges, of 13 stars, have the frequency
$\tau^{-6}$: their images fall in the window shrunk by $\tau^{-2}$; the star of twenty
prolate tips has $\tau^{-9}$. Measured on a $24^3$ patch (18,127 cells; 15,274 interior
vertices, those around which the solid angles of the cells add up to $4\pi$): exactly
these 24 stars, the six most frequent within 6 % (the stars of many cells are more
often cut by the faces of the box).

**Periodic approximants** (`approximant`: an order $k \ge 1$, or one per axis;
`approximant_grid`, `approximant_period`). The three tilings fill periodic boxes through
their rational approximants (Elser & Henley 1985; Entin-Wohlman et al. 1988; Duneau et al.
1989; Goldman & Kelton 1993): a phason strain turns the physical space of the
cut-and-project into a rational subspace, so that the strip, hence the tiling, is
periodic, while the projection, hence the tiles, stays the same. In the dual method the
grids $x \cdot g_j + \gamma_j \in \mathbb Z$ take integer vectors $g_j$: the $e_j$ with
their irrational ratios made rational, scaled along each axis. $\tau \to F_{k+1}/F_k$
(Fibonacci numbers) in the components $2F_k\,(1, \frac{\tau - 1}2, -\frac\tau2,
-\frac\tau2, \frac{\tau - 1}2)$ and $F_{k+1}\,(0, 1, \tau^{-1}, -\tau^{-1}, -1)$ of the
pentagrid (each summing to 0, which keeps the index $\sum_j K_j \in \{1, 2, 3, 4\}$);
$\sqrt2 \to H_k/P_k$ (Pell numbers, $\lambda^k = H_k + P_k\sqrt2$, so that $\lambda \to
P_{k+1}/P_k$) in $H_k\,(1, \frac1{\sqrt2}, 0, -\frac1{\sqrt2})$ and $H_k\,(0,
\frac1{\sqrt2}, 1, \frac1{\sqrt2})$; $\tau \to F_{k+1}/F_k$ in the axes $F_k\,(\pm 1,
\tau, 0)$ and their cyclic permutations, the cubic approximants 1/1, 2/1, 3/2, 5/3...
of the icosahedral tiling. The grid then has the period 1 along each axis, column $a$ of
the $g_j$ being that period in $\mathbb Z^n$, and its dual tiling, whose cells keep the
edges $e_j$, the period $\sum_j g_{ja} e_j$ along axis $a$: rectangles of
$\sqrt5\,\tau^k \times 2\sin 72°\,\tau^k$ edges (Penrose; $15.3 \times 13.0$ for $k =
4$), squares of side $\lambda^k$ (Ammann–Beenker) and cubes of side
$2\tau^{k+1}/\sqrt{2 + \tau}$ (2.753, 4.454, 7.207 and 11.66 edges from 1/1 to 5/3).
The cells of edges $e_r, e_s$ ($e_t$) number $|\det(g_r, g_s)|$ ($|\det(g_r, g_s, g_t)|$)
per period: $2L_{2k+1}$ thick and $2L_{2k}$ thin rhombi (Lucas numbers: 8 and 6 for $k =
1$, 152 and 94 for $k = 4$), $H_{2k}$ squares and $2P_{2k}$ rhombi (3 and 4, then 17 and
24), $4F_{3k+2}$ prolate and $4F_{3k+1}$ oblate rhombohedra (20 and 12 in the 1/1, 356
and 220 in the 3/2): ratios that tend to $\tau$, $\sqrt2$ and $\tau$, their errors
divided by about $\tau^4$, $\lambda^4$ and $\tau^6$ per order. The cells cover the
period, $\det \sum_j e_j g_j^{\mathsf T} = \sum_{r<s} \det(g_r, g_s) \det(e_r, e_s)$,
when every term has the same sign: the grids keep the orientations of their tiles (for
every order up to 6 along each axis; others would be refused). The intersections in the
box of grid periods give the cells, and their corners, vectors of $\mathbb Z^n$, are
reduced modulo the periods $B$ in exact integers, $K - Bc$ with $c = \lfloor
\mathrm{adj}(B_I) K_I / \det B_I \rfloor$ for a minor $B_I$ of the periods: the vertices
of the torus, numbered without tolerance (the number of cells of each family checked
against its determinant). The box holds the nearest whole number of periods along each
axis (refused under half a period), fitted to it by an affine scaling like the unit
cells of the periodic tilings: the tiles keep their shapes when the box is a multiple of
the period (`approximant_period`), and are affine images otherwise, whose shared edges
and faces give the fluxes of the Laplacian. The mean area or volume of the tiles is
$h^2$ ($h^3$) in the limit (within 2.1 % for $k = 1$). Measured:

* the tiles: every cell has edges $\pm e_j$ and the area or volume of one of the tiles
  ($10^{-12}$), they fill the box ($10^{-12}$), and random points (3,000) lie in exactly
  one cell, the one the point location finds (nearest images of the cells);
* periodicity: every edge (face) is shared by two cells, 4 (6) face neighbours each, with
  pairs across every face of the box; the tiling translated by a period is itself (its
  centres within $10^{-9}$, the same tiles in the same orientations), and the rasterized
  cells continue across the faces of the box (no seam);
* Euler's relation on the torus: $V - E + F = 0$ ($V = F$, $E = 2F$) and $V - E + F - C =
  0$ with exactly $V = C$ and $E = F = 3C$ (1/1 and 2/1 in 2 × 2 × 2 periods, 3/2 and 5/3
  in one: 256, 1,088, 576 and 2,440 cells), the densities of the icosahedral tiling;
* tori too small for their cells are refused, with their remedy (a larger box, i.e. more
  periods, or a higher order): a cell meeting its own image (a vertex twice among its
  corners), two cells meeting through several images (the vertices they share, counted
  before the adjacency is deduplicated, not those of a single common vertex, side, edge
  or face, so that their neighbourhoods would be wrong), or a face shared through another
  image than the nearest one, which the fluxes take. Measured over the orders 1 and 2
  along each axis and up to three periods: refused exactly when the neighbourhoods would
  be wrong, for a single period along an axis of order 1 (Ammann–Beenker; Penrose
  rhombi of orders (1, 1) with one period along $x$, or (2, 1) with one along $y$: 5 face
  neighbours for some rhombi) and for one period along an axis of the cubic approximants
  1/1 and 2/1 (the 2/1 has its 6 face neighbours per cell, but 46 pairs of cells share
  two vertices through two images, which would be taken for an edge: 29 edge
  neighbours). Two periods along every axis (any order), the orders 2 and above along
  both axes of the planar tilings and the cubic approximants 3/2 and 5/3 with one period
  pass, their face and edge neighbourhoods those of the shared sides, edges and faces;
* vertex stars: Ammann–Beenker approximants have the six stars and no other at every
  order (its undecorated stars do not force aperiodicity), at frequencies within 2.9 %,
  0.087 %, $2.6\cdot10^{-5}$ and $7.5\cdot10^{-7}$ of the window's at orders 3 to 6;
  Penrose approximants have de Bruijn's eight stars and exactly 8 vertices of other stars
  per period (the defects of the phason strain: 3.3 % of the vertices at order 4, 0.47 %
  at 6, 0.026 % at 9), the eight at frequencies within 7–20 % at order 4, 1–3 % at order
  6 and 0.15–0.3 % at order 8 (three offsets); in the cubic approximants of the
  icosahedral tiling every vertex has its star ($V = C$) and the mean coordination is
  exactly 6; the 24 stars come at frequencies within 0.012–0.019 (3/2, 576 cells),
  0.0025–0.0033 (5/3), 0.001 (8/5) and 0.0002–0.0006 (13/8, 43,784 cells) of the
  window's, beside vertices of other stars (the phason strain): 3.3 % at 3/2, 0.2–0.4 %
  at 5/3 and 8/5, 0.05–0.1 % at 13/8 (two offsets);
* the models: the automata, `activator_inhibitor` and `reaction_diffusion` run on
  approximants in periodic boxes (planar tilings, prisms, rhombohedra; windows of larger
  approximants on non-periodic domains), and `TilingField`s rebuild them from their
  specification; Gray–Scott on two periods of the order-4 Penrose approximant (34.0 ×
  28.9 cell sizes, volume fraction 0.30) through the FFT solver gives the apparent bulk
  modulus 1.884, between the Hashin–Shtrikman bounds 1.001 and 3.212 (phases of Young's
  moduli 1 and 20), its energy equal within $2\cdot10^{-13}$, in 47 iterations.

Built in 0.11 s: the order-9 Penrose approximant (30,254 tiles, 188.6 × 160.4 cell
sizes); 0.20 s: the order-6 Ammann–Beenker one (47,321); 0.56 s: the cubic approximant
13/8 (43,784 rhombohedra, a cube of 35.2 cell sizes).

**Reaction–diffusion** (Gray–Scott; Pearson 1993):
$\partial_t u = D_u \Delta u - u v^2 + F(1-u)$,
$\partial_t v = D_v \Delta v + u v^2 - (F + k) v$, explicit Euler steps of unit time on
unit cells (7-point Laplacian), stable for $D \le 1/(2d)$. Presets (with
$D_u = 0.16$, $D_v = 0.08$): spots $(F, k) = (0.030, 0.062)$, worms
$(0.046, 0.065)$, labyrinth $(0.037, 0.060)$, holes $(0.039, 0.058)$; their period is
about 12 cells. For these rates $F < 4(F + k)^2$ except for holes: the uniform state
$(1, 0)$ is the only homogeneous steady state, the patterns are localized structures,
and lattices narrower than about two periods let them die (the model then draws new
initial conditions).

*On tilings* (`lattice`; `gray_scott_tiling`) the Laplacian is that of finite volumes
with two-point fluxes (Eymard et al. 2000):
$(\Delta u)_i = V_i^{-1} \sum_j (A_{ij}/d_{ij})(u_j - u_i)$ over the cells $j$ sharing
with $i$ a face of length or area $A_{ij}$, their centres $d_{ij}$ apart, $V_i$ the area
or volume of $i$, all in cell sizes so that $D$ keeps its units (`Tiling.face_measures`,
`Tiling.diffusion_weights`). The faces: the edges of the polygons, times the layer height
on the sides of prisms, the cells' areas on their bases; in periodic tilings, affine
images $S$ of Voronoi tilings, $A\,|\det S|\,|S^{-1} n|$ (Nanson); every edge of rhombi
has the length $\ell$, every face of rhombohedra the area $(2/\sqrt5)\,\ell^2$; the free
edges of patches have no flux. Measured:

* on the square tiling, the scheme is the grid's 5- or 7-point scheme: the fields agree
  within $2.5\cdot10^{-14}$ over 4,000 steps in 2D and 3D, the patterns cell for cell;
* on Voronoi tilings (the offsets of the centres normal to the faces) fitted to their
  box, the pyramids on the faces fill the cells ($\sum_j A_{ij} d_{ij}/2 = d\,V_i$ to
  $10^{-12}$: squares, hexagons, triangles, prisms, BCC, FCC), and the Laplacian of
  $\cos kx$ is $-k^2$ within 1 % at $k = 0.26$ per cell size;
* on rhombi and rhombohedra the offsets of the centres are not normal to the faces, and
  the flux of a linear field is not exact (its energy 6.5–7.4 % too high on Penrose and
  Ammann–Beenker tiles, 13.5–14.3 % on rhombohedra), but the graph relaxes it: its
  homogenized diffusivity (the discrete Laplace equation with $u = x$ on the cells near
  the edge of the patch, the energy of the inner faces) is that of the plane within
  0.5–1.3 % (Penrose, Ammann–Beenker, 80 × 80) and 1–2 % (rhombohedra, $30^3$).

The steps of unit time are split into $\lceil D \max_i (\sum_j w_{ij}/V_i) \rceil$ explicit
substeps (`stable_substeps`: the eigenvalues of the Laplacian lie within twice that rate,
Gershgorin), one on squares, hexagons, triangles, Ammann–Beenker tiles and BCC and FCC
cells for $D_u = 0.16$, two on Penrose rhombi, triangular prisms and rhombohedra; the
initial blobs are the highest values of a white noise smoothed by the heat equation (a
kernel of standard deviation `seed_size`), and with `volume_fraction` the threshold keeps
the cells of highest activator up to that fraction of the window's volume (0.299 measured
for 0.3 on Penrose rhombi). Wavelengths of the patterns (the centroid of the radial power
spectrum about its peak; 128 × 128 cell sizes, 6,000 steps, two seeds): labyrinths 11.72
cells on the grid, 11.63 on hexagons, 11.68 on triangles, 11.86 on Penrose rhombi, 11.68
on Ammann–Beenker tiles; spots 11.45, 11.22, 11.41, 12.38 and 11.92. The periodic
tilings agree with the grid within 2 %, labyrinths on quasi-periodic tilings within
1.2 %; spots are 4–8 % wider there, localized structures whose spacing depends on their
replication, sensitive to the irregular cells, more than on the diffusivity.

**Lattice microstructures** (`LatticeField`). A cell-wise realization is exact on its
own lattice. Elsewhere, its level set is the trilinear interpolation of
$(\tfrac12 - \chi)\,h\,\max(1, \sqrt{2\pi}\sigma)$ ($\chi$ the indicator, optionally
smoothed over $\sigma$ cells), or of $\tau - f$ for structures with a continuous field
$f$ thresholded at $\tau$ (concentration, arrival time): about the signed distance to
the interface, which MMG meshes conformingly.
