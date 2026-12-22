# 256. STIT tessellations: cells divided until time 1, Poisson polyhedra not face to face (`models.stit`, `kernels.stit`)

The STIT tessellations of Nagel & Weiss (2005), the tessellations stable under iteration, are
made in a window by dividing its cells (Jeulin 2021, §7.9, construction ii, p. 254).

**Construction.**
- Each cell `C`, born at a time `β`, lives an exponential time of rate `Λ([C])`, the measure
  of the planes that hit it.
- It is then cut in two by a plane drawn from that measure, which starts the lives of its two
  halves.
- The cells alive at time 1 are the tessellation.

With the measure of planes `γ dr φ(du)` (`φ` the law of the unit normals, `r` the offset),
Theorem 7.6, (7.41)–(7.42), p. 253, gives

$$\Lambda([C]) = \gamma\,E_\varphi\,w_u(C) = \gamma\,\bar b(C)\ \text{(isotropic)},\qquad
\bar b(C) = \frac{1}{4\pi}\sum_e l_e(\pi-\alpha_e),$$

`w_u` being the width of `C` along `u` and `b̄` its mean width (§240). The plane that divides
`C` has:
- a normal of law `φ(du) w_u(C)/E_φ w_u(C)`, drawn by rejection against twice the radius of
  `C`, or exactly when the law is discrete (the axes);
- an offset uniform over the projection of `C` on that normal.

The STIT of the window is the STIT of space seen through it (Nagel & Weiss 2005; Mecke, Nagel
& Weiss 2008), so a realization needs no margin. `γ` is its surface density `S_V`. A STIT
cannot wrap around a periodic box.

**What it shares with Poisson planes** of the same `γ` and `φ` (Theorem 7.7, p. 254; §8.6, p.
267):
- every cell is a Poisson polyhedron, and the typical cell is that of Poisson planes (Nagel &
  Weiss 2003, 2005): 6 faces, 12 edges and 8 vertices on average, the mean volume `6/(γ³ζ₃)`,
  area `12/(γ²ζ₃)` and mean width `3ζ₂/(2γζ₃)` (`48/πγ³`, `96/πγ²`, `3/γ` isotropic: (7.31),
  p. 247, with `γ = 2πλ₃`), where `ζ₂ = E|u₁×u₂|` and `ζ₃ = E|det(u₁,u₂,u₃)|` (`π/4`, `π/8`);
- a line meets the faces at the points of a Poisson process of intensity `λ(v) = γE_φ|u·v|`;
- a convex set lies in one cell with the probability `Q(K) = exp(−γE_φ w_u(K))`: the first
  division of `K` comes at the rate `Λ([K])`;
- hence the mosaic has the covariance `p² + pq exp(−λ(h)|h|)`, the central second- and
  third-order functions (8.24)–(8.25) (p. 266) and the laws of the sup and inf over segments
  (8.28)–(8.29) (p. 267);
- a box meets as many cells on average as Poisson planes give (`expected_cells`).

Moments of order four and more differ (p. 267–268). The Euler characteristics of the phases are
not given, since the cells are not face to face.

**What differs: the arrangement** (Nagel & Weiss 2008, Eqs 5–10, any `φ`). A face of a cell is
divided among several cells beyond it.

$$N_0 = S_V^3\zeta_3,\quad N_1 = 2S_V^3\zeta_3,\quad N_2 = \tfrac{7}{6}S_V^3\zeta_3,\quad
N_3 = \tfrac{1}{6}S_V^3\zeta_3,\quad L_V = S_V^2\zeta_2 .$$

Here `N0` counts the nodes (six times as many as Poisson planes), `N1` the edges, `N2` the
faces of the tessellation (each the contact of two cells), `N3` the cells (as many as Poisson
planes), and `L_V` the edge length (twice). Further:
- on the boundary of the typical cell lie 24 nodes, 36 edges and 14 faces (8, 12 and 6 for
  Poisson planes);
- a face has `36/7` edges and the mean area `6/(7S_V²ζ₃)`;
- an edge has the mean length `ζ₂/(2S_Vζ₃)`;
- 4 edges, 6 faces and 4 cells meet at a node.

The nodes are the vertices of the cells and the crossings of the traces that the cells on the
two sides of a face leave on it (their Appendix, case (c)): 4 and 2 per cell.

In the plane (Nagel & Weiss 2008; their corrigendum of 2015 for the edge), with `L_A` the
edge length and `ζ = E|sin∠(u₁,u₂)|` (`2/π` isotropic):
- `N0 = L_A²ζ` nodes, all T-shaped;
- `N2 = L_A²ζ/2` cells;
- a cell has 6 nodes and edges on its boundary for 4 corners;
- the typical edge is `2/3` as long as that of Poisson lines.

Normals in a plane give prisms over a planar STIT.

**Realizations.** The divisions make a binary tree:
- each internal node is a plane, and each leaf is a cell with a random 64-bit key that draws
  its phase;
- a point descends the tree to its cell;
- the cells are convex polyhedra kept exactly (their vertices and the planes active at each).
  This gives their statistics, the faces shared by neighbours (`contacts`), the nodes
  (`nodes`, `incidences`), and exact plane sections.

The implicit function of a phase at a point looks across the planes of the point's ancestors
within a band: the point mirrored just beyond the foot of each plane falls in a cell whose
phase says what lies across. Its signs are exact everywhere. Walls of a phase along the faces
(cracks; `boundary_thickness` `t`) leave a point free with the probability `exp(−γt)`.

**Checked** (`tests/test_random_tessellations.py`, `examples/random_tessellations.py`):
- the cutting of polyhedra: volumes add up, the mean width equals the mean of the widths, and
  `E = V + F − 2`;
- the mean values against Mecke's relations;
- the typical cells: 6 faces, 12 edges, 8 vertices;
- two points in one cell: `exp(−S h/2)` within 0.03 over 40 boxes;
- the cells of a box over 60 realizations;
- the walls;
- 6 neighbours per cell in the plane;
- boxes for the axes;
- the arrangement over 555 cells (slow): 5.88 nodes (6), 6.90 faces (7), 13.80 neighbours
  (14), 23.53 boundary nodes (24) per cell, 4.000 cells per node (4), `S_V` 1.945 (2), face
  area 0.523 (0.546), and mean width 1.438 (1.5).
