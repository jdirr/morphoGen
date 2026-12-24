# 63. Extended finite elements of level sets (`homogenization.xfem`)

A two-phase morphology is given by its level set `φ` at the nodes of a regular grid of
the periodic box (`LevelSetSample`; negative in the phase 1). Each cell is cut into six
linear tetrahedra (the Kuhn triangulation, whose faces match across the cells and the
periods), in which `φ` is linear: the interface is a plane within each element.
Following Moës, Cloirec, Cartraud & Remacle (2003), the displacement (or the potential
of a transport problem) is enriched in the elements that an interface between two
materials cuts,

    u(x) = Σ_i N_i(x) u_i + Σ_j N_j(x) ψ(x) a_j,    ψ(x) = Σ_i N_i(x) |φ_i| − |Σ_i N_i(x) φ_i|,

the ridge `ψ` continuous, with a kink on the interface — the jump of the normal strain
that the continuity of the tractions asks for — and zero in the elements that the
interface does not cut: no blending elements. A cut element is integrated on the
sub-tetrahedra of its two sides (a tetrahedron and a prism, or two prisms, that the
plane makes of it, each prism cut into three tetrahedra), each with its material and
four Gauss points, which integrate the stiffness exactly. Where one side is a void or an inert phase, the element
is not enriched and only its solid part is integrated (Sukumar et al. 2001); the nodes
without solid around them are left out. A node of the void has unknowns of its own for each
part of the solid that the elements around it hold: two of its neighbours in the solid are of
the same part when edges of these elements lead from one to the other through the solid. A
void of less than two cells would otherwise hold its two sides together by the nodes that lie
in it. A wall or a strut of about one cell has as few nodes, and leaves several parts beside a
node too: they are joined where the level set, negative in the solid, is convex. All the parts
around the node $i$ are when $\sum_v (\varphi_{i+v} - \varphi_i) \ge 0$ over its 26 neighbours;
two neighbours $a$ and $b$, ends of a diagonal of a face or of a cell, are when the second
difference at the middle of this diagonal, $\sum_c (\varphi_{3c - a - b} - \varphi_c)$ over the
corners $c$ of this face or cell, is not negative. A convex body is so never cut, however thin
and in any direction, and the nodes that lie in a void between two planes do not hold its sides
together where the walls beside it are thicker than the longest edges of the tetrahedra, 1.73
cells. These edges may: a void between such walls opens in any direction when it is wider than
them, and a thinner one where none of them has its two ends in the solid on either side, as from
one cell between plates normal to an axis (oblique to the grid, a void of one cell can leave half
and more of the conductivity across it). Across a void of 1.74 to 2.1 cells between thinner walls,
one sample in seven still conducts, 0.5 % of what the full solid does at most. Where walls and voids
of a cell or two meet, the grid does not tell them apart, and the same rule decides: a thin strut at
its joint, and grains or rods of a few cells, whose gap widens on either side as a neck does. Grains
that are neighbours along a diagonal of the cells are still joined in some positions at gaps of 2 to
2.8 cells (2.4 when they are thicker than 3 cells), in none at 2.9.
The level set is moved away from the nodes it passes closer to than `snap` times the edge of
the cells, which bounds the conditioning.
The unknowns are the periodic fluctuations, standard and enriched, on the torus of the
grid, with the macroscopic gradient as in §25; loading paths follow the nonlinear
behaviours on the same discretization, the integration points of the cut elements those
of their sub-tetrahedra, each with the behaviour of its side. In finite strains
(`kinematics="finite"`) the formulation is the total Lagrangian one of §33: the level set
cuts the elements of the reference configuration, whose enrichment functions do not
change; the measures of the points are the displacement gradients `H_iJ = Σ_a u_ai
∂N_a/∂X_J` of the standard and enriched functions plus the upper triangular macroscopic
gradient, their conjugates the first Piola–Kirchhoff stresses, the tangent `∫ ∇N · A ·
∇N`.

A plane interface of any orientation is represented exactly; curved ones to second
order in the size of the cells. Linear tetrahedra lock under isochoric plastic flow: for
plasticity prefer quadratic conforming meshes or the voxels of the FFT solver (B-bar).

Checked: layers oblique to the grid against the exact laminate to round-off (1e-14),
elastic and thermal, where voxels of the same grid err by percents; spheres of contrast
10, whose bulk modulus on 8³ cells is closer to the converged value than those of 32³ to
64³ voxels; a spherical void, convergent at second order (the trilinear voxels have a
smaller constant there: the gain of the cut elements is for interfaces between
materials); plates and spheres one node of the void apart, which bear nothing across it, and a
slit of 0.07 across half of the cell, whose modulus $E_3$ on 16³ cells is 0.74 for 0.69 by 32³
voxels (0.94 with its sides held together); the parts of the solid around each node, and the
strains that nothing holds, of 6,400 random level sets of up to 4³ cells against a search and
the null space of the dense operator; 3,000 convex bodies (walls, struts, plates, grains, 0.2
to 3 cells thick, in random directions) in one piece, and the voids of these shapes open; a
wall of 1.2 cells oblique to the grid, which conducts 0.23 along itself for 0.27, and
gyroids, Kelvin and octet lattices of thin walls and struts, on 10 and 12 cells for 32;
loading paths of a damaging inclusion against the voxels;
in finite
strains, a rubber on both sides of interfaces oblique to the grid against its material
point in tension to a stretch of 1.5 and in simple shear (1e-8), and two rubbers in
layers stretched across them to 1.5, their sides held, against the stretches of the
layers that give the same nominal stress (1e-8: the tolerance of the iterations).
