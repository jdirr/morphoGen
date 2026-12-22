# 122. Periodic plates: their stiffness of Kirchhoff and Love (`homogenization.plates`)

**The cell.** A plate periodic in its plane — a sandwich panel over a honeycomb core, a
laminate, a plate with holes through it, a pattern of one material on a layer of another, a
lattice cut by the faces of its plate — has for its cell the box of one period of its plane
through its whole thickness $h$, its faces along $z$ free. Under the membrane strains
$E_{\alpha\beta}$ and the curvatures $K_{\alpha\beta}$ of its reference plane $z = z_r$ (its
middle, unless given), its displacement is

$$u_\alpha = \big(E_{\alpha\beta} + (z - z_r) K_{\alpha\beta}\big)\,x_\beta + w_\alpha, \qquad
u_3 = -\tfrac12 K_{\alpha\beta}\,x_\alpha x_\beta + w_3,$$

the fluctuation $w$ periodic along $x$ and $y$ only. The strain of the first part is
$E + (z - z_r) K$ in the plane and nothing across it, that of Kirchhoff and Love; the
fluctuation gives the plate the strains across it that its structure lets it take, its
faces free (Caillerie 1984; Kohn & Vogelius 1984; Lewiński & Telega 2000). Its resultants
per unit area, $N_{\alpha\beta} = h\langle\sigma_{\alpha\beta}\rangle$ and
$M_{\alpha\beta} = h\langle (z - z_r)\,\sigma_{\alpha\beta}\rangle$ (the means over the cell,
its pores included), follow them linearly,

$$\begin{pmatrix} N \\ M \end{pmatrix} = \begin{pmatrix} A & B \\ B^T & D \end{pmatrix}
\begin{pmatrix} E \\ K \end{pmatrix},$$

in the notation of laminates (11, 22, 12, the engineering shears $2E_{12}$ and $2K_{12}$):
symmetric and positive, $B$ zero for a cell symmetric about its reference plane, symmetric
for a laminate, any matrix for other cells. A change of temperature $\Delta T$ adds the
thermal resultants $\Delta T\,(N^T, M^T)$, and the free plate stretches and bends by
$-\Delta T\,[ABD]^{-1}(N^T, M^T)$. The reference plane moved by $s$ moves the stiffness as
the theorem of parallel axes has it: $A' = A$, $B' = B - sA$, $D' = D - 2sB + s^2 A$.

**The elements.** The strains of the six unit generalized strains, those of Kirchhoff and
Love, $e_j = E_j + (z - z_r) K_j$ in the plane, are taken at the points of integration, not
interpolated from the displacements above: their energies $G_{ij} = \int_Y e_i : C : e_j$,
the nodal forces $f_j = \int_Y B^T C\, e_j$ that the fluctuations balance, $K w_j = -f_j$,
periodic along $x$ and $y$ only (the periodic conditions of §11, `periodic_map(mesh,
axes=(0, 1))`, the nodes of the faces along $z$ tied to none of the other face), and

$$[ABD]_{ij} = \big(G_{ij} + f_i\cdot w_j + w_i\cdot f_j + w_i\cdot K w_j\big)/|\omega|$$

($K$ the stiffness of the mesh, $|\omega|$ the area of the cell), by a rule exact to degree
3. Exact on 4-node tetrahedra as on 10-node ones: the displacements of the curvatures,
quadratic, are not held by linear elements, whose interpolation of them adds transverse
shears that the fluctuations cannot remove — on 2 × 2 × 2 boxes of linear tetrahedra, $D$
two to four times too stiff —; on straight 10-node tetrahedra, which hold them, the two are
the same to round-off. The thermal resultants are the work of the stress of a unit change
of temperature on the strains of the unit states, $-(w_j\cdot f^T + \int_Y e_j : C :
\alpha)/|\omega|$ ($f^T$ the forces of the expansions): Levin's relation for plates (§26),
without another solution; those of a unit content of an absorbed species likewise, from the
swelling of the materials that swell (`swelling_resultants`, `swelling_strains`,
`swelling_curvatures`): the hygromorphs of §40, with patterned layers. The translations of
the fluctuations are held at one node where the material of the cell is one piece (no
shift of the diagonal); `unit_displacements()` gives the displacements above plus the
fluctuations (`fluctuations()`), for display. Under `integration="bbar"` (10-node
tetrahedra, the volume change of each as its mean, §77) the loads are those of the
displacements at the nodes, consistent with that matrix. A plate the same along $x$ (or
$y$), the cell extruded from a mesh of its section — the 2-D structure genomes of OpenSG
(§307) —, has its nodes of each line along that axis tied (`prismatic=0`): its fluctuations
are then those of the 3- or 6-node triangles exactly, whatever the width and the layers of
the extrusion (untied, 10-node tetrahedra have more freedom across the layer, $D$ within
4.4·10⁻⁴ of the triangles' on a layer 0.4 wide over a section of 1 × 0.5). A plate of
homogeneous layers has a fluctuation along $z$ only, quadratic in each layer: on a mesh whose
faces follow the layers its ten-node tetrahedra give the stiffness of the classical theory of
laminates, $A = \sum_k Q_k (z_k - z_{k-1})$, $B$ and $D$ the moments of the reduced
stiffnesses $Q_k = C_{pp} - C_{pn} C_{nn}^{-1} C_{np}$ of its layers ($p$: 11, 22, 12; $n$:
33, 23, 31), to round-off. The cell of a plate over a mesh of its plane (`plate_cell`): the
prisms over its triangles between levels along $z$ (`TriMesh.extruded(heights=...)`), each
layer of the phases of the plane or of one phase — the skins of a sandwich over the cells
of its core (the lumens meshed with the walls, so that the skins cover them), the layers of
a laminate —, the faces of all the layers following each other. In a run, `mesh.plate`
gives its layers from the lower face of the box (`thickness`, `divisions`: the layers of
elements across it, `phase`: one for the whole layer), `homogenization.properties` the
property `plate_stiffness`, under periodic conditions; a mesh of the box in space
(`mesh.plane: false`) is the cell of a plate of its thickness. The results are named as
those of laminates: `A11`, `A12`, `A16`, `A22`, `A26`, `A66`, the nine of `B`, those of
`D`, the moduli `membrane_E1`... and `bending_E1`... of the homogeneous plates of the same
compliances, the thermal resultants `NT1`... and `MT1`..., the membrane strains `alpha1`...
and the curvatures `kappa1`... of the free plate per kelvin (`swelling_beta1`... and
`swelling_kappa1`... per unit content), each an RVE property of the ensemble studies
(`plate_stiffness.A11`...: the windows of a plate of a fixed thickness, their volumes
the areas of their squares, the statistics in dimension 2). The stiffness is that of
Kirchhoff and Love: of plates thin compared to the wavelengths of their loads, rigid in
transverse shear; their transverse shear — that of the core of a thick sandwich — is that
of the bending gradient (§123), and the shears of a honeycomb along its prisms are those of
§119.

**Checked** (`tests/test_plates.py`). A homogeneous plate of thickness 0.8, its nodes moved
at random: $A = hQ$ on linear and ten-node tetrahedra and $D = h^3 Q / 12$ on the latter to
round-off (its contraction across it is quadratic in $z$), its moduli those of its
material; the linear tetrahedra hold its contraction across it piecewise linearly: $E_1$ in
bending 2.05, 0.44 and 0.105 % stiff with 2, 4 and 8 layers across (the square of their
thickness), $G_{12}$ exact (a twist contracts nothing). A plate of a material that couples
its strains in the plane to no stress across it (orthotropic, $C_{13} = C_{23} = 0$, its
fluctuations zero) on 2 × 2 × 2 boxes of 4-node tetrahedra moved at random: $A$, $B$, $D$
and its local stresses those of the theory to round-off, the displacements of the
curvatures interpolated at the nodes two to four times stiffer. A cell of two phases on
10-node tetrahedra: its stiffness and its thermal resultants those of the displacements
interpolated at the nodes to round-off. A section of two phases extruded along $x$, its
lines tied: its stiffness, transverse shear and thermal resultants the same for a layer
0.05 wide and for three layers 0.4 wide, to 10⁻¹², on 3- and 6-node triangles.
Bimetals on meshes whose nodes are moved in their plane: layers of 0.4 of moduli 10 and 30,
expanding by 10⁻⁵ and 3·10⁻⁵ per kelvin, of Poisson's ratios 0.3 and 0.3, or 0.2 and 0.4,
have the stiffness and the thermal resultants of the theory of laminates to round-off, and
with equal ratios the curvature of Timoshenko's bimetallic strip (1925),
$6\,\Delta\alpha\,(1+m)^2 / \big(h\,(3(1+m)^2 + (1+mn)(m^2 + 1/(mn)))\big)$ = 3.4615·10⁻⁵
per kelvin ($m$ the ratio of the thicknesses, $n$ that of the moduli). The unsymmetric
laminate [0/45/−30/90] of plies of carbon and epoxy turned about $z$ (the orientations of
the grains of the mesh), to 8·10⁻¹⁶: its $B$ full, stretching, bending and twisting
coupled, the free plate twisting as it cools. The hygromorph multilayers of
`coupling.plates` (§40), the theory of laminates in closed form, under a uniform
concentration — a layer that swells by 0.02 along $x$ and 0.005 along $y$ over one that does
not —: their stiffness, the strains of their bottom face and their curvatures to
round-off. Printed hygromorphs: a passive layer under a layer of stripes, one of two
swelling and five times softer (a hydrogel in a stiff polymer), curves 3.4 times more
across its stripes, along which they act in series, than along them, where the stiff
stripes hold the soft ones, and the pattern turned swaps its curvatures; of one
stiffness, the stripes curve it as their mean swelling, alike in all directions (Levin's
relation: the effective eigenstrain of a uniform stiffness is the mean of the local ones).
The template `hygromorph_bilayer` (its card in the gallery) is such a bilayer, printed: PLA
under stripes of a polymer five times softer that swells by 1 % per unit content, run as
configured (the stripes of the laminate model along $x$, the layers by `mesh.plate`): it
curls across its stripes 3.7 times more than along them (0.023 against 0.0063 per
millimetre and unit content).
A thin plate with round holes through it (the sections of long fibres, 21 %) is in plane
stress: its membrane stiffness $A/h$ is that of the solver of the plane on the same
triangles — plane stress of $(E, \nu)$ is plane strain of $(E(1+2\nu)/(1+\nu)^2,
\nu/(1+\nu))$, the same law of the plane — within 2.2·10⁻⁵, 1.1·10⁻⁵ and 7.9·10⁻⁶ for the
thicknesses 0.1, 0.05 and 0.025 of the plate. Its bending is not its membrane scaled by
$h^2/12$ (1.2 times stiffer) but that of its dual: in the plane, moments in equilibrium
are turned compatible strains ($\mathrm{div}\,\mathrm{div}\, M = \mathrm{inc}(R^T M R)$,
$R$ the quarter turn) and curvatures turned stresses in equilibrium, so that the law of
the plate $M = D_p((1-\nu)K + \nu\,\mathrm{tr}K\,I)$ becomes that of a plane of modulus
$1/D_p$ and Poisson's ratio $-\nu$, and the free edges of the holes the edges of rigid
inclusions (Milton 2002): its $D$ is the compliance of that plane turned,
$Q^{-1} S' Q'$, by the solver of the plane, within 7.3·10⁻³ and 3.6·10⁻³ for the
thicknesses 0.05 and 0.025 — the first order of the thickness, the boundary layers of
the free edges of the holes.
A random laminate meshed in space by the conforming mesher (its interfaces,
planes, exact in the level set), its stack shifted at random: the stiffness of the theory
of laminates to 2·10⁻¹⁵, $B$ nonzero, the free plate curving; run as configured, meshed
in space, its row isotropic in its plane. The bottom face as the reference plane, by the
theorem of parallel axes to round-off. A plate of one material with holes through it
expands freely by its expansion and does not curve, its stresses zero (the theorem of
uniform thermal strains, §60). A sandwich panel run as configured, skins of aluminium 0.05
thick over a hexagonal honeycomb core 1 high (walls of 0.1 in cells of 1; 82 000 nodes in
30 s): isotropic in its plane as the hexagonal symmetry of its core has it,
$A_{66} = (A_{11} - A_{12})/2$ and $D_{66}$ likewise within 10⁻⁴; $B$ only the asymmetry of
the cuts of its prisms (3·10⁻⁴ of $hA$); its membrane stiffness 1.6 times and its bending
stiffness 1.2 times those of its skins alone (1.58 and 1.22 with four layers of elements
across the core, 1.60 and 1.23 with two): the skins hold the walls of the core, which
stretch with them instead of bending; of one material with empty cells, it expands freely
by the expansion of aluminium (to 10⁻⁹, the tolerance of the solver) and does not curve.
It is the template `sandwich_plate` (its card in the gallery), which the slow tests run as
written. The cells of laminates are stacked over a rectangle of the plane (`rectangle_mesh`,
two triangles per square), their plies turned by their `orientations` (an angle about $z$,
or three Bunge angles for the tows of the composite cylinders, their fibres along their
third axis); the tutorial *Periodic plates* goes from the fibres to the laminates, the
bimetal and the panel.

**Conduction.** The same cell carries the transport phenomena of a scalar potential
(`plate_conductance`; heat by default, any other of `TRANSPORT` with `physics`). Along the
plane, its faces insulated, the gradients $g_\alpha$ of the potential give the fluxes through
a unit width, $q_\alpha = K_{\alpha\beta} g_\beta$: the sheet conductance $K$ (a conductivity
times a length), from the potentials $u_\alpha = x_\alpha + w_\alpha$, the fluctuation
periodic along the plane, $K_{\alpha\beta} = u_\alpha \cdot \mathsf{L} u_\beta / |\omega|$
($\mathsf{L}$ the matrix of the conduction of the mesh), and the mean
conductivity along the plane $K/h$. Across it, its faces at the potentials 0 and 1, the
fluctuation zero on them and periodic along the plane: the conductance per unit area
$G = u \cdot \mathsf{L} u / |\omega|$ of $u = (z - z_0)/h + w$, the conductivity across $G h$ and the
resistance $1/G$. Layers have $K = \sum k_i h_i$ and $1/G = \sum h_i/k_i$ to round-off, on
linear and ten-node tetrahedra (the potential is linear in each layer); stripes through the
plate the series of their widths across them, their parallel along them and across the
plate; rods through it — thermal vias, copper (400) in an insulating board (0.3), 21 % —
the parallel of their fractions across it to round-off (the rods invariant across the
plate, its faces isothermal), and along it the conductivity of the section by the solver of
the plane times $h$, within 10⁻⁴ (the prisms over its curved triangles cut into tetrahedra
whose inner diagonals are straight). In the runs `plate_conductance` gives `K11`, `K12`,
`K22`, `k11`... (along the plane), `G`, `k33` and `R` (across), and the tool *Plate
stiffness* of the interface its tables with the conductivities of the phases.

**Bowing.** A temperature that differs between the faces of the plate bows it: the sun on
one side of a panel, a board warmer on the side of its components. The potential of the
conductance across, less one half, is the temperature of each point per unit difference
between the faces, their mean unchanged ($T = u - \tfrac12$: $-\tfrac12$ on the lower face,
$+\tfrac12$ on the upper one, the warmer); its thermal strains $\alpha T$ load the cell of the
plate held flat, and Levin's relation gives its resultants per unit difference,
$(N^\Delta, M^\Delta)_i = -u_i\cdot f(T)/|\omega|$ ($f(T)$ the forces of the eigenstrains
$\alpha T$, integrated with the temperature at the points of the elements by the rule of
degree 3), and the free plate stretches and curves by $-[ABD]^{-1}(N^\Delta, M^\Delta)$
(`plate_bowing`). With `physics="diffusion"`, the content of an absorbed species across the
plate between a humid face and a dry one swells its phases: the cupping of a panel, a
hygromorph in a gradient. A homogeneous plate curves by $\alpha/h$ without stretching, to
round-off, whatever its conductivity; a laminate has the temperature of its layers in
series, linear in each, its drop in each as its resistance $h_i/k_i$, and the bowing of the
theory of laminates for it, to round-off, its curvatures the same about any reference
plane. The sandwich of the template, all aluminium, its cells empty: its core holds the
difference, its walls conducting through a fifth of its area (its conductance across 4.6 %
below its skins and walls in series, the heat spreading between them), and it bows as
sandwich panels do (Allen 1969), by $\alpha\,\Delta T_s/d$, $\Delta T_s$ the difference of the
mean temperatures of its skins and $d$ the distance between them, within 0.07 %,
isotropic, without stretching. In the runs `plate_bowing` gives `N1`... and `M1`... (the plate held flat), `alpha1`...
and `kappa1`... (the free plate), `G` and `thickness`, with the conductivities and the
expansions of the materials; the tool *Plate stiffness* its table when both are given.

**Permeance.** A plate with holes through it — a sieve, a filter, a membrane, a perforated
panel — passes a fluid across it: the permeance $P = Q/(A\,\Delta p)$, the flux through a
unit area for a unit drop of pressure across the plate (`plate_permeance`). The plate of the
mesh of its plane, its holes its void phases, lies between two layers of fluid (half the
longest side of the cell each, by default), stacked periodically along $z$: the creeping
flow of a unit force along $z$ on the elements of Taylor and Hood (§121) gives the
permeability $k_{33}$ of the stack, whose period $H = t + 2f$ loses all its pressure across
the plate — the flow uniform away from it, the disturbance of the holes decaying as
$e^{-2\pi z/L}$ —, so that $P = k_{33}/(\mu H)$. The flow is singular at the edges of the
holes, where the faces of the plate meet their walls (the corners of 270° of the fluid):
the layers of elements at the faces are as thick as the sides of the triangles at the
edges of the holes, each 1.5 times thicker than the one before away from them, across the
plate up to the size of the triangles in the holes, and across the fluid. A single round
hole of radius $r$ in a thin plate passes $Q = \Delta p\, r^3/(3\mu)$ (Sampson 1891); through
a plate $t$ thick, its tube adds the resistance of Poiseuille in series,
$\Delta p = \mu Q\,(3/r^3 + 8t/(\pi r^4))$, which Dagan, Weinbaum and Pfeffer (1982) found
close to their exact series: an axisymmetric computation of the flow through one hole
(Taylor and Hood on triangles graded toward its edges, the half-spaces truncated at 30
radii) gives Sampson's 3 to 10⁻⁴ for thin plates, the total end correction 2.954 of long
tubes, and a resistance 0.45 to 0.9 % below that sum for $t/r$ between 0.13 and 2. A hole
of 0.15 in a periodic square of 1 (7 % open): the permeance 0.9 % above that sum for a
plate 0.02 thick, 2.9, 2.1 and 1.0 % above it for 0.1, 0.3 and 1 (2/3 to 6.7 radii), with
the triangles of a plane meshed at 0.1 (40 000 unknowns, 3 s each, the flow along $z$ alone); of the array, the
holes drawing a little more than one alone, and of the singular edges, which a plane refined
at them brings closer (1.6 % above the sum at $t/r = 2/3$ with bands of 0.02 about the edge:
0.7 % above the single hole). The permeance is computed on the cell of the plate, as its
stiffness: the cell gives back the mesh of its plane (`plate_plane`: the lower faces of the
elements of its first layer of the phases of the plane) and its layers, the phases of the
triangles in each read from its elements: screens and gaps of a void phase between them (a
layer without holes would stop the flow), each layer of elements finer toward the faces of
the layers. The phases of a layer of a cell may map those of the plane (`plate_cell`:
`{plane phase: phase}`, or the phases of its triangles): the cells of a core filled in a
layer, screens whose holes are staggered. Two screens 0.02 thick a gap of 1 apart, wider
than the holes are apart, are in series, each of its own resistance (within 10⁻⁵ for
aligned holes); the disturbances of their holes decay across the gap as $e^{-2\pi g/L}$, in
phase for aligned holes and out of phase for staggered ones (the hole of one at the corner
of the cell of the other): half as far, +3 % against −4 % of the sum. Facing each other
with no gap, aligned, they are one plate 0.04 thick, to round-off; staggered and 0.02 apart,
the fluid runs along the gap from the holes of one to those of the other, 240 times the
resistance of one screen and 200 times that of aligned ones (Hele-Shaw's flow in the gap).
In the
runs `plate_permeance` gives `permeance` (for a unit viscosity), `resistance` ($1/(\mu P)$,
of the plate whatever the fluid), `open_area` and `thickness` (`mesh.plate`, the holes the
void phases), and the tool *Plate stiffness* of the interface its table. An ensemble study
of a random sieve — holes of 0.2 through a plate 0.1 thick, 15 % open, many across the
periodic sides of its windows of 2 and 3 — gives its statistics by the areas of the
windows, the permeance 9 % above the sum of its holes alone (the holes of the array drawing
more, as the lattice of the inertance below shows for the potential flow).

**Inertance.** Sound drives the fluid of the holes back and forth; once the viscous layers
are thin against the holes, its flow is potential, the velocity the gradient of a harmonic
potential whose flux is zero through the walls: the conduction of the fluid between
insulating walls, on the same stack (`plate_inertance`). With $k_{33}$ the conductivity of
the stack for a unit one of the fluid, the length $\ell = H/k_{33} - 2f$ is that of the
column of fluid at the mean velocity across the plate of the same kinetic energy: a fluid
of density $\rho_0$ moves the mass $\rho_0 \ell$ per unit area, the reactance $\omega \rho_0
\ell$ of the transfer impedance of a perforated panel. Its reciprocal is Rayleigh's
conductivity of the openings per unit area ($2r$ for a round hole in a thin plate), the
tortuosity of the plate as a layer of an equivalent fluid $\alpha_\infty = \varphi\ell/t$,
and the end correction $(\varphi\ell - t)/2$ the length a straight hole gains at each end.
A grating of slits a quarter of the period $L$ wide in a thin plate: the conformal map gives
$\ell = (2L/\pi)\ln(1/\sin(\pi\varphi/2))$ (the excess of the potential across a grating of
strips); the plates 0.01, 0.005 and 0.0025 thick, extrapolated as $\ell_0 + t/\varphi + a\,t\ln
t + b\,t$ (the corners of the edges of the slits), give it within 5·10⁻⁵ (2·10⁻⁴ on the
triangles of the test). Round holes of radius $r$ in a square array of period $L$, a thin
plate: each hole is a source on one side and a sink on the other, Rayleigh's $2r$ for its
own flow, and the others add the potential $Q\,S/(2\pi L)$ on each side, $S = \sum' 1/|n| =
4\zeta(1/2)\beta(1/2) = -3.9003$ the regularized sum over the square lattice, so that $\ell =
L^2/(2r) + S L/\pi + O(r^2/L)$: for $r = 0.15$, 2.092, 37 % below Rayleigh's alone; the
extrapolated plates give 2.105, 0.6 % above. Through a plate 1 thick, each end of the long
holes is that of a flanged pipe, 0.8216 $r$ (Norris and Sheng 1989), less the lattice, $S
\varphi L/(2\pi)$: 0.0794, and the stack gives 0.0798 (0.6 %). The layers of elements across
long holes grow to half their viscous length $2A/P$ (half the radius of round ones), where
the flow is that of their tubes. The flow along the plane through the core of a sandwich,
between its skins, is the permeability of its cell, a periodic mesh of its box (an empty core
between two skins is the channel of Poiseuille, $h^3/(12H)$ per unit volume, to
round-off). In the runs `plate_inertance` gives `length`,
`conductivity`, `tortuosity` and `end_correction`, with the same conditions as the
permeance, and the tool *Plate stiffness* its table with that of the permeance and, over a
cavity of air, the absorption of the plate as a panel (§68). The
template `perforated_panel` (its card in the gallery) is a micro-perforated panel of steel,
holes of 0.4 mm through 0.4 mm, 1 % open: its membrane stiffness 2.8 % below that of the
sheet (the dilute holes of plane stress, $1 - 3\varphi$), the permeance of its holes 1.8 %
above Sampson's hole and its tube in series, their inertance with ends of 0.70 radius each;
the slow tests run it as written and make of its row the panel of §68.
