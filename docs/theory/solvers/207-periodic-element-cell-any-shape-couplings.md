# 207. The periodic element of a cell of any shape, its couplings and its meshes (`homogenization.periodic_element`, `mesh.periodic`)

The periodic element of §25 and §31 adds the macroscopic strain to the unknowns of a box
meshed with matching opposite faces. `PeriodicElement` gives it to a mesh of any shape of
one cell of a lattice: a box, the parallelogram or the Voronoi cells of an oblique
lattice of the plane, the union of the whole grains of a periodic polycrystal (a
*raspberry*, §24, whose boundary follows the grain boundaries). The macroscopic gradient,
or its dual, is among the degrees of freedom of the element, in space and in the plane,
for elasticity, the transport of a potential and the strong couplings of §60.

**The lattice and the links of the nodes** (`mesh.periodic`). The periods are the rows
$a_k$ of a matrix $A$ (two vectors in the plane, three in space), and the measure of the
cell is $V = |\det A|$, its pores included. A mesh of a cell is periodic when the nodes
of its boundary come in classes of translates: with a node at $x$, its images $x + nA$
on the boundary ($n$ a row of integers) are nodes too. `periodic_links` finds the classes
from the periods alone. The coordinates $\xi = x A^{-1}$ of the nodes of the boundary in
the basis of the periods, wrapped onto the torus ($\xi - \lfloor \xi \rfloor$, scaled by
the lengths of the periods), are matched within $10^{-7}$ times the longest period by a
k-d tree with periodic boundaries. The pairs found are joined into classes (the
connected components of their graph), each tied to its node of lowest index, its
*master*, by the integers $n = \operatorname{round}(\xi_s - \xi_m)$ of each other node, a
*slave*. The nodes of an edge of a box form one class of four, its corners one class of
eight: no equation is written twice, nor in a cycle. The classes do not depend on the
basis of the lattice: $A$ and $UA$ ($U$ integer and unimodular) give the same ones, with
other integers. Refused: two distinct nodes at the same place (the faces of a crack: the
nodes of the outer boundary are then the candidates), a slave farther than ten times the
tolerance from the image of its master, and a mesh whose elements cover more than $V$
(periods that are not those of the mesh), or whose faces do not match: every node of the
boundary has a translate, but those of a porous cell that face a pore of the next one (all the
nodes of a layer that one face only of its box touches).

**The element.** With $u = E\,x + w$, $w$ periodic, the strain of an element is
$Z = E + B\,w$ ($B$ the gradients of its shape functions): besides the fluctuations of its
nodes, each element has the components of $E$ for degrees of freedom of its own, shared
by all the elements of the mesh. In the displacements of the nodes, each link is the
multi-point constraint

$$u(x_s) - u(x_m) = E\,(x_s - x_m),\qquad x_s - x_m = \textstyle\sum_k n_k\,a_k,$$

so that the unknowns are the fluctuations of the masters, which the slaves take, and the
macroscopic components. Whatever the shape of the cell, the mean of $Z$ over it is $E$:
the integrals of $w \otimes \nu$ over its boundary cancel on the translated faces, of
opposite normals. The energy $\tfrac12\int_\Omega Z \cdot L Z - \int_\Omega Z \cdot
\lambda\,\Delta T$ of the law $S = L Z - \lambda\,\Delta T$ of the elements ($\lambda = C
\alpha$ the thermal stress) is stationary for the bordered system

$$\begin{pmatrix} K_{ww} & K_{wE} \\ K_{Ew} & K_{EE} \end{pmatrix}
\begin{pmatrix} w \\ E \end{pmatrix} =
\begin{pmatrix} f_w\,\Delta T \\ V\,\bar S + f_E\,\Delta T \end{pmatrix},$$

$$K_{ww} = \int_\Omega B^T L B,\quad K_{wE} = K_{Ew}^T = \int_\Omega B^T L,\quad
K_{EE} = \int_\Omega L,\quad f_w = \int_\Omega B^T \lambda,\quad f_E = \int_\Omega \lambda,$$

whose second row says that the mean flux $\bar S = \frac1V \int_\Omega S$ (zero in the
pores) is the dual of $E$: its reactions are $V \bar S$. Each component of $E$ is
prescribed (a strain: its row is removed, its column goes to the right-hand side) or free,
its dual prescribed (a stress; zero when the loading does not name it): a uniaxial
stress, a plane strain with free stresses, a heating free of stress. The fluctuation is
defined up to a constant: one node of each piece of the mesh connected by its elements
and its links is held. A piece that touches no other cell (no link: an inclusion in a
pore) carries nothing and is left out with a warning; a node of a field that no element
carries (the displacement of a dielectric pore) is held too.

**Condensation.** $K_{ww}$ does not depend on the loading: it is factorized once (or, for
large meshes, preconditioned by the algebraic multigrid of §11, on two levels for the
10-node tetrahedra: the masters of their corners, interpolated linearly into the masters
of their mid-edge nodes), and the fluctuations of the unit
gradients and of the change of temperature, $X = K_{ww}^{-1} K_{wE}$ and $X_T =
K_{ww}^{-1} f_w$, reduce the system exactly to the effective law of the macroscopic
degrees of freedom (the static condensation of the element on its own degrees of
freedom):

$$\bar S = L^* E - \lambda^* \Delta T,\qquad L^* = \frac{K_{EE} - K_{Ew} X}{V},\qquad
\lambda^* = \frac{f_E - K_{Ew} X_T}{V},$$

with the thermal expansion $A^* = L^{*-1} \lambda^*$ (§26). Every loading is then a small
dense system on the free components $U$, the others $P$ prescribed:

$$E_U = (L^*_{UU})^{-1}\left(\bar S_U + \lambda^*_U\,\Delta T - L^*_{UP}\,E_P\right),
\qquad w = X_T\,\Delta T - X E.$$

The bordered system itself (`bordered_system`; `solve(..., bordered=True)`: its rows and
columns scaled by the square roots of their diagonals, then solved by sparse LU) gives the
same solutions to the round-off.

**In the plane** (`TriMesh`, the fields independent of $x_3$). Plane strain has the
in-plane displacements for unknowns and $E_{11}, E_{22}, E_{12}$ for macroscopic degrees
of freedom, the strains across the plane zero. Plane stress has the same unknowns and
$\sigma_{33} = \sigma_{23} = \sigma_{31} = 0$ at each point: the law of each point is
condensed on the in-plane components $a$, $L_{aa} - L_{ac} L_{cc}^{-1} L_{ca}$ and
$\lambda_a - L_{ac} L_{cc}^{-1} \lambda_c$ ($c$: the components across the plane,
recovered after the solve), and the normal flux of a potential vanishes likewise.
Generalized plane strain has the three displacements for unknowns, the anti-plane one
giving the shears 23 and 31, and the six components of $E$ (the three of a gradient) for
macroscopic degrees of freedom: a cell of columnar grains as a slice of the solid, its
$E_{33}$ free or prescribed.

**Couplings.** The fields of a coupling of §60 are solved together, their generalized
gradient $Z$ (the strain and the gradients of the potentials) and flux $S = L Z$ stacked,
each with its macroscopic components: piezoelectric ($E$ and the gradient $G$ of the
electric potential; $S$ and $D$), piezomagnetic ($E$ and $G$ of the magnetic potential;
$S$ and $B$), magnetoelectroelastic ($E$, $G$ and $H$ of the magnetic potential; $S$, $D$
and $B$), magnetoelectric ($G$, $H$; $D$, $B$) and thermoelectric ($G$ of the electric
potential, $H$ of the temperature; the current $J$ and the heat flux $Q$). The physical
fluxes are those of $S$ but for their signs: $-1$ for the potentials of the
magnetoelectric and thermoelectric laws, and $-T_0$ for the heat flux (§60); a transport
alone has $Q = -K G$. The coupled matrices are indefinite (saddle points of the electric
enthalpy) and are factorized. A loading names any of these components,
`"E11=0.01 S22=0 G3=-1e5 dT=10"`, the others free of flux.

**Loading paths** (`PeriodicElement.path`). The elastic problems follow a loading path
with the behaviours of the phases integrated at the Gauss points by the kernels of the
nonlinear solver of §31 (plasticity, viscoelasticity, damage, crystals, the bricks of
§206, MFront and learned behaviours). Newton's method solves the same bordered system with
the consistent tangents of the points, for the fluctuations and the free macroscopic
components, which are eliminated as in §31 (one solve per free component). Each tangent
is factorized; with the multigrid preconditioner (kept across the tangents of a step) the
iterations are inexact Newton ones, as in §31: the correction to the relative residual of
the forcing term (Eisenstat & Walker 1996), the fluctuations of the free components to
$10^{-4}$ from those of the previous iteration, the residuals deciding the convergence. A
step is predicted from the previous ones and corrected with a line search on the residual;
the steps are divided where Newton's method does not converge, and lengthened back. In plane
stress each point solves its strains across the plane by Newton's method on
$\sigma_{33} = \sigma_{23} = \sigma_{31} = 0$, its tangent condensed alike; a path of a
problem of the plane prescribes its in-plane components only.

**Whole cells of the plane** (`whole_cell_mesh`). The power diagram (Voronoi, Laguerre)
of germs $p_i$ of weights $w_i$ repeated by a lattice of the plane is the projection of
the lower convex hull of the points $(p_i, |p_i|^2 - w_i)$ (their regular triangulation;
Aurenhammer 1987). It is computed with the images of the germs by a reduced basis of the
lattice (Lagrange and Gauss: its first vector the shortest of the lattice, the second the
shortest independent of it), more images being added until they cover the neighbourhoods
of the cells. Each cell is taken whole around its germ: a convex polygon whose vertices
are the power centres of triangles of the hull, computed once for the triangles that are
translates of each other, so that the vertices of translated edges are translates to the
last bit; vertices that coincide (four cocircular germs) are merged on the torus. Each
edge is divided at the element size once for all its translates, and each cell is meshed
by triangles within its divided boundary (a triangular lattice of points and a
constrained Delaunay triangulation; quadratic triangles have straight sides). The cells
tile the plane by the lattice, and the edges of the boundary of their union come in
translated pairs with the same nodes, whatever the lattice. A tessellation of coplanar
germs gives its germs, weights, periods, phases, and the grains of its germs with their
orientations. In space, the whole grains of periodic tessellations are meshed as in §24,
and their nodes linked alike.

**Whole cells of space** (`whole_cell_mesh` with three periods, `periodic_cells` with
`periods`). The germs are repeated by any lattice of space, brought into the cell of its
periods. Their images are taken by a reduced basis $b_k$ of the lattice (Lenstra,
Lenstra and Lovász 1982, $\delta = 0.99$: nearly orthogonal vectors by increasing
lengths), as far as the neighbourhoods of the cells need. A neighbour $j$ of the cell of
germ $c$ shares one of its vertices $v$, $|v - p_j|^2 = |v - p_c|^2 - w_c + w_j$, so that it
lies within $\rho_c = r_c + (r_c^2 - w_c + w_{\max})^{1/2}$ of $p_c$ ($r_c$: its farthest
vertex); the images by $-m_k$ to $m_k$ times each $b_k$ cover these balls when $m_k \ge
\lceil s_k + \rho\,|b^k| \rceil - 1$ ($s_k$: the spread of the coordinates of the germs
along $b_k$; $b^k$: the dual vectors), and more images are taken until they do. Each cell
is the intersection of the half-spaces of its nearest images (§24), closed when no image
is closer to one of its vertices, within twice the parallelepiped $|x \cdot b_k| \le
|b_k|^2/2$ that contains the cell of its own images. The vertices that are translates of
each other are found on the torus of the lattice (their coordinates in the reduced
basis, a periodic k-d tree, the tolerance scaled by the stretch of that map); each class
gets one position, its members exact translates by integer combinations of the periods,
so that the facets bounding the union come in pairs of exact translates. A cell alone in
the cell of its lattice (the rhombic dodecahedron of the face-centred cubic lattice) has
several facets on translates of the same vertices: they are paired by their
translations. The short edges are contracted alike on their translates (§24), and the
cones from the centroids of the cells over their facets remeshed by MMG, the triangles of
the facets bounding the union kept (each pair meshed once, the translate taking the same
triangles); the mesh records its periods, and every node of its boundary is checked to
have a translate. Three periods along the sides of a box, in any of its bases, give the
cells of the box of §24.

**Multi-point constraints for other codes** (`io.write_periodic_equations`,
`io.write_periodic_pairs`). On a box, the equations are those of §111. For the cell of an
oblique lattice, one reference node $R_k$ per period carries $E\,a_k$: each link gives,
for each component,

$$u(x_s) - u(x_m) - \textstyle\sum_k n_k\,u(R_k) = 0$$

(`*EQUATION` of Abaqus and CalculiX), and $u(R_k) = E\,a_k$ prescribed applies the
macroscopic displacement gradient $E$. The reactions $F_k$ of the reference nodes satisfy
$\sum_k F_k \otimes a_k = V\,\Sigma$ (the virtual work of $\delta u(R_k) = \delta E\,a_k$),
so that a macroscopic stress is applied by the forces $F_k = V\,\Sigma\,b_k$, $b_k$ the
dual basis of the periods ($a_j \cdot b_k = \delta_{jk}$, the columns of $A^{-1}$:
$\sum_k b_k \otimes a_k = I$). The rotation, then free, is held by one component of $R_1$
in the plane (three components of $R_1$ and $R_2$ in space), the translation by the node
`CORNER`; the temperature has one equation per link and the concentrated fluxes $-V\,Q
\cdot b_k$. The table of the links gives each node, its image, the integers $n$ and the
translation.

**Validation** (`tests/test_periodic_element.py`, `tests/test_mesh_periodic.py`). On
boxes, the effective stiffness and conductivity of the 4- and 10-node tetrahedra equal
those of the periodic finite element solver (§11) within $10^{-7}$, and those of the
plane those of the solver of the plane, in plane strain and generalized plane strain.
The laminates of an elastic stack and of every coupling equal Backus' formula and the
exact laminate of §60 within $10^{-9}$, in space and in the plane (generalized plane
strain is the stack in space; plane strain and plane stress, the laminates of the laws
restricted or condensed to the plane). A uniaxial stress gives the compliance within
$10^{-10}$, the other stresses below $10^{-11}$ of it; a heating free of stress, the
effective expansion within $10^{-9}$; the bordered system, the condensed solutions within
$10^{-8}$ of the size of each field; a homogeneous cell, its law exactly with a
fluctuation below $10^{-12}$. The whole cells of hexagonal and oblique lattices give the
law of their material exactly (a patch test, within $10^{-8}$), and the law of two
phases does not change when a cell is moved by a period, nor when a box is cut into
another cell of its lattice or given another basis (within $10^{-9}$). Paths: a laminate
of an elasto-viscoplastic layer (two hardenings, Norton's flow) and an elastic one along
a cycle with a shear stress and a heating equals the exact laminate within $10^{-6}$ of
its stresses ($5\cdot10^{-8}$ as run); elements of a behaviour of bricks equal the
material point in space, in plane stress and in generalized plane strain within
$10^{-5}$ ($5\cdot10^{-7}$ as run); a sphere of bricks in an elastic matrix equals the
nonlinear solver of §31 within $10^{-5}$ ($1.6\cdot10^{-7}$ as run). Meshes: the links
of a box are its 19 classes (12 of the faces, 6 of the edges, the corners); those of
points of an oblique lattice are found in any basis; the whole cells tile the cell of the
lattice (their area within $10^{-9}$), their free edges in translated pairs, each
element in the cell of its germ; the equations written for an oblique cell hold for an
affine field $u = E x$, $u(R_k) = E\,a_k$, within $10^{-12}$. In space, a basis of the
cubic lattice skewed by integers reduces to the unit vectors, one of the face-centred
cubic lattice to its shortest vectors, and translates of points are classed in any
basis; the cells of the unit lattice in two of its bases are those of the periodic box
(their volumes within $10^{-12}$); the Laguerre cells of a triclinic lattice fill its cell
within $10^{-12}$, each facet of the boundary the translate of another by the period of
its neighbour (within $10^{-12}$); their meshes of 4- and 10-node tetrahedra link every
node of their boundary, within $10^{-12}$, and fill the cell within $10^{-9}$; the cell
of the face-centred cubic lattice has its vertices in three classes (six of four facets,
two tetrahedra of four of three); two Laguerre cells in layers across a lattice of
hexagonal prisms give Backus' law and the series and parallel conductivities within
$10^{-10}$ ($8\cdot10^{-16}$ as run).
