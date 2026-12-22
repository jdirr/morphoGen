# 125. Plate lattices (`plate_lattice`)

**The plates.** A family of plates is a family of parallel lattice planes $n\cdot x = c +
jd$ ($j \in \mathbb Z$), each plate the slab $|n\cdot x - c - jd| \le t/2$ of its
thickness about its plane. The families are the closest-packed planes of the cubic
lattices of the cell of edge $a$, as the plate lattices of Tancogne-Dejean et al. (2018):
the {100} planes of the simple cubic lattice (`cubic`: three families of spacing $a$), the
{110} planes of the bcc lattice (`bcc`: six, $a/\sqrt2$) and the {111} planes of the fcc
lattice (`fcc`: four, $a/\sqrt3$). They all go through the nodes of the cubic lattice, so
that they mix. Their mid-planes cut space into cubes, into the tetragonal disphenoids of
the Delaunay tessellation of the bcc lattice (12 per cell, of volume $a^3/12$, their faces
isosceles triangles of sides $a, \frac{\sqrt3}2a, \frac{\sqrt3}2a$, their inradius
$a/4\sqrt2$), and into the regular tetrahedra and octahedra of the octet truss (8
tetrahedra of volume $a^3/24$ and inradius $a/4\sqrt3$, 4 octahedra of volume $a^3/6$ and
inradius $a/2\sqrt3$ per cell): the fcc plates are the walls of the octet foam of Berger,
Wadley & McMeeking (2017), whose edges are the struts of the octet truss. The plates are
infinite and cross at their junctions: their union closes every cell. `offset` translates
the lattice (in cells); in a non-periodic domain `rotation` turns it about the centre of
the domain (Bunge angles, the lattice $= g$ sample) and `thickness_gradient` grades its
thickness linearly along `gradient_axis`, $h(x) = h_0 + b\cdot x$: the faces of a plate are
then the planes $(\pm n - b)\cdot x = \pm c + h_0$.

**The density and the surface.** The voids are the cells of the mid-planes shrunk by the
half-thicknesses of their faces. These cells are tangential polyhedra, so that plates of
one thickness shrink each about its incentre by $1 - t/2r$ ($r$ its inradius), and with
$\tau = t/a$:

$$\bar\rho_{cubic} = 1 - (1 - \tau)^3, \qquad \bar\rho_{bcc} = 1 - (1 - 2\sqrt2\,\tau)_+^3,
\qquad \bar\rho_{fcc} = 1 - \tfrac13(1 - 2\sqrt3\,\tau)_+^3 - \tfrac23(1 - \sqrt3\,\tau)_+^3,$$

$$aS_V = 6(1 - \tau)^2, \qquad 12\sqrt2\,(1 - 2\sqrt2\,\tau)_+^2, \qquad
4\sqrt3\,\big[(1 - 2\sqrt3\,\tau)_+^2 + (1 - \sqrt3\,\tau)_+^2\big]$$

(the bcc cells fill at $\tau = 1/2\sqrt2$, the tetrahedra of the fcc plates at $1/2\sqrt3$,
their octahedra at $1/\sqrt3$). To first order the density is that of the mid-planes,
$\bar\rho_1 = \sum_k S_k t_k$, $S_k = 3/a, 6\sqrt2/a, 4\sqrt3/a$ the area of the mid-planes
of each family per unit volume (`volume_fraction_first_order`: the junctions counted in every
plate that crosses them). For mixtures and plates of several thicknesses the voids are
computed: the box is cut into convex pieces family after family (`slab_pieces`), each piece
split into the slabs of the plates of the family (pieces of plates, not split further: the
plates of the first family whole, those of the next ones in panels between the plates before
them) and the strips between them, which the next family splits; the strips of the last
family are the voids. Each piece is clipped by Sutherland–Hodgman, the points within
$10^{-12}$ of a plane on it (four plates meet at each vertex of the octahedra), the section
the polygon of the points of the clipped faces on the plane. The density and the specific
surface are the volume of the voids of a cell (cones from a vertex) and the area of their
faces of plates: exact, a few milliseconds. A target density gives the thickness by Brent's
method on this exact density (increasing), the ratios of the thicknesses kept.

**The implicit function.** $\varphi(x) = \min_k\big(|n_k\cdot x - c_k|_{d_k} - h_k(x)\big)$,
$|s|_d$ the distance of $s$ to the nearest multiple of $d$: the signed distance to the plates
outside them, the depth in the deepest plate inside them (a lower bound of the distance to the
voids near the junctions), 1-Lipschitz ($1 + |b|$ graded). The pieces partition the box, the
faces of opposite sides on the same planes: the exact meshes of their facets
(`polyhedral_mesh`, §94) at any thickness, periodic faces matching.

**The stiffness at low density.** The plates carry the load as membranes: each family of
parallel planes takes the macroscopic strain of its planes, $P\varepsilon P$ ($P = I - nn$),
in plane stress, so that to first order in the thickness

$$C = \sum_k f_k\,C^{ps}(n_k), \qquad C^{ps}_{ijkl} = \frac{E}{1-\nu^2}\Big[\nu P_{ij}P_{kl}
+ \frac{1-\nu}2\big(P_{ik}P_{jl} + P_{il}P_{jk}\big)\Big]$$

($f_k = t_k/d_k$, `membrane_stiffness`): the affine strain of the membranes, which the
junctions (their volume counted twice, in a triaxial state) and the bending of the plates
correct at the next orders. Per unit volume fraction of a family, over $E/(1-\nu^2)$:

| Family | $C_{11}$ | $C_{12}$ | $C_{44}$ | Zener ratio $2C_{44}/(C_{11} - C_{12})$ |
|---|---|---|---|---|
| cubic | $2/3$ | $\nu/3$ | $(1-\nu)/6$ | $(1-\nu)/(2-\nu)$ |
| bcc | $1/2$ | $(1+4\nu)/12$ | $(3-2\nu)/12$ | $(6-4\nu)/(5-4\nu)$ |
| fcc | $4/9$ | $(1+3\nu)/9$ | $(5-3\nu)/18$ | $(5-3\nu)/(3-3\nu)$ |

The cubic plates are stiffest along their axes, $E_{100} = \frac23\frac{2-\nu}{(1-\nu)(2+\nu)}
E\bar\rho_1$ (0.704 at $\nu = 0.3$: two of their three walls and the Poisson effect of the
third, the $S_E \approx 2/3$ of Berger et al.), and a third of them carries a shear, $C_{44} =
G\bar\rho_1/3$ (their $S_G = 1/3$); the bcc and fcc plates are stiffest along ⟨111⟩.
Since $C^{ps}_{iijj} = 2E/(1-\nu)$ whatever $n$, the bulk modulus of every plate lattice is
$K = 2E\bar\rho_1/9(1-\nu)$: the upper Hashin–Shtrikman bound to first order, $K_{HS} =
4G_sK_s\bar\rho/(4G_s + 3K_s(1-\bar\rho))$. The defect of isotropy $D = 2C_{44} - C_{11} +
C_{12}$ of each family is $-1/3$, $1/12$ and $2/9$ (times $E/(1-\nu^2)$), whatever $\nu$, so
that a mixture is isotropic when

$$12 f_{cubic} = 3 f_{bcc} + 8 f_{fcc},$$

the design map of the isotropic plate lattices, independent of Poisson's ratio:
$f_{fcc}/f_{cubic} = 3/2$ and $f_{bcc}/f_{cubic} = 4$ for two families, the thicknesses
$t_{fcc}/t_{cubic} = 3\sqrt3/8$ and $t_{bcc}/t_{cubic} = \sqrt2$ (`isotropic`), the ratio
$t_c/t_o = 8\sqrt3/9$ of the cubic and octet foam of Berger et al. (2017). An isotropic
stiffness of membranes is its isotropic projection, the mean of $C^{ps}$ over the
orientations, $G = \frac{7-5\nu}{30(1-\nu^2)}E\bar\rho_1$: the upper Hashin–Shtrikman bound
of the shear modulus to first order too, and $E = E\bar\rho_1/2$ at $\nu = 1/3$. With an
anisotropy the normals are mapped, $n \to A^{-T}n/|A^{-T}n|$, the fractions kept (the
stiffness no longer isotropic, its bulk modulus the same).

*Measured* (a periodic cell, $E = 1$, $\nu = 0.3$, 10-node tetrahedra on the exact meshes of
its pieces). The cubic plates $0.02a$ thick ($\bar\rho = 0.0588$): $C_{11}$, $C_{12}$ and
$C_{44}$ at 1.004, 1.088 and 1.036 times those of the membranes with elements of $0.1a$
(8,581 elements), at 0.999, 1.068 and 1.019 with elements of $0.05a$ (46,796; the excess of
$C_{12}$ the triaxial state of the junctions), the bulk modulus $0.01933E$, 0.25 % below the
Hashin–Shtrikman bound $0.01937E$ (0.6 % above it on the coarser mesh: one flat element
through a plate stiffens its bending). The isotropic cubic and fcc plates at 10 %: a Zener
ratio of 1.003, $K$ and $G$ 0.5 % and 0.4 % above the bounds of Hashin and Shtrikman with
elements of $0.07a$ (70,724), 1.8 % above with $0.1a$, approaching them from above as the
elements shrink; 0.994 at 5 %; the isotropic cubic and bcc plates at 10 %, 0.997; the fcc
plates alone at 10 %, 1.83 (1.95 for their membranes). The density and the surface of a cell
take a few milliseconds; the pieces of a box of $2^3$ cells 0.05 s (349 pieces, cubic and
fcc) to 0.3 s (1,549, the three families).

*Tested* (`tests/test_plate_lattices.py`): the closed forms of the density and of the
surface of each family to round-off ($10^{-13}$, past the vanishing of the fcc tetrahedra),
mixtures against $2^{21}$ uniform points of the implicit function (within $2\cdot10^{-3}$), the
solved thicknesses ($10^{-12}$), the isotropic ratios and that of Berger et al.; the pieces
(their volumes the box's to $10^{-12}$, convex, their phases those of the implicit function,
the voxels of the box) in periodic and non-periodic boxes, shifted, turned and graded
lattices; the distance outside the plates (the foot of the gradient on their surface, the
ball of that radius empty), 1-Lipschitz, periodic; the plane stress of a membrane, the table
above, the bounds of Hashin and Shtrikman and the design map for random mixtures; the theory
of graded and anisotropic lattices; the exact mesh of a periodic cell (its volume, matching
faces); the finite elements of the isotropic cubic and fcc plates (slow).
