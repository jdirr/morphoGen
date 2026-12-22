# 111. Code_Aster and OpenFOAM: the meshes, the conditions and the cases written (`io.code_aster`, `io.openfoam`)

**Code_Aster's mesh.** The native format of Code_Aster (`LIRE_MAILLAGE(FORMAT='ASTER')`,
read by its routine `lrmast`) is made of blocks, each opened by a keyword at the start of
a line and closed by `FINSF`, the file by `FIN`; words of at most eight characters (the
names of the nodes and elements: `N` or `M` and at most seven digits), group names of at
most 24 after `NOM=`, lines read up to their 80th character, comments after `%`.
`write_aster_mesh` writes `COOR_3D`, the tetrahedra (`TETRA4`, `TETRA10`) and the
triangles of the faces of the box (`TRIA3`, `TRIA6`) in the order of their nodes that
Code_Aster's format, VTK and morphoGen share (the corners, then the middles of the edges
1-2, 2-3, 3-1, 1-4, 2-4, 3-4), and the lists of an element or a group continue on the
next lines. MED numbers
the corners of a tetrahedron with the second and the third swapped (Code_Aster permutes
them back as it reads them, a permutation that is its own inverse): its tetrahedra are
written in that order, its groups as families, those of the elements numbered
$-1, -2, \dots$ and those of the nodes $1, 2, \dots$, one per set of groups an item
belongs to. The file is written with h5py in the layout of MED 4.2 that MED's library
writes (that of MEDCoupling): the coordinates and the nodes of the elements one component
after the other, each type of element with its number (`GEO`: 304 for `TE4`, 310 for
`T10`, 203 and 206 for the triangles), the groups of the families of the elements and of
the nodes indexed by their order of creation, which MED's library walks. MED's library of
Code_Aster 18 refuses a file without them, as meshio's writer makes them (MED 3.0, without
`GEO`: an abort while reading the elements; the families without the index of their order:
an error of HDF5).

**Periodic conditions without redundant equations.** In a periodic element the
displacement is $u = E\,x + w$, $w$ periodic. A node $x$ of the upper faces and its image
$x - s \odot L$ on the lower faces, $s_d = 1$ along each axis whose upper face holds the
node and 0 along the others ($L$ the edges of the box), obey
$u(x) - u(x - s \odot L) = E\,(s \odot L)$. The nodes of the same $s$ form a class: three
faces, three edges and a corner for the seven $s \ne 0$ of a mesh of the box (whole
periodic cells: the translations of $-1$, 0 or 1 period along each axis that tie the nodes
of their boundary to the first of their translates, `mesh.periodic_links`). Each class is the group `PS_<s>` and its images the group `PM_<s>`;
one `LIAISON_GROUP` per class and component pairs each node of `GROUP_NO_1` translated by
`TRAN` $= -s \odot L$ with the nearest node of `GROUP_NO_2` (Code_Aster's routine `pacoap`:
the vis-à-vis after the transformation, the lists of the same length, no node of the second
used twice) and imposes `COEF_MULT_1` $u_i(x_1)$ + `COEF_MULT_2` $u_i(x_2)$ = `COEF_IMPO`,
here $u_i(x_1) - u_i(x_2) = (E\,(s \odot L))_i$, the same for the whole class. A node of the
upper faces is in one class only and its image lies on no upper face, so that no image is
tied to another node: the $3 \sum_s |PS_s|$ equations are independent, at the edges and
corners too, where the pairs of opposite faces taken one by one would tie the four
nodes of an edge by four equations of rank three; the node `ORIGIN`, tied to no other, is
fixed (the rigid translations). The temperature: $T(x_1) - T(x_2) = G \cdot (s \odot L)$,
and `ORIGIN` at 0. The jump of the displacement imposed keeps the stresses `SIEF_ELGA`
those of the total strain, $\sigma = C\,\varepsilon(u)$, whose means are the apparent
stresses (`CALC_MATE_HOMO` solves for the fluctuation under a pre-strain, `PRE_EPSI`, and
takes the energies of its correctors instead). Kinematic conditions:
$u = E\,x$ ($T = G \cdot x$) at the nodes of the boundary, by `FORMULE` of `X`, `Y`, `Z`.
`CALC_MATE_HOMO` (Code_Aster's own homogenization) imposes symmetric and antisymmetric
conditions on the faces, which are the periodic ones for cells symmetric about their three
mid-planes only; the conditions above hold for any cell.

**The loadings and their averages.** The six unit strains of Voigt's order (11, 22, 33,
23, 31, 12), of engineering shears ($E_{23} = E_{32} = \tfrac12$ for the fourth), and the
three unit gradients; `MECA_STATIQUE`, `THER_LINEAIRE` (stationary, at the one instant of
its required `INCREMENT`). `POST_ELEM`, `INTEGRALE` over the 3D elements of the model
(`TOUT='OUI'`, `TYPE_MAILLE='3D'`) gives `VOL` and $\int \sigma_{ij}\,dV$
(`INTE_SIXX`...; `peecal`: the columns `NOM_CHAM`, `NUME_ORDRE`, `INST`, `VOL`, the place,
`INTE_<c>`, `MOYE_<c>`), printed by `IMPR_TABLE` (`FORMAT='TABLEAU'`) a file per loading,
its reals with 14 significant digits (`FORMAT_R='E20.13'`; the default, `E12.5`, keeps 6, a
relative error of $5\cdot10^{-6}$ on the apparent tensors).
`read_code_aster` divides the integrals by the volume of the box — the voids, left out of
the mesh, carry no stress —: the column $k$ of the apparent stiffness is the mean stress of
the unit strain $k$, and minus the mean flux of the unit gradient $k$ that of the
conductivity. **Crystals**: `ELAS_ORTH` of the engineering constants of the stiffness in
the axes of the crystal ($E_L = 1/S_{11}$, $\nu_{LT} = -S_{21}/S_{11}$, $G_{LT} = 1/S_{66}$...,
$S = C^{-1}$; an error for a stiffness that couples normal and shear components there),
`THER_ORTH` of a diagonal conductivity, and `AFFE_CARA_ELEM`, `MASSIF`, `ANGL_EULER` of the
Bunge angles of the grain: Code_Aster turns them (routine `eulnau`) into the matrix
$R_z(\psi)\,R_x(\theta)\,R_z(\varphi)$ whose columns are its local axes, which for
$(\psi, \theta, \varphi) = (\varphi_1, \Phi, \varphi_2)$ is $g^T$, $g$ Bunge's matrix
(crystal $= g$ sample): the local frame is the frame of the crystal. The phases without
grains: `ANGL_REP` $(0, 0, 0)$, the axes of the sample.

**OpenFOAM's mesh.** A polyMesh is a list of faces; each has an owner and, inside, a
neighbour; a cell is the set of the faces that it owns or neighbours. The rules
(`polyMesh`, `primitiveMesh::checkMesh`): the internal faces first, the owner the lower
cell, sorted by owner and then by neighbour (the upper-triangular order of the matrices of
OpenFOAM); the order of the points of a face gives its normal by the right-hand rule, from
the owner to the neighbour, outward on the boundary; the boundary faces patch by patch,
each patch a contiguous range (`startFace`, `nFaces`). On the voxels, the cells are
numbered with x varying fastest, so that the neighbour across $+x$, $+y$ or $+z$ is the
higher cell, and the face at $+a$ of a voxel has the points $(b_0 c_0), (b_1 c_0),
(b_1 c_1), (b_0 c_1)$ of the two other axes in the order $e_b \times e_c = e_a$. A face
between a cell and a voxel of another phase is a wall; along a cyclic axis, the face of
the box of a cell whose voxel across the periodic face is of the phase too is cyclic, a
wall otherwise. **Cyclic pairs**: OpenFOAM couples the face $k$ of a cyclic patch with the
face $k$ of its neighbour, the points of the one in the reverse order of the other from the
same first point once translated (the faces of both patches are sorted by their position
on the face of the box; those of tetrahedra matched by the centres of their translates, and
their points turned). The patches give no transform: both lines compute the translation
from the faces (OpenCFD's `transform` `unknown` by default, the Foundation's `unspecified`),
and a translation given would be wrong for one of them, whose conventions are opposite —
OpenCFD's separation is the centre of the neighbour minus that of the patch
(`coupledPolyPatch::calcTransformTensors`: `Cr - Cf`), and a `separationVector` that
differs from it is kept with a warning; the Foundation's is the centre of the patch minus
that of its neighbour (`cyclicTransform`: `ctr - nbrCtr`), and one that does not bring the
centres together is a fatal error. Run by OpenFOAM v2412, the cases written with the
Foundation's sign had their cyclic faces non-orthogonal by 180° and their points not
opposite their coupled ones (`checkMesh`), the neighbours across them coupled at the
distance $2L - h$ instead of $h$.

**The cases.** The flow: no slip on the walls, $p = \Delta p$ at the inlet and 0 at the
outlet (kinematic, $p/\rho$), zero gradients of the velocity there, the other faces
symmetry planes or cyclic. Darcy's law over the whole section, $Q/A = (k/\nu)\,\Delta p/L$,
gives $k = \nu\,Q\,L / (A\,\Delta p)$ ($Q$ the flow rate through the outlet, `sum(phi)` of
the function object `surfaceFieldValue`); the Reynolds number is that of the case
($\nu$, $\Delta p$ and the sizes): small for a creeping flow. The diffusion:
$T = \Delta T$ at the inlet, 0 at the outlet, no flux through the walls; the mean flux over
the box is $\langle q \rangle = -D_T\,I/V$ with $I = \int \nabla T\,dV$ over the cells
(the function objects `grad` and `volFieldValue`, `volIntegrate`), and the effective
diffusivity $D_\mathrm{eff} = -\langle q \rangle_a\,L / \Delta T = -D_T\,I_a\,L / (V\,\Delta T)$,
$D_\mathrm{eff}/D_T$ the inverse of the formation factor of the phase. With two-point
fluxes on the orthogonal mesh of the voxels, the Gauss gradient summed over the cells is
the sum $\sum_f T_f\,S_f$ over the faces of the boundary, the outlet flux of the scheme:
the same effective diffusivity. A component of the phase that joins the inlet to no outlet
(through the cyclic faces too) has no fixed value of $p$ or $T$, a singular block of the
equations: it is left out (`connected`).

**Tetrahedra.** The finite volumes of OpenFOAM are collocated, the velocity and the
pressure in the cells, coupled by the interpolation of Rhie and Chow (SIMPLE). On
tetrahedra they solve the diffusion well: $-\Delta T = 1$ in a slit with $T = 0$ on its
walls (`laplacianFoam` with a source, 6 tetrahedra per cube) converges to the exact mean
$H^2/12$ at the second order (+4.2 %, +1.04 %, +0.26 % for 8, 16 and 32 cubes across), and
a linear $T$ is exact. Not the creeping flow: in the same slit, the permeability of
`simpleFoam` converges, as the mesh is refined, to a value 19 % lower than the exact
Poiseuille flow (−11.6 %, −16.4 %, −18.0 % for 8, 16 and 32 cubes; −22 % on tetrahedra
moved at random, the walls kept plane), with the pressure oscillating from cell to cell by
14 % of its drop; the Gauss gradient on skew faces is not exact for a linear field, nor the
explicit part of the viscous stress, and least squares or a skew correction do not remove
it (`icoFoam` likewise, −6 % then −9 %). On the polyhedral dual of the same meshes
(`polyDualMesh`, a cell around each node of the tetrahedra) it converges to the exact value
at the second order: +10.9 %, +2.95 %, +0.74 %. `Allrun` therefore makes the dual of a
tetrahedral mesh before the flow (`dual`, the feature angle 75°: the edges of the box kept;
OpenCFD's `polyDualMesh -overwrite`, the Foundation's without, which overwrites by default
and knows `-noOverwrite`), and the diffusion runs on the tetrahedra themselves. The dual of
a mesh with slivers (dihedral angles near 0 or 180°, as conforming meshes of curved
interfaces can hold) can be invalid (`checkMesh`: faces of incorrectly oriented pyramids);
the voxels of the sample are then the case to run. Conforming meshes of overlapping spheres
(the matrix, 49 % of the box) hold such slivers at their interfaces: a periodic mesh, whose
faces keep the triangles of their cuts, has 452 elements of a dihedral angle below 5° out of
197 628 (381 of them on the faces of the box) and a dual of 72 faulty faces; a mesh that is
not periodic (symmetry planes on the sides), 73 such elements and duals of 33, 53 and 97
faulty faces for the element sizes 0.1, 0.07 and 0.05 of the box — on the last a cell of
negative volume. `simpleFoam` converges on the first ($7.72\cdot10^{-4}$), not within 6000
iterations on the second ($7.16\cdot10^{-4}$), and fails on the third, where the voxels of
the same sample give $6.14\cdot10^{-4}$, $6.28\cdot10^{-4}$ and $6.34\cdot10^{-4}$ for 24, 48
and 96 voxels across (the walls as stairs, of the first order). `polyDualMesh`'s
`-concaveMultiCells` and smaller feature angles leave the faulty faces. The voxels are the
case of the flow through curved interfaces, and `write_openfoam` warns of a flow through a
conforming mesh.

Checked (`tests/test_code_aster.py`, `tests/test_openfoam.py`; `tests/fake_code_aster.py`
and `tests/fake_openfoam.py` stand in for the programs, with their own readers of the
files and their own linear elements or finite volumes): the meshes in Code_Aster's format
read back node for node, element for element and group for group, every line within 80
characters and every name within eight; the seven classes of a periodic box, every node of
the upper faces in one, the images tied to no other node, the translations exact; the
command file run by the stand-in (linear tetrahedra, the pairs of `LIAISON_GROUP` found as
`pacoap` finds them, Lagrange multipliers) against morphoGen's finite elements on the same
mesh of two phases, $3 \times 3 \times 3$ cells of six tetrahedra moved by 20 %: the
stiffness and conductivity within $1.9\cdot10^{-13}$ and $1.1\cdot10^{-13}$ (periodic),
$1.8\cdot10^{-13}$ and $8\cdot10^{-14}$ (kinematic); cubic crystals and orthotropic
conductors in three grains turned by their Bunge angles (`ELAS_ORTH`, `THER_ORTH`,
`ANGL_EULER` through Code_Aster's `eulnau`, equal to $g^T$ within $10^{-12}$) within
$1.4\cdot10^{-13}$; a void phase left out, whole periodic cells of a Voronoi tessellation
(classes of $-1$ periods) and the homogeneous material of a polycrystal, under both
conditions. MED (with h5py): the groups read back by meshio as the
families of the elements and nodes, the tetrahedra in MED's order, of negative volumes in
VTK's. The polyMesh of voxels (7 × 6 × 5 voxels, 65 % of pores, anisotropic spacings) and
of tetrahedra, without and with cyclic patches: every cell closed (the sum of the outward
area vectors of its faces below $10^{-12}$ of a face), of its volume ($10^{-12}$),
the order and the orientations of the faces, the walls counted, the cyclic faces matched
point by point; read back; and by VTK's `vtkOpenFOAMReader` (where VTK is installed): the
same cells, points and patches, the volumes within $10^{-6}$ (VTK's single precision). The
case of the diffusion run by the stand-in of `laplacianFoam` (its own parsers, two-point
fluxes, the cyclic faces coupled face by face): straight channels give their fraction,
0.15, within $10^{-12}$; a random medium of 10 × 8 × 8 voxels at 69 % of pores, the
effective diffusivity of finite volumes written directly on the voxels within
$3\cdot10^{-13}$ (0.3389 with symmetry planes, 0.3764 with cyclic faces: the closed pores,
0.6 % of the box, left out in the first); the flow rate read back to the permeability.

**Code_Aster itself** (18.1.11 of conda-forge, `run_code_aster`;
`test_with_code_aster` where `run_aster` is found): the same studies in its format and in
MED, of linear and quadratic tetrahedra, under periodic and kinematic conditions, the
stiffness and conductivity of morphoGen's finite elements within $3.4\cdot10^{-14}$ in its
format (the coordinates of 15 digits) as in MED, without an alarm; the crystals within
$1.4\cdot10^{-13}$ (their engineering constants); the void phase and the whole cells of the
Voronoi tessellation (1034 tetrahedra) within $3.2\cdot10^{-13}$; the results in MED
(`fields`); a conforming mesh of 79 968 tetrahedra of overlapping spheres (periodic, in a
box and in whole cells; kinematic) within $6.4\cdot10^{-10}$, the tolerance of morphoGen's
conjugate gradients, in 26 to 41 s per study. Found so and mended, which the stand-ins had
not caught: the tables of 6 digits (and the coordinates of 12, now 15), and MED's
layout.

**OpenFOAM itself** (v2412 of conda-forge, `run_openfoam`; `test_with_openfoam` where
OpenFOAM is found): `checkMesh` passes the polyMesh of voxels and of tetrahedra, cyclic
pairs included; a slit of 8 voxels between two walls, the permeability of finite volumes
with the walls on the faces of the cells, $\phi\,(H^2/12 + h^2/6)$ ($H = n h$ the width of
the slit, $\phi$ its fraction of the section: the discrete Poiseuille flow, the parabola
raised by the half-cell distance to the walls and sampled at the centres of the cells),
within $1.2\cdot10^{-10}$ with symmetry planes and with cyclic pairs (`simpleFoam`); the
random medium, the effective diffusivity of the finite volumes written on its voxels
within $1.6\cdot10^{-11}$ (`laplacianFoam`, both lateral conditions); a linear $T$ through
tetrahedra exactly; the slit of tetrahedra on its dual as above. On overlapping spheres
(a phase of 49 % joining the faces), the effective diffusivity of `laplacianFoam` on
the 78 809 tetrahedra of the phase (197 628 in the mesh), 0.32250, against 0.32253 by
morphoGen's quadratic elements and 0.32675 by its linear ones (an upper bound) under the
same conditions (fixed values on two faces, no flux elsewhere); the permeability on the
voxels, $6.71\cdot10^{-4}$ and $6.90\cdot10^{-4}$ of the box for 24 and 48 voxels across,
against $7.46\cdot10^{-4}$ and $7.54\cdot10^{-4}$ by morphoGen's lattice Boltzmann method (a
periodic cell driven by a body force, its walls halfway between the nodes).

**The builds of OpenFOAM.** The two builds of v2412 of conda-forge that were tried
(`openfoam 2412 h946d6a9_1` and `h9f65adc_0`) solve wrongly the creeping flows along $x$
between walls normal to $z$, and only those; the benchmark `flow` found it (the simple
cubic array of 20 % of spheres on $32^3$ voxels gave, for the same flow along $x$, $y$
and $z$, pressure gradients of $5.819\cdot10^{-3}$, $4.875\cdot10^{-3}$ and
$4.947\cdot10^{-3}$, where the cubic symmetry makes them equal). Isolated on a case of
blockMesh, without morphoGen: between two plates normal to $z$, $8^3$ cells, the cyclic
pairs along $x$ and $y$, the flow along $x$ driven by a uniform source of momentum, the
mean velocity is $6.398\cdot10^{-4}$ instead of $9.238\cdot10^{-4}$ (0.693), and the
velocity oscillates from cell to cell along $x$ and $y$ (by up to a third next to the
walls), where the flow is invariant along both; the same with `pimpleFoam`, and when a
jump of the pressure across the cyclic pair drives the flow instead (`simpleFoam`); the
five other pairs of the direction of the flow and of the normal to the plates give
$9.238\cdot10^{-4}$, the value of the finite volumes, as do `icoFoam` of the same build
(no model of the laminar stresses) and v1912 of Ubuntu 24.04 on the failing pair. The
meshes are not at fault: those of morphoGen and of blockMesh fail alike, a case rotated
so that its flow runs along $x$ between walls normal to $z$ goes wrong and comes right
when rotated back, and the wrong value moves by less than half a per cent whatever the
algorithm (SIMPLE or SIMPLEC), the solver of the linear systems, the convection, the
relaxation, the numbering of the cells or the sides along $y$ (cyclic or symmetry
planes); the solver converges to the wrong field. Through the slit of 8 voxels between
walls normal to $z$, `test_with_openfoam` gets 0.66 of the exact permeability from it.
Run by v1912, the cubic array gives $4.873455\cdot10^{-3}$ along all three axes, within
$2\cdot10^{-10}$. The function objects of v1912 of Ubuntu cannot be read (the digest of
their dictionaries fails, OpenFOAM's issue 2481 of the builds before v2206 by recent
compilers): `Allrun` runs `simpleFoam` again without them, and the flow rate of a
periodic flow is the mean velocity of the cells along the axis that `meanVelocityForce`
prints at each iteration (`uncorrected Ubar`, before its correction) times their
fraction of the box and the area of the section, exact at convergence; that of a flow
driven by a pressure drop is the sum of the flux `phi` over the faces of the outlet
written with the last iteration, what the function object sums (the slit of 8 voxels:
$4.4\,(1 + 1.2\cdot10^{-10})$ for 4.4 exactly); the diffusion needs the function
objects.

Sources: EDF, *code_aster* 17, its sources (gitlab.com/codeaster/src:
the catalogues of the commands `LIRE_MAILLAGE`, `AFFE_CHAR_MECA` (`LIAISON_GROUP`,
`PRE_EPSI`), `AFFE_CHAR_THER`, `THER_LINEAIRE` (`C_INCREMENT`), `POST_ELEM`,
`IMPR_TABLE`, `AFFE_CARA_ELEM`, `DEFI_MATERIAU`, `CALC_MATE_HOMO`; the routines `lrmast`,
`stkgrp`, `lirtet`, `stkmai` of the reader of its format, `pacoap`, `calinn` and
`caliag` of `LIAISON_GROUP`, `eulnau` and `matrot` of the frames, `peecal` of
`INTEGRALE`; `run_aster/export.py` of the export files); EDF, *code_aster* 18.1.11
(conda-forge); the MED file format 4.2 and MEDCoupling 9.16 (the layout of the files);
OpenCFD, *OpenFOAM* v1912 (Ubuntu 24.04), v2412 (conda-forge) and v2606, its issue
2481 (develop.openfoam.com), and the OpenFOAM Foundation,
*OpenFOAM* 11, 12 and dev, their sources (`cyclicPolyPatch`, `coupledPolyPatch`,
`cyclicTransform`, `polyDualMesh`, `surfaceFieldValue`, `volFieldValue`, `grad`); H. G.
Weller, G. Tabor, H. Jasak, C. Fureby, Comput. Phys. 12 (1998) 620 (the finite volumes of
OpenFOAM); C. M. Rhie, W. L. Chow, AIAA J. 21 (1983) 1525; H. Darcy (1856).
