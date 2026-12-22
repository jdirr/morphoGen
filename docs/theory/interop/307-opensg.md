# 307. OpenSG: its structure genomes written and read, its test suite as a benchmark, and a cross-check (`io.opensg`, `validation.opensg_cases`)

OpenSG (Purdue University, W. Yu's group; Apache-2.0) computes the constitutive law of a
beam, a plate or a three-dimensional solid from a *structure genome* (SG) by the Mechanics
of Structure Genome (Yu 2025): a finite element mesh with its materials, one YAML file. The
macro models are the Euler-Bernoulli beam (`[ε11 κ1 κ2 κ3]`, 4 x 4) and Timoshenko's
(`[ε11 γ12 γ13 κ1 κ2 κ3]`, 6 x 6), the plate of Kirchhoff and Love (`[ε11 ε22 2ε12 κ11 κ22
2κ12]`, 6 x 6) and of Reissner and Mindlin (with `γ13 γ23`, 8 x 8), and the Cauchy
continuum (6 x 6); with the thermal resultants of a beam or a plate per unit change of
temperature, the expansion and the conductivity of a solid. The laws of the solids and the
classical laws of the plates are those of periodic homogenization, the problems that
morphoGen solves by its periodic finite elements (§11), its plate cells (§122, §123) and
the classical theory of laminates (§229). This section sets out how morphoGen writes and reads OpenSG's
files, the problems of morphoGen that solve OpenSG's exactly, and the two comparisons: the
reference values of OpenSG's test suite, and OpenSG itself on the cells that morphoGen
writes.

**The axes.** OpenSG solves in the axes `(y1, y2, y3)` of the macro model: `y1` the axis of
a beam, `y3` the normal of a plate. A 1-D SG lies along `y3` (a laminate), a 2-D SG in
`(y2, y3)` (the cross-section of a beam, the section of a plate or of a solid invariant
along `y1`), a 3-D SG fills `(y1, y2, y3)`; the files of a 3-D beam give its nodes in the
order `(y2, y3, y1)`, the axis last. morphoGen keeps the coordinates of the files: a 3-D SG
is a `TetMesh` of its columns, a 2-D SG a `TriMesh` of the plane `(x, y) = (y2, y3)` with
`z = y1` across it. So morphoGen's `(x, y, z)` are `(y1, y2, y3)` for the 3-D plates and
solids (`IDENTITY`), `(y2, y3, y1)` otherwise (`CYCLIC`): a stiffness of morphoGen is
OpenSG's after the permutation of its Voigt indices that this map gives (`to_opensg_axes`).

**The materials and their frames.** A material is given by `E, nu` (isotropic), by the nine
engineering constants (`E1 E2 E3 G12 G13 G23 nu12 nu13 nu23`, its stiffness the inverse of
their compliance) or by its 6 x 6 stiffness `C` (order `11 22 33 23 13 12`, engineering
shears: morphoGen's Voigt order), its expansion by 1, 3 or 6 values (`2α23 2α13 2α12` the
last three) and its conductivity by 1, 3 or 6. A material's `angle` turns it about `y3`
(the fibres of a ply at `+θ` from `y1` towards `y2`), and an element's frame (nine numbers)
gives the three axes of its material, each by its components along `(y2, y3, y1)`: OpenSG's
solver cycles them to `(y1, y2, y3)`, so that the identity of the solver reads
`[0 0 1 1 0 0 0 1 0]`. With `r` the matrix whose columns are the axes of the material in
OpenSG's axes, `r = r_frame r_angle`, the stiffness of the element is

    C' = K(r) C K(r)ᵀ,   K_IJ = r_ip r_jq + r_iq r_jp (p ≠ q),   I = (ij), J = (pq),

`K` the turn of the stresses (`voigt_rotation`; morphoGen's turn of a crystal by its Bunge
angles is the same with `r = gᵀ`), the expansion and the conductivity `r a rᵀ` and
`r k rᵀ`. morphoGen gives each pair of a material and an orientation a phase, its material
turned into morphoGen's axes (the material's own number where one orientation serves all
its elements, and for the isotropic ones).

**The same discrete problems.** The 10-node tetrahedra of the files are in Gmsh's order,
whose last two mid-edge nodes (edges 2-3 and 1-3) are VTK's and morphoGen's swapped. The
other elements:

- *Triangles of a 2-D solid SG.* morphoGen's finite elements of the plane (§119) solve the
  structure invariant along `z`, the three components of the fluctuation free: OpenSG's
  2-D SG. Both integrate straight 3- and 6-node triangles exactly.
- *Line elements of a 1-D SG.* A strip of triangles one element wide, periodic across it:
  the nodes on its two sides are the same unknowns, so a field is constant across the strip,
  and the linear interpolant of a triangle whose two corners share their values is the
  linear function of `y3` alone. The strip of 3-node triangles is the line of 2-node
  elements; on homogeneous layers the fields of a solid are linear in each layer, so the
  line elements of any order give the same.
- *Triangles of a 2-D plate SG.* One layer of prisms along `y1`, three tetrahedra each,
  periodic along `y1`: every tetrahedron of a prism holds both ends of one of its vertical
  edges (four corners among three columns) and spans the three columns, so periodic nodal
  values that do not vary along `y1` interpolate the 2-D linear field (`plate_cell`); the
  nodes of each line along `y1` are tied (`PlateProblem(..., prismatic=0)`), so that the
  fluctuations are those of the 3- and 6-node triangles, and the strains of the plate,
  `E + z K` in its plane, are taken at the points of integration, as OpenSG takes them
  (§122): the displacements of the unit curvatures, `u3 = -½ K_ab x_a x_b`, `u_a = z K_ab
  x_b`, quadratic, would not be held by the 4-node tetrahedra. Solved by LU (a layer: the
  sparsity of a plane problem).
- *Triangles of a 2-D beam SG* (a cross-section). One layer of tetrahedra along `y1`, the
  nodes of each line along it tied, the strains of the theory of beams taken at the points
  of integration (§305): the fluctuations and the loads of the 3- and 6-node triangles. A 3-D
  beam SG periodic along `y1` is a cell of tetrahedra (§305); a segment without periodic ends
  (`aperiodic`) is not solved.
- *Quadrilaterals and hexahedra of a regular grid.* A voxel image, one voxel across a 2-D
  SG, periodic: morphoGen's voxels are trilinear hexahedra integrated at eight Gauss points
  (§12), OpenSG's 2 x 2 x 2; across one periodic voxel the field does not vary, and the
  2 x 2 x 2 points of the voxel integrate the bilinear quadrilateral as its 2 x 2. Other
  quadrilaterals (an O-grid) and hexahedra are cut into triangles and tetrahedra on request,
  another discretization.

**Plates and laminates.** OpenSG's reference plane is `y3 = 0` of the SG: the plate of
morphoGen is solved about `z = 0` (`plate_stiffness(..., reference=0)`), and the laminate of
a 1-D SG, whose stiffness the classical theory gives about its middle, is moved by `d`, the
height of its middle above `y3 = 0`: `B + d A`, `D + d (B + Bᵀ) + d² A`, `Mᵀ + d Nᵀ`
(`moved_stiffness`). The classical law of a 1-D SG is that of the classical theory of
laminates: its zeroth-order fluctuation frees the transverse stresses `σ_i3`, which leaves
each ply its reduced stiffness of plane stress. A layup file (`sections`: the plies from the
bottom, their materials, thicknesses and angles, and `sg: reference_fraction`) is placed as
OpenSG places it. OpenSG's thermal resultants are `+∫ Q α dz` (the law
`N = A ε + B κ - Nᵀ ΔT`): those of morphoGen's laminates, the opposite of `plate_stiffness`'s,
the resultants of the plate held flat.

**Writing.** `write_opensg` writes a `TetMesh` (4 or 10 nodes; a mesh of the box) or a
`TriMesh` (3 or 6 nodes) with the materials of its phases as the SG of a solid, a plate or
a beam: `cells` 0-based in Gmsh's order, `mat_id`, one material per phase (`type: 0` for an
isotropic material, `type: 2` and its stiffness in its axes for a crystal, with its density,
expansion and conductivity), the frames of all the elements when a material is oriented (the
rows of `g` of each grain, by their components along `(y2, y3, y1)` in morphoGen's axes).
Voids are left out with their nodes, and the law of a solid is divided by the measure of the
box (`omega`), as morphoGen's apparent properties are. A plate's reference plane (the middle
of the box by default) and a beam's axis (the centre of its section) are moved to the
origin, OpenSG's reference; a beam of tetrahedra is written with its axis as the third
column. OpenSG ties the faces of the SG that match: those of a box meshed with matching
faces.

**OpenSG's test suite** (`validation.opensg_cases`). OpenSG's repository keeps 36 SGs of
solid elements in `tests/solid` (read at the commit 61a9dac) with the reference values its
tests compare with, which were printed with eight significant digits, and a manifest that
maps their blocks onto OpenSG's results (their signs, the parts and indices they cover: of a
Reissner-Mindlin plate, the classical part `A, B, D` only). morphoGen fetches the files of
a case from GitHub at that commit, checks their SHA-256 sums and solves it; it compares by
OpenSG's measure, `max |a_ij - b_ij| / sqrt(b_ii b_jj)` for a matrix (`max |a - b| / max |b|`
for a vector), which its tests hold below `10⁻⁶`. The 34 cases (not the cube of 16
divisions, which agrees to `1.6 x 10⁻⁸` too, nor the tapered segment of a beam without
periodic ends) run in about 15 s once morphoGen's compiled kernels are cached, and fetch in
10 s (2.2 MB):

| family (cases) | morphoGen | scaled difference |
|---|---|---|
| laminates, plates of 1-D SGs (5: three Kirchhoff-Love, two Reissner-Mindlin; three with thermal resultants) | the classical theory of laminates, moved to `y3 = 0` | `1.3 x 10⁻⁹` to `3.4 x 10⁻⁸` |
| plate of a 3-D SG of 10-node tetrahedra (1) | the plate cell | `2.6 x 10⁻⁸` |
| plates of 2-D SGs of 3-node triangles (2) | one layer of 4-node tetrahedra, tied across it | `2.3 x 10⁻⁸` |
| plate of a 2-D SG of quadrilaterals (1) | the quadrilaterals cut into triangles | `6.9 x 10⁻²` |
| solids of tetrahedra (3: 4 and 10 nodes, stiffness, conductivity) | periodic finite elements | `1.6` to `3.1 x 10⁻⁸` |
| solids of triangles (4: 3 and 6 nodes, frames, expansion, conductivity) | finite elements of the plane | `5.0 x 10⁻⁹` to `2.0 x 10⁻⁸` |
| solids of 1-D SGs (3: plies, a gap) | a strip of triangles | `1.3 x 10⁻¹¹` to `2.3 x 10⁻⁸` |
| solids of regular grids (7: quadrilaterals, hexahedra, frames, voids) | voxels | `4.9 x 10⁻⁹` to `3.6 x 10⁻⁸` |
| solid of an O-grid of quadrilaterals (1) | the quadrilaterals cut into triangles | `1.0 x 10⁻²` |
| beam section of 3-node triangles (1: the honeycomb sandwich, plies at ±45 degrees, Timoshenko) | `section_stiffness` | `1.4 x 10⁻⁸` |
| beam sections of quadrilaterals (5: 4 and 9 nodes, voids, two materials, plies; three Timoshenko, two thermal) | the quadrilaterals cut into triangles | `9.2 x 10⁻³` to `0.17` |
| beam cell of hexahedra (1: periodic, Timoshenko) | the hexahedra cut into tetrahedra | `0.17` |

The 26 cases solved on the same discrete problems agree to the digits printed: among them
the plates of the 2-D SG of 3-node triangles (a honeycomb sandwich, 6,640 triangles), `A`
and `D` to `2.3 x 10⁻⁸` since the strains of the plate are taken at the points of
integration (§122; their displacements interpolated at the nodes left `D` `6 x 10⁻⁵` to
`1.2 x 10⁻⁴` higher). On the same triangles turned to 6-node ones (the layer of 10-node
tetrahedra tied across it), `A` and `D` are 0.17 to 0.35 % lower: the discretization error
of the 3-node triangles, which both codes share. The eight others differ by their
discretizations, as measured:

- *The plate of a 2-D SG of 42 bilinear quadrilaterals* (with a hole): morphoGen has no plate
  of quadrilaterals; cut into 3-node triangles, `A` is 0.3 to 6.9 % and `D` 0.05 to 1.4 %
  higher, and on 6-node triangles 0.1 to 3.1 % and 0.4 to 2.4 % lower: the reference between
  the two. A coarse mesh, solved by two different elements.
- *The conductivity of an O-grid of 256 quadrilaterals* (a fibre in a matrix): no regular
  grid for voxels; cut into 3-node triangles, the transverse conductivity is 1.0 % higher
  (0.23 % lower with 6-node triangles on the same nodes), the axial one, the mean of the
  phases, exact.
- *The `D` of the bimetallic strip*, which the manifest leaves out: its reference was
  computed with two 2-node elements per layer, `D` integrated at one point of each (the
  file says so). The mid-point rule misses `h³/12` of `∫ z² dz` over each element of
  height `h`, so the reference `D` is `15/16` of the exact one: morphoGen's laminate gives
  `16/15` of it to `3 x 10⁻⁸`, and `A` and `B` to the digits printed.

- *The beams of quadrilaterals and hexahedra* (6): coarse meshes (a rectangle of 4 x 2 4-node
  quadrilaterals, of two 9-node ones, a hollow square of 64, a square of two materials of 16,
  a box of plies at ±45 degrees of 224, a periodic cell of 4 x 2 x 3 hexahedra), cut into
  triangles or tetrahedra: another discretization. Against the converged values (6-node
  triangles, 8 x 8 of them in each quadrilateral, within `10⁻³` of 4 x 4) both are off by the
  same order: `GJ` of the rectangle of 4 x 2 7.5 % above in the reference, 26 % here, its `EI`
  4.4 and 9.4 %; the shear stiffness of the rectangle of two 9-node quadrilaterals 17 % in the
  reference, 14 % here; of the box 2.1 and 4.9 %, its axial thermal force 1.4 and 2.2 % off;
  `EA` exact in all (`DIFFERENCES`).

**The beams** are solved by `section_stiffness` (a 2-D SG) or `beam_stiffness` (a 3-D SG,
periodic along `y1`) about OpenSG's reference axis, the thermal resultants of OpenSG's sign
(the beam held straight, `-`), its `F2` and `F3` zero for Timoshenko's; `beam_case` gives the
same mesh, the voxels of a regular grid (the reference's discretization), the materials, the
axis, the reference matrix and the thermal resultants to another beam solver.

**The cross-check** (`cross_check`), as §304 checks Code_Aster (and §111 its linear studies): a cell of a plate of 288
10-node tetrahedra (two skins of an orthotropic ply turned by 30 and -60 degrees about `z`
over a core of a matrix with a stiff insert; expansions, conductivities and densities) and a
section of a fibre composite of 72 6-node triangles (the fibre's crystal turned out of the
plane by the Bunge angles (20, 35, 10)), written by `write_opensg` and run by OpenSG 2.4.0
(pip, in a virtual environment of its own; 2 to 5 s a run, most of it JAX's start). The
same discrete problems, the same laws to the digits that OpenSG prints:

| quantity | scaled difference |
|---|---|
| plate: `A, B, D`; thermal resultants; mass per unit area | `1.8 x 10⁻⁸`; `1.1 x 10⁻⁸`; `2.0 x 10⁻¹⁵` |
| solid of tetrahedra: stiffness, expansion, conductivity | `2.5 x 10⁻⁸`, `7.9 x 10⁻⁹`, `1.6 x 10⁻⁸` |
| section of triangles: stiffness, expansion, conductivity | `2.4 x 10⁻⁸`, `9.0 x 10⁻⁹`, `1.5 x 10⁻⁸` |
| the section as a beam: Euler-Bernoulli (4 x 4), Timoshenko (6 x 6), thermal resultants, mass | `1.4 x 10⁻⁸`, `1.4 x 10⁻⁸`, `3.9 x 10⁻⁹`, `3.6 x 10⁻⁸` |
| plate: transverse shear stiffness (another theory) | `7.3 x 10⁻³` |

A beam written by `write_opensg` (a rectangle 2 x 1 of 6-node triangles, isotropic) gives
`EA`, `EI22 = E b h³/12` and `EI33 = E h b³/12` to the digits printed, and the same prism of
10-node tetrahedra along `x` or along `z` the same law. The transverse shear of a beam is the
same theory in both: the energy of the stresses of the gradients of the moments with the
energy they share with those of Euler and Bernoulli (§305) gives OpenSG's 6 x 6, its
couplings included, on the fibre section and on the honeycomb sandwich of the test suite.

**The transverse shear of a plate** is not the same theory in the two codes. morphoGen's
plate cell gives the Reissner-Mindlin part of the bending-gradient plate of Lebee & Sab
(2011, §123), its laminates the shear stiffness of the equilibrium of cylindrical bending
(Whitney 1973, §229); OpenSG fits the shear stiffness of Yu's variational-asymptotic plate by
least squares (Yu, Hodges & Volovoi 2002), a fit made for laminates that OpenSG also applies
to 2-D and 3-D SGs. On the symmetric layups they agree closely: on the sandwich of nine
plies, Whitney's `F11` and `F22` differ from OpenSG's by `+1.1 x 10⁻⁵` and `-2.1 x 10⁻⁴`, on the
sandwich of five `+1.4 x 10⁻³` and `-1.7 x 10⁻³`; on the cross-check cell (thin skins turned
by 30 and -60 degrees) Lebee and Sab's diagonal is 0.55 to 0.73 % below OpenSG's, and on the
honeycomb sandwich `F11` 0.48 % above (its small `F12`, 0.2 % of `F11`, 10 % below). On a
bilayer of two isotropic layers of moduli 70 and 7 GPa they part: Whitney's `F` is 7,949 and
Lebee and Sab's 8,016 (converged), OpenSG's 9,622 from a 1-D SG with its reference at the
bottom, 9,550 with it in the middle, and 9,830 from the 3-D SG of the test suite
(`plate_cube_tet10_r1`): the fitted stiffness of an unsymmetric laminate depends on the
reference plane, which the shear stiffness of an equilibrium does not.

*The scheduled job.* `programs.yml` installs OpenSG with pip in a virtual environment of
its own (its JAX, basix and mpi4py kept apart from morphoGen's) and runs the tests of
`io.opensg` and `validation.opensg_cases` with it, the cases of the test suite fetched from
GitHub (`MORPHOGEN_OPENSG_CASES`), and the example `examples/opensg_cases.py`.

Sources: OpenSG at the commit 61a9dac (README, the input and output references, the theory
of the plate and the beam, `sg_utilities.read_sg`, `rotate_C_with_matrix`,
`elem_rotation_from_yaml`, `sg_gamma`, the manifest of `tests/solid` and `homo_check.py`);
W. Yu, *Multiscale Structural Mechanics* (Wiley 2025); W. Yu, D. H. Hodges, V. V. Volovoi,
*Int. J. Solids Struct.* 39 (2002) 5185; A. Lebee, K. Sab, *Int. J. Solids Struct.* 48
(2011) 2878; J. M. Whitney, *J. Compos. Mater.* 7 (1973) 403.
