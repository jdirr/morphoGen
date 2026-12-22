# 146. Meshes for LS-DYNA and ANSYS (`io.structural`)

The voxel meshes (8-node bricks) and the tetrahedral meshes of morphoGen go to the codes of
structures with their phases and their elastic materials (morphoGen writes Abaqus inputs
with periodic constraint equations already).

**LS-DYNA** (`.k`, the keyword format of its manual): `*NODE` (numbers in 8 columns,
coordinates in 16) and `*ELEMENT_SOLID` (the number, the part and eight nodes in 8 columns
each: 80 columns), a 4-node tetrahedron as a degenerate brick repeating its fourth node
($n_1\,n_2\,n_3\,n_4\,n_4\,n_4\,n_4\,n_4$); a `*PART` per phase (`pid = phase + 1`) with
its `*SECTION_SOLID` (ELFORM 1, the one-point brick; 10, the one-point tetrahedron) and,
for an isotropic elastic material, its `*MAT_ELASTIC` (density — 1 when none is given —,
Young's modulus, Poisson's ratio), these cards in the free format of commas that LS-DYNA
reads; the nodes of the six faces of the box as `*SET_NODE_LIST_TITLE` (`X0` to `Z1`), for
the boundary conditions. Linear elements only (the 10-node tetrahedra are refused).

**ANSYS Mechanical APDL** (`.ans`, commands of `/PREP7` read by `/INPUT`): the element type
(`SOLID185`, the 8-node brick; `SOLID285`, the 4-node tetrahedron; `SOLID187`, the 10-node
tetrahedron), the isotropic elastic materials (`MP,EX`, `MP,PRXY`, `MP,DENS`; `MAT = phase +
1`), a command `N` per node and `EN` per element (`EMORE` for its nodes beyond eight),
`TYPE` and `MAT` before the elements of each phase, and the components of the nodes of the
faces selected by their location (`NSEL,S,LOC`, `CM,X0,NODE`...).

The node orders are those of morphoGen's meshes, which are Abaqus's and those of the three
element types: the lower face of a brick counter-clockwise seen from inside then its upper
face; the middles of the edges of a 10-node tetrahedron in the order 1-2, 2-3, 3-1, 1-4,
2-4, 3-4. The units are those of the mesh and of the materials, as given. The files are
written to the formats of the manuals of the two codes, checked by their own reader
(LS-DYNA's) and their structure; neither code runs here.

Validated in `tests/test_structural.py`: a voxel mesh of two phases written for LS-DYNA and
read back node for node and element for element, its parts, materials, sections, node sets
and columns; 4-node tetrahedra repeating their fourth node, the comment of a phase without
material, quadratic tetrahedra refused; the APDL input of the bricks (element type,
materials, a command per node and per element, the components of the faces), of linear and
quadratic tetrahedra (SOLID285, SOLID187 with `EMORE`); a run that writes both.
