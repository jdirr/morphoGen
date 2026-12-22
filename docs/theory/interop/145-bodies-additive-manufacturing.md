# 145. Bodies for additive manufacturing: surfaces that tile their box, layers of TPMS, 3MF and STEP (`mesh.surface`, `io.printing`)

**Bodies that tile the box.** A part printed in several materials is a set of closed
bodies that share their interfaces exactly. Marching cubes (Lorensen & Cline 1987) on the
implicit function of each phase gives the same interface points to complementary
functions ($\varphi$ and $-\varphi$ cross zero at the same point of each edge), but the
caps that close each body at the faces of the box do not match: on the voxel centres, the
crossing of an edge from the last centre to a padding far outside lies near the centre,
and each body joins its interface to the face by its own oblique wall (the solid and the
void of a sheet gyroid on $32^3$ voxels add up to 0.993 of the box).
`phase_surfaces` samples the functions at the nodes of the grid, the faces of the box
included (`node_grid`: $n + 1$ centres from face to face), pads them by the mirror
$\ell + |\varphi - \ell|$ about the level $\ell$ — the crossing of the padded edges half a
cell out of the faces, on the side of the body only — moves those crossings back onto the
faces, drops the walls it flattens and merges the vertices that meet. The caps of
complementary bodies are then the two sides of the same zero curves on each face, and
the bodies tile the box: closed (each edge of two triangles), their volumes adding up to
the box within $10^{-12}$, their interior vertices the same (sheet and network TPMS, an
octet lattice). Layers with more than two phases tile it within the resolution of their
thinnest layers.

**Layers of a TPMS** (`tpms_layers`). With the variable $v$ of the variant ($\varphi$,
$|\varphi|$ or $-\varphi$, §140) and the fractions $f_k$ of the layers, the bounds
$t_k = F_v^{-1}(f_1 + \dots + f_k)$ (the quantiles of $v$ over the cell) make the phase
$k$ the band $t_{k-1} < v \le t_k$ ($t_0 = -\infty$) and the phase 0 the rest $v > t_n$
(none when the fractions add up to 1): from a sheet, the sheet and then the layers on both
of its sides; from a network, the network
and the layers around it. The function of the band $k$ is the first-order distance
$\max(t_{k-1} - v,\ v - t_k)/|\nabla\varphi|$, and adjacent bands share their zero sets.

**3MF** (3MF Consortium, core specification 1.3). A ZIP package of three parts (the
content types, the relationships, the model `3D/3dmodel.model`), the model a resource of
base materials (one per body: its name and display colour) and an object of type `model`
per body, its vertices and triangles (counter-clockwise seen from outside) and its
material (`pid`, `pindex`), each placed in the build; the unit of the coordinates is the
model's (`millimeter` by default). A slicer prints each body in its own material.

**STEP** (ISO 10303-21 and the schema of AP214, `AUTOMOTIVE_DESIGN`). Each body a
product (product, formation, definition, shape) and a shape representation in a context of
length units (`SI_UNIT(.MILLI.,.METRE.)`). `kind="solid"` (the default) writes each
connected piece of a body (its faces joined by their vertices) as a
`MANIFOLD_SOLID_BREP`: a `CLOSED_SHELL` of `ADVANCED_FACE`s, each a `PLANE` (through its
first vertex, along its outward normal) bounded by an `EDGE_LOOP` of three
`ORIENTED_EDGE`s, each `EDGE_CURVE` (a `LINE` between two `VERTEX_POINT`s) shared by the
two faces of the edge; `kind="faceted"`, lighter, writes `FACETED_BREP`s of
`FACE_SURFACE`s bounded by `POLY_LOOP`s of shared points, which readers take as shells.
OpenCascade 7.8 (the kernel of FreeCAD) reads the solids as valid solids at the volumes
of their surfaces within $10^{-9}$: the three pieces of a gyroid sheet cut by its box, its
void, an octet lattice of 63 168 faces.

Validated in `tests/test_printing.py`: the solid and the complement of a sheet gyroid, of
the network of an I-WP and of an octet lattice, closed, their volumes adding up to the box
within $10^{-12}$, the same interior vertices; the nodes of a grid; the layers of a gyroid
(fractions within 0.01, the bands, the functions of the three phases negative exactly on
their voxels and at points, the three bodies tiling the box within $10^{-3}$, read back);
a 3MF package of two bodies, its parts, names, colours, unit and meshes read back; the
STEP files of the two kinds, their entities (an `EDGE_CURVE` per edge), the faceted bodies
read back at their volumes; OpenCascade's solid of an octet lattice (where `cadquery-ocp`
is installed); the surfaces of a run: the STL of the solid by default, the bodies of every
phase as STL, 3MF and STEP, the errors of the configuration.
