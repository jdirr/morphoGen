# 200. CAD files as the envelope of a part: units, faces and meshes (`io.cad`)

**Reading.** STEP (ISO 10303-21, the protocols AP203, AP214 and AP242), IGES and BREP files
are read by the OpenCascade kernel that gmsh carries. A STEP file declares its unit of length
in the global units of its representation context (`SI_UNIT` with the prefix of the metre,
or a `CONVERSION_BASED_UNIT` such as the inch, which morphoGen reads to report it), an IGES
file in the units flag of its global section; the reader converts the coordinates to the
unit asked for during the transfer, exactly. A BREP file has no unit, and a file whose
declaration is overridden (`file_unit`) is read as written: there the shapes are kept and the
results scaled (coordinates by $s$, areas by $s^2$, volumes by $s^3$), since a dilation of
the shapes turns their planes and cylinders into splines (a cylinder then loses 1e-3 of its
volume). The volumes and areas are the integrals of the kernel on the exact surfaces. The
trimmed surfaces of an IGES file that bound no solid are sewn, each group of surfaces whose
boxes touch into the shell of a solid. Solids that touch are cut by each other (the
fragments of their union): they share the faces of their contact, which are then not on
the envelope, and their tetrahedra are conforming across them. The solids take the names
of the products of a STEP file. gmsh 5 writes solids that share faces as one non-manifold
product (`Geometry.OCCWriteSTEPNonManifold`, on by default), which names none of them:
morphoGen turns it off where it writes its own parts (`shape_step`, the parts of the
verification), a product for each solid as gmsh 4 writes them.

**The envelope.** The faces of the solids are triangulated (their largest triangle a
thirtieth of the diagonal of the box, finer where they curve), each face consistently. The
faces are oriented together by their shared edges: an edge runs once in each direction on a
closed oriented surface, so that two faces whose triangles run along a shared edge in the same
direction have opposite orientations, and a traversal of the graph of the faces flips them
consistently. A connected shell is then turned outwards when its signed volume
$\tfrac16\sum_k a_k\cdot(b_k\times c_k)$ is negative, and the shells nested inside another
(an odd number of shells around them, by the parity of the crossings of a ray) are the
cavities of its solid, turned inwards of themselves. A triangle mesh (STL, OBJ, PLY, OFF,
3MF, 3DM) is oriented the same way, triangle by triangle; its faces are the pieces of its
surface between its edges of dihedral angle above `angle`, split where a piece could not be
parametrized for remeshing, each outer shell a solid with the shells inside it as cavities.
Every face of the boundary keeps its number at each reading of the same file with the same
options, which the boundary conditions name.

**Meshes.** gmsh meshes the solids by tetrahedra (Delaunay, then improved by its
optimizers, the slivers removed), of size `size` at most and refined to `curvature`
elements along a turn of a curved face; the middle nodes of the 10-node elements are put on
the faces of the CAD geometry, so that their edges follow the curved faces (isoparametric
elements; the ratio of their volume element to that of their straight tetrahedra checked
positive). The boundary faces of the elements are labelled by the triangles of the faces of
the kernel, matched by their corners. gmsh 4.13 and later mesh them; gmsh 5 puts fewer
nodes inside the solids at the same size. The optimizer of Netgen that gmsh 4 runs
(`Mesh.OptimizeNetgen`) also splits the longest edges, which inserts nodes, while that of
gmsh 5 (Netgen 6.2) only moves nodes and reconnects elements: a cube of side 10 meshed at
1 has 1 088 nodes of 4-node tetrahedra with gmsh 5 against 1 244 with gmsh 4, a plate 4
thick meshed at 4 none inside against 69, and the beam 1 × 1 × 10 of the tests, meshed at
0.5, 481 10-node elements against 808. The optimizer of Netgen still raises the quality of
the elements of gmsh 5 (the worst of a plate with a hole, 0.43 against 0.26 without it).

**Proprietary formats.** CATIA V5 and SolidWorks export their documents as STEP through their
automation interfaces (`CATIA.Application`: `Documents.Open`, `ExportData(target, "stp")`;
`SldWorks.Application`: `OpenDoc`, `SaveAs3` of a copy), which morphoGen drives on Windows
through the package pywin32.

**Checked** (`tests/test_cad.py`): a box, a cylinder and a plate with a hole made by the
OpenCascade kernel and read at their exact volumes and areas to 1e-12, their envelopes closed
and outward; a STEP file in metres read in metres and in millimetres, one in inches, the
declaration overridden; an IGES file of trimmed surfaces sewn into a cylinder and a box at
their exact volumes; a BREP file in centimetres; two boxes that touch, named, their contact
inside, their tetrahedra conforming; the plate meshed by 10-node elements at its volume to
1e-5, each CAD face covered by the faces of the elements at its area (the sides exactly, the
hole to 1e-4), the boundary closed (its vector areas summing to zero, their first moment the
volume); an STL box and a box with a cavity, read with their faces and meshed with the cavity
left out; a CATPart and an sldprt converted by fake automation objects, the other formats
refused with what to do.
