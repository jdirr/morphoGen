Bodies that touch one another in a mesh file, such as STL, are read as so many solids, and a cavity
that touches the outside of its solid at one point as a cavity (`read_cad`, `morphogen.io.cad`).
Whether a body was inside another was read from one of its corners, even where this corner was on
the surface of the latter: a pin of 8 sides in the bore of a plate was read as a cavity (6,069 mm³
for 7,200), and a cube of 4 mm with a cavity of 1.33 mm³ as two solids (65.33 mm³ for 62.67). In a
CAD file the volumes were right, but the triangles of the part (`surface`) could turn outwards
around such a cavity.
