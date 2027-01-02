Bodies that touch, hardly miss or overlap one another in a mesh file, such as STL, are read as so
many solids, pillars sunk in the walls of a closed box too, and a cavity that touches the outside of
its solid, or whose facets cross it, as a cavity (`read_cad`, `morphogen.io.cad`). Whether a body
was inside another was read from its first corner, even where this corner was on the surface of the
latter or just across it: a pin of 8 sides in the bore of a plate was read as a cavity (6,069 mm³
for 7,200), four pillars sunk by 1 mm as four cavities of their box, and a cube of 4 mm with a
cavity of 1.33 mm³ as two solids (65.33 mm³ for 62.67). In a CAD file the volumes were right, but
the triangles of the part (`surface`) could turn outwards around such a cavity.
