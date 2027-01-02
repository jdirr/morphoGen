A cavity that touches the outside of its solid at one point is read as a cavity (`read_cad`,
`morphogen.io.cad`). In a mesh file, such as STL, it was a second solid: a cube of 4 mm with such a
cavity of 1.33 mm³ was read at 65.33 mm³, for 62.67. In a CAD file the volume was right, but the
triangles of the part (`surface`) could turn outwards around such a cavity.
