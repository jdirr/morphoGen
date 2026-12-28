The surfaces written for printing keep their sharp edges and their rims on the faces of
the box (`morphogen.mesh.surface.sharpened`, after the feature meshing of the same
paper): `part_surface(..., sharp=None)` and `write_part(..., sharp=None)` restore them
by default, closed and oriented; `sharp=False` keeps the surface of the marching cubes.
