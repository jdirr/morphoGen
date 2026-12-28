The conforming meshes of parts and of unions, intersections, differences and complements
of models follow their sharp edges by default (`sharp_edges=None`, as for the unions of
primitives); `sharp_edges=False` rounds them as before. Their meshes have fewer elements
at the same size, and take longer to make (86 s against 58 s for a gyroid part with a
shell and two skins).
