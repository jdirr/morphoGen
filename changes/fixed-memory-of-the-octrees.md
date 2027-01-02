The octrees of the meshes without a grid (`mesh.exact`) hold a quarter to two thirds less memory: they
look at 8192 cells at a time, whatever their number, and the functions of a tree of shapes no longer
keep their values until Python's next collection. The meshes are the same.
