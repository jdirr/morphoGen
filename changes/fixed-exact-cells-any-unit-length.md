The exact cells of a tessellation (`cell_complex()`), what is made of them (the meshes and
the view of a polycrystal, the statistics of its cells, the models `harmonic` and
`defective_polycrystal`) and the polyhedra of `boolean_polyhedra` and `concrete` no longer
depend on the unit of length. Grains of micrometres given in metres stopped with "the
tessellation is degenerate" or an error of Qhull, and so did a box of 1e6, or a box of 0.01
that held a thousand cells: the linear programs that find a point in each cell have absolute
tolerances. They are now solved in a unit where the cells have a size near one. The cells of
the usual sizes (a box up to 1e4, cells at least 1.7e-3 apart) are the same to the last digit.
