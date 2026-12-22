`outputs.damask: true` writes the DAMASK files of every model of grains with orientations: EBSD
maps, seeded grains, nested grains, harmonic structures, dead leaves, growths that leave no
matrix and stretched tessellations, as the interface did; the configuration files took the
Voronoi and Laguerre tessellations alone. A phase that is not that of the grains (between the
grains of a tessellation with a `boundary_thickness`), which the files would lose, is refused by
both: `write_damask` takes the `image` of the phases to check it.
