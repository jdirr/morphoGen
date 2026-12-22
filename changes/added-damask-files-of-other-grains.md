`outputs.damask: true` writes the DAMASK files of every model whose grains, blocks or fibres have
orientations, as the interface did: EBSD maps, seeded and nested grains, harmonic structures, dead
leaves, growths that leave no matrix, stretched tessellations, the grains of steels, of titanium
and nickel alloys, dendrites, precipitates, wood, textiles... The configuration files took the
Voronoi and Laguerre tessellations alone. A phase that is not that of the grains (between the
grains of a tessellation with a `boundary_thickness`), which the files would lose, is refused by
both: `write_damask` takes the `image` of the phases to check it. A model of one's own whose
realizations have orientations says it by its attribute `oriented`.
