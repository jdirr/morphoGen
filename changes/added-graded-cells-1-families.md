Graded cells: any periodic cell, optimized ones included, thickened and thinned about its
skeleton to other densities, with its conductivity and stiffness as laws of the density
(`morphogen.optimization.CellFamily`, `DensityLaw`, `sample_law`, `model_law`; [theory
notes](../docs/theory.md) §415). The members are nested, so that neighbours of different densities
join, and the skeleton keeps thin ones in one piece. `morphogen.analysis.periodic_skeleton` and
`periodic_distance` thin and measure any periodic image.
