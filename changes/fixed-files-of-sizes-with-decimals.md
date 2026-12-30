The files of the samples of an RVE study whose sizes have decimals (`sizes: [1.6, 2.4]`): the
fields, the flows, the cracks, the grids for DAMASK and the tables of the hysteresis loops and of
the crack fronts were named by the whole part of the size alone (`balls_L1.vti` for
`balls_L1.6_0000_conductivity_periodic.vti`), and each sample overwrote those of the others. So did
an `outputs.name` or a sample given to `morphogen homogenize` with a dot in its name. The results
and the fits of the studies were right.
