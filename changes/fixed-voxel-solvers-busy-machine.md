On a machine whose cores other processes keep busy, the solvers on voxels took 10 to 100
times too long on small images, each of their parallel loops waiting for its threads: the
FFT solver and its loading paths, the coupled laws, the flow through the pores, the phase
field and the cells of the optimization (`morphogen.homogenization`,
`morphogen.fracture.phasefield`, `morphogen.optimization.cell`). They now run on one thread
where it is faster, as the finite elements do ([theory notes](../docs/theory.md), §12).
The permeability computed with several threads, whose last digits depended on their number,
is now that computed with one.
