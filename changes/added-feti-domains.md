Parts too large for one machine (`solver="feti"`, `morphogen.structures.Domains`; §394, [large
parts and clusters](../docs/structures.md#large-parts-and-clusters)): the mesh is cut into
subdomains that keep each grain whole, and an adaptive multipreconditioned FETI method solves
for the forces between them, on threads or on the ranks of MPI (`mpirun -n 32 morphogen
structure part.yaml --mpi`). `morphogen submit` writes the MPI job of a part for the usual
schedulers (`--launcher`). On one machine the multigrid solver stays the faster.
