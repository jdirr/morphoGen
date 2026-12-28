Loading paths followed by their arc length (`NonlinearFEProblem.run(path,
control=ArcLength(...))`; [theory notes](../docs/theory.md) §351): the load factor of a
proportional path of strains is an unknown of each step, under Crisfield's constraint on
the fluctuation (the affine part would hide a strut that snaps), through limit points and
snap-backs; after a failure at a kink (a law that starts to soften), the step starts
again from the tangent ahead, in the direction along which it dissipates (measured against
the elastic unloading of the structure as it is, plastic and damaged); where the
tangent is indefinite (past a snap) and multigrid fails, its iterations solve a shifted
tangent, the equilibria unchanged (`LinearSolver.solve` takes a `maxiter`).
