A negative smallest `stiffness`, as `A16`, `D16` or `nuxy` may need, holds in every search of
`morphogen.laminates.optimize`. `enumerate_designs` and `optimize_laminate` accepted the stacks
that break it, and `milp_laminate` those below a negative Poisson's ratio. Among stacks of 8
carbon plies at 0 and -45° with `A16` of at least -10⁶ N/m, the best had a strength factor of 254;
the right one has 32. Make again the stacks designed with a negative limit; those with positive
limits do not change. A smallest stiffness or `buckling_factor` that is not a number is refused:
most searches ignored it.
