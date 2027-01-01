The lightest trusses and cells (`morphogen.lattices`: `truss_layout`, `cell_layout`) and the stacks
proven by `morphogen.laminates.optimize.milp_laminate` are the same in any consistent units: HiGHS,
whose tolerances are absolute, solves them in units of their own. In m, N and Pa, cantilevers of 50
µm and 10 mm came out up to four times as heavy as the lightest and cells up to 8.8 times as dense;
the best stacks were "infeasible" in µm and MPa, or "optimal" at 0.98 of the best load or less in m
and GPa. Make again the layouts whose `bound()` is below their volume, and the stacks not made in m
and Pa, mm and MPa or in and psi. Several load cases with strengths 10⁴ apart or more are no longer
refused. Of layouts or stacks that share the optimum, another may come out.
