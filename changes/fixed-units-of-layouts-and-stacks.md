The layouts of trusses (`morphogen.lattices.truss_layout`, `cell_layout`) and the stacks by integer
programming (`morphogen.laminates.optimize.milp_laminate`) no longer depend on the units of the
lengths, forces and strengths ([theory notes](../docs/theory.md) §341 and §343). HiGHS, which solves
their programs, compares the numbers that it receives with absolute tolerances. In metres, newtons
and pascals, the truss of a part of 50 µm to 100 mm came out up to 4 times too heavy, and that of a
cell of 1 m 2.1 times too dense, though `converged`; with lengths in micrometres, the stack of
largest buckling load, or the lightest one that resists a load, was declared infeasible, and
`proven` so; in kilometres, or in metres and gigapascals, a stack of 0.8 % of the largest buckling
load was proven the best. Beside a load of 1, `method="highs-ds"` left a load case of 10⁻⁷ without
forces. The programs are now written in units of their own sizes, loads and strengths, each load
case in its own, and their solutions given back in those of the user: the closed forms of the
trusses and the optimum of the enumeration of the stacks come out in every system of units tried.
Where several stacks share the optimum, another of them may come out than before. A program that
HiGHS refuses gives the status `failed`, no longer the proof that no stack exists. Under several
load cases, a truss that needs both ties and struts, with one strength 10⁻⁴ of the other or less,
was often refused because "no forces of the bars are in equilibrium": it has its layout.
`ground_structure_of` keeps every bar within a `radius` equal to the step of a grid (132 or 176 of
the 220 of a grid of 10 x 10 before, by the round-off) and refuses two nodes that coincide to the
round-off; `ground_structure` refuses divisions and a level that are no integers (2.7 was cut to 2,
1.9 to 1).
