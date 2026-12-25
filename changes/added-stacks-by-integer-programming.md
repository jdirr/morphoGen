Stacking sequences by integer programming (`morphogen.laminates.optimize.milp_laminate`;
[theory notes](../docs/theory.md) §341; [the page of
laminates](../docs/laminates.md#3-choosing-plies-and-stacking-them)), after Haftka & Walsh
(1992) and Nagendra, Haftka & Gürdal (1992): the best stack of a `LaminateDesign`
proven, where the genetic algorithm finds good ones. A symmetric stack is a path of
binary variables from its mid-plane outwards, each laying an allele from a height (in
plies, or in a common divisor of their thicknesses where the bending stiffness counts),
so that `A`, `D`, the mass, the thickness, the cost and Whitney's buckling are linear in
them, and the rules of design are rows: balance, contiguity (across the mid-plane, where
the innermost plies double), shares, outer angles, positions, numbers of plies. An
unsymmetric stack has a path for each total thickness. The constraints that are not
linear (the strength of the load cases, the moduli of the membrane, `buckling="ritz"`)
are checked on each optimum, which is cut off when it fails, with every stack of its
plies where the failure does not depend on their order, and the program solved again;
an objective that is not linear takes every stack that meets the rules in turn. Whitney's
buckling holds the rows of the modes `m, n <= 8` to start with, and the critical mode of
an optimum is added where they lack it, the program solved again. HiGHS solves the
programs (`scipy.optimize.milp`, no new dependency), to a relative gap of 10⁻⁹; the
result is that of `optimize_laminate`, with what the programs proved (`MILPReport`: the
status, the bound, the gap, the programs, cuts, nodes and modes added). The stack
of §230 is proven in one program; on small designs the optimum is that of the
enumeration of every stack; 64 plies of stacks of two are proven in 17 nodes, above the
best of the genetic algorithm. Against the two papers (Haftka & Walsh's values from
their report, NASA TM-104033, 1991), in their units: the formulation is theirs (their
ply-identity binaries are the arcs of the path, the rows of contiguity Nagendra et al.'s
Eqs. 16–17 at every height), and the optima they print come out, the 16-ply stacks of
largest buckling load from `Ny/Nx` = 0.125 to 2.45, with the contiguity or a smallest
`A11`, the fewest plies under a buckling load, the 48-ply stacks of two plies; every
optimum of Nagendra et al. is that of the enumeration of its 3¹² stacks. Better stacks
than those printed: for the buckling alone at `Ny/Nx` = 0.25 (0.017 %; the stack printed
is the optimum with the contiguity), and under the strain limits and the contiguity at
0.125 and 0.25 (0.03 % over their genetic algorithm, 0.05 % and 0.45 % over their
linearized programs). Not in `milp_laminate`: Haftka & Walsh's ties broken by the largest
load factor among the thinnest stacks (a second program does it), and Nagendra et al.'s
strain limits with their objective of failure, open (the tests reach their exact optimum
by the compositions, whose strains do not depend on the order of the plies). Some of
their numbers are not those of their stacks: 1.02 for 1.033 at `Ny` = 45 lb/in in Haftka &
Walsh's Fig. 5, and the strains of four rows of Nagendra et al.'s Table 1. New public
names: `laminates.optimize.milp_laminate` and `laminates.optimize.MILPReport`;
`OptimizationResult` takes the field `solver`.
