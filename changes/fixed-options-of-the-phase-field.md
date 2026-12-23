The options of the alternate minimization of the phase field (`homogenization.fracture`,
`PhaseFieldProblem`, the specimens in bending and those of a section) are read as every other number,
and a wrong one is refused by its name when the file is read: `max_staggered: 0` stopped the run by an
`UnboundLocalError`, `max_staggered: .inf` by an `OverflowError`, `2.5` was cut to 2, `tol: true` was a
tolerance of 1.
