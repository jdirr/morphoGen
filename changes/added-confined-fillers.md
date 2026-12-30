Fillers at their own bulk modulus: on 10-node tetrahedra in finite strains with
`integration="bbar"`, the pressures of the elements are unknowns of Newton's iteration for
phases of Poisson's ratio 0.49 or more (`mixed` of `NonlinearFEProblem`;
[theory notes](../docs/theory.md) §433). The solution is the same, and a cell filled with a
silicone of 1.18 GPa is pressed by 30 % in less than a minute, where 10 % took ten. The results of
a path in finite strains have the `volume_ratio` of each phase, and a run warns of a nearly incompressible
phase whose mean volume has changed by more than 2 %: its stress then follows from its bulk modulus.
