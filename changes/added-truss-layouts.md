Layouts of trusses: the pin-jointed truss of least volume chosen among the bars of a
ground structure by linear programming (plastic design; Dorn, Gomory & Greenberg 1964),
solved by HiGHS through scipy (`morphogen.lattices.truss_layout`, `cell_layout`,
`ground_structure`, `ground_structure_of`, `least_density`, `GroundStructure`,
`TrussLayout`; [theory notes](../docs/theory.md) §343, [lattice structures](../docs/lattices.md)
section 11). The ground structures are the grids of boxes in the plane or in space (the
bars within a `level`, none through a node), any set of nodes, or periodic cells; a part
takes the supports and loads of `lattices.conditions` (or masks and nodal forces), under
one or several load cases, a cell one or several macroscopic stresses, every node in
equilibrium, with strengths in tension and compression. The members are added from the
bars between near neighbours by the duals of the program (Gilbert & Tyas 2003; He,
Gilbert & Song 2019), central ones from HiGHS's interior point without its crossover
(8 programs on the cantilever of 40 x 20 divisions, against 26 to 35 with the duals of
vertices), until no bar of the ground structure is violated; the layout gives the areas,
the forces of each case, the volume or density, the virtual displacements and strains,
the largest violation and a lower bound. Its members become a `LatticeStructure` (struts
of radius √(a/π): frames of beams, voxels, 3MF) or, in a cell, a periodic `Framework`
(frames and their stiffness), and a figure. Checked against exact layouts (the two-bar
cantilever of equal and unequal strengths, 2PL/√(σ_T σ_C), in the plane and in space; the
three-bar truss under two load cases, 3P/√2σ0), the cantilever of He et al. at 20 x 10,
40 x 20 and 60 x 30 divisions (7.0747, 7.0454 and 7.0376 PL/σ0, theirs, 0.71, 0.30 and
0.18 % above the exact 7.024707829 that Graczykowski & Lewiński 2010 tabulate,
7.0247078278 by the closed form of Lewiński, Zhou & Rozvany 1994), the half strips of
strengths σ_T = κ σ_C of Graczykowski & Lewiński (κ = 2 to 9: 0.68 to 0.80, 0.31 to 0.33
and 0.19 to 0.20 % above their volumes on the same grids, and a load in each subdomain of
their nets for κ = 3, always from above), the member adding against the program of the
whole ground structure, and in cells the bound of a uniform stress,
`(|σ1| + |σ2| + |σ3|)/σ0`.
