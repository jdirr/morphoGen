The load at which a crack appears at a notch, a hole or a pore, by strength and energy together
(the coupled criterion of Leguillon 2002; `morphogen.fracture.onset`; [theory
notes](../docs/theory.md) §439), with the length of the crack, its arrest and the size effect:
sharp notches in closed form (`notch_onset`), holes in a wide plate (`hole_path`), any body meshed
in its plane by finite elements that give the cracks of every length from one solution
(`body_path`), and the first crack of a cell with pores or of a notched body, in a solid of one
phase or of several, whose interfaces may be weaker (`CrackOnsetProblem`; the property `crack_onset`
and the template `homogenization_crack_onset`). With 20 % of cylindrical pores, a glass cracks at
17 % of its own strength if they are a millimetre in radius, at half of it if they are a micrometre.
Against published tests, nothing being fitted, the loads of 38 notched specimens are 2 % too low on
average (7 % in absolute value); those of 44 notched beams 14 % if the root of the notch is taken as
sharp, 4 % if its radius is 25 µm; those of drilled plates within 11 %. Another set of drilled plates
broke at 1.3 to 1.6 times the load computed with the toughness that its authors measured on a crack in
growth: enter that of cracks that start at once.
