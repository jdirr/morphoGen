`morphogen.lattices.ground_structure_of` refuses nodes given twice to round-off (closer than 1e-8
of the longest bar) like those given twice exactly. Closer than about 1e-9, each lost bars to the
other, and the lightest trusses and cells were too heavy: by half for a cantilever of two bars.
Make the layouts of such nodes again. When HiGHS does not solve the program of the first bars,
more bars are tried, and "no forces of the bars are in equilibrium" is said only where it is true:
of 322 layouts made hard on purpose, all with a solution, 3 stop with an error and not 6. The
others are the same.
