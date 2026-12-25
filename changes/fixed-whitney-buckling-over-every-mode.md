Whitney's buckling of a simply supported panel (`laminates.optimize.whitney_buckling`,
the buckling of `LaminateDesign` and so of the genetic algorithm and of
`enumerate_designs`) took the least of the modes of at most 8 half-waves each way, and
overrated the long and wide panels whose critical mode has more: an all-90° stack of
graphite-epoxy under `Nx` by 1.4 %, 11 % and 51 % at `a/b` = 5, 6 and 8, where it
buckles in 9, 11 and 14 half-waves, and more under a transverse tension. It is the least
over every mode now ([theory notes](../docs/theory.md) §230): at each number of half-waves
across the panel the load factor falls, then rises, with the number along it, so it is
least at one of the two numbers next to the ratio that minimizes it, and a lower bound on
the modes of more half-waves stops the search, which evaluates a few modes where it took
64. `modes` is `None` (every mode) by default; `modes=8` keeps the former search. The
integer program adds the critical modes of its optima to its rows (`MILPReport.modes`,
§341). The results of the theory notes do not change (§230, §341: the panels of the
papers buckle in at most 7 half-waves).
