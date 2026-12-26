The limit analysis (`LimitAnalysis`, `FrameLimitAnalysis`; [theory notes](../docs/theory.md) §338 to
§340) gives the same bounds in any units of length and of stress, along directions of any size. Its
programs held these numbers as they were written, while the tolerances of their solver are absolute
for small ones: it stopped far from the optimum without a word. In pascals, the lower bounds of
cells of 250 MPa along directions of 1e8 Pa were 30 to 2600 times too low in 24 examples. In metres,
the lower bound of the moment of a plate 0.1 mm thick was 176 times too low, and a cubic lattice of
period 0.1 mm, its struts cut into two to four elements, was as many times too strong in shear. A
honeycomb of 100 MPa was 87 times too strong with walls of 1e-7, and 120 times too weak with walls
of 1e4. The programs are now written over the scales of the problem, a small limit is found again in
a unit of its size, and the results come back in the units given.

The bounds of the limit analysis are those of admissible fields: the stresses and the velocities
that the solver leaves are replaced by the closest ones that satisfy their equations and their
criteria. A lower bound could be above the exact limit: 0.019 in place of zero for a plate with holes
650 times wider than thick. The bounds of plates hundreds of times wider than thick no longer depend
on their width. Meshes of thin walls keep their bounds in shear: walls of a thousandth of
the period had a lower one up to nine times too low, and no upper one. The report of each program
(`info`) tells how far its bound is from the optimum (`gap`), with a warning beyond 1 %. The upper
bound of a frame is the optimum that the dual objective tells. Where the lower bound is infinite, so
is the upper one, which could be `nan`.

Directions, rates and strengths of a limit analysis that are not finite numbers, and the unknown
components of a rate, are refused by name. The rays of `domain` for a plate, in the plane of a force
and a moment, are evenly spaced with the moment over the thickness, whatever the unit.
