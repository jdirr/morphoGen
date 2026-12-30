Cylinders, fibres, aggregates, flats, dead leaves and random functions of random sizes no longer
lose their widest grains either. Their closed forms took means over sizes of equal probability,
which miss the few grains that carry much of the volume. For unbounded laws (lognormal, gamma,
Weibull, normal) and normal laws cut at a largest size, they now go up to the largest size drawn
([theory notes](../docs/theory.md) §1). With lognormal sizes of a coefficient of variation of 0.6,
at a fraction `p` of 0.3:

- Realizations change where a fraction or a coverage asked sets an intensity or a threshold, and now
  have it. `BooleanAggregates` asked at 0.10 gave 0.117. Asked at 0.30, `BooleanFunction` and
  `DilutionFunction` gave 0.36, `DeadLeavesFunction` 0.345 and `BooleanVarieties` up to 0.344. The
  other random functions of primary functions change in the same way: alternate, hierarchical,
  coupled, sequential, restricted, and of several components.
- The covariance at the distance 0 is the fraction. It was off by 5 % of `p (1 - p)` for
  `BooleanCylinders` (24 % with round caps), 3 % for `PoissonFibers`, 13 % for `BooleanAggregates`
  and `MultiBoolean`, 9 % for `SequentialCoxBoolean` and `ConditionalDeadLeaves`, and 5 % for
  `HierarchicalBoolean`. The fractions of `ThreePhaseBoolean` were off by up to 22 %, that of the
  cells of `CompositeDeadLeaves` by 7 %.
- The integral range of few cylinders was 33 % too small (79 % with round caps), that of
  `DeadLeavesModel` 64 %, that of `DilutionFunction` up to 92 %, and the variance of the images of
  `ThickSlice` 33 %.

Normal laws of a deviation of 0.6 times the mean, cut at 3 times it, missed less: at the distance
0, 1 % of `p (1 - p)` for `BooleanCylinders` (7 % with round caps) and 3 % for `BooleanAggregates`.

Flat random functions (`primary: cylinder`) now take the exact probability that a height exceeds a
level, for the other bounded laws of heights too (uniform, LSW, power law). Realizations change
there as well where a fraction asked sets a threshold: asked at 0.30, it was off by up to 0.01 for
`CoupledAlternateFunction` and `SequentialCoxFunction` (by its closed form, which is an
approximation), 0.007 for `BooleanFunction` and `MultivariateFunction` (at a coverage of 4), 0.005
for `DeadLeavesFunction` and less than 0.002 for the others. The phases that the theory of
`MultivariateFunction` gives were off by up to 0.04 (0.05 for a cut normal law).

The closed forms are now within 0.1 % of `p (1 - p)`, 0.5 % for the covariances between two
components of `MultivariateFunction`. The integral ranges are within 0.4 %, 6 % for a
`DilutionFunction` as high as wide, to which sizes too large to be drawn contribute. Constant and
measured sizes keep their values, and so do the other bounded laws, flat random functions apart.
Most covariances take a few milliseconds more, those of cylinders with round caps 0.3 s for 20
distances instead of 0.12 s; the flat random functions that change are faster, 6 ms on lines instead
of 2 s. `MultiBoolean` of two laws of 3000 measured sizes takes 0.5 GB of memory instead of 5.2.
