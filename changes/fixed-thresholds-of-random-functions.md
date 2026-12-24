The thresholds that give the random functions (`boolean_function`, `dead_leaves_function`,
`alternate_function`, `hierarchical_function`...) their volume fractions are found to their own
precision, whatever the largest height that can be drawn. They were moved up by 1e-7 of that
height: for `volume_fraction: 0.3` with lognormal heights of coefficient of variation 5, 0.299 of
solid, and 0.268 at 30. Where a function keeps one value over a part of the space (between the
functions, or under cylinders of one height), the threshold stands on the side of this value that
gives the nearest fraction, but for an empty or a full space, and a warning says what is obtained if it
is not about what is asked. Cylinders of one height over 0.86466 of the space gave no solid at all for
`volume_fraction: 0.86466`; the template `hierarchical_function` asked for 30 % of functions that cover
16 % of the space, and has more of them now. The fractions of `sequential_cox_function` and
`coupled_alternate` with cylinders of all heights were up to 0.009 off.
