The thresholds that give the random functions (`boolean_function`, `dead_leaves_function`,
`alternate_function`, `hierarchical_function`...) their volume fractions are found to their own
precision, whatever the largest height that can be drawn. They were moved up by 1e-7 of that
height: for `volume_fraction: 0.3` with lognormal heights of coefficient of variation 5, 0.299 of
solid, and 0.268 at 30. A fraction given to four digits or more that is what the functions cover is
theirs: with cylinders of one height over 0.86466 of the space, `volume_fraction: 0.86466` gave no
solid at all. Where no threshold gives the fraction asked (the space without any function is all at
one level), a warning says what is obtained: the template `hierarchical_function` asked for 30 % of
functions that cover 16 % of the space; it has more of them now, and its 30 %.
