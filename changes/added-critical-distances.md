Critical distances (`morphogen.homogenization.critical_distance`; [theory notes](../docs/theory.md)
§320): El Haddad's length of a threshold and a plain limit (`critical_length`); the point,
line and volume methods (`CriticalDistance`, `along`; the ball of radius `1.54 L` whose
radius Bellett et al. chose, found again from the field of a crack); the inverse search of
the length from a plain and a notched strength (`inverse_length`) or of the length and the
intrinsic strength from two notches (`two_notches`), the lengths of lives as a power law
(`length_of_life`); means over balls of the solid in each point's phase on voxel grids and
over points (`ball_mean`). `fatigue` and `path_fatigue` take `distance=` (the volume
method), and a configuration `homogenization.fatigue.distance`: the fields of a cell read
over balls before the criteria judge them.
