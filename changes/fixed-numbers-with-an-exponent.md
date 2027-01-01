A number without a unit is in the units of the file, as the documentation says, however it is
written: YAML reads `2e-1` as a text, and a text without a unit was taken in metres or in pascals.
This concerns the limits of a process (`morphogen.printing`: `printability`, `--limit`) and the
values of the section `coextrusion` (`morphogen.config`). In a part in mm, `min_wall: 2e-1` was a
wall of 0.2 m, and the build volume `200 200 200` of `--limit` 200 m wide: a part of 400 mm passed
its check. Make those reports again. A text without a unit that was meant in metres or in pascals,
`min_wall: 2e-4` for 0.2 mm, is read in the units of the file too: write `0.2 mm`.
