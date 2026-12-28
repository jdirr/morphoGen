`track_fibres` looks for the second section of a fibre, whose motion is not known yet, within the
radius of a fibre (`first_shift`) instead of half of it: fibres at 45° and more to the axis are
followed from their first slice at a few pixels across ([theory notes](../docs/theory.md) §383). Pass
`first_shift` equal to `max_shift` for the former links; tracks near the axis hardly change.
