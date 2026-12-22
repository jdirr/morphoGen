`morphogen printability --solid K` writes the phase K that it checks: the part of `--output` and
the toolpath of `--toolpath` were those of the phase 1. So do `mg.export` with
`printability={"process": ..., "solid": K}` and the toolpath of a run whose section
`printability` gives `solid`. The option takes several phases everywhere (`--solid 1 --solid 2`,
`solid=(1, 2)` in `mg.export` and `part_surface` too), in one closed surface: two phases that
touch make one body. Their toolpath was cut along their interface where it fell on the points of
the layers. See [printing](../docs/printing.md).
