**Toolpaths as G-code** (`morphogen.io.gcode`; [theory notes](../docs/theory.md) §203):
`write_gcode` writes a toolpath in plain G-code, in millimetres and absolute coordinates
whatever its unit, after a header of comments: each layer reached at its top, each path
by a travel (`G0`) and traced by printing moves (`G1`) at the feed rate of its speed (the
`laserspeed` or `depositionspeed` of its profile, or `speed`, a number or one per profile),
a dwell between layers (`G4 P`). A beam is switched on and off around each path by
commands of one's own (`on="M3 S{power}"` and `off="M5"` by default; `M106 S{power}` and
`M107` for a machine that reads those), the power written as given, with no conversion;
beads push filament along the axis `E`, relative (`M83`, the default) or absolute (`M82`),
the volume of their bead over the cross-section of the filament (1.75 mm by default), and
draw it back on the travels with `retract`. The numbers have a fixed number of decimals:
the same toolpath gives the same file. `read_gcode` reads G-code back, the files of other
programs too (moves, arcs `G2` and `G3` cut into chords within a tolerance, `G4`,
`G20`/`G21`, `G90`/`G91`, `G92`, `M82`/`M83`, the commands of the source), as the printed
paths of each layer with their filament, speed and power, the travels and the dwells.
`Toolpath.write` writes `.gcode`, `.gco` and `.nc` files with the options of
`write_gcode`. New public names: `io.write_gcode`, `io.read_gcode` and the module
`io.gcode` with its constants; new keyword arguments `**options` of `Toolpath.write`.
