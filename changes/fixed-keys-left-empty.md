A key left empty in a [configuration file](../docs/configuration.md#configuration-files) (`figures:`
without a value) has its default, as if it were not there, or is refused by its name. Some were read
as `false` or as an empty list: the figures, the fields and the G-code of a laser sheet, the files of
a lattice, the fields and the local analysis of a structure, `cellular.realize`, the box `periodic:`,
the formats of the surfaces. A limit of the process left empty in `printability` (`overhang:`) was no
limit at all, without a word; `shear:` left the beams of a lattice without their shear. Others stopped
the run by a `TypeError`: a parameter of a model that has a default (`cell_size:`), `checks:` of
`printability`, the options of the solvers of other codes and of the surrogate of a lattice, `name:`
and `directory:` of the outputs, which named the files `None`; or were refused without their name:
the keys of a selection of nodes, of a loading, of a layer of a strand, `components:` of a support, the
options of the solver of the phase field. An option that is on or off takes
`true` or `false` (or 1 or 0) in every section, and nothing else: `gcode: 'no'` meant yes, and
`sharp_edges: 1` was refused.
