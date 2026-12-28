The order of the paths of a toolpath (`toolpath(..., order="ranks")` or `"free"`,
`Toolpath.ordered`; [printing](../docs/printing.md#toolpaths), [theory notes](../docs/theory.md)
§203): the moves between the paths, which print nothing, are shortened by a search from
nearest path to nearest path, then 2-opt and moves of short runs of paths. The contours
stay before the hatches or the infill, rank by rank from the boundary inwards or mixed.
`Toolpath.travel` and `ToolpathLayer.travel` give the length of these moves: for a bcc
lattice of 10 mm by laser, 277 m as traced and 54 m once ordered, for 136 m of contours
and hatches. By default the paths are printed as traced, as before. In a configuration:
`outputs.toolpath: {order: ranks}`.
