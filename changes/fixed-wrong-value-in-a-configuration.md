A wrong value in a [configuration file](../docs/configuration.md#configuration-files) gives a
message that names its key and what is expected (`domain: expected a mapping (key: value),
got 5`), never the traceback of a `TypeError`: `domain: 5`, `analysis: true` or
`outputs: {geometry: false}` ended in one, and so did wrong options of the laser sheets, the
lattices, the structures and the optimizations. The laws of the materials, the models, the
loadings and the paths name the wrong value in the same way (`hyperelasticity.lock: expected a
number, got 'stiff'` where it read `could not convert string to float`), and the shape and the
size of the `voxels` and the sizes of the `rve` are checked when the file is read, not when the
image is computed. A parameter that a model needs is missing when its value is empty (`radius:`
without a number was accepted, and the generation failed).
