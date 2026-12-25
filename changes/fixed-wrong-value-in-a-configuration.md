A wrong value in a [configuration file](../docs/configuration.md#configuration-files) gives a
message that names its key and what is expected (`domain: expected a mapping, got 5`), and no
longer the traceback of a `TypeError`: `domain: 5`, `analysis: true` or `outputs: {geometry:
false}` ended in one, and so did wrong options of the laser sheets, the lattices, the structures
and the optimizations. The laws of the materials, the models, the loadings and the paths name the
wrong value in the same way (`hyperelasticity.lock: expected a number, got 'stiff'` where it read
`could not convert string to float`). The numbers are checked when the file is read, not when
they are used: the `steps` of the certification of a design against fracture stopped the run once
the design was found, the `resolution` of a filled part once the part was solved, the shape of the
`voxels` when the image was computed, an unknown unit of `printability` once the structure was made,
the `sense`, the `axes` or the nodes of the optimization of a lattice once the lattice was solved. The
numbers that mean nothing for the design of a cell are refused too: voxels of a negative size gave a
wrong design without a word, no iteration at all (`iterations: 0`) a design of value NaN. The wrong
parameter of a model inside another one is told with its place (`model.inner: model.radius: ...`),
a design made of a void by what its material is (`optimization.material`).

A whole number may be written `64.0`, which stopped the run at places, but `2.7` is no longer cut
to 2 where one is expected, nor `true` read as 1. `false` puts off an optional section, and `.inf`
still means no limit where a limit is expected. A key that is needed is missing when its value is
empty (`radius:` without a number was accepted, and the generation failed), a number may be left
empty in a list only where it is a bound or a free component (`[400, null]`; the `size: [null, 4,
4]` of a part was accepted), and an empty `unit:` of the domain is no unit (it was one named
None). A list has the length that is expected: a table of three columns was read as pairs, one
number after the other (the hardness against the temperature of a sheet). From Python, the numbers of
NumPy are taken where those of Python are (`anisotropy=np.float32(2)`, a rate of `np.float64`).
