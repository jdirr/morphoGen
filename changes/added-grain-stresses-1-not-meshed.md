The stress of each grain of a part whose grains are not meshed (`morphogen.homogenization.
Polycrystal`, `morphogen.structures.part_grains`, `grain_stresses`; [theory
notes](../docs/theory.md) §391, [parts made of grains](../docs/structures.md#parts-made-of-grains)).
The part is analysed with the self-consistent behaviour of its polycrystal; the grains are
drawn in it, of a size that may vary (`graded_size`), and the stress of each follows from the
strain around it, its orientation and its neighbours, in closed form. Against full fields of a
nickel alloy in elastic tension the von Mises stress of the grains is 4.2 % off (root mean
square), 6.4 % without the neighbours and 17 % if each grain had the macroscopic stress.
`largest_grain` gives the law of the largest over the parts that one can draw. In
configurations, a `polycrystal` material and a section `grains`; the template
`structure_polycrystal`.
