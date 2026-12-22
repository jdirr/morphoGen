A parameter of a model that is `None` where its default is something else (`core` of
`wire_rope`, `lath_width` and `sub_block_width` of `steel`, `misorientation` of `nested_grains`,
`pattern` of `reaction_diffusion`, `volume_fraction` of `box_aggregates`) is written in its
configuration: a structure saved by `save_microstructure` had its default again when it was read
(a rope its core, a steel its laths), or was refused (aggregates given by their intensity). The
[interface](../docs/interface.md) keeps these `None` too when it simulates or exports a
morphology.
