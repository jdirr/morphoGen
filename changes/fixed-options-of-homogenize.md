`homogenize` passes each of its options to every property asked for, and says which it cannot
follow. After a plate property (`plate_strength`, `plate_collapse`, `plate_buckling`), the
next boundary conditions stopped on an error, or were solved with the default solver and
tolerance. `poroelastic` and `swelling` ignored `integration`: beside `elastic` with
`integration: bbar`, their drained stiffness was that of the full integration, 52 % to
320 % away for nearly incompressible phases. The reduced model (`ntfa`) followed the paths
of polycrystals without the `grains` and `orientations`, as if no crystal were turned
(`train_ntfa` now takes them). The phase field takes `tol` and `maxiter` when they are
given. What an option does not reach gives a warning: the properties solved on the CPU with
`device: gpu`, `microdamage` in the paths of the phase field.
