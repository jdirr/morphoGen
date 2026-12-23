The design of a cell for a target stiffness with an entry of shear (`objective: target`) stopped
with an `IndexError`: any entry of the tensor may be the target. An entry beside the diagonal may be
given on one side of it (`C12` alone counted for nothing) or on both, to the same design; a target
that is not symmetric or without any entry is refused, and so is `target_conductivity` with nothing
asked. An entry that the mirror planes of the symmetry of the design make zero (`C16` of an
orthotropic cell) gives a warning.
