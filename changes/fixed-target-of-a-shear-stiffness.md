The design of a cell for a target stiffness with an entry of shear (`objective: target`) stopped
with an `IndexError`: any entry of the tensor may be the target. An entry beside the diagonal may be
given on one side of it or on both, to the same design, for `target_conductivity` too: `C12` alone
counted for nothing, and for half beside `C11` and `C22` (such a target now gives another design than
before). A target that is not symmetric, of another size or without any entry is refused, and so is
`target_conductivity` with nothing asked. An entry that is zero whatever the design gives a warning:
`C16` for the mirror planes of the symmetry of the design, `C14` for a planar cell, its own mirror.
The stiffness or the conductivity computed of another cell is a target as it is: its round-off beside
the diagonal, which refused such a conductivity with `symmetry: orthotropic`, is not aimed at. So is
that of layers, which conduct nothing across them: a target of zero (`[0.5, 0]`) was refused, and one of
1e-16 told to be out of reach.
