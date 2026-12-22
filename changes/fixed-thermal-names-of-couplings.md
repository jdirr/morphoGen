A study that asks for an expansion or a thermal stress of a coupling whose phases do not
expand (`piezoelectric.A11`, `magnetoelectroelastic.beta1`...) is refused when the
configuration is read: it computed all its realizations, then failed for want of the column.
`coupled.entry_names(coupling, thermal=False)` gives the names without them.
