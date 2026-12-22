The struts of a lattice (`morphogen lattice`, `outputs.beams_3mf`) are written in the unit of the
lengths that its `units` name: `structure.3mf` said millimetres whatever they were, a lattice in
metres being 1000 times smaller. The inputs of explicit dynamics (`dynamics.explicit_test`,
`io.write_radioss`, `morphogen radioss export`) take the lengths of the morphology in the unit of
its domain: a cube of 8 µm was a cube of 8 mm in the deck unless `length_scale` said otherwise.
Without a unit of length (`units: MPa` names none), or with a `length_scale`, nothing changes.
