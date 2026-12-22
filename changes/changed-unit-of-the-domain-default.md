The unit of the domain (`domain.unit`) is the default of the options that name the unit of the
lengths ([configuration files](../docs/configuration.md)): `outputs.surface.unit` (3MF, STEP
and 3DM files), `homogenization.sound.length_unit`, `homogenization.micromagnetics.length_unit`
(which takes a name too: `nm`), the `length_unit` of the model `composite_laminate`, those of
`micromagnetic_options` and `bed_flow`, and the unit of `micro_3dm`. They were millimetres,
metres or micrometres whatever the domain said: a run in `um` wrote its surfaces in
millimetres beside its struts in micrometres, the same part 1000 times larger, and gave the
sound reduction index of a panel 1000 times as heavy. The log of a run says which options took
the unit of the domain, and warns when a format does not have it and when the files of the run
are in several units. An option given still wins, and a domain without a unit gives the files
and the results of before.
