A hybrid absorber, such as a tube and its filler, compared with its parts
(`homogenization.compare_hybrid`, `Absorber`, `crush_measures`, `mass_exponent`): its synergy and its
gain over each part brought to the same mass, with the interval that the scatter of the repeated tests
gives them ([theory notes](../docs/theory.md) §458,
[how to](../docs/behaviours.md#a-hybrid-against-its-parts)). Explicit runs give the energy of each phase
(`ExplicitResult.part_energies`) and the mass of the deleted elements (`dynamics.deleted_mass`), and warn
when a crush goes beyond the compression at which the solid fills its box.
