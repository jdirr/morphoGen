`Laminate.stiffness()` gave its thermal resultants and free thermal strains with the
wrong sign for the form of `plate_stiffness` it has: the resultants `+∫ Q α dz` of the
classical theory where `plate_stiffness` gives those of the plate held flat, `-∫ Q α dz`,
and the free strains `-α` of a heated homogeneous laminate. A laminate panel held in its
plane and heated (`Laminate.buckling(..., temperature=..., held="plane")`) was in tension
and did not buckle, and cooled it buckled. The thermal resultants of `stiffness()` are now
those of the plate held flat and its free strains those of `response(temperature=1)`; the
property `Laminate.thermal_resultants` keeps the classical sign.
