Phases that are not bonded in linear homogenization: `homogenization.Interface` ties them along their
interfaces by springs (a normal and a tangential stiffness per area), lets them slide, or keeps
them apart by a contact resistance to heat and the other transports; for all the phases or by
pairs, as `homogenize(..., interfaces=)`, `homogenization.interfaces` in a configuration and
`--imperfect` on the command line ([theory notes](../docs/theory.md) §473,
[how to](../docs/properties.md#phases-that-are-not-bonded)).
