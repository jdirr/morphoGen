What a lattice part bears when it loses a joint or a strut: `damage_check` takes out each of them in
turn and tells, for every load case, whether the rest keeps its limits on stress, displacement and
buckling, and which joints are critical (`morphogen.lattices.damage`; [theory
notes](../docs/theory.md) §462, [guide](../docs/lattices.md)). The statics of a damaged frame follow
from those of the whole one exactly, and one factorization tells whether it is stable, with struts
that bend as an exact beam under its axial force (`morphogen.lattices.stability`): a hundred joints of
a lattice of 436 struts take half a second. Section `damage` of a lattice configuration.
