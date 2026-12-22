The phases that a model announces (`active_phases()`) and the names of those of a realization
(`phase_names`) are those that its voxels hold: a configuration that lacks the material of a
phase of a Gaussian excursion, a nucleation and growth, a geodesic tessellation, a
superposed tessellation, a lattice gas or a nested combination is refused when it is
read, not after the generation; `iterated_dead_leaves` can be homogenized from a
configuration and drawn on the page, which failed. The phases of a realization without a model
are named `phase 0`, `phase 1` and so on. A Gaussian excursion, a nucleation and growth, dead
leaves and a lattice gas of three phases are no longer taken for one level set
(`has_level_set`): the extended finite elements (`method: xfem`) gave the phase 2 the material
of the phase 0 (a stiffness of 3.3 in place of 12.5) and now refuse them, as do `part`, `hybrid`
and `level_set_measures`, which take two phases; their sections are drawn with the three.
