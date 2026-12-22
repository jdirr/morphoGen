`contains()`, `level_set()` and `level_set_at()` of the strands and of the wire ropes are those of
the phase 1, as in every structure: the core, or all the wires where they are one phase
(`merge: true`). They were those of the union of all the wires, which are now
`phases_at(points) > 0` and the opposite of the function of the matrix,
`-phase_level_set(0)` and `-phase_level_sets_at(points)[0]`; a strand whose layers leave the
phase 1 out has no `level_set()`, and a combination that holds a strand takes its phase 1, in
its functions as in its voxels. As a part, a strand is all its wires: its closed surface (STL,
3MF), as before, and now its printability, the part made printable and its toolpath, which
looked at the voxels of its core alone. The new property `Microstructure.solid_phases` names the
phases of the part, the phase 1 of the other structures.
