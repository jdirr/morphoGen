Soft sheets with holes, loaded in stages through their snaps: the new package
`morphogen.snapping` ([guide](../docs/snapping.md); [theory notes](../docs/theory.md) §422 and §424).
A rubber sheet, thin or thick, is squeezed, pressed, held or left free (`SoftSheet`, `Loading`), and its
path is followed where its equilibrium turns back. `read_path` gives what a test would show: the snaps
and the energy each releases, the energy of a cycle, the states of rest, the regime. A path checks
itself: where the work of the force is not the change of the energy, it adds states or makes the step
again. The force agrees with CalculiX on the same mesh to 0.1 % of its range.
