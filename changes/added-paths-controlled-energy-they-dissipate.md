Paths controlled by the energy they dissipate (`morphogen.fracture.control`;
[theory notes](../docs/theory.md) §329): `CohesiveProblem.run(control=DissipationControl(...))`
switches, once a step under the displacements dissipates more than a threshold, to steps
that each dissipate a prescribed `½ (f₀ · u − u₀ · f)` (Gutiérrez 2004; Remmers 2006), the
load factor an unknown solved with the equilibrium by the bordering algorithm, the steps
scaled by the Newton iterations and bounded, and back under the displacements once
nothing dissipates (`result.control`, `result.dissipated`). A bar whose interface snaps
back follows the closed form of its path (bilinear and exponential laws) and dissipates
`G_c A`; the double cantilever beam runs without viscosity, within 7.5 % of the
corrected beam theory along its propagation (12 % with the viscosity it needed).
`BendingSpecimen.run(control=...)` controls the sections broken by the phase-field
cohesive zone model by the energy of their cracks (after Singh et al. 2016): the
deflection becomes an unknown of the alternate minimization, and a brittle notched beam
whose force fell at once is followed down its snap-back, its peak found again.
