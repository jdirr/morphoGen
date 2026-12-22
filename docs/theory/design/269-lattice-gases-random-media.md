# 269. Lattice gases of random media (`automata.lattice_gas`, `models.lattice_gas`)

A lattice gas moves particles of unit speed between the nodes of a hexagonal lattice, at most
one per velocity: six directions and rest, seven channels, seven binary images (Frisch,
Hasslacher & Pomeau 1986; Jeulin 2021, §16.5). Each cycle propagates the particles to their
neighbours (bounced back by aggregated nodes) and redistributes them at each node by a
collision keeping its mass and momentum: here the new state is drawn uniformly among the
states of the same mass and momentum (128 states in 80 classes, rest particles included).
The species of the particles of a node are then shuffled over its occupied channels.
`lattice_gas` makes planar structures of three of the book's uses, extruded through the
thickness of the domain, each point taking the phase of its nearest node.

- **Schlögl** (§16.5.6; Dab & Boon): at a node of `n` particles one is annihilated with
  probability `(n/7) P10(n)` and one created with `(1 - n/7) P01(n)`, `P01(3) = 0.24`,
  `P01(4) = 0.08`, `P01(5) = 0.04`, `P10(1) = 0.15`, `P10(2) = 0.1`, three reactions per cycle
  (`R³ ∘ C ∘ T`). The nodes settle at 0 or 6 particles, the absorbing states of the reaction;
  the phase 1 is where the particles over a node and its six neighbours exceed 3 per node.
  From the book's 0.2 particle per velocity, the unstable state, the outcome depends on the
  realization: two states, or the lattice filled.
- **Decomposition of species** (§16.5.6; Decker & Jeulin 1997): a particle whose species has
  one or two particles at its node changes to each other species with probability 0.1 or
  0.05; the particles are kept. Each species is a phase where it holds more than half the
  particles over a node and its neighbours, the phase 0 elsewhere.
- **Aggregation** (§16.5.5): particles of a fluid and of a suspension; a suspended particle
  sticks with probability `p+` where the aggregate lies ahead of it (rule A), in a cone of
  120° (B) or on two of the three nodes of that cone (C). From one seed, the aggregate grows
  as diffusion-limited aggregates do.

**Checked** (`tests/test_lattice_gas.py`): every collision keeps the mass and momentum; the
decomposition keeps the particles, its species in shares of 1/3; the Schlögl nodes at their
two states; the aggregate of rule A of mass `∝ r^α` within `r` of its seed, `α` = 1.74 over
three aggregates of 1500 cycles on 160² nodes (the book: 1.736; DLA, 1.715).
