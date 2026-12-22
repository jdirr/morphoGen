# 280. Variants of the aggregation, scatterers, and the coating of a substrate by a lattice gas (`automata.lattice_gas`, `models.lattice_gas`)

Jeulin (2021, §16.5.5–16.5.6; Decker & Jeulin 1997) varies the aggregation of §279.

* **Disintegration.** In each cycle, a node of the aggregate with a free neighbour leaves it
  with probability `p-` (one per colour), unless it is a seed or the plate. It becomes a
  particle of the suspension of its colour, moving toward a free neighbour. Aggregates are
  more compact: the exponent of their mass is 2.12 for `p- = 0.02`, against 1.72 for the plain
  aggregate.
* **Continuous germination.** Each free node becomes a seed with probability `p_g` per cycle:
  Poisson germs in space and time, and aggregates of dispersed sizes (Fig. 16.16). The
  expected number of seeds is `p_g` times the free nodes summed over the cycles.
* **Deposition under a vertical force** (Fig. 16.17). A particle of the suspension moving up
  (velocities 1 and 2) is turned down (5 and 4) with probability `P_f` when that channel is
  free. The bottom row is a cold plate (fixed, sticky), the top row an inert wall that
  bounces back, and the field is periodic laterally. This gives dendritic solidification on
  the plate and, with disintegration, a packing by gravity.
* **Multiphase aggregates.** A suspension of `n` colours, where a particle of colour `i`
  sticks to the aggregate of colour `j` met first with probability `p_ij` (`affinities`, by
  rows) and the node it joins takes the colour `i`. The phases are the colours. With
  `p_ij = δ_ij`, each colour grows on its own seeds only.
* **Scatterers** (§16.5.6, the Schlögl reaction with random obstacles). A fraction of the
  nodes reverses the velocities of their particles in each cycle, keeping the rest particle.
  The mass is kept, the momentum is not, and over scatterers everywhere the gas is back to
  its start after two cycles.

**Coating** (§16.5.6, Fig. 16.21; Cochelin et al. 1997). Molten droplets projected on a
substrate:

* Droplets of radius `R` (species 2, "red") lie in a carrier gas (species 1, "blue") at
  `d = 0.7` particles per node.
* The collisions are those of the immiscible gas of Rothman & Keller (1988). Among the
  states of the class of a node (same mass and momentum) and their colourings with as many
  red particles, the outgoing state maximises the work `q · f` of the colour flux
  `q = Σ_c e_c (r_c - b_c)` against the colour field `f = Σ_c e_c (R - B)(x + e_c)` of the
  neighbours, with ties drawn at random. This surface tension keeps the droplets together.
* A vertical deflection `P_f = 0.15` projects them on the substrate (the bottom row).
* A red particle moving into a solid node solidifies its own node with the probability `P_a`
  of that node: the book's 0.01 for 80 % of the nodes and 0.8 for 20 %, a mean of 0.168.
* The field is periodic laterally, with a wall above. The phases are the coating (1) and the
  substrate (2).

At the book's density, few nodes hold more than one particle, so the surface tension is
weak. After 300 cycles, the share of red around the red particles is 0.45 and 0.33 (two
seeds), against 0.33 and 0.26 for a plain gas. At 3.5 particles per node it is 0.94 and 0.92,
against 0.35 and 0.19.

As in the book, the textures have no closed form. The theory gives the initial density, the
mean probability of solidification and the deflection.
