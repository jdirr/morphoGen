# 299. Self-assembly of patchy tiles: rigid tiles of beads in Langevin dynamics, and their designs (`models.patchy`, `kernels.patchy`, `design.patches`)

Lin et al. (2026) model square DNA-origami tiles with sticky ends as rigid bodies of beads
(their Methods, eqs. 5–9). `patchy_tiles` follows their model.

**A tile.** It is a core of 3 x 3 beads of diameter `σ` and mass `m` at spacing `σ`, its edges
at `±3σ/2` from its centre, plus patch beads of the same size at up to twelve sites, three per
edge. The protrusion ratio `p = d/D` is how far a patch stands beyond its edge, over the bead
diameter. Here the centre of a patch lies `(1 + p) σ` from the centre of the tile along the
normal of its edge. So the patch stands `pσ` beyond the edge, and at `p = 1/2` its centre lies
on the edge with half of it outside, as in the half discs of the paper's Fig. 1a. The paper's
snapshots confirm it: patch centres at `1.1σ` for `p = 0.1` and `1.7σ` for `p = 0.7`.

The sites are read clockwise around the tile (`x` to the right, `y` up), edge after edge from
the top one. On an edge of outward normal `n`, the tangent `t` is `n` turned by -90 degrees,
and the sites are `(1 + p) n + s t` for `s = -1, 0, 1` in that order. A design is twelve bits
in that order, or four edge codes from 0 to 7 whose leading bit is the first site of the edge
met clockwise. The top edge is read from left to right, the right edge from top to bottom, and
so on. The paper's file `64610.20` is the design `6461` at `p = 0.20`.

**Interactions.** Two patch beads of different tiles interact by the Lennard-Jones potential
truncated at `r_c = 2.5σ` and shifted to zero there (eq. 5). Every other pair of beads of
different tiles repels by the potential of Weeks, Chandler & Andersen (1971, eq. 6). Beads of
one tile never interact. Both potentials have the energy `ε`, the unit of energy, and `k_B T`
is counted in it. The pairs are kept in Verlet lists, found in cells, with a skin of `σ`. The
lists are built again when a bead may have moved by half the skin: `|Δx| + R |Δθ|`, `R` the
distance of the farthest bead from the centre.

**Dynamics.** The forces on the beads of a tile add up to its force `F`, and their moments
`(r_k - x) × f_k` to its torque `τ`. A tile has the mass `M = n_b m` (its `n_b` beads, patches
included) and the moment of inertia `I = Σ m |b_k|²`. Its centre and angle follow Langevin
dynamics, integrated by the BAOAB splitting of Leimkuhler & Matthews (2013):
- a half kick `v += (h/2) F/M`, `ω += (h/2) τ/I`;
- a half drift;
- the exact Ornstein-Uhlenbeck step `v ← c v + sqrt((1 - c²) k_B T / M) ξ`, `c = e^{-γ h}`
  (and `ω` with `I`);
- a half drift, the new forces, and a half kick.

With `γ = 0` it is the velocity Verlet scheme. The paper's damping time `1/γ = 100 τ` and step
`h = 0.01 τ` are the defaults, `τ = σ sqrt(m/ε)`. The paper ran LAMMPS and does not say how its
thermostat acts on the rotation of the rigid bodies; here the rotation has the same friction.
The temperature is `T_0` for `n_0` steps, then falls linearly to `T_1` over `n_1` steps and to
`T_2` over `n_2`. The paper's schedule is `T = 1, 0.3, 0` with `n = 10^6, 10^6, 5 x 10^7`.
Its 400 tiles fill a box of `80 sqrt(2) σ`, 0.03125 tiles per `σ²` (the "about 0.03" of the
text), which is `density`. Here the cross-section of the domain is the periodic box.

**Speed.** On one core of the container, shared with other runs, the dynamics takes about
5,700 steps a second for the paper's 400 tiles at `T = 1`, faster as they cool. The paper's
schedule would take about 2.5 hours. The default schedule, `10^4, 10^4, 10^5` steps, is 430
times shorter (20 to 30 s): the tiles bond into clusters, but they do not reach the order of
the paper's slow cooling (below).

**The realization.** It is the cross-section extruded along `axis`. The phases are the void
(0), the cores (1) and what the cores leave of the patches (2), the beads drawn as discs of
diameter `σ`. With `d_c` and `d_p` the distances to the nearest centres of core and patch
beads, the implicit functions are `d_c - σ/2` (cores), `max(d_p - σ/2, σ/2 - d_c)` (patches)
and `σ/2 - min(d_c, d_p)` (void). `centres` and `angles` keep the final state of the tiles,
and `bonds()` the pairs of tiles with two patches within `1.5σ`.

The closed forms of a tile are its mass and moment of inertia and the areas of its phases.
The core is `9πσ²/4`, since its beads only touch. The patches next to a corner overlap each
other when `p < 1/sqrt(2)`, so their area is computed exactly as the area of a union of discs.
By Green's theorem, it is `1/2 Σ ∫ (x dy - y dx)` over the arcs of each circle that no other
disc covers, holes included. When no two tiles overlap, as at zero temperature (beads of
different tiles stay `2^(1/6) σ` apart), these give the area fractions of the phases.

**Designs** (`design.patches`). Designs that differ by a rotation are the same tile. By
Burnside's lemma, their number is the mean over the rotations of the designs each keeps,
`(l + 1)` to the power of its cycles on the sites:

$$N(n, k, l) = \frac{1}{n}\sum_{i=1}^{n} (l+1)^{k \gcd(i, n)}$$

for `n` edges, `k` sites per edge and `l` kinds of patches (eq. 9). For the square tile,
`N = (2^12 + 2^3 + 2^6 + 2^3)/4 = 1044`. The paper's 1043 leaves out the tile without
patches, which it does not say. Mirror images are told apart, as in the paper. With the
reflections too (the dihedral group), the cycles are counted on the sites: 570 designs.
`patch_designs` lists the smallest word of each orbit, `canonical_design` gives it for any
design, and `parse_design` and `edge_codes` read and write the codes.

**Checked.**
- The forces and torques are minus the gradient of the energy: central differences of step
  `10^-6` on three bonded tiles of twelve patches agree to `10^-5`. The forces add up to zero,
  and the energy is the same across the periodic boundary and in a box too small for cells.
- Without thermostat (`γ = 0`, `h = 0.005`; 30 tiles `2222` at `T = 0.6`, 4,000 steps), the
  total energy per tile varies by `8 x 10^-5`, against a kinetic energy of 0.81.
- Equipartition: 60 tiles `7070` at `T = 0.7` with `1/γ = τ` have mean translational and
  rotational energies of 1.003 `T` and 1.012 `T/2`.
- Free tiles diffuse as Ornstein-Uhlenbeck particles. Over `50 τ`, 400 bare tiles at `T = 1`
  and `γ = 0.5` have mean square displacements of 0.95 times
  `4D (t - (1 - e^{-γt})/γ)`, `D = k_B T/(Mγ)`, and 1.04 times the same for the angles with
  `I`. The test allows 15 %.
- A dimer of two tiles `7000` facing each other: its energy is `-4.17 ε`, the sum of its
  three pairs at the minimum, four at `1.5σ` and two at `2.3σ`. The fraction of `200 τ` that
  it stays bonded (three seeds) is 1 at `T = 0.1` and 0.92 to 1 at 0.5. It is 0.12 to 0.98
  at 0.8, 0.04 to 0.2 at 1.0, and at most 0.06 at 1.5 and 3. So it melts near `T = 0.9`.
- The areas of the unions of discs against Monte Carlo (2 x 10^6 points), for a tile of
  twelve patches:

  | `p` | exact | Monte Carlo |
  |---|---|---|
  | 0.1 | 8.169 | 8.159 |
  | 0.5 | 12.680 | 12.671 |
  | 0.9 | 16.141 | 16.138 |

  The fractions of the voxels of realizations agree with them within `4 x 10^-3`.
- Burnside's counts against the orbits of all the words, enumerated, for `n = 3` to 6, `k = 1`
  and 2, `l = 1` and 2, with and without reflections. Among them are 6 (one site per edge),
  1044 and 570.
- The assemblies against the paper's own (its processed descriptors: the mean of `|ψ_k|` over
  the `k` nearest tiles, the means of its histograms):

  | design, `p` | | paper, 5.2 x 10^7 steps | here, 1.2 x 10^5 (default) | here, 1.1 x 10^6 |
  |---|---|---|---|---|
  | `2222`, 0.1 | `ψ_4` | 0.81 | 0.42 | 0.55 |
  | | `ψ_6` | 0.40 | 0.29 | 0.32 |
  | `2222`, 0.6 | `ψ_4` | 0.32 | 0.30 | 0.30 |
  | | `ψ_6` | 0.85 | 0.45 | 0.65 |
  | `7777`, 0.5 | `ψ_4` | 0.56 | 0.49 | 0.49 |
  | | `ψ_6` | 0.55 | 0.51 | 0.50 |

  One realization each, of 400 tiles at the paper's density (100 tiles for `7777` over 1.1 x
  10^6 steps).

  The design `2222` turns from fourfold at `p = 0.1` to sixfold at `p = 0.6`, here as in the
  paper. The paper's values near 0.8 come from 5.2 x 10^7 steps of slow cooling; here they
  are lower, and they rise with the length of the anneal (`ψ_6` at `p = 0.6`: 0.45, then
  0.65, for the paper's 0.85). The design `7777` stays disordered in both, at about 0.5.
  The slow test checks the switch of `2222` on 200 tiles: `ψ_4` above `ψ_6` by 0.08 at
  `p = 0.1`, and the reverse at `p = 0.6`.
