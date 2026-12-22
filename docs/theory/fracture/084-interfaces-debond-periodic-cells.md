# 84. Interfaces that debond in periodic cells (`fracture.periodic`)

The cohesive zones of §46 open the interfaces of a body under prescribed displacements;
those of §81 rub once broken. `CohesiveCell` puts them in the periodic element of the
loading paths (§25): the interfaces of the phases of a cell, or the boundaries of its
grains, open, break, close again and rub along a path in strains, stresses or both —
the debonding of particles and fibres (Needleman 1987; Segurado & LLorca 2005; Inglis et
al. 2007), intergranular fracture.

**Insertion on the torus** (`open_cell`). A periodic cell is a torus: a node of a face
and its translate on the opposite face are one point of the medium, a face of an element
there and its translate one face. Each node has its point of the torus `c` (the first
node of its class of translates) and its translation `s` from it, in periods. A face of
an element is known on the torus by the points of its corners and their translations
from the first, the corners taken in the order of `(c, s)`: two faces with the same key
are one face, shared by two elements — inside the cell or across one of its faces, the
two sides then `s⁺ − s⁻` periods apart. The faces between different phases (or grains)
are opened; the corners of the elements (an element may hold a node and its translate:
cells one element thick) are grouped by the shared faces left closed, corner to corner
in the order of the keys, and each group of each point becomes a node at each place
where it has corners. The nodes of one group are linked by the periodic conditions,
those of different groups are not: the two lips of an interface that crosses a face of
the cell go on in the next cell, each with its own images. Mid-edge nodes are made again
on the opened corners (§46, §76) and linked when their original nodes are translates
between the same groups of their two corners.

**Macroscopic stress and strain.** With `u = H X + w`, `H` the macroscopic gradient and
`w` periodic, the separation of an interface inside the cell is the jump of `w`. An
interface on a face of the cell joins a face of an element and the image of a face of
the opposite side: the image of a node moved by a period `L` is displaced by `u + H L`,
and the forces that it receives go to the node. The tractions of the lips are opposite
at one place of the reference cell and carry no stress, but for the interfaces on the
faces, whose forces `f` work in a change of `H`:

$$
\Sigma = \frac1V \Big( \int_V \sigma\, dV + \sum_{\text{images}} f \otimes L \Big) ,
\qquad
E = \langle \varepsilon \rangle + \frac1V \int_\Gamma \operatorname{sym}([u] \otimes n)\, dS ,
$$

the second sum being that of §82 for the contacts through the faces (in finite strains,
the nominal stress and `Σ f ⊗ X` over the reference places). The residuals are those of
§25 with the forces of the interface elements; their tangent (central differences of
the law at each point; of the forces of an element in finite strains, where the frame
of the tractions turns with the interface) goes into the tangent of the fluctuation and,
through the displacements of the nodes and images under the six unit strains, into the
blocks of the macroscopic unknowns. It is not symmetric (the mixed-mode damage, the
friction): the tangent is kept whole and factorized.

**The iteration.** Three things let Newton's method through the changes of the lips.
*The predictor*: the first tangent of a step keeps closed the lips of broken points that
touched at its start (an opening below `1e-6` of the size of the interface elements: a
cell brought back to its shape at rest has all its lips there, open or closed by a
round-off). *A nonmonotone line search* (Grippo, Lampariello & Lucidi 1986): a step of
the correction is taken when its residual is below the largest of the last four
iterates, not below the last — where lips open and close along a correction the residual
rises along a direction that is the right one, and the next linearization, with the lips
as they have become, corrects it (an active-set iteration, which the short steps of a
monotone search let change its set only little by little); the bound keeps it from
cycling. *The elastic slip of the friction*: Coulomb's bound `μ p` is reached over a
slip `γ` (by default 0.005 times the size of the interface elements), a stiffness of
the stick of `μ p / γ` instead of the penalty. With a rigid stick, lips that come to
touch — their pressure and their slip both start from nothing — slide at once along `s /
|s|`, a direction that means nothing at `s = 0`, and the iteration diverges; with the
elastic slip the traction of lips that stick is `μ p s / γ`, smooth.

**Laws and fields.** One law for all the interfaces, or one for each pair of phases
(`{(0, 1): law, (0, 2): other}`; `interfaces: {laws: {0-1: {...}}}` in a configuration):
the interfaces are then those of these pairs — or, with `faces: grains`, every boundary
of a grain, with the law of the two phases that it parts (`1-1` for two grains of the
phase 1). The fields of a path have, for each element, the damage and the opening of
the interface elements on its faces (`interface_damage`, `interface_opening`: the
largest of their means), which the figures may colour by.

**Scales of the residuals.** A cell whose interfaces are broken carries nothing, and no
residual is small against forces that are zero: the scales have floors, the force of
the strength of the interfaces on one of their elements and that strength as a stress
of the cell. The same holds for any cell brought back to zero stress — an elastic cell
unloaded to zero strain did not converge, by finite elements or FFT: the scales of a
state now keep `1e-6` of the largest reached along the path.

**Softening.** A bar of length `L` and modulus `M` with a bilinear interface of strength
`N` and openings of onset and failure `δ_0`, `δ_f` softens along

$$
\sigma = \frac{\bar\varepsilon L - \delta_f}{L / M - (\delta_f - \delta_0) / N}
$$

if `L / M < (δ_f − δ_0) / N`; otherwise it gives back more than the interface takes, and
no equilibrium follows the peak under prescribed strains (a snap-back). The debonding of
a bead is of that kind (the cap of a pole lets go at once). The viscous regularization of
Gao & Bower (2004), with the time of the path, `d = (d_n + r d_∞) / (1 + r)`, `r = Δt /
ζ`, lets the steps through: the error of a path without viscosity says so.

*Checked* (a bar of three layers, one interface opened inside the cell or on its faces,
4- and 10-node elements). The bilinear law in tension and in shear to `2e-5` of the
stress above; the work of the stress, `G_c / L`, to `1e-3`; the lateral stress `ν / (1 −
ν) σ`; the lips pushed back, `σ = ε L / (L / M + 1 / K)`; Coulomb's bound `μ p` after a
stick of compliance `L / G + γ / (μ p)`, the energy dissipated `A μ p (γ̄ L − μ p (L / G +
γ / (μ p)))` to `1e-6`, and the stick of the reversal; lips without adhesion; the
exponential law; uniaxial stress (Young's modulus, Poisson's contraction of the bar
alone); finite strains, `P = M ln λ / λ` for Hencky's bar, to `5e-5`; the recurrence of
the viscous damage to `1e-6`, the inviscid law at a vanishing viscosity, a brittle
interface that fails without viscosity and passes with it. The torus: the counts of
nodes, interface elements and links of a bar opened inside, on its faces and everywhere,
cells one element thick, 10-node elements, grains; the lips each linked to their own.
Kinematic conditions: the displacements of the solver of bodies with interfaces (§46) to
`2e-8`. Glass beads in an epoxy (9 % of beads of radius 0.45 in a cell of 2, `N = 30`,
`G_c = 0.05`, `μ = 0.3`, `ζ = 0.02`; the template `homogenization_debonding`): the
modulus of the bonded composite to 1 % before the interfaces break (3760 on the mesh of
the template); the beads let go between 1.25 and 2.5 % of strain, the stress nearly
level around 65; a tangent modulus of 2540 at 3 %, between that of the matrix with holes
and that of the bonded composite; 2710 along the unloading, back to the origin; and
3490 in compression, 93 % of the first (the poles of the beads carry the load, their
equators open). Forty steps without a division, some four iterations each. Three
interfaces in series, each with its law: the weakest breaks along its own curve while
the two others unload along their penalties (`2e-5`). A polycrystal of eight grains
(isotropic, `N = 300`, `G_c = 0.5`: tough enough to soften without a snap-back, and
without viscosity) pulled until a crack has crossed it from boundary to boundary: a peak
of 385, 1.28 times the strength of the boundaries, which are not across the load; a
crack of 1.32 times the section of the cell; and the work of the stress, 0.6617, is the
fracture energy times the area of the crack, 0.6608. Whole grains — their boundaries on
the faces of the cell, half of the interface elements joining a face and an image — and
grains cut by the box — boundaries inside, periodic links — give the same peak and the
same crack to 1 %: the two treatments of the periodicity agree. With a viscosity the
peak rises (443 for `ζ = 0.001`, 562 for `0.005`): it is a regularization, to be kept
small. The template `homogenization_intergranular` is this study with cubic crystals.

*Limits.* The tangent is factorized: cells of some 10⁴ to 10⁵ unknowns. One law for all
the interfaces of a cell. The lips are matched node to node: slips small against the
elements (large slips are the contact of §82). The viscosity makes the response depend
on the rate of the path; no arc-length control follows a snap-back. The stick of the
friction is that of the elastic slip, whatever the tangential stiffness of the law.
