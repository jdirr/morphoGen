# Glossary

The words of this documentation that have a precise meaning here, each in a few lines
with where to read more. The [theory notes](theory.md) give the formulas, the
[guide to the physics](physics.md) the problems and their solvers.

```{glossary}
:sorted:

Poisson mosaic
  The cells of Poisson hyperplanes (planes in space, lines in the plane), each of a phase
  drawn independently (Matheron 1975): an exponential covariance, cells of 8 vertices, 12
  edges and 6 faces on average in space, and all its characteristics in closed form in any
  dimension (`poisson_mosaic`; [theory notes](theory.md), §227).

apparent property
  The property that a finite volume shows under given {term}`boundary conditions`: what
  `homogenize` computes. It depends on the volume, on the realization and on the
  conditions, and tends to the {term}`effective property` as the volume grows
  ([theory notes](theory.md), §10).

effective property
  The property of the homogeneous medium that stands for the heterogeneous one at a
  larger scale: the limit of the apparent properties of growing volumes, whatever their
  boundary conditions.

homogenization
  Computing the properties of that equivalent homogeneous medium from the properties of
  the phases and their arrangement, by solving a problem on a volume of the
  microstructure.

tunnelling length
  The length `ξ` over which the conductance between two conductors falls as the gap `δ`
  between them grows, `exp(-2 δ / ξ)`: 0.1 to 10 nm in composites of conducting particles
  ([theory notes](theory.md), §491).

critical gap
  The narrowest gap for which the junctions no wider than it, contacts and tunnelling gaps
  between particles, cross a material along an axis: with the {term}`tunnelling length`, it
  fixes the conductivity of a network of particles ([theory notes](theory.md), §491).

interaction index
  For two fillers of contents `a` and `b` that do together what `A` of the first or `B` of the
  second does alone, `a / A + b / B`: below 1 when they help each other (Berenbaum 1989;
  [theory notes](theory.md), §492).

library of materials
  The constituent materials that morphoGen holds by their names — metals and alloys,
  single crystals, ceramics and glasses, polymers and elastomers, fibres, fluids — with
  their properties and the references they come from, which the phases of a study take in
  Python, in configurations, on the command line and in the interface, in the units of the
  study ([the library of materials](library.md)).

representative volume element
  A volume large enough for the mean of an apparent property over `n` realizations to
  lie within a relative error `ε` of the effective one (RVE; Kanit et al. 2003). It is
  not one size: it depends on the property, on the contrast of the phases, on `ε` and
  on `n` — many small volumes can do the work of a large one, as long as they are large
  enough for the boundary conditions not to bias them
  ([guide to the physics](physics.md), §9).

integral range
  The volume `A₃` over which a random medium is correlated: the variance of the mean of
  a property over a much larger volume `V` is the {term}`point variance` times
  `A₃ / V`, as if the volume held `V / A₃` independent pieces
  ([theory notes](theory.md), §9).

point variance
  The variance of a property from point to point: `p (1 − p) (Z₁ − Z₂)²` for two phases
  of values `Z₁` and `Z₂`, the first of volume fraction `p`.

scaling law
  `D²(V) = K V^-γ`, the variance of an apparent property against the volume, fitted to
  realizations of several volumes. `γ = 1` when the integral range is finite; it is
  smaller for correlations of long range (2/3 for fibres on Poisson lines), and the
  representative volume then grows much faster with the precision asked.

boundary conditions
  Of the problem solved on a volume: kinematic uniform (`kubc`: the displacements of
  the macroscopic strain on the boundary), static uniform (`subc`: the tractions of the
  macroscopic stress), `mixed`, `periodic`, and {term}`antipodal conditions`. On the same
  volume the apparent stiffness under `subc` is below the periodic one, itself below that
  under `kubc`; the three meet as the volume grows ([theory notes](theory.md), §10).

antipodal conditions
  The {term}`boundary conditions` of a volume symmetric about its centre, a ball say,
  that couple each point of its boundary to its antipode: the same fluctuation of the
  displacement, opposite tractions. The mean strain is the macroscopic one whatever the
  microstructure, periodic or not (Glüge et al. 2012; [theory notes](theory.md), §154).

attenuation
  The decay of the amplitude of a wave along its path, `exp(-α x)`: `α = -Im k` (nepers
  per unit length) of its complex wavenumber. The homogenized medium of viscoelastic
  phases attenuates by dissipation (its inverse quality factor `1/Q = Im M / Re M`); a
  periodic medium also by scattering, in its band gaps (`wave_attenuation`,
  `bloch_attenuation`; [theory notes](theory.md), §155).

band gap
  An interval of frequencies at which no Bloch wave travels through a periodic medium: its waves
  decay from cell to cell. The gaps come from the scattering of the cells (wavelengths of about two
  periods) or from resonators inside them (longer wavelengths). A load moves them
  (`band_structure`, `loaded_band_structure`; [theory notes](theory.md), §44 and §398).

dynamic density
  The force that accelerates a cell of a composite over its volume and its acceleration, at a
  frequency. Soft inclusions that resonate in a stiff matrix make it differ from the mean density,
  even negative above a resonance, where no wave propagates: a {term}`band gap` of local resonance
  (`dynamic_density`; [theory notes](theory.md), §400).

shunt
  The circuit (a resistance, an inductance, a capacitance) that closes the electrodes of a
  piezoelectric patch: it harvests or dissipates the energy of a vibration, and with an inductance
  resonates with the capacitance of the patch (`Shunt`, `patch_capacitance`; [theory
  notes](theory.md), §401).

transmissibility
  The motion of the free end of a structure over that of its shaken base at a frequency, often in
  decibels, `20 log10 |u_N / u_0|`: below zero, the structure isolates. For a row of cells in a
  {term}`band gap` it falls with their number (`row_transmissibility`; [theory notes](theory.md),
  §399), and a load moves it (`loaded_cell`; §414).

contrast
  The ratio of a property between two phases. The larger it is, the more iterations the
  {term}`FFT solver` takes and the larger the representative volume.

realization
  One draw of a random model in a {term}`domain`, fixed by its {term}`seed`: an explicit
  description of the geometry (centres and radii, axes, cells), not an image.

seed
  The integer that fixes the random draws of a realization. The realization `i` of a
  run takes `derive_seed(seed, i)` from the seed of its configuration.

domain
  The box of a realization: its sizes, its origin, and whether it is {term}`periodic`.

periodic
  A periodic realization wraps its grains across the faces of its box, which then tiles
  space: the cell of an infinite medium, as the periodic boundary conditions assume.

phase
  A constituent of a microstructure, an integer of its images and meshes: 0 for what
  surrounds (the matrix, the pores of a lattice), 1 for what the model places, further
  integers for coatings, inclusions and the like.

voxel image
  A regular grid of cells, each holding the integer of its phase (`VoxelImage`, from
  `micro.voxelize`): the sample of the FFT solver, with interfaces drawn as stairs.

implicit function
  A function negative inside a phase, zero on its boundary and positive outside — a
  level set. Every phase of every model has one, exact where the model puts its
  interfaces; sections, surfaces and conforming meshes are cut from it
  ([theory notes](theory.md), §75).

conforming mesh
  A mesh of tetrahedra whose faces follow the interfaces between the phases, with
  matching nodes on the opposite faces of a periodic box (`mg.mesh.conforming_mesh`,
  with the mesher MMG): the sample of the finite elements, of 4-node elements or of
  {term}`quadratic elements <quadratic element>`.

quadratic element
  A tetrahedron of ten nodes, its corners and the middles of its edges, whose
  displacements are quadratic: the element of the finite element analyses (the 4-node
  one is too stiff, and locks under plastic flow). Its edges may be curved — an
  isoparametric element —, and the nodes of the interfaces are put on the implicit
  surfaces of the phases, so that the mesh keeps their volumes
  ([theory notes](theory.md), §76).

FFT solver
  The solver of voxel images under periodic conditions: conjugate gradients on the
  finite elements of the voxels, preconditioned in Fourier space by a homogeneous
  reference medium. It needs no mesh, runs on the CPU or a GPU, and its iterations grow
  with the contrast, not with the number of voxels ([theory notes](theory.md), §12).

extended finite elements
  Finite elements on a regular grid that the interfaces cut (XFEM): the cut elements
  are enriched so that the strain can jump across the interface, which a level set
  places. They follow the interfaces without a mesher (`LevelSetSample`;
  [theory notes](theory.md), §63); the same idea carries cracks through a mesh.

Voigt notation
  Stresses and strains as six components in the order 11, 22, 33, 23, 31, 12, the
  strains with engineering shears (`γ₂₃ = 2 ε₂₃`); a stiffness is then a 6 × 6 matrix.

loading path
  Components of the macroscopic strain or stress prescribed in time, in increments; the
  components that are not prescribed are free of stress (`LoadingPath`).

material point
  A point of a homogeneous material, without a microstructure: `simulate_point` follows
  a loading path there, to try a behaviour or to compare a composite with its matrix.

nominal stress
  The force per unit of initial area (the first Piola–Kirchhoff stress): what a path in
  finite strains gives, with the true stress (Cauchy: per unit of current area) and the
  logarithmic strain beside it.

hyperelasticity
  A behaviour that derives from a strain energy, for the large reversible strains of
  rubbers, soft tissues and foams (neo-Hookean, Mooney–Rivlin, Yeoh, Arruda–Boyce,
  Ogden...; [theory notes](theory.md), §61).

storage and loss moduli
  The real and imaginary parts of the complex modulus of a viscoelastic material under a
  harmonic strain: the energy stored and the energy dissipated in a cycle; their ratio is
  the loss factor `tan δ`. A composite of viscoelastic phases has a complex stiffness at
  each frequency (`dynamic_stiffness`; [theory notes](theory.md), §62).

Prony series
  A relaxation modulus written as a long-term modulus plus decaying exponentials,
  `M(t) = M_∞ + Σ M_i exp(-t/τ_i)`: the generalized Maxwell model of the `viscoelasticity`
  of a phase (pairs of a relative modulus and a time). Fitted with nonnegative weights to
  the complex moduli of a composite, it gives the composite its relaxation in time
  (`effective_viscoelasticity`).

toughness
  `G_c`, the energy that a unit area of crack costs (J/m²): the critical energy release
  rate, the only fracture property that the {term}`phase field` asks for.

effective crack energy
  The toughness of a composite for cracks of a given normal: the least energy of a surface
  that cuts its periodic cell, weighted by the toughness of the phases that it crosses. It
  depends on their arrangement and not on their stiffness ([theory notes](theory.md), §397).

crack front
  The edge of a crack in its plane. Where the plane is not uniformly tough, the front bows out
  between the tough places that hold it, and a load must supply more than the mean
  {term}`toughness` to drive it through (`CrackFrontProblem`; [theory notes](theory.md), §436).

crack bridging
  What holds the faces of a crack together behind its {term}`crack front`: particles, fibres or
  spots of glue that the front has gone round and left whole. They relieve the front, so that the
  load rises with the growth, until as many break as are left behind: the length of the bridged
  zone (`BridgedFrontProblem`; [theory notes](theory.md), §444).

coupled criterion
  The rule that a crack appears at a notch, a hole or a pore over a finite length, once the
  stress over it was the strength and its appearance releases what its surface costs (Leguillon
  2002): its load and its length follow from the strength and the {term}`toughness` alone
  (`notch_onset`, `CrackOnsetProblem`; [theory notes](theory.md), §439).

phase field
  Of fracture: a field `d` from 0 (sound) to 1 (broken) that spreads the cracks over a
  length `l`. The cracks start, turn, branch and merge by the minimization of an energy,
  without being meshed or tracked ([theory notes](theory.md), §64). Its two usual crack
  densities are AT2, whose damage grows from the first load, and AT1, which has an
  elastic domain and no damage away from the cracks.

cohesive zone
  A surface that opens under a traction which falls as it opens, and dissipates a
  fracture energy: an interface that debonds, or a crack along a path known in advance.

covariance
  `C(h)`, the probability that two points a vector `h` apart both lie in a phase. `C(0)`
  is the volume fraction, and `C` falls to its square at distances beyond which the
  medium is no longer correlated.

specific surface
  The area of the interface between two phases per unit volume.

percolation threshold
  The volume fraction above which a phase forms a cluster that spans the medium: from
  there a conducting phase in an insulator conducts across it
  ([theory notes](theory.md), §55).

tortuosity
  How much longer the shortest paths through a phase are than straight lines (the
  geometric tortuosity), or how much the phase slows a diffusion through it (from the
  effective diffusivity).

periodic plate
  A plate whose structure repeats in its plane — a laminate, a sandwich panel, a
  perforated sheet — solved on the cell of one period through its whole thickness, its
  faces free: its stiffness of Kirchhoff and Love (the matrices A, B and D), its
  {term}`transverse shear`, its conductance and its {term}`bowing`, and with holes
  through it their {term}`permeance` and {term}`inertance` ([tutorial](tutorial_plates.md);
  [theory notes](theory.md), §122).

bowing
  The curvature of a plate whose faces are not at the same temperature (or the same
  humidity): the temperature that varies across it expands it more on its warm side — the
  sun on one side of a panel, the warm side of a circuit board, the humid side of a wooden
  panel ([theory notes](theory.md), §122).

transverse shear
  The shear of a plate across its thickness under the shear forces, the gradients of its
  bending moments: the stiffness `F` of Reissner and Mindlin (`Q = F γ`, `5/6 G h` for a
  homogeneous plate), from the theory of the bending gradient of Lebée and Sab, which
  balances on the cell the stresses of moments that vary along the plate; what the shear
  forces leave out of it is the warping of the plate ([theory notes](theory.md), §123).

elastic limit
  The load at which a structure first yields somewhere: for a {term}`periodic plate`, the
  resultants (membrane forces, moments, shear forces) at which a point of its cell first
  reaches the criterion of its phase — the faces of a sandwich in bending, the walls of
  its core in shear; past it the plate redistributes its stresses before it collapses
  ([theory notes](theory.md), §129).

limit load
  The load at which a structure of perfectly plastic materials collapses, its resultants
  no longer rising as it deforms: bounded below by any stresses in equilibrium within the
  criteria of its phases, above by any mechanism of plastic flow (limit analysis). For a
  {term}`periodic plate`, the limit of each membrane force and moment of its cell, and its
  ratio to the {term}`elastic limit`, its plastic reserve — 1.5 in the bending of a
  homogeneous plate, a little above 1 for a sandwich of thin faces ([theory notes](theory.md),
  §133).

hierarchical structure
  A structure whose phases are structures in turn, at smaller and smaller scales: a
  lattice whose struts are lattices, fibres of fibrils, grains of lamellae, the bone and
  the wood of biology (Lakes 1993). The model `hierarchy` nests any models four or five
  levels deep, each in the frame of the members or grains of the level above; its
  effective law comes {term}`level by level <iterated homogenization>`
  ([theory notes](theory.md), §137).

accumulative drawing and bundling
  A wire drawn, cut into hexagonal elements, stacked into a tube and drawn again, stage
  after stage: the Cu-Nb conductors of pulsed magnets, millions of niobium filaments in a
  hierarchy of copper channels of nanometres to micrometres. The model `coextrusion`
  stacks its section; its scales are homogenized {term}`one after the other <iterated
  homogenization>`, with the {term}`size effect` of its channels ([theory
  notes](theory.md), §156). Twisted, its filaments follow nested helices; stacked in cubes
  rather than bundled, its three-dimensional counterpart is the model
  `accumulative_stacking`, particles in a hierarchy of walls (§157).

size effect
  A property that depends on the size of a phase and not only on its fraction: the
  conductivity of a channel narrower than the mean free path of its electrons (Dingle's
  law), the yield stress of a channel that its dislocations cross by bowing between its
  walls (Orowan) ([theory notes](theory.md), §156).

self-consistent scheme
  The estimate in which each grain, or each phase, is an inclusion in the effective medium
  itself, solved for it by iteration: Hershey's polycrystal of cubic crystals, the
  textured polycrystals of drawn wires of elongated grains ([theory notes](theory.md),
  §156).

iterated homogenization
  The homogenization of a hierarchical structure from its smallest scale up: the
  effective law of each level is the material of the phase it fills in the level above.
  Exact when the scales separate (and for laminates of laminates), it replaces a problem
  that no grid holds by one small problem per level ([theory notes](theory.md), §137).

magnetic domain
  A region of a ferromagnet magnetized along one direction, bounded by walls where the
  magnetization turns over a width `sqrt(A / K1)`. Domains lower the energy of the
  demagnetizing field; they move, turn and nucleate as the field changes, which makes the
  hysteresis of a magnet (`micromagnetics`; [theory notes](theory.md), §138).

coercive field
  The field, opposite to the magnetization of a saturated magnet, that brings its
  magnetization back to zero; the remanence is the magnetization left at zero field. A
  hard magnet (Nd–Fe–B) has a coercive field of a large share of its anisotropy field, a
  soft one (iron, permalloy) a small one ([theory notes](theory.md), §138).

magnetization curve
  The magnetization of a material against the applied field: linear at first (the
  initial susceptibility), then saturating. The curve of a composite of soft magnetic
  particles depends on their arrangement — chains along the field magnetize more easily
  than a random dispersion — and tends to the mean of the saturations of its phases
  (`magnetization_curve`; [theory notes](theory.md), §135).

Maxwell stress
  The stress that a magnetic field exerts on matter, and on vacuum: a tension along the
  field and a pressure across it, `h⊗b - ψ* I`. In a magnetoelastic material it adds to
  the mechanical stress; on the faces of a specimen, that of the field outside loads it.

magnetostriction
  The strain of a material in a magnetic field. That of a composite of magnetizable
  particles in a soft matrix (a magnetorheological elastomer) is that of a specimen,
  the field outside loading its faces: morphoGen gives those of a free long rod along
  the field and of a thin film across it, whose fields inside are uniform
  ([theory notes](theory.md), §136).

magnetorheological effect
  The change of the stiffness of a magnetorheological elastomer in a field — its shear
  modulus between the plates of a rheometer, its Young's modulus along the field — over
  its stiffness without a field: the particles, magnetized, attract and repel each other
  as the matrix deforms ([theory notes](theory.md), §136).

yield line
  A line along which a plate collapsing under a lateral load hinges, the slope of its
  deflection jumping across it; its plastic moment per unit length, that of the curvature
  across the line alone, depends on its direction in an orthotropic or ribbed plate. The
  rigid segments of a panel between its yield lines rotate about its supports (Johansen's
  mechanisms), the lines fanning out at its corners: the least pressure whose work equals
  the power of the lines bounds its collapse pressure from above ([theory notes](theory.md),
  §134).

wrinkling
  The buckling of the thin faces of a sandwich panel compressed in its plane, which fold
  on its core over a wavelength set by their bending and the stiffness of the core
  (Allen's formula for a soft continuous core); over the cells of a honeycomb they dimple
  instead, panel by panel between the walls. The Bloch modes of the cell of the
  {term}`periodic plate` give both, and its homogenized plate the buckling of the panel as
  a whole ([tutorial](tutorial_plates.md); [theory notes](theory.md), §128).

thermal buckling
  The buckling of a plate whose expansion its supports hold back: heated between edges
  that do not move, it takes membrane forces in compression and buckles at a critical
  change of temperature — as a whole, or by the wrinkling of the faces of a sandwich; the
  mismatch of the expansions of its phases loads its cell too. Swelling (moisture, a
  solvent) does the same ([theory notes](theory.md), §130).

Lamb waves
  The waves guided along a plate between its free faces, symmetric (stretching it) and
  antisymmetric (bending it), and the shear horizontal waves with them: the Bloch waves
  of a {term}`periodic plate` are those of its cell, which its holes, inclusions or
  pillars scatter and whose resonances open band gaps (phononic plates); at long
  wavelengths, those of its homogenized plate ([tutorial](tutorial_plates.md);
  [theory notes](theory.md), §127).

permeance
  The flux of a fluid through a unit area of a plate with holes for a unit drop of
  pressure across it, `P = Q / (A Δp)`: its creeping flow through the holes, Sampson's
  converging and spreading at their ends included (a sieve, a filter, a membrane; the
  resistance of a perforated panel at low frequencies).

inertance
  The mass per unit area of the fluid that sound drives through the holes of a plate,
  over its density: the length of the column of fluid of the same kinetic energy, from
  their potential flow — the reactance of a perforated panel at high frequencies, the
  ends of its holes included (Rayleigh's conductivity of a hole).

Boolean model
  Grains placed at the points of a Poisson process, free to overlap; their union is the
  phase 1. Its volume fraction, covariance and integral range are closed forms
  ([theory notes](theory.md), §1).

primary function
  A random function of bounded support about a germ, a profile of the distance to it
  (cone, paraboloid, half sphere, cylinder, Gaussian bump), dropped on the germs of a
  Poisson process to build random functions (`boolean_function`, `dead_leaves_function`,
  `alternate_function`, `dilution_function`; [theory notes](theory.md), §260).

Boolean random function
  The supremum (or infimum) of primary functions on Poisson germs; its thresholds are
  Boolean models (`boolean_function`; [theory notes](theory.md), §260).

dead leaves random function
  The value at each point of the last primary function to cover it, in a sequence falling
  one on another (`dead_leaves_function`; [theory notes](theory.md), §260).

sequential alternate random function
  A random function worn and rebuilt by primary functions deposited (supremum) and dug
  (infimum) in turn (`alternate_function`; [theory notes](theory.md), §260).

dilution random function
  The sum of primary functions on Poisson germs (shot noise); with cylinders of height 1,
  the number of grains over a point (random tokens) (`dilution_function`; [theory
  notes](theory.md), §260).

zones of influence of random functions
  The cells of a tessellation defined by primary functions: each point goes to the germ of
  least value (Voronoi, Johnson–Mehl, Laguerre cells in local metrics;
  `function_tessellation`; [theory notes](theory.md), §261).

tessellation
  A partition of space into cells — those of Voronoi, nearest to their germs, or of
  Laguerre, with weights: the grains of a polycrystal, the cells of a foam.

iterated dead leaves
  Dead leaves tessellations whose leaves are the classes of the previous one, generation
  after generation: grains neither convex nor connected, whose reduced covariogram is
  r / (2^k − r (2^k − 1)) (`iterated_dead_leaves`; [theory notes](theory.md), §292).

composite dead leaves
  Dead leaves of grains made of parts of several phases, as spheres whose cores lie on top
  of their shells: the boundaries of a dead leaves tessellation dilated by a ball
  (`composite_dead_leaves`; [theory notes](theory.md), §293).

germination in a melt
  The colour dead leaves seen from below: a point takes the phase of the first grain that
  covers it, a crystal growing in the liquid only; the same tessellation as the coverage at
  constant intensities, another when they vary in time (`colour_dead_leaves`;
  [theory notes](theory.md), §294).

third central correlation function
  W3(h1, h2) = E[(Z(x) − E Z)(Z(x + h1) − E Z)(Z(x + h2) − E Z)], the third-order statistic
  of a random medium used by the third-order bounds of its effective properties
  (`hierarchical_boolean.central_correlation`; [theory notes](theory.md), §296).

geodesic Laguerre cell
  The points whose geodesic power `d_G(x, x_k)² − R_k²` is least for the germ `k`; some
  germs have none ([theory notes](theory.md), §290).

Miles–Lantuéjoul correction
  The weight `1 / Π (a_i − w_i)` of a cell of widths `w_i` inside a box of sides `a_i`,
  which removes the bias of the cells seen in a window towards small cells ([theory
  notes](theory.md), §289).

sequential absorption
  A packing in which each new particle, set at random, is moved along a random direction to
  the contact of another (Jeulin 2021, §7.7) ([theory notes](theory.md), §291).

STIT of cells
  A STIT dividing each class of an initial tessellation independently (Remark 7.2) ([theory
  notes](theory.md), §289).

indentation model
  A sheet whose height is a dilution random function of craters and rims of zero volume at
  Poisson impacts: its covariance has a hole effect and a zero integral range (`sheet_indentation`;
  [theory notes](theory.md), §285).

roughness transfer
  The imprint of the peaks of a rolling cylinder on a sheet, increment by increment, the metal
  they displace rising in rims about their prints (`roughness_transfer`; [theory
  notes](theory.md), §285).

Poisson cluster random set
  A Boolean model of aggregates, each the grains of a Boolean model whose germs fall in a
  ball: a Cox Boolean model of an intensity that is a random set (`boolean_aggregates`;
  [theory notes](theory.md), §288).

mosaic random function
  A random function constant in each cell of a random tessellation, the values of the cells
  independent and of one law (Jeulin 2021, ch. 8) ([theory notes](theory.md), §281).

third-order central correlation
  `W_3(h_1, h_2) = E[(Z(x) − m)(Z(x + h_1) − m)(Z(x + h_2) − m)]`; for a mosaic function,
  the probability that the three points share a cell times the third central moment of the
  values ([theory notes](theory.md), §281).

multivariate sequential alternate random function
  Components deposited and dug together: each germ raises all its components (`Z_i ∨ H_i f`)
  or digs them all (`Z_i ∧ (top − H_i f)`) (Jeulin 2021, §13.5) ([theory notes](theory.md),
  §282).

own supports
  The primary functions of the components of a germ have supports of their own, so the
  components of a dead leaves function may come from different leaves ([theory
  notes](theory.md), §282).

sequential Cox Boolean random function
  The supremum of primary functions implanted one after the other at intensities that depend
  on the union of the supports already there (Jeulin 2021, §12.3) ([theory
  notes](theory.md), §283).

sequential Cox mosaic random function
  Cylinders of several values implanted one after the other, each kind at rates set by the
  value of the function under its germ: a mosaic whose phases steer their own growth
  (§12.3.4) ([theory notes](theory.md), §283).

coupled sequential alternate random functions
  Two alternate random functions built on the same deposits and pits, each deposit raising
  one and lowering the other within its support (Jeulin 2021, §13.2.2) ([theory
  notes](theory.md), §284).

saturation process
  Geyer's Gibbs point process of density `β^n Π_i γ^{min(s, t_i)}`, `t_i` the neighbours of
  `x_i` within a radius: a proper model of clustering (γ > 1), whose saturation `s` bounds
  the reward of each point (`germ_grain`, `germs: saturation`; [theory notes](theory.md) §279).

soft-core process
  The Gibbs process of Ogata and Tanemura of pair potential `(σ/r)^{2/κ}`: a hard core of
  diameter σ as κ goes to 0 (`germs: soft_core`; [theory notes](theory.md) §279).

Whittle–Matérn and Cauchy kernels
  Covariances of determinantal point processes of Lavancier, Møller and Rubak, of shape ν:
  exponential to Gaussian, their range bounded by the spectral density
  (`germs: determinantal`, `kernel`; [theory notes](theory.md) §279).

immiscible lattice gas
  A lattice gas of two colours whose collisions send each colour toward its own (Rothman and
  Keller): a surface tension that keeps the droplets of the coating together
  (`lattice_gas`, `mode: coating`; [theory notes](theory.md) §280).

hierarchical Boolean model
  Boolean models implanted independently in the cells of a random tessellation, each at
  its own intensity: clusters of grains at the scale of the cells
  (`hierarchical_boolean`; [theory notes](theory.md), §277).

random aggregate
  A grain made of many: a ball cut out of a random set, or the spheres whose germs fall in a
  ball (`boolean_aggregates`; [theory notes](theory.md), §277).

Cox dead leaves
  Dead leaves falling at an intensity that depends on the place, the phase of another
  model: a multiscale tessellation (`dead_leaves`, `cox`; [theory notes](theory.md), §278).

truncated Gaussian random set
  The set of the points where a Gaussian field exceeds a level; two levels, or two fields,
  cut three phases (`gaussian_excursion`; [theory notes](theory.md), §276).

opening size distribution
  The share of the volume of the cells of a tessellation removed by the opening of each
  cell by balls of a radius: for Poisson polyhedra a polynomial times an exponential
  (`opening_distribution`; [theory notes](theory.md), §272).

hierarchical mosaic
  A tessellation whose cells each hold their own realization of a model, its parameter drawn
  for the cell: a structure of two scales (`hierarchical_mosaic`; [theory notes](theory.md),
  §274).

modified STIT
  A STIT whose dividing planes fall near the middle of the cells, or whose cells live by
  their volumes: more regular cells, no longer a STIT (`stit_tessellation`; [theory
  notes](theory.md), §273).

Strauss process
  Points whose density holds a factor γ for each pair closer than a distance: Poisson
  points at γ = 1, the hard-core Gibbs process at γ = 0 (`germ_grain`, `voronoi`; [theory
  notes](theory.md), §268).

determinantal point process
  Points whose joint densities are determinants of a kernel, a covariance: repulsive, of
  exact intensity and pair correlation (the Gaussian kernel: `1 - exp(-2 r²/α²)`)
  (`germ_grain`, `voronoi`; [theory notes](theory.md), §268).

Cox–Voronoi tessellation
  The Voronoi cells of Poisson germs drawn in the phase of a random set, small cells there
  and large ones elsewhere (`voronoi`, `germs: cox`; [theory notes](theory.md), §268).

lattice gas
  Particles of unit speed moving between the nodes of a lattice, at most one per velocity,
  whose collisions keep the mass and momentum of each node; with reactions, textures of
  species (`lattice_gas`; [theory notes](theory.md), §269).

flooding tree
  The tree of the catchment basins of a function flooded from its lowest level: its minima
  are the leaves, the levels where basins meet the nodes (`analysis.flooding_tree`; [theory
  notes](theory.md), §270).

multivariate random function
  Random functions of several components built on the same Poisson germs, each germ carrying
  a primary function of every component: the components are correlated by the germs they
  share (`multivariate_function`; [theory notes](theory.md), §266).

hybrid tokens
  Poisson spheres and vertical cylinders counted as tokens of value 1: the points under one
  sphere or one cylinder alone (`hybrid_tokens`; [theory notes](theory.md), §266).

Cox random function
  A random function whose germs are those of a Cox process, gathered in the phase of another
  model: two scales, the primary functions within aggregates (`cox_function`; [theory
  notes](theory.md), §267).

Markov jump function
  A random function made by events falling one after another, each defining the points of
  its support that no event before it defined: along time, the value at a point jumps as a
  Markov process (`markov_jump_function`; [theory notes](theory.md), §267).

restricted random function
  A random function whose primary functions are a stationary random function restricted to
  random compact sets, here random-phase fields on Poisson balls (`restricted_function`;
  [theory notes](theory.md), §267).

flower of a set
  The union, over the points of a set, of the places where a germ would win them from the
  germ of a class: the set lies in that class when no germ falls in its flower; its measure
  gives the probability (`function_tessellation`, `compact_probability`; [theory
  notes](theory.md), §262).

eroded tessellation
  A tessellation whose classes are eroded by a ball: the points near a boundary form thick
  boundaries (`function_tessellation`, `erosion`; [theory notes](theory.md), §262).

thick slice image
  The image in transmission of grains deposited in a slice: the sum of their chords along the
  beam, a dilution random function (`thick_slice`; [theory notes](theory.md), §264).

STIT tessellation
  A tessellation made by dividing cells at random times by random planes, each cell living an
  exponential time of rate proportional to its mean width: stable under iteration (Nagel &
  Weiss 2005); its cells are Poisson polyhedra that do not meet face to face, like a network
  of cracks (`stit_tessellation`; [theory notes](theory.md), §256).

Cauwe tessellation
  Poisson planes each doubled by a parallel plane at a random distance, the model of the
  fragments of milled ores of Cauwe and Matheron: the cells of Poisson planes, with thin slabs
  between the doublets (`cauwe_tessellation`; [theory notes](theory.md), §257).

geodesic tessellation
  The zones of influence of germs for the length of the shortest paths in a medium, of speeds
  of growth or of a relief, instead of the Euclidean distance (`geodesic_voronoi`; [theory
  notes](theory.md), §258).

triggered germs
  Germs that open when a front comes within their reach, that of a crack or that of another germ:
  their cells are the marks of the microcracks ahead of a fast crack, bounded by conics
  (`trigger` of `geodesic_voronoi`; [theory notes](theory.md), §438).

Voronoi flower
  The union of the balls centred on the points of a set `K` that reach a germ `y`: `K` lies in
  the cell of `y` when its flower holds no other germ (Theorems 7.1 and 7.2 of Jeulin 2021;
  [theory notes](theory.md), §258).

superposition of tessellations
  The tessellation whose classes are the intersections of the cells of independent
  tessellations; a set lies in one class with the product of the probabilities of the
  components (`superposed_tessellation`; [theory notes](theory.md), §259).

intact grains
  The grains of a dead leaves model that no grain fallen before them overlaps, seen from
  below: a random packing of non-overlapping grains (`dead_leaves_packing`; [theory
  notes](theory.md), §247).

dead leaves of rank m
  Dead leaves in which each point takes the m-th leaf that covers it, not the first: a more
  fragmented tessellation (`dead_leaves`, `rank`; [theory notes](theory.md), §248).

sequential Cox Boolean model
  Grains implanted one after the other at intensities that depend on whether their germ falls
  in the union of those already there: aggregates or repulsion (`sequential_cox_boolean`;
  [theory notes](theory.md), §249).

conditional dead leaves
  Dead leaves whose grains of each colour fall at intensities that depend on the colour of the
  point where their germ falls, the first or the last colour kept (`conditional_dead_leaves`;
  [theory notes](theory.md), §249).

Poisson varieties
  The flats of a Poisson process of lines or planes. Dilated by random balls they give
  strata and fibres; points implanted on them, grains in rows or in planes. Their
  covariance never reaches its sill, and the variance of the volume fraction decreases as a
  power of the volume below 1 (`boolean_varieties`; [theory notes](theory.md), §250).

multi-component Boolean model
  Germs of one Poisson process carrying several grains at once, one per component: the
  components are Boolean models but not independent (`multi_boolean`;
  [theory notes](theory.md), §251).

Galton–Watson tree
  The tree of a branching process in which each branch splits into two, or stops,
  independently of the others: the random trees of kidneys and glands (`random_tree`;
  [theory notes](theory.md), §252).

Poisson polyhedron
  A cell of isotropic Poisson planes. Its covariogram is exponential; it has 6 faces and 8
  vertices on average. The grains of the Poisson Boolean model (`boolean_polyhedra`;
  [theory notes](theory.md), §253).

Matérn hard-core process
  Poisson points thinned so that no two lie closer than a distance: every point with a
  close neighbour deleted (I), or the later of each close pair (II). Its pair correlation
  function is in closed form (`hardcore_spheres`; [theory notes](theory.md), §255).

Turing instability
  A homogeneous state of a reaction–diffusion system that is stable to uniform
  perturbations but unstable to some wavelength, which the pattern then takes
  (`reaction_diffusion`; [theory notes](theory.md), §254).

configuration
  A YAML file that describes a run: the model, the domain, the voxels or the mesh, the
  outputs, the measures, the homogenization, an RVE study (`morphogen run`; the keys are
  in the [configuration reference](configuration.md)).

template
  An example configuration that comes with morphoGen (`morphogen template`): the
  [gallery](gallery.md) shows them all.

workspace
  In the graphical interface, the list of the morphologies, simulations, behaviours and
  runs of the session, from which every tab takes its inputs.

lattice structure
  A finite structure of struts built cell by cell (`morphogen.lattices`), its cells
  graded, removed, mapped or cut by a shape, as it is printed: not one periodic cell. It is
  computed as a frame of beams whose joints are stiffened
  ([lattice structures](lattices.md)).

family of struts
  The struts of one kind of cell (BCC, cubic, octet...) in a {term}`lattice structure`,
  with its own radius in each cell; a cell holding several families is a hybrid cell.

penalized joint
  The end of a strut at a joint of a frame of beams, stiffer than the strut (its radius
  1.5 times larger) over the length that its neighbours set, `r_k / tan(γ_k / 2)`: what
  the material of the joint adds to the beams that overlap there (Cadart et al. 2025;
  [lattice structures](lattices.md), §2).

Schur complement
  The stiffness of a cell condensed on the nodes of its faces, its inner nodes
  eliminated: the cell as the rest of the structure sees it. The decomposition of a
  {term}`lattice structure` into its cells solves the faces alone, then recovers the inner
  nodes cell by cell ([lattice structures](lattices.md), §3).

surrogate of a cell
  The {term}`Schur complement` of a cell interpolated in its radii: a reduced basis of
  complements computed at training radii, chosen greedily, and their coefficients
  interpolated; it stands for the exact condensation of every cell of the same families
  ([lattice structures](lattices.md), §3).

kirigami sheet
  A thin sheet cut by a pattern of slits, holes and solids, clamped at its ends and
  stretched: its ligaments bend, twist and buckle out of its plane, or its units rotate in
  it (`morphogen.kirigami`; [kirigami sheets](kirigami.md)).

global envelope test
  The test of a model against an image by its functions (covariance, capacities, Euler
  curve): those of the image and of realizations of the model ranked point by point,
  each function ordered by its extreme rank length, the functions combined in two steps;
  the image rejected when it is among the most extreme (Myllymäki et al. 2017; Myllymäki &
  Mrkvička 2024; `morphology.identification.envelope_test`; [the tutorial from images to
  models](tutorial_images.md), §3; [theory notes](theory.md), §232 and §442).

parallel sets, Euler curve
  A phase eroded and dilated by balls of growing radius, and the Euler characteristic of
  these sets (pieces − tunnels + cavities) as a function of the radius: at which sizes the
  phase splits, connects and closes (Arns et al. 2004; `analysis.parallel_sets`;
  [measures](measures.md#the-curves-of-a-phase-eroded-and-dilated); [theory
  notes](theory.md), §441).

Jeulin's checks of the Boolean hypothesis
  Properties that the Choquet capacity of a Boolean model must have, checked on an image
  without simulations: the Steiner polynomials of convex grains, Miles' formulas for
  isotropic grains, the infinite divisibility, no negative correlation. They can only
  reject the hypothesis, and give no p-value; each reports its worst point and its error
  by the block jackknife (Jeulin 2021, §6.8; `morphology.boolean_checks`; [theory
  notes](theory.md), §238).

infinite divisibility
  A random set is infinitely divisible for the union when it is, for every `m`, the union
  of `m` independent random sets of one law: then `1 − T(K) = exp(−Ψ(K))` with `Ψ` a Choquet
  capacity (Matheron). Boolean models and Poisson varieties are; their `log Q(l)` is convex
  and their capacities on points satisfy inequalities of every order (Jeulin 2021, §6.7–6.8).

block jackknife
  The error of a statistic of an image from the statistic computed again with each block of
  the image left out in turn (Künsch 1989); in `morphology.boolean_checks`, the anchors of
  the probes are split into blocks.

geometric tortuosity along the skeleton
  The law of the lengths of the shortest paths along the skeleton of a phase from random
  points of a face to the opposite face, over the distance between the faces (Thiedmann
  et al. 2009): `skeleton_tortuosity`, with the radius of the largest ball rolled along
  each path and the Voronoi area of its point ([theory notes](theory.md), §241).

gas-diffusion layer
  The porous sheet of carbon fibres between the flow field and the catalyst of a fuel cell
  (PEM): `layered_fibers` models the non-woven ones as stacks of layers of curved fibres
  (Gaiselmann et al. 2012; [theory notes](theory.md), §241).

force-biased algorithm
  A collective rearrangement that packs spheres densely (Mościński et al. 1989; Bezrukov,
  Bargieł & Stoyan 2002): spheres placed at random overlap; each step pushes apart those
  whose outer spheres overlap and shrinks the outer spheres, until the inner spheres (the
  largest that do not overlap) meet them (`method: force_biased` of `hardcore_spheres`,
  `packing_method: force_biased` of `laguerre`; [theory notes](theory.md), §239).

mean width
  The mean over the directions of the width of a convex body, its mean breadth `b̄`: for a
  polyhedron `Σ_e l_e (π − α_e) / 4π` over its edges, `α_e` their dihedral angles;
  Redenbach's "diameter" of the cells of foams. In a normal tessellation the cells have
  the mean width `L_V / 4N_V` ([theory notes](theory.md), §240).

normal tessellation
  A tessellation of space whose vertices each lie in four cells, its edges in three and its
  faces in two, as the Laguerre and Voronoi tessellations of points in general position:
  its mean number of faces per cell is `2(γ₀ + γ₃)/γ₃`, of edges per face `6 − 12/F̄_C`
  ([theory notes](theory.md), §240).

composite laminate
  Plies stacked through the thickness of a plate, each at its angle: unidirectional
  composites, fabrics, mats, 3D weaves, metal and ceramic plates, foams. The classical
  lamination theory gives its stiffness ``[[A, B], [B, D]]`` from those of its plies; its
  plies fail one by one (`morphogen.laminates`, `composite_laminate`;
  [composite laminates](laminates.md); [theory notes](theory.md), §229).

netting analysis
  The design of a filament-wound structure whose fibres alone carry the loads, the matrix
  left out: the helical and hoop layers of a cylinder under pressure, the angle of 54.74°
  of a cylinder wound helically alone ([composite laminates](laminates.md), §4;
  [theory notes](theory.md), §231).

World-Wide Failure Exercise
  The comparison of nineteen theories of the failure of composite laminates on the same
  four laminae, six laminates and fourteen cases (Soden, Hinton & Kaddour 1998), then
  against tests of tubes under biaxial loads (Hinton, Kaddour & Soden 2002; the tests
  tabulated by Soden, Hinton & Kaddour 2002) (`morphogen.laminates.wwfe`; [composite laminates](laminates.md), §6; [theory
  notes](theory.md), §237).

isotensoid dome
  The end of a filament-wound pressure vessel whose fibres all carry the same stress: with
  geodesic winding, its meridian solves the equilibrium of the netting shell, its fibres
  at Clairaut's angle ``r sin(alpha) = r0`` from the polar opening ([composite
  laminates](laminates.md), §4; [theory notes](theory.md), §231).

Archimedean tiling
  A tiling of the plane by regular polygons, every vertex surrounded by the same polygons
  in the same order, its vertex configuration (`3.4.6.4`: a triangle, a square, a hexagon
  and a square); there are eleven. Each, cut along its edges with slits turned about every
  vertex, makes an auxetic {term}`kirigami sheet` (`archimedean_kirigami`;
  [kirigami sheets](kirigami.md), §9; [theory notes](theory.md), §228).

line notation of kirigami
  A cut pattern written as one string (Hanakata 2026): slits, cracks, polylines, holes and
  solids, their {term}`kerf` and their symmetries in the free form, a motif repeated on a
  lattice of cells in the lattice form ([kirigami sheets](kirigami.md), §1).

kerf
  The width of the material that the tool removes along a cut: a cut with a kerf is a
  slot, a cut of zero width only parts the material, and cuts that meet must have one
  ([kirigami sheets](kirigami.md), §1 and §2).

geometry key
  The first 12 hexadecimal digits of a hash of the cuts of a {term}`kirigami sheet`, its
  coordinates rounded to 0.01 mm: the same however the design is written, and under the
  mirrors of the sheet ([kirigami sheets](kirigami.md), §1; [theory notes](theory.md),
  §213).

Kirchhoff-Love shell
  A thin shell whose strains are those of its deformed surface: the Green-Lagrange
  strain of the surface and its curvature measured with the normal of the deformed
  surface, so that a rigid rotation of any size costs no energy. The shell of a
  {term}`kirigami sheet` follows its parts through rotations of tens of degrees, where the
  Föppl-von Kármán plate, which keeps the rotations to leading order only, overestimates
  the deflection ([kirigami sheets](kirigami.md), §6; [theory notes](theory.md), §217).

post-buckling coefficient
  The coefficient `c` of the amplitude `δ₀² = c h² (Δ/Δ_c − 1)` of the deflection of a
  sheet stretched past its buckling threshold `Δ_c`, from the expansion of its energy
  about the flat state (Koiter 1945; [kirigami sheets](kirigami.md), §6; [theory
  notes](theory.md), §215).
```
