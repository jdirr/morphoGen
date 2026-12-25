# morphoGen specification

| | |
|---|---|
| Document | Software requirements specification |
| Version | 2.57 |
| Date | 2026-12-14 |
| Author | @jdirr |
| Status | Kept up to date through pull requests that change this file and its change log (§13) |

Companion documents: [architecture.md](architecture.md) (modules, data model, tests),
[interop.md](interop.md) (formats, other programs), [theory.md](theory.md) (formulas, checks).

## 1. Context

Virtual microstructures let researchers compute the properties of random and architected
materials, and tell how large a sample must be to represent them. The statistical method
of Kanit et al. (2003) fits the variance of an apparent property Z over volumes V,
D_Z²(V) = K V^-γ, and gives the size of the representative volume element (RVE) for a
relative error ε_rel with n realizations. It has been applied to fibre networks
(Dirrenberger et al. 2014), polycrystals (Yang et al. 2019) and nanolayered films
(Bironeau et al. 2016). Each study needs many realizations of controlled morphology at
several sizes, their characterization and their full-field simulation. morphoGen does all
of this in one open, portable and scriptable Python package, for researchers and
engineers in the mechanics and physics of materials.

## 2. Objectives

* **O1.** Generate microstructures from random models and architectures, periodic or not, reproducibly.
* **O2.** Give their characteristics: closed forms when known, measures on realizations.
* **O3.** Describe each realization exactly, and export meshes and images for other codes.
* **O4.** Support RVE studies end to end, from the realizations to the RVE sizes.
* **O5.** Run on a laptop (Windows, macOS, Linux), on clusters, and on GPUs when available.
* **O6.** Stay maintainable and extensible by researchers working in Python, as free software.
* **O7.** Compute apparent properties and responses with built-in solvers, up to fracture.
* **O8.** Design microstructures for target properties.

## 3. Scope

In scope:

* generating, describing and measuring microstructures, and RVE statistics;
* the properties and responses of cells and volume elements, from linear physics to fracture, contact and fatigue, and their design;
* a Python API, a command line, configuration files, a graphical interface, parallel runs, GPUs, and exchanges with other programs;
* two application modules: laser-architectured sheets (§4.7) and explicit dynamics with OpenRadioss;
* panels and shells of variable stiffness and thickness, linear and in finite rotations (§4.11).
* synthetic grey images of the structures for digital volume correlation, with their ground truth, and the correlation of volumes to measure displacement fields on them and on scans (§4.12).

Out of scope:

* nonlinear analyses of whole structures outside these modules: morphoGen exports them to the codes that run them;
* segmentation of micrographs and tomographs beyond thresholds (FR-M7);
* CAD editing. Commercial programs are never required: morphoGen writes their files, and its add-ins run inside them.

## 4. Functional requirements

Priority: **M** must, **S** should, **C** could. Status: **Done**, **Partial** or **Planned**.

### 4.1 Models and representations

| ID | Requirement | Prio. | Status |
|---|---|---|---|
| FR-G1 | Boolean model of spheres (Poisson germs, constant or random radii), set by its volume fraction or its intensity | M | Done |
| FR-G2 | Poisson fibres: a Boolean model of infinite cylinders on isotropic Poisson lines | M | Done |
| FR-G3 | Finite fibres: Boolean cylinders or spherocylinders with laws of size and orientation; random-walk, cross-linked and Delaunay fibre networks | M | Done |
| FR-G4 | Hard-core spheres by random sequential addition, at a target fraction, with a minimal gap and polydispersity | M | Done |
| FR-G5 | Voronoi and Laguerre tessellations, with a phase per cell and random crystal orientations | M | Done |
| FR-G6 | Excursion sets of Gaussian random fields, set by their correlation length and volume fraction | S | Done |
| FR-G7 | TPMS (gyroid, Schwarz P and D, Neovius), sheet or network, set by a level or a volume fraction | S | Done |
| FR-G8 | Strut lattices (cubic, BCC, FCC, octet), set by a strut radius or a relative density | S | Done |
| FR-G9 | Further models: random laminates, dead leaves, Kelvin cells, Johnson-Mehl tessellations, dense packings, hard-core and curved fibres, cherry-pit spheres, hyperuniform germs | S | Done |
| FR-G10 | Every model in periodic and non-periodic boxes where meaningful; non-periodic samples are unbiased windows of the model | M | Done |
| FR-G11 | A realization is set by its model, domain, seed and version, whatever the splitting of a study into jobs | M | Done |
| FR-G12 | Combinations of models: union, intersection, difference, complement, inclusions in polycrystals, grain-boundary phases | S | Done |
| FR-G13 | Nested models: a model filling a phase of another, coatings, hollow members, hierarchical lattices, fractal sponges | M | Done |
| FR-G14 | Bio-inspired models (nacre, plywoods, honeycombs, wood, osteons, foams, trabecular bone, branching networks) with their closed forms | M | Done |
| FR-G15 | Stochastic reconstruction of two-phase media from their two-point probability and lineal-path function | S | Done |
| FR-G16 | Foams as level sets of distance fields: open or closed cells, curved struts, a target solid fraction | S | Done |
| FR-G17 | Scale-rich networks in 2D: ligaments grown one after another until they meet, with their density in closed form | S | Done |
| FR-G18 | Scale-rich networks in 3D: plates splitting convex voids into cells, or beams grown until they touch | S | Done |
| FR-G19 | Long fibres along an axis (unidirectional composites): random or regular sections, straight or misaligned, without overlap | S | Done |
| FR-G20 | Woven textiles: 2D weaves in plies and 3D weaves, tows along crimped paths with the orientations of their material | S | Done |
| FR-G21 | Nested crystalline structures: grains filled with turned subgrains or with another model | S | Done |
| FR-G22 | Monodisperse or polydisperse objects in every model with sizes, with closed forms from the moments of the laws | S | Done |
| FR-G23 | Random variability of woven tows along their paths (centrelines, widths, thicknesses), correlated between neighbours | S | Done |
| FR-G24 | 3D woven interlocks of any binding depth, and angle interlocks without stuffer warps | S | Done |
| FR-G25 | An image (volume, stack or section) segmented into phases and used as a microstructure | S | Done |
| FR-G26 | Spinodal decomposition by the Cahn-Hilliard equation, at a given fraction and coarsening age | S | Done |
| FR-G27 | Grains grown from ellipsoidal seeds with laws of size and shape, meshed grain by grain | S | Done |
| FR-G28 | Plate lattices on the {100}, {110} and {111} planes of cubic lattices, set by thickness or relative density | S | Done |
| FR-G29 | TPMS: ten surfaces, either network or the sheet, set by a level, a fraction or a graded fraction | S | Done |
| FR-G30 | Spinodoids: level sets of sums of random waves, isotropic or within cones, as a network or a sheet | S | Done |
| FR-G31 | Hybrid architectures: two models blended across a plane, a cylinder or a sphere | S | Done |
| FR-G32 | Parts ready to print: a model filling a shape, with shells, skins and supports; conformal TPMS | S | Done |
| FR-G33 | More strut lattices: octahedral and rhombic dodecahedral cells, reinforcing struts, curved struts, custom cells | S | Done |
| FR-G34 | Layers of a TPMS: several materials in bands of levels, at given volume fractions | S | Done |
| FR-G35 | Stranded structures: strands of helical wires in layers, and wire ropes of strands | S | Done |
| FR-G36 | Wires of accumulative drawing and bundling: filaments in a hierarchy of channels | S | Done |
| FR-G37 | Coextrusion in 3D: wires twisted stage by stage, and particles stacked in a hierarchy of walls | S | Done |
| FR-G38 | Tissue grown by curvature into the pores of scaffolds | S | Done |
| FR-G39 | Prismatic layers of shells: prisms coarsening along the growth axis, with their walls and crystal orientations | S | Done |
| FR-G40 | Wood cells with layered walls wound at their microfibril angles, growth rings, rays and vessels | S | Done |
| FR-G41 | Tessellated cartilage: tiles, oriented joints, core and perichondrium | S | Done |
| FR-G42 | Sutures: interdigitated seams of several waveforms and orders | S | Done |
| FR-G43 | Bone remodelling: bone resorbed at random and deposited under a mechanical stimulus computed by FFT | S | Done |
| FR-G44 | Staggered composites: tablets or platelets in rows within a thin matrix, with positional disorder | S | Done |
| FR-G45 | Crossed-lamellar structures of shells: lamellae of laths dipping in turn, with organic layers | S | Done |
| FR-G46 | Tubular composites: tubules with lumens and lamellar walls in an intertubular matrix | S | Done |
| FR-G47 | Foam-core tubes: a cortex of fibre layers around a closed-cell foam, with radial stiffeners | S | Done |
| FR-G48 | Swelling honeycombs: hexagonal cells lined or filled by a swelling layer | S | Done |
| FR-G49 | Graded models: any numeric parameter of any model varying along an axis or the radius | S | Done |
| FR-G50 | Precipitates in a matrix: particles of many shapes, sizes and orientations, placed with a minimal gap | S | Done |
| FR-G51 | The γ/γ' structure of nickel-based superalloys, with rafts and tertiary γ' | S | Done |
| FR-G52 | Harmonic structures: shells of fine grains forming a network around cores of coarse grains | S | Done |
| FR-G53 | Steels: ferrite, pearlite, martensite, bainite and retained austenite in prior austenite grains, with their crystal variants | S | Done |
| FR-G54 | Titanium alloys: lamellar, basketweave, bimodal, equiaxed and martensitic structures, with their crystal variants | S | Done |
| FR-G55 | Widmanstätten structures: plates on the habit planes of parent grains, as sideplates or intersecting plates | S | Done |
| FR-G56 | Polycrystals with defects: pores and precipitates in grains, on boundaries, edges and corners; films and cracks on boundaries | S | Done |
| FR-G57 | Solidification structures: columnar and equiaxed dendrites, and the cells of rapid solidification | S | Done |
| FR-G58 | Pre-cracked media: cracks with laws of size and normal, their percolation and the moduli of the cracked solid | S | Done |
| FR-G59 | Topologically interlocked layers of tilted-face or osteomorphic blocks, or of one of the five Platonic solids (identical blocks), with a proof that each block is held | S | Done |
| FR-G60 | Discrete assemblies: packings of convex grains and arms (jacks, tetrapods), with their contacts, coordination and fabric | S | Done |
| FR-G61 | Auxetic lattices of the plane and of space, each with the parameter of its mechanism (re-entrant, arrowhead, star, missing rib, chiral) | S | Done |
| FR-G62 | Rotating units (squares, rectangles, rhombi, triangles) hinged at their vertices, along their opening angle | S | Done |
| FR-G63 | Perforated auxetic sheets (slits, ellipses, peanuts) and cubes cut by orthogonal slots | S | Done |
| FR-G64 | Ground coffee in an espresso basket: bimodal irregular grains tamped by Kawakita's law, graded fines, swollen grains | S | Done |
| FR-G65 | The wheat endosperm: A-type and B-type starch granules in walled cells and a protein matrix, vitreous or mealy | S | Done |
| FR-G66 | Chocolate from a recipe (sugar, cocoa and milk solids, bubbles) and the chocolate bar with its V-grooves | S | Done |
| FR-G67 | The flesh of apple and pear: elongated cells, walls, air channels and cavities, stone cells | S | Done |
| FR-G68 | The coconut shell: stone cells with thick walls and pit canals, crossed by vascular bundles | S | Done |
| FR-G69 | Aperiodic tilings: struts along the edges of the Penrose, Ammann–Beenker and icosahedral tilings (stationary windows or periodic approximants) and of the pinwheel, hat and spectre tilings | S | Done |
| FR-G70 | Multi-material sandwiches for armour: plates, square or hexagonal tiles with their joints, layers of any model and fibrous media (nonwoven felts, mats, 2D and 3D weaves) stacked along an axis, the share of each phase and its implicit function; the closed forms of impacts on layered armour (areal density, impedances, yarns struck across, residual velocity) | S | Done |
| FR-G71 | Kirigami sheets: a sheet cut by a pattern written in one line, its cuts of zero width drawn as slots of the width of the tool, the exact share of its material and its implicit function | S | Done |
| FR-G72 | Poisson mosaics in any dimension: the cells of Poisson hyperplanes of any law of normals, or normal to the axes and periodic, each of a random phase, with walls; their closed forms (covariance, chords, surfaces, Euler characteristics, faces of the cells, cells of a box), the exact count and labels of the cells of a realization and the signed distances to its interfaces | S | Done |
| FR-G73 | Kirigami of the eleven Archimedean tilings: the periodic cell of a tiling cut by slits turned about its vertices, set by the edge, the width of the cuts, the ligament and the neck; its geometry and exact porosity in closed form, and its implicit function | S | Done |
| FR-G74 | Multilayer composite laminates: plies of unidirectional composites, fabrics, mats, 3D weaves, metals, ceramics and foams at their angles, stacked along an axis as slabs of their phases, symmetric or not; the classical lamination theory as their theory | S | Done |
| FR-G75 | Dense packings of spheres by the force-biased algorithm of Mościński and Bargieł for any law of the diameters (Bezrukov, Bargieł & Stoyan 2002): hard-core and penetrable spheres packed to a fraction, the germs of Laguerre tessellations packed by it or by the Lubachevsky–Stillinger algorithm, the radii of spheres of lognormal or gamma volumes, the numbers of contacts of a packing | S | Done |
| FR-G76 | Layers of fibres: independent layers one fibre diameter thick, each a Boolean model of horizontal fibres from Poisson germs of the layer, straight or curved by three autoregressive processes (straight, left- and right-curved parts, the fit of Gaiselmann et al. 2012 to a non-woven gas-diffusion layer), plus sampled or wrapped in a periodic box; the fibre fraction, specific surface and length densities in closed form | S | Done |
| FR-G77 | Random packings of the intact grains of the dead leaves: spheres falling on Poisson germs of space and time, constant or shrinking with time, kept when no sphere fallen before overlaps them; their exact volume fraction, number, sizes by number and by volume, and pair correlation | S | Done |
| FR-G78 | Dead leaves of rank m: each point the m-th leaf over it; the probability of one leaf and the covariances of the phases | S | Done |
| FR-G79 | Sequential Cox Boolean models (two kinds of grains conditioned on the union, two variants, an initial set) and conditional dead leaves (n colours conditioned on the state of their germs, the first or the last colour kept), with the book's first-order theory and a closure on pairs | S | Done |
| FR-G80 | Boolean models on Poisson varieties: Poisson planes or lines dilated by random balls (strata, fibres; strips of the plane), and balls on Poisson points of Poisson lines or planes or of Poisson lines in Poisson planes (iterated varieties); the capacities of balls, the covariance, specific surface and power-law variance scaling in closed form | S | Done |
| FR-G81 | Boolean models of several components: Poisson germs carrying concentric balls of every component, and single grains; the dependent components, their phases, the fractions and cross covariances in closed form | S | Done |
| FR-G82 | Random trees of a binary Galton–Watson branching process (Markov with exponential lengths) embedded by random walks (normal, directed, isotropic), as tubes tapering by generations; the moments of the generations, the extinction probability, the law of the size of the trees and of the distances of the nodes | S | Done |
| FR-G83 | Boolean models of polyhedra: Poisson polyhedra, whose typical cell is sampled exactly (the Poisson Boolean model), and random parallelepipeds, aligned or turned; the fraction, covariance, lineal path and specific surface in closed form | S | Done |
| FR-G84 | Reaction–diffusion systems of random media: Schlögl's bistable kinetics, the Brusselator and Maginu's Turing structures, the complex Ginzburg–Landau equation and two modified models, integrated by a semi-implicit spectral scheme; their Turing conditions and wavelengths | S | Done |
| FR-G85 | Matérn's hard-core processes I and II for non-overlapping spheres: their intensities, largest fractions and pair correlation functions in closed form | S | Done |
| FR-G86 | STIT tessellations: a box divided at random times by random planes of any law of normals or normal to the axes, until time 1 (the STIT of space seen through it); each cell of a phase, with walls; the cells kept as exact polyhedra; the closed forms shared with Poisson planes (typical cell, covariance, chords, cells of a box) and those of the arrangement of Nagel & Weiss (2008), its faces and nodes measured | S | Done |
| FR-G87 | Cauwe tessellations: Poisson planes doubled with a probability by parallel planes at random distances of any law; their capacity (Jeulin 2021, Theorem 7.5), covariance, lineal path functions, law of the chords and of the spacing along lines, walls | S | Done |
| FR-G88 | Zones of influence of Poisson germs for the L^p metrics (exact) and for geodesic distances on a lattice (a medium of speeds, a Gaussian relief), with Johnson–Mehl germs born at random delays; Theorem 7.2 on the lattice | S | Done |
| FR-G89 | Superpositions of independent tessellations: the intersections of their cells, each class of a phase; the probability of a set in one class as the product of the components', the covariance in closed form | S | Done |
| FR-G90 | Boolean, dead leaves, sequential alternate and dilution random functions (Jeulin 2021, ch. 9, 11, 13, 15): primary functions of random radii and heights (cones and powers, half spheres, cylinders, Gaussian bumps and their Laplacian) on Poisson points, lines or planes, combined by supremum or infimum, the last to fall, deposits and abrasions in turn, or sum; their phases the thresholds of the functions; their laws, bivariate laws, laws over balls, summits, moments, the random tokens and the levels of the number of grains over a point, exact | S | Done |
| FR-G91 | Random tessellations of random functions (Jeulin 2021, ch. 10): Voronoi, Johnson–Mehl and Laguerre cells in local metrics of random spheroids, with rough boundaries and thick boundaries from a growth stopped at a level; the fraction not reached and the probability of two points in one cell | S | Done |
| FR-G92 | The tessellations of random functions beyond pairs of points: the probability that any set of points lies in one class by the measure of its flower (Jeulin 2021, Theorem 10.2), rough boundaries included; the classes eroded by a ball, exact for Voronoi and Laguerre cells of the Euclidean metric, with the eroded Poisson-Voronoi cells in closed form; two scales, composite primary functions (10.22) or fine cells given to the class of their germ; the watersheds of the function and of its erosions by segments | S | Done |
| FR-G93 | Three-phase media by a Boolean random function of flat primary functions of two levels (cores, coated cores, grains of the second phase; Jeulin 2021, §9.11.2): the fractions, the bivariate law of the three phases and the lineal path functions in closed form | S | Done |
| FR-G94 | Grains deposited at random in a thick slice and their image in transmission (Jeulin 2021, §15.6): a dilution random function of their chords along the beam, its mean and covariance from the transitive covariogram of the chords, closed or by the numerical method of §15.6.3 | S | Done |
| FR-G95 | Multivariate random functions: germs carrying a primary function of every component about the same centre, and germs of single functions; each component the supremum, the last to fall or the sum of its functions; the phases from one threshold per component (each combination of levels, or the first component above its level); the joint law at a point and the cross laws or covariances between two points | S | Done |
| FR-G96 | Hybrid tokens of spheres and vertical cylinders: the points under one sphere or one cylinder alone; their fractions and covariances | S | Done |
| FR-G97 | Multiscale random functions: Cox functions whose germs gather in the phase of another model (a compact support when none fall outside), hierarchical Boolean functions of random intensities in the classes of a Voronoi tessellation; Markov jump functions of Gaussian fields; the intact functions of the dead leaves function, the cumulants of the dilution function and the trivariate law of the number of grains | S | Done |
| FR-G98 | A stationary random function restricted to random balls: random-phase fields on Poisson balls, their supremum or the first over each point; their law and bivariate law | S | Done |
| FR-G99 | Germs of interacting and varying point processes: Strauss and hard-core Gibbs processes by a birth–death Metropolis–Hastings chain (the saddlepoint approximation of their intensity), the Gaussian determinantal process by its spectral algorithm (exact intensity and pair correlation), Poisson points of an intensity varying along an axis, Cox points in the phase of a directing model; spheres on them (`germ_grain`) and Voronoi cells of them (the Cox–Voronoi tessellation) | S | Done |
| FR-G100 | Lattice gases of random media on a hexagonal lattice, collisions keeping the mass and momentum of each node: the Schlögl reaction of creation and annihilation, the reactive decomposition of several species, the aggregation of a suspension by the rules A, B and C | S | Done |
| FR-G101 | Walgraef's reaction–diffusion model, the Weibull law of lengths and sizes, and the flooding trees of functions on grids, with the density of the maxima of a Boolean random function | S | Done |
| FR-G102 | STIT tessellations started from Poisson planes or a STIT (one-cell probabilities and typical cell of the summed density; a STIT again from a STIT), and the modified STITs of León et al. (2020) (Gaussian divisions, lives by volume: `E N = E N_0 + N_V V`); the random tree of the divisions of a STIT | S | Done |
| FR-G103 | Hierarchical mosaics: the cells of a STIT or of Poisson planes, each with its own realization of a model of a parameter drawn per cell; the covariance `p² + r_1(h)(E_θ C_θ(h) − p²)` | S | Done |
| FR-G104 | Concrete of Poisson polyhedra: classes of typical Poisson polyhedra sieved by their inscribed balls, packed without overlap, the largest first; the granulometry of the book's fit | S | Done |
| FR-G105 | Boolean models in the cells of a random tessellation at intensities drawn per cell, of random aggregates (cut out of a random set, or spheres in balls), of Poisson polyhedra of random intensities, and of several components on Poisson planes and lines; their fractions and covariances in closed form | S | Done |
| FR-G106 | Dead leaves of rank m in a finite fall, Cox dead leaves whose fall is thinned by the phase of another model, and the overlapping components of the multi-component sequential Cox Boolean model as phases (the sets of colours over each point), with the book's first-order theory | S | Done |
| FR-G107 | Three phases of truncated Gaussian fields: two levels of one field, or the excursions of two independent fields of their own correlation lengths; their fractions, covariances and cross covariances (the boxes of the bivariate normal law) and specific surfaces in closed form | S | Done |
| FR-G108 | Other Gibbs germs: the multiscale Strauss potential of steps (a hard core first), the soft core of Ogata and Tanemura and Geyer's saturation process, by birth–death Metropolis–Hastings chains; the activity of an intensity from the Poisson–saddlepoint approximation, closed for the steps and the soft core | S | Done |
| FR-G109 | Determinantal germs of Whittle–Matérn and Cauchy kernels (Lavancier, Møller & Rubak 2015) by the spectral algorithm: exact intensity, pair correlation `1 - (C/ρ)²`, the largest range from the spectral density | S | Done |
| FR-G110 | The germs of `germ_grain` (Gibbs, determinantal, Cox) for Voronoi and Laguerre cells | S | Done |
| FR-G111 | Variants of the aggregation lattice gas (§16.5.5): disintegration, continuous germination, a vertical force over a cold plate, multiphase aggregates of affinities `p_ij`; scatterers; the coating of a substrate by droplets of an immiscible lattice gas (§16.5.6, Fig. 16.21) | S | Done |
| FR-G112 | Mosaic random functions on Poisson planes (isotropic, or normal to the axes and periodic in a periodic box), each cell of an independent value of a given law, and sums of independent Poisson mosaics, cut into phases by thresholds or fractions, with the law at a point, the bivariate laws (8.11)–(8.12), the central covariance (8.14), (8.26), the third-order correlation (8.19), (8.27) and the laws of the supremum and the infimum along a segment (8.28)–(8.29) | S | Done |
| FR-G113 | Multivariate random functions with supports of their own for each component of a germ (sup, first, alternate) and the alternate combination of deposits and abrasions of all the components of a germ, with the joint law at a point of any number of dead leaves or alternate components and the cross bivariate laws (9.44), (11.132) and (13.30) | S | Done |
| FR-G114 | The sequential Cox Boolean random functions (the supremum of primary functions on the grains of a sequential Cox Boolean model) and the multi-component sequential Cox mosaic random functions (spheres of several kinds and values, each kind kept at rates set by the value under its germ), with the book's first-order laws (12.32), (12.40)–(12.41), the closed form of the germs outside the grains and the closure on pairs carried to the sections | S | Done |
| FR-G115 | Coupled sequential alternate random functions (the same deposits and pits driving two functions, their roles exchanged, from the initial values ∓∞ after a finite coverage), with the laws (13.9) of both, and the counterexample showing that their supremum is not the Boolean random function of Proposition 13.2 | S | Done |
| FR-G116 | Rough sheets (Jeulin 2021, exercise 15.12.4 and §9.10.2): the indentation of a sheet by Poisson impacts, a dilution random function of primary functions of zero integral, with its covariance, cumulants and zero integral range in closed form; the roughness transfer of a rolling mill, a Boolean random function of peaks pressing the sheet by increments, the removed volume rising in rims `B(r) = k r exp(-β r²)`, the volume kept; the sheet the points under its height, its sections exact | S | Done |
| FR-G117 | Mixtures of kinds of particles in thick slices (Jeulin 2021, §15.6.3): the union of independent thick slices, the mean and covariance of its image the sums of those of the kinds; grains turned about the beam by a Fisher law | S | Done |
| FR-G118 | Two-scale tessellations of random functions: the probability that any set of points lies in one class, a Monte Carlo estimate on local germs with its standard error (no flower formula); the classes as the basins of the watershed of the function on the whole grid, eroded by segments or not (Jeulin 2021, §10.4.2) | S | Done |
| FR-G119 | The covariance of the Poisson cluster random set (Jeulin 2021, exercise 15.12.1), the Boolean model of aggregates of spheres whose germs fall in balls, by quadrature of the measure of an aggregate dilated by two points | S | Done |
| FR-G120 | STITs started from the cells of a Poisson-Voronoi tessellation or the visible leaves of a dead leaves model (Remark 7.2): one-cell probability `P_0(h) e^(-γh/2)`, covariance, intensity of cells from Voronoi cells; León et al.'s boundary rule (the cells at the boundary kept) and the Miles–Lantuéjoul edge correction | S | Done |
| FR-G121 | Concrete packed by the book's sequential absorption (each polyhedron moved to the contact of another, the largest volumes first, uniform axes per trial): 45 % of aggregates against 30 % by random addition | S | Done |
| FR-G122 | Geodesic tessellations: Laguerre cells of the power of a geodesic metric (exact on the lattice), and a 98-neighbour stencil (lengths within 4.9 % against 12.8 %) | S | Done |
| FR-G123 | Iterated dead leaves tessellations: the classes of one tessellation as the leaves of the next, generation after generation (perfect simulation on a lattice), a mosaic of phases on the last or a Boolean model of its classes as grains; leaves of spheres or of cubes turned about z; the reduced covariogram of the grains of each generation (11.22) and the covariances that follow | S | Done |
| FR-G124 | Composite dead leaves: the boundaries of a dead leaves tessellation of spheres dilated by a ball, as dead leaves of composite spheres (a core on top of its sphere); the capacities of balls and segments, the covariances of the two phases (11.175) and the specific surface in closed form; the dilated boundaries of any realization of dead leaves of spheres | S | Done |
| FR-G125 | Colour dead leaves whose intensities vary in time: the leaves of each phase falling at a rate growing as a power of the time, the first leaf over a point kept (germination in a melt) or the last (coverage), the uncovered points liquid; the fractions (11.36)–(11.37) and the covariances of all the phases | S | Done |
| FR-G126 | Boolean aggregates of boxes: rectangles in the plane (extruded) or boxes in space implanted on the Poisson germs of a box, the aggregates on Poisson points; the measure of an aggregate dilated by a box in closed form ((14.73)–(14.74) and its extension to space), the capacities of boxes and segments and the covariance | S | Done |
| FR-G127 | The third order of the hierarchical Boolean model: the trivariate law and the third central correlation function on Poisson planes and STIT tessellations, the union of three spheres | C | Done |
| FR-G128 | Self-assembled superlattices of patchy square tiles (Lin et al. 2026): rigid tiles of 3 x 3 beads with patches at twelve edge sites protruding by a ratio, truncated Lennard-Jones attraction between patches and Weeks–Chandler–Andersen repulsion otherwise, Langevin dynamics of the centres and angles (BAOAB) along the paper's schedule of temperatures; void, cores and patches with exact implicit functions, the final tiles and their bonds kept; checked against the gradient of the energy, energy conservation, equipartition, Ornstein–Uhlenbeck diffusion, the melting of a dimer and the paper's own assemblies | S | Done |
| FR-G129 | Particles of implicit shapes, convex or not (spheres, tori, dumbbells, closed triangle surfaces, functions of one's own): a certified test of their overlaps by an octree on a lattice fixed in space, pruned by the slope of their functions; their interpenetration and its derivatives with respect to their translations and rotations; packings by random sequential addition and by relaxation as they grow; the union of the particles with its point-wise function, voxels, meshes and files | S | Done |
| FR-G130 | Fillets at the nodes of strut lattices: the smooth union of the struts by the polynomial smooth minimum folded over their distances in increasing order (slope at most 1, the plain union away from the nodes), exact at any point with the periodic images; lattices of a given density with fillets, counted at scrambled Sobol points; checked against the octet trusses of Latture et al. 2018 (the material of their fillets, their modulus, where the tension concentrates) | S | Done |
| FR-R1 | Vector description: explicit primitives, germs and weights, Fourier modes and analytic surfaces, saved as JSON | M | Done |
| FR-R2 | Implicit description: level-set fields on any grid, and point membership queries | M | Done |
| FR-R3 | Voxel images of phases or labels at any resolution, with optional partial-volume voxels | M | Done |
| FR-R4 | Volumes larger than memory, generated slab by slab into memory-mapped files | S | Done |

### 4.2 Measures and RVE statistics

| ID | Requirement | Prio. | Status |
|---|---|---|---|
| FR-M1 | Closed-form characteristics of each model when known: fraction, specific surface, covariance, integral range, cell statistics | M | Done |
| FR-M2 | Measures on images: fraction, specific surface, covariance, connected components, percolation and its thresholds, cell statistics | M | Done |
| FR-M3 | Further measures: granulometry, chords, Minkowski functionals, tortuosity, correlation functions, Choquet capacities, fabric tensors, stereology | S | Done |
| FR-M4 | Statistical analysis of apparent properties (Dirrenberger et al. 2014): intervals, errors, exponents, RVE sizes, isotropy | M | Done |
| FR-M5 | Exact measures on the implicit geometry without a grid, including the Minkowski functionals of unions of spheres | S | Done |
| FR-M6 | Identification of a morphological model from an image or a section, among ranked candidates | S | Done |
| FR-M7 | Segmentation of grey-level images and stacks by thresholds, with particle statistics and segmentation scores | S | Done |
| FR-M8 | Reconstruction from descriptors by gradient descent, towards a model or an image; a volume from a section | S | Done |
| FR-M9 | Printability by additive manufacturing: thin walls, overhangs, islands and closed cavities, with a verdict | S | Done |
| FR-M10 | Cellular motifs of the plane: canonical cells, the descriptors of a cellular design and its nearest motif | S | Done |
| FR-M11 | Small-angle scattering of images: intensity, invariant, Porod's law and detector patterns | S | Done |
| FR-M12 | Properties of a tensor in every direction: elastic moduli, Poisson's ratio, wave speeds, second- and third-order tensors, their extremes | S | Done |
| FR-M13 | The limits of the printing processes against the peer-reviewed literature: its results with their kinds, materials and sources, a verdict per limit, the results cited by the checks that fail; the roughness of the steps of the layers and the walls of directed energy deposition | S | Done |
| FR-M14 | The model of an image tested and imaged: the Poisson mosaic among the candidates, the models measured through the imaging and the segmentation of the image (their fraction calibrated with their length), the global envelope test of a model against an image (the covariance, the capacities of balls and segments and the Euler density, each by its extreme rank length, combined in two steps), and the spheres of a micrograph from the sizes of their sections (Saltykov's unfolding, Delesse's principle) | S | Done |
| FR-M15 | The checks of the hypothesis of a Boolean model on the capacities of an image (Jeulin 2021, §6.8), without simulations: the Steiner polynomials of convex grains (segments, digital balls and cubes through the Minkowski functionals of their hulls), one set of coefficients for every convex set and Miles' formulas for isotropic grains, the infinite divisibility (`log Q(l)` convex, the inequalities of the second and third order) and no negative correlation; each check with its worst point, its error by the block jackknife and a tolerance of Student's law with Bonferroni's bound, its terms on common anchors; the widest class of models rejected | S | Done |
| FR-M16 | The exact statistics of the cells of tessellations: the volume, area, faces, edges, vertices, edge length and mean width of each cell, the edges of each face, the intensities of the vertices, edges and faces of a periodic tessellation | S | Done |
| FR-M17 | The law of the geometric tortuosity of a phase along its skeleton (Thiedmann et al. 2009): shortest paths from random points of a face to the opposite face, their relative lengths, the radius of the largest ball rolled along each and the Voronoi area of each point, the means weighted by either | S | Done |
| FR-M18 | The order of point patterns (Lin et al. 2026): the bond-orientational order of the plane over nearest, cutoff or Voronoi neighbours and its laws, ties among the nearest averaged; the exact areas of periodic Voronoi cells and their law free of scale; the peaks of g(r) in the plane; Steinhardt's q_l and ŵ_l of spheres with the averages of Lechner & Dellago and the solid particles; the exact periodic vertices of the Archimedean, Pythagorean and gyrated tilings and the tiling nearest to a pattern | S | Done |
| FR-M19 | Persistent homology of images: the persistence diagrams of the components, tunnels and cavities of the sublevel sets of a field, or of the signed distance of a phase (its erosions and dilations), on the cubical complex of the voxels of morphoGen's Euler characteristic and Betti numbers, in planes and volumes, periodic along any axes (their Betti numbers and Euler characteristic at every level those of the sublevel sets); Betti and Euler curves, landscapes, persistence images, total persistence and entropy; the bottleneck and Wasserstein distances between diagrams; the measure `persistence` of configurations, the command line and the interface | S | Done |
| FR-M20 | The orientation of fibres in voxel images by the structure tensor: Gaussian derivatives at a scale of the noise (exact on linear fields at any scale) averaged over a window, by slabs, periodic or not, anisotropic voxels, the faces trimmed; the fibre direction of each voxel of a mask, the orientation tensors `a2` and `a4`, the mean direction, the misalignment (its RMS, percentiles and law) and its tilts in two planes; the von Mises–Fisher, beta and girdle laws fitted by maximum likelihood to axes; Voigt's and Reuss's stiffness of a transversely isotropic ply over the measured directions (Advani & Tucker's invariants); the measure `fibre_orientation`; checked against wavy long fibres, Poisson fibres and virtual scans of known directions | S | Done |
| FR-M21 | Fibres tracked through a volume image: the sections of each slice (a phase, or a grey image above a threshold, smoothed or not; touching sections split by the watershed), their centroids and areas weighted by the partial volumes, or the fibres of each slice found by templates (a disc of the fibre's radius, given or found, against its surround; or the likelihood score of Creveling et al. 2019), linked slice to slice to the predictions of the fibres by the one-to-one set of least cost, cluster by cluster (their motion, gaps bridged, merged sections shared among the fibres they hold, sections merged and left whole passed by), broken tracks stitched; the centre lines, radii, angles and the fibres clear of the frame; the measured fibres as a realization (chains of spherocylinders); the parameters of `long_fibers` identified about the fibres' mean direction (fraction, radius, the waviness length fitted to the correlation of a mean-removed window, the transverse correlation, the misalignment calibrated on a realization of the model); the exact centre lines of a realization of `long_fibers`; a cell periodic along its three axes made of the fibres measured (the sections cut by the frame put back whole, the fibres of centre in the box kept once, each closed on itself across the height, the overlaps on the torus removed) | S | Done |
| FR-V1 | Point variance (two-phase and multiphase), ensemble statistics per size, relative error | M | Done |
| FR-V2 | Fit of D²(V) = K V^-γ, with γ free or imposed, on a chosen range of sizes | M | Done |
| FR-V3 | RVE volume for a precision and a number of realizations, and the number of realizations for a volume | M | Done |
| FR-V4 | Ensemble method (independent realizations) and window method (sub-volumes of one large realization) | M | Done |
| FR-V5 | Fit of external tables (CSV), such as moduli computed by other codes | M | Done |
| FR-V6 | Bootstrap confidence intervals of γ, K and V_RVE; detection of several scaling regimes | C | Partial: bootstrap done |
| FR-V7 | RVE statistics of nonlinear responses: quantities of loading paths analysed like apparent properties | S | Done |
| FR-V8 | Spherical and cubical volume elements cut from a non-periodic medium, with the statistics of their moduli and anisotropy | S | Done |

### 4.3 Exports and interoperability

| ID | Requirement | Prio. | Status |
|---|---|---|---|
| FR-E1 | Voxel volumes as VTK, MetaImage, NumPy and TIFF files | M | Done |
| FR-E2 | Hexahedral voxel meshes with phase sets, face sets and periodic node pairs, for Abaqus, CalculiX, Gmsh and VTK | M | Done |
| FR-E3 | Watertight STL surfaces from level sets, closed on the faces of the box | M | Done |
| FR-E4 | Gmsh scripts (.geo) of unions of spheres and cylinders, for conforming meshes | S | Done |
| FR-E5 | Conforming tetrahedral meshes of implicit geometry (MMG), periodic when needed, mirrored for symmetric cells | M | Done |
| FR-E6 | XDMF, FEniCSx, Neper and DAMASK files; periodic equations for Abaqus and CalculiX; AMITEX_FFTP inputs and results | S | Done |
| FR-E7 | MFront sources of morphoGen's nonlinear laws, and the materials of AMITEX_FFTP and Abaqus inputs, user laws included; from TFEL 5.2 on, the user's laws of finite strains that declare a stress-free expansion refused for Abaqus, whose interface has none in finite strains | S | Done |
| FR-E8 | Tables (CSV, TXT, XLSX) and figures (PNG, TIFF, SVG, PDF, TikZ) through one export entry point | S | Done |
| FR-E9 | Exact conforming meshes without a background grid, by default wherever the model has an exact geometry | S | Done |
| FR-E10 | Particles of a phase for the discrete element method: surfaces, sphere clumps, files for LMGC90, LAMMPS and YADE | S | Done |
| FR-E11 | Voxel images shared without copies with JAX, PyTorch and CuPy (DLPack); states of spectral phase-field solvers | S | Done |
| FR-E12 | Microgen: its shapes as a model, morphoGen's phases as its shapes, meshes both ways | C | Done |
| FR-E13 | Blender: a microstructure as a scene for its fluids, and particles settled as its rigid bodies | C | Done |
| FR-E14 | Alloys from alloy-design tools: their phases, multiscale microstructures and effective elasticity | C | Done |
| FR-E15 | Code_Aster: studies of apparent stiffness and conductivity, written, run and read back | S | Done |
| FR-E16 | OpenFOAM: meshes and cases of pore flow and diffusion, written, run and read back | S | Done |
| FR-E17 | VIMSEO: morphoGen's computations as its models, for verification, validation and uncertainties | C | Done |
| FR-E18 | Triangular meshes of the plane for structures invariant along an axis, with exact contours | S | Done |
| FR-E19 | Forchheimer's law fitted to periodic pore flows at finite Reynolds numbers, run by OpenFOAM | S | Done |
| FR-E20 | Bodies for additive manufacturing and CAD: phase surfaces that share their interfaces, 3MF packages, STEP solids | S | Done |
| FR-E21 | Voxel and tetrahedral meshes for LS-DYNA and ANSYS Mechanical APDL | S | Done |
| FR-E22 | Rhino files (3DM): phase bodies on layers, member axes as curves; meshes read back | S | Done |
| FR-E23 | Grasshopper components (Hops) for models, lattices, infills, strands and printability | S | Done |
| FR-E24 | A command of Autodesk Fusion and Rhino that fills a body with a morphoGen architecture | S | Done |
| FR-E25 | CAD files read as the envelope of a part (STEP, IGES, BREP, meshes) with their units and faces; CATIA and SolidWorks parts through these programs | S | Done |
| FR-E26 | Surfaces of directional properties written for ParaView (VTP, VTU, PLY) | S | Done |
| FR-E27 | Printing by a process: the limits of ten additive manufacturing processes (ISO/ASTM 52900) with their sources, the checks and fixes of a part, toolpaths, 3MF beam lattices, slices and toolpaths | S | Done |
| FR-E28 | The periodic equations of the cell of an oblique lattice for Abaqus and CalculiX (a reference node per period, the dual basis for stresses) and the table of the links of its nodes | S | Done |
| FR-E29 | The open-source chain of a structural analysis: the part meshed by Gmsh, solved by CalculiX, its results read and turned into the files of ParaView with the script that draws it in bands of stress and animates it, CalculiX checked against morphoGen on the same mesh | S | Done |
| FR-E30 | Benchmarks open to other codes: cases given by their exact geometry, their inputs for other codes (voxels, periodic meshes, studies of Code_Aster, cases of OpenFOAM), reference values with their uncertainties, results files and their check against the references (`morphogen benchmark`) | S | Done |
| FR-E31 | OpenSG: its structure genomes (`msg: solid`) of the meshes of morphoGen, of tetrahedra (4 and 10 nodes) and of triangles of the plane (3 and 6), with the materials of their phases, their frames and their voids, as the SGs of a solid, a plate (classical or Reissner-Mindlin; its reference plane moved to the origin) or a beam (Euler-Bernoulli or Timoshenko, periodic or a segment); its files read back as morphoGen's meshes and materials (Gmsh's order of the nodes, the materials by number or by element set, the frames by their components along y2, y3, y1, the angles of plies, the layups of 1-D SGs), its runs (`opensg`, or `MORPHOGEN_OPENSG`) and its results read (the stiffness and compliance of the law, the engineering constants, the expansion, the thermal resultants and strains, the conductivity, the mass); `morphogen opensg export\|run\|read`, `morphogen doctor` | S | Done |
| FR-E32 | Toolpaths as G-code: the paths of a beam, its source switched around each path by commands of one's own (the power as given), and of beads, the filament of the axis E relative or absolute (the volume of the beads), retracted on the travels; in millimetres from any unit, at the speeds of the profiles or one's own, dwells between layers, the same file for the same toolpath; G-code read back (moves, arcs cut into chords within a tolerance, units, modes, the commands of the source) as the printed paths of each layer and the travels | S | Done |
| FR-E33 | Sharp edges and named faces of the combinations of implicit functions: the trees of smooth leaves of parts (shape, bore, infill, shell and its walls, skins, supports) and of the unions, intersections, differences and complements of models, their winning margins, signs and dominations; conforming meshes (grid and adaptive routes, 4- and 10-node elements) cut by each leaf in turn where it may decide the phase, the lines where two leaves meet kept as sharp edges, the faces of the interfaces named after their leaves; the surfaces written for printing with their edges and their rims on the faces of the box restored, closed and oriented | S | Done |
| FR-E34 | Conforming tetrahedral meshes of two phases without MMG by isosurface stuffing (Labelle and Shewchuk 2007): a body-centred cubic lattice filling the box, its vertices near the surface warped onto it one after the other with the thresholds of the paper's Table 1 for one side or both (within the faces of the box, the cut points off them held back), the tetrahedra cut by the paper's stencils (diagonals by its parity rule), conforming across the surface and the periodic faces; the dihedral angles off the faces of the box within the paper's bounds; 4-node or curved 10-node elements | S | Done |

### 4.4 Interfaces, parallel runs and results

| ID | Requirement | Prio. | Status |
|---|---|---|---|
| FR-I1 | Documented Python API for scripts and notebooks | M | Done |
| FR-I2 | Command line: run configurations, fit RVE data, analyse images, find percolation thresholds, homogenize, list models, print examples | M | Done |
| FR-I3 | Configuration files in YAML (JSON and TOML accepted), validated with explicit error messages | M | Done |
| FR-I4 | Graphical interface in the web browser (`morphogen gui`): forms, a session workspace, every tool of the package, 3D views | M | Done |
| FR-I5 | Parameter metadata (description, kind, unit, default) for the code, the command line, the documentation and the interface | S | Done |
| FR-I6 | Figures: sections, periodic tilings, 3D surfaces, histories, animated GIFs | S | Done |
| FR-I7 | Videos: sweeps through images and meshes, turntables, fields animated on deformed meshes | S | Done |
| FR-I8 | The whole chain in one configuration: model, image, mesh, fields, figures, videos and tables | S | Done |
| FR-I9 | Workspace items closed or undone in one click, the 3D fields of loading paths in the page, an editor of size laws | S | Done |
| FR-I10 | An additive manufacturing tab: a part designed in one form, its printability and its files | S | Done |
| FR-I11 | A cables tab: the stiffness of a strand and its bending under tension | S | Done |
| FR-I12 | Fracture design of plane cells and fracture in every direction, in the interface | S | Done |
| FR-I13 | The commands `morphogen directional`, `morphogen cad` and `morphogen structure` | S | Done |
| FR-I14 | The printability of a part by a process in the interface: its limits, build direction, fixes and files | S | Done |
| FR-I15 | A map of the program by layers and stages of a study (`morphogen map`, the help of the command line by stages), the layers those of the imports (a module imports at its top only packages of its layer and below, the exceptions listed with their reasons, no cycle across layers, kept by a test) and drawn with them in the documentation, the interface by the same stages, a tab of behaviours of bricks (catalogue, assembly, identification on curves) and the command `morphogen behaviour` | S | Done |
| FR-I16 | The command `morphogen periodic` and a tool of the periodic element in the interface: the law of a cell, a loading, the links and equations of its nodes | S | Done |
| FR-I17 | The programs and Python packages that morphoGen uses when they are installed, checked in one place (`morphogen doctor`, `morphogen.doctor`): each one found as the module that runs it finds it, with its path and version, an environment variable that names nothing reported, a package that does not load reported, how to install those missing; an exit status for those named | S | Done |
| FR-B1 | Multithreaded kernels, with a thread-count option | M | Done |
| FR-B2 | Studies split across cluster jobs (task id and count), with per-task results and a merge step | M | Done |
| FR-B3 | Optional GPU backend (NVIDIA, CuPy) for the FFT solvers, linear and along loading paths | S | Done |
| FR-B4 | Distributed generation of one very large volume by slabs | C | Planned |
| FR-B5 | Parallel realizations on one machine and on clusters (job arrays of the usual schedulers, MPI), resumable, independent of the splitting | M | Done |
| FR-P1 | A one-file database of every configuration tested and its results, exported to CSV | M | Done |
| FR-P2 | Selection of records by conditions on any configuration key or result | M | Done |
| FR-P3 | Normalized Ashby charts, readable by colour-blind readers, in light and dark themes | M | Done |

### 4.5 Homogenization

| ID | Requirement | Prio. | Status |
|---|---|---|---|
| FR-H1 | Apparent elastic and thermal properties of each realization, with field averages and per-phase statistics | M | Done |
| FR-H2 | Kinematic, mixed, periodic and static boundary conditions | M | Done |
| FR-H3 | Finite elements (4- and 10-node tetrahedra) on conforming meshes; no finite elements on voxels | M | Done |
| FR-H4 | FFT solver of voxel images under periodic conditions | M | Done |
| FR-H5 | Solvers for 10⁵ to 10⁶ unknowns on a laptop, with binary wheels only | M | Done |
| FR-H6 | Validation against exact solutions, an independent finite element code, bounds and the ordering of the conditions | M | Done |
| FR-H7 | Isotropy criteria and the discrepancy between boundary conditions | M | Done |
| FR-H8 | Local fields (stress, strain, energy, flux) written for ParaView | S | Done |
| FR-H9 | Homogenization in configurations, RVE studies and the command line | M | Done |
| FR-H10 | Conforming meshes of polycrystals from their exact cells, one subdomain per grain | M | Done |
| FR-H11 | Anisotropic phases: crystal stiffness and conductivity turned grain by grain, in both solvers | M | Done |
| FR-H12 | Periodic polycrystals meshed from whole grains, linked node to node across their faces | M | Done |
| FR-H13 | Macroscopic loadings mixing prescribed strains and stresses, for every condition and both solvers | M | Done |
| FR-H14 | Thermo-elasticity: thermal expansion of the phases, apparent expansion tensor, thermal stresses | M | Done |
| FR-H15 | Post-processing: engineering constants, anisotropy indices, normalized and specific values | M | Done |
| FR-H16 | Nonlinear behaviours of the phases: von Mises and Hill elasto-viscoplasticity with hardening; a material point simulator | M | Done |
| FR-H17 | Loading paths in time (strains, stresses, temperature) solved by finite elements with the periodic element | M | Done |
| FR-H18 | Crystal plasticity of polycrystals (Méric-Cailletaud), slip systems turned grain by grain | M | Done |
| FR-H19 | Finite strains for every nonlinear behaviour and loading path | M | Done |
| FR-H20 | Loading paths on voxel images by the FFT solver, without locking, in small and finite strains | M | Done |
| FR-H21 | MFront behaviours in every nonlinear solver through MGIS, and behaviours learned from data; with TFEL 5.1 and 5.2, the sources compiled again when MFront changes (its path and version in the key of the cache), in MFront's compatibility mode 5.2.0 from TFEL 5.2 on (recorded in the library and the law), with a configuration file of MFront (`MORPHOGEN_MFRONT_CONFIGURATION`), and with flags of their own where `tfel-config` prints NUL bytes (conda-forge's TFEL 5.1.0); a material that expands while its MFront behaviour computes no stress-free expansion warned (TFEL 5.2's `mfront-query`) | S | Done |
| FR-H22 | Couplings of transport, chemistry and mechanics: diffusion, oxidation, ageing, hydrolysis, hygromorph layers | S | Done |
| FR-H23 | FEniCSx as an interchangeable solver of the finite element problems | S | Done |
| FR-H24 | Nonuniform transformation field analysis: reduced models of elastoplastic composites | S | Done |
| FR-H25 | Bloch waves in periodic cells: band structures and band gaps | S | Done |
| FR-H26 | Post-bifurcation patterns of periodic architectured materials by group theory, linear and along nonlinear paths | S | Done |
| FR-H27 | Z-mat (Z-set) material files read, translated and written | S | Done |
| FR-H28 | Cohesive zone elements for interfaces and fracture, in small and finite strains | S | Done |
| FR-H29 | Crack propagation in 3D by remeshing and by extended finite elements | S | Done |
| FR-H30 | Mixed-mode cracks in 3D: energy release rate and stress intensity factors along the front, kinking | S | Done |
| FR-H31 | Porous elasto-(visco)plasticity: Gurson-Tvergaard-Needleman, Rousselier and elliptic criteria | S | Done |
| FR-H32 | Micromorphic continua: the microfoam model, and micromorphic damage models that crack | S | Done |
| FR-H33 | Cracks in inelastic solids, polycrystals and any morphology: driving forces, state transfer between meshes, ductile growth | S | Done |
| FR-H34 | Identification of behaviour parameters on one or several reference responses | S | Done |
| FR-H35 | Finite elements on conforming meshes by default; the FFT solver for what only it does | M | Done |
| FR-H36 | Unidirectional fibre composites in closed form, and the tows of woven textiles | S | Done |
| FR-H37 | Thermo-chemo-elastic couplings in time, on voxel images and conforming meshes | S | Done |
| FR-H38 | Finite elements of the plane: generalized plane strain, plane strain and conduction | S | Done |
| FR-H39 | Periodic plates: Kirchhoff-Love stiffness (A, B, D) and thermal resultants from the cell through the thickness, the strains of Kirchhoff and Love taken at the points of integration (exact on 4-node as on 10-node tetrahedra), the nodes of each line of a cell extruded from its section tied along the extrusion (the fluctuations those of its triangles) | S | Done |
| FR-H40 | A library of constituent materials, used by name, with their properties and sources | S | Done |
| FR-H41 | Guided waves and band gaps of periodic plates | S | Done |
| FR-H42 | Local buckling of periodic plates under membrane forces (wrinkling, dimpling) | S | Done |
| FR-H43 | Elastic limits of periodic plates under membrane forces, moments and shear forces | S | Done |
| FR-H44 | Thermal and hygral buckling of periodic plates | S | Done |
| FR-H45 | Waves of prestressed periodic plates | S | Done |
| FR-H46 | Panels of homogenized plates: buckling, vibrations and deflection under pressure | S | Done |
| FR-H47 | Collapse of periodic plates: limit loads of the cell, with the plastic reserve | S | Done |
| FR-H48 | Collapse of plate panels by yield lines | S | Done |
| FR-H49 | Harmonic regimes on conforming meshes, and the relaxation spectra of viscoelastic composites | S | Done |
| FR-H50 | Nonlinear magnetostatics: magnetization curves of composites with saturating phases | S | Done |
| FR-H51 | Magnetoelastic coupling at finite strains: magnetostriction and stiffening of magnetorheological elastomers | S | Done |
| FR-H52 | Magnetorheological elastomers: chains of particles as a model, with a template, a tutorial and a tool | S | Done |
| FR-H53 | Hierarchical structures over four or five scales, homogenized level by level | S | Done |
| FR-H54 | Micromagnetics: magnetic domains on voxels, their dynamics and hysteresis loops | S | Done |
| FR-H55 | Beams with deformable sections in contact and friction | S | Done |
| FR-H56 | Homogenization of strands: tension, torsion and bending, with friction and hysteresis | S | Done |
| FR-H57 | Fracture of periodic plane cells by a phase-field cohesive model, in twelve directions | S | Done |
| FR-H58 | Antipodal boundary conditions on volume elements symmetric about their centre | S | Done |
| FR-H59 | Attenuation of waves in homogenized viscoelastic media; damped Bloch waves | S | Done |
| FR-H60 | Library of materials extended to minerals, rocks and biological materials | S | Done |
| FR-H61 | Multiscale homogenization of drawn and bundled wires, with the size effects of their channels | S | Done |
| FR-H62 | Generalized continua: Cosserat, micromorphic and second gradient media, their elements, plasticity and homogenization | S | Done |
| FR-H63 | Thermoelasticity of generalized continua: thermal eigen-strains, heated chiral Cosserat media, second grade heat conduction, thermal expansion of cells | S | Done |
| FR-H64 | Flexoelectricity of second gradient media and the apparent piezoelectricity of periodic cells | S | Done |
| FR-H65 | Second-order homogenization of scalar transport: the second gradient tensor of a cell and the dispersion of its waves | S | Done |
| FR-H66 | Flow through packed beds: permeability against Kozeny-Carman, channelling, Darcy's flow rate, extraction of solubles | S | Done |
| FR-H67 | Fracture of plane sections in bending by the phase-field cohesive zone model, with the closed forms of notched beams | S | Done |
| FR-H68 | Linear static analysis of CAD parts with the homogenized stiffness of an architecture, its local stresses and exports to finite element codes | S | Done |
| FR-H69 | Flow stresses of metals at high rates and temperatures (Johnson–Cook, Zerilli–Armstrong, Cowper–Symonds and others), with adiabatic heating and the failure of Johnson and Cook, written for explicit dynamics | S | Done |
| FR-H70 | Behaviours assembled from elementary bricks (elasticities, criteria, flows, isotropic and kinematic hardenings, Kelvin units, dashpots) in Python, in configurations or as rheological formulas, integrated by compiled kernels at material points and in the solvers; their parameters identified on tests (least squares by a trust region, the simplex of Nelder and Mead or differential evolution; standard errors, correlations) and their bricks searched by an information criterion; the Prony series of the linear viscoelastic ones | S | Done |
| FR-H71 | The periodic element of a mesh of any shape of one cell of a lattice (a box, the cells of an oblique lattice, whole grains): the macroscopic gradient or its dual among its degrees of freedom, any mix of prescribed strains and stresses (exactly condensed, or the bordered system), in space and in plane strain, plane stress and generalized plane strain, for elasticity, transport and the strong couplings (piezoelectric, piezomagnetic, magnetoelectroelastic, magnetoelectric, thermoelectric); loading paths with the behaviours of the nonlinear solver | S | Done |
| FR-H72 | Periodic meshes of any shape: the nodes of a mesh linked to their translates by the periods of any lattice (multi-point constraints, classes of translates, in any basis); the meshes of the whole cells of power diagrams of lattices of the plane and of space | S | Done |
| FR-H73 | The analysis of parts verified on benchmarks of published reference values (NAFEMS LE1 and LE10, Cook's membrane), the convergence of its meshes estimated by Richardson's extrapolation and the grid convergence index; lines of nodes held by the conditions of a part | S | Done |
| FR-H74 | Simulations compared with experiments in the terms of ASME V&V 20 (the comparison error, the validation uncertainty of the numerics, the inputs and the data, and their interval), on the published curves of six notched mortar beams in three-point bending, packaged with their provenance and their checks; the sections in bending soften by the linear, exponential or Cornelissen law, read their deflection by a yoke, and give the fracture energy of RILEM | S | Done |
| FR-H75 | Fitted laws judged on the tests they were not fitted to: a group of tests held out at a time (a coupon, a condition such as a strain rate, a range of loading), and the range of stretch over which a fitted uniaxial response keeps rising (Considère); the published tension curves of eighteen dumb-bells of a polyurethane adhesive at three strain rates, packaged with their provenance and their checks | S | Done |
| FR-H76 | The conduction of heat in parts with the homogenized behaviour of an architecture (the effective conductivity, heat capacity and expansion of its cell, turned in the part): steady or transient by the θ-method, held temperatures, fluxes, powers, exchanges with a fluid and sources varying in time, the heat of each condition and its balance; the thermal strains of the part from a reference temperature and the local stresses of the cell under a change of temperature; the stresses at the nodes averaged within some solids, where a stress jumps between materials; the temperatures and expansions in the inputs of Abaqus and CalculiX; verified on NAFEMS T3 and T4, on the thermal stresses of NAFEMS LE11 and T1 (plane stress computed in plane strain) and on a thick hollow sphere | S | Done |
| FR-H77 | Learned laws that can be trusted: errors on test paths held out of the training, the domain of their training strains guarding their use, conformal bands of their stresses over whole paths, and the number of evaluations from which they pay off | S | Done |
| FR-H78 | Sections of pixels broken by the phase-field cohesive zone model under displacements prescribed on sets of their nodes (edges or masks), step after step, with the force and the moment that each set carries; compared in the terms of ASME V&V 20 with the two mixed-mode crack propagation tests of the CARPIUC benchmark, driven by their edges measured by digital image correlation, whose edges, forces and torques are packaged with their provenance, their processing and their checks | S | Done |
| FR-H79 | Guaranteed bounds of the effective conductivity tensor (and of every transport property) of a periodic voxel medium of scalar or tensor conductivities: the energies of trilinear temperatures above, the complementary energies of fluxes of Raviart and Thomas free of divergence (the curls of edge fields of Nédélec) below, both integrated exactly, so that they hold on any grid and after any number of iterations; the inner and outer media of a finer image, or of a model sampled at several points per voxel, bound it on a coarser grid | S | Done |
| FR-H80 | The digital rock physics benchmark of Andrä et al. (2013), its public data fetched at run time and checked: the Fontainebleau sandstone and the sphere pack, their porosities, the properties computed by its codes and those measured in the laboratory; the identification of their models and the formation factor of the pack against the codes; the formation factor and the dry moduli of the Fontainebleau sandstone, whole and by octants, its faces treated as each code treated them (joined across the box, mirrored, a layer of brine), against the codes, the laboratory, the specimen of the tomogram and Arns et al., and the bounds of the voxel medium that separate the discretizations | S | Done |
| FR-H81 | Mechanical MNIST (Lejeune 2020), its public data fetched at run time and checked: the reaction forces of blocks of the moduli of handwritten digits pulled in the linear range, against the sections of pixels, and a page of the public datasets to check morphoGen against | S | Done |
| FR-H82 | Diggle's heather (Diggle 1981), the data of spatstat.data fetched at run time from CRAN, checked and read without R (R's serialization of vectors, lists and attributes): its three digitizations as planar images, the identification of their models and their envelope tests against Diggle's Boolean model of discs | S | Done |
| FR-H83 | Packings and foams against the literature: the densities and contacts of the force-biased packings of Bezrukov et al. (2002, Fig. 3), the cells of Laguerre tessellations of packings against Redenbach (2009, Tables 1–2 and 6–7), and his fits of two open foams | S | Done |
| FR-H84 | The layered fibres checked against Gaiselmann et al. (2012) (the parameters, intensity and fibre fraction, the parts and their curvature, the spherical contact distribution of the pores, the geometric tortuosity) and the tortuosity along the skeleton against Thiedmann et al. (2009) (their multilayer model with four models of binder) | S | Done |
| FR-H85 | Anderson's acceleration of fixed points (type II, weighted, with a ridge, a reach, the rejection of a candidate whose merit grows, a wait for a contracting stage and a projection on the admissible set), in the alternate minimizations of the phase field (by default on voxels in small strains, on request in finite strains, bending and sections) and in the microdamage of cleavage planes; checked on linear maps and against the plain alternations | S | Done |
| FR-H86 | Loading paths by the fixed point of a homogeneous reference medium (`scheme="fixed_point"`): its stiffness inverted in Fourier space on voxels (the basic scheme in the form of the displacement), factorized or its multigrid built once for the path on meshes, the macroscopic stresses condensed with it, accelerated by Anderson; the results of the paths count their integrations, linearizations and linear solves and their times; checked against the material point, the laminate and Newton's method, and timed against it | S | Done |
| FR-H87 | An inelastic cross-check against Code_Aster and MFront: a notched round bar on a structured mesh of linear tetrahedra (its volume against the exact one), von Mises elasto-viscoplasticity under cyclic tension and the porous plasticity of Gurson, Tvergaard and Needleman under tension and torsion out of phase, solved by morphoGen and by Code_Aster on the same mesh, elements, instants and laws (MFront's brick compiled from morphoGen's export, its elastic constants as material properties); their differences over the whole histories (the force, the torque, the mean cumulated plastic strain of the notch, the cumulated plastic strain and the porosity of every point at every instant) within the tolerances of their Newton iterations; a scheduled job of the CI runs it with the other tests that need MFront, MGIS, Code_Aster or CalculiX | S | Done |
| FR-H88 | The stiffness of beams from a cross-section or from a cell periodic along an axis: Euler and Bernoulli with Saint-Venant's torsion (4 x 4), the tension and shear centres, Timoshenko's shear by the gradient of the moments with the prestrain of their fluctuations and the energy they share with the states of Euler and Bernoulli (6 x 6, the energy of Saint-Venant's flexure, the couplings of anisotropic sections: OpenSG's model), the strains of the theory of beams at the points of integration (exact on linear elements), a cross-section on one layer whose lines along the axis are tied (its fluctuations those of the triangles), the thermal resultants and the mass per unit length | S | Done |
| FR-H89 | The local fields of the cells of plates and beams under given generalized strains or resultants, shear forces and a change of temperature (their dehomogenization): the strains, stresses and energy of the elements, written to a .vtu file | S | Done |
| FR-H90 | OpenSG's test suite as a benchmark: its structure genomes of plates and solids and the reference values stored with them, fetched at run time at a pinned commit and checked by their SHA-256 sums, solved by morphoGen's own problems on the same discrete equations (the laminates of 1-D SGs by the classical theory of laminates moved to OpenSG's reference plane; the plates of 2-D SGs on one periodic layer of tetrahedra tied across it and of 3-D SGs on their tetrahedra; the solids by the periodic finite elements of tetrahedra, of the plane and of voxels for regular grids, a strip of triangles for 1-D SGs) and compared by OpenSG's own measure, each difference explained by its discretization; its beams solved as sections or cells periodic along their axis (their meshes, materials, axis and references also given to another beam solver); a cross-check against OpenSG itself on a cell of a plate and a section of a fibre composite (as a solid and as a beam) that morphoGen writes, run weekly by a job of the CI | S | Done |
| FR-H91 | A tailored composite wing box of NASA Langley (Wijayratne 2004, NASA/CR-2004-212650) as a case study: its geometry, layups, material and measured bending, twist and strains transcribed with their tables, the report fetched and checked by its SHA-256 sum; its cross-section meshed ply by ply, each ply turned in the axes of its wall, for the beams of FR-H88; the prismatic cantilever under a force at a point of the section; the report's closed-form code run again | S | Done |
| FR-H92 | A closed-cell AlSi10Mg foam (Schlüter et al. 2026, Zenodo, CC BY 4.0) as a case study: the members of the record's archives read by HTTP range requests and checked by SHA-256 (the whole archive and its MD5 where ranges are refused), workbooks read without a spreadsheet library, raw slices of the DICOM scans read out of their archives; its segmented volumes, the thickness of its plates from their scans, the nanoindentation of its walls, its compression tests with the strains of image correlation as the paper measures them, the paper's homogenization and simulated tests transcribed with their tables; the cores of the plates computed between platens by the FFT solver | S | Done |
| FR-H93 | The tortuosity factor of the pores of a voxel image between two of its faces, the others closed, by the finite volumes and the conditions of TauFactor (fluxes through the faces of the voxels only, harmonic means of the diffusivities, the concentrations held half a voxel outside), the phases at any diffusivity, the voxels that do not span the two faces left out: the effective diffusivity, the MacMullin number, the tortuosity factor, the percolating porosity, the flux read from the energy of the field; the fit of Bruggeman's relation or Archie's law; Gershgorin's bound of the spectral radius as an option of the smoothed aggregation | S | Done |
| FR-H94 | Fourteen lithium-ion electrodes of the NLR battery microstructure library as a case study: their volumes fetched at run time and checked by SHA-256 (under NLR's terms of use), read with the through-plane axis along z, and the tortuosity factors that Usseglio-Viretta et al. (2018) measured by impedance and computed on them, transcribed with their tables | S | Done |
| FR-H95 | The whole plates of the AlSi10Mg foam from its raw scans: the archives that hold them downloaded by parallel range requests and checked by Zenodo's MD5 sums, each slice reduced to its grey levels over blocks of 4 x 4 pixels and its metal at 15.1 µm; the frame of each plate measured (the rectangle of least area of its footprint, the planes that bear on its faces, by linear programs) and recorded, its core registered on the authors'; its ends read at 15.1 µm, the plate stood on one of them between parallel platens and the walls they touch crushed until they carry the load at the walls' flow stress; the plate compressed between platens bonded to its ends or to the walls that touch them, and the strain of its faces read by six virtual extensometers placed as the tests'; the anisotropy of the tests set against that of the plates and of their contacts | S | Done |
| FR-H96 | S–N curves: Basquin's law with a knee and a second slope or an endurance limit, its inverse; fitted to fatigue tests with their run-outs kept as right-censored lives (Bayesian, Gibbs' sampler with the lives of the run-outs drawn, the slope free, held or given a prior), the median and the characteristic curves at a survival and a confidence (95 % and 75 % of the IIW and EN 1993-1-9, the noncentral-t tolerance limit without run-outs), bands of the median and of one more test; the regression of ASTM E739 with its intervals, its band, its replication and its test of linearity | S | Done |
| FR-H97 | The five criteria of multiaxial fatigue in finite life: their limits replaced by the S–N curves of their two tests, the criterion at a life calibrated on the stresses of the curves there, the life of each point where its utilization reaches 1 (Findley's plane at the life found), searched where the ratio of the curves keeps the criterion meaningful; the lives of the points of a cell along a cycle, the shortest of them, in configurations (`fatigue_life`) | S | Done |
| FR-H98 | The criteria against the multiaxial tests of two open records fetched at run time and checked by their sums: the benchmark of COST CA23109 (12 materials, plain and notched) and the tension–torsion tests of Chen et al. (2024); the records' errors read as documented; the error indices at the fatigue limit of ten series, the lives predicted on the curves fitted to each series' own tests, by kind of loading | S | Done |
| FR-H99 | Strain–life: Coffin, Manson and Basquin's curve with Morrow's mean stress and Smith, Watson and Topper's parameter, the torsion curve after von Mises or given, the cyclic curve of the compatibility; its fit to strain-controlled tests (ASTM E606 with stresses, the four constants with strains alone); a von Mises plasticity with kinematic hardenings that follows the cyclic curve; Smith–Watson–Topper, Fatemi–Socie and Brown–Miller on critical planes, a period as one cycle or counted by rainflow (ASTM E1049) with Miner's sum; the lives of the points of a cell along a cycle that yields, in configurations | S | Done |
| FR-H100 | The criteria of strain against the 914 tension–torsion tests under strain control of Chen et al. (2024): each material calibrated on its own uniaxial and torsion tests, the stresses of a material point of its cyclic curve, the lives of the proportional, non-proportional and asynchronous tests | S | Done |
| FR-H101 | The S–N tests of additively manufactured coupons of FatigueData-AM2022 (Zhang & Xu 2023), its workbook fetched at run time from figshare, checked by its MD5 sum and read without a spreadsheet library: each test's amplitude, load ratio, largest and mean stresses, run-out, study, material, process, steps of processing, surface, pressing, loading, notch and environment; the tests of one alloy, process, surface and cycle (L-PBF Ti-6Al-4V as built, not pressed hot, axial, R = 0.1, plain by default), the architectured specimens that the record holds left out as documented; S–N curves fitted with the run-outs kept per study and pooled, their median and characteristic strengths at a life and the share of coupons that outlast it at a stress; in the case study of the fatigue of titanium lattices, the endurance of the struts calibrated on one lattice set against the coupons, and the endurance of the lattices predicted from the coupons alone | S | Done |
| FR-H102 | The criteria in finite life against the multiaxial tests of an additively manufactured steel, Karolczuk & Kurek (2025, Mendeley Data, CC BY 4.0): 313 thin-walled tubes of 18Ni300 built by laser powder bed fusion, aged, as built, in 22 axial–torsional load paths in phase and a quarter of a cycle apart, fully reversed and with means; the record fetched at run time from Mendeley Data or a copy and checked by its SHA-256 sum, read as documented (amplitudes, not ranges; the tests without a crack as run-outs); each criterion judging the tests but those of its own two curves (Sines calibrated on the repeated tensions); the lives predicted by kind of loading | S | Done |
| FR-H103 | Critical distances: El Haddad's length of a threshold and a plain limit; the point (`L/2`), line (`2L`) and volume (the ball of radius `1.54 L` that the solid holds, Bellett et al.'s radius found again from the field of a crack) methods, the stress tensors read or averaged before the criteria judge them; the inverse search of the length from a plain and a notched strength, or of the length and the intrinsic strength from two notches, and the lengths of lives as a power law; the fields of a cell averaged over balls of the solid in each point's phase (voxel images by FFT, periodic or padded; meshes by their elements' centroids and volumes) in `fatigue`, `path_fatigue` and the configuration (`homogenization.fatigue.distance`) | S | Done |
| FR-H104 | The critical distances against the notched specimens of the benchmark of COST CA23109 of seven publications (42CrMo4+QT, EN-GJS-600-3, Ti-6Al-4V, En3B, AISI 316L: Santus et al. 2018, Benedetti et al. 2022, Pedranz et al. 2023, Meneghetti et al. 2018, Susmel & Taylor 2007 and 2008, Braun et al. 2024): their dimensions read from the papers' drawings; the elastic fields of round bars under a unit nominal tension, torsion and bending (the first harmonic) and of plates in their plane (plane stress, an edge notch, a cutout, a central hole, notches on both edges) on 9-node quadrilaterals (a transfinite mesh graded towards the root, its rows slanted along flanks across the bar), the papers' stress concentration factors found again (Braun et al.'s on the same notches on both edges, not on the plates they tested); the readings along the bisector held within the ligament; Santus et al.'s lengths and Susmel & Taylor's power laws found again; the lengths in finite life found from a plain and a notched series (the paper's median curves where the record lacks them) or from two notched ones; the lives of the other notched tests predicted by the criteria in finite life read at the lengths of mode I or of each mode, by the plain curve of their load ratio for plates in tension, and at the root | S | Done |
| FR-H105 | Paths controlled by the energy they dissipate (`fracture.control.DissipationControl`): cohesive problems whose load factor becomes an unknown once a step under the displacements dissipates more than a threshold, each step then dissipating a prescribed `½ (f₀ · u − u₀ · f)` (Gutiérrez 2004) under any loading, solved with the equilibrium by the bordering algorithm, the steps scaled by the Newton iterations within bounds, the steps that damage nothing or leap refused, back under the displacements when nothing dissipates; sections in bending by the phase-field cohesive zone model whose deflection becomes an unknown of the alternate minimization, each step growing the energy of the cracks by a prescribed amount (after Singh et al. 2016): snap-backs followed, checked on the closed form of a bar whose interface snaps back, the double cantilever beam without viscosity and a brittle notched beam; for paths of large rotations, the dissipation of Verhoosel, Remmers & Gutiérrez (2009) by the dissipative forces of the system (`measure="nonlinear"`) | S | Done |
| FR-H106 | The cohesive laws of Xu & Needleman (1993; its mixity parameters `q` and `r`), of van den Bosch, Schreurs & Geers (2006, `variant="modified"`) and the trapezoid of Tvergaard & Hutchinson (1992), irreversible by the secant at the largest effective separation, with a penalty in compression and the friction of their broken share; by name in the mappings of periodic cells | S | Done |
| FR-H107 | Porous plasticity of a Hill matrix: the potentials of Gurson–Tvergaard–Needleman and of compaction of Hill's equivalent stress (`hill`; Benzerga & Besson's criterion with `q2 = 2 / h`, `anisotropy_factor`), integrated by a closest point projection with its analytical Jacobian and consistent tangent in small and finite strains (CPU), written for MFront as TFEL 5.2's generalised GTN of the brick and checked against it; Rousselier's criterion, kinematic hardening, the GPU and Z-mat's files refuse it | S | Done |
| FR-H108 | A cross-check of the mean-field estimates against TFEL/Material through TFEL 5.2's Python bindings: Hill's polarization tensors of spheroids in an anisotropic crystal, the self-consistent estimates of polycrystals of spherical and elongated grains, Hashin and Shtrikman's bounds of isotropic phases well ordered or not; TFEL before 5.2 refused; a scheduled job of the CI runs it where conda-forge's TFEL is 5.2 or later | S | Done |
| FR-H109 | The cohesive laws of Yang & Thouless (2001: unrelated trapezoids of the two modes, the point failed by the sum of their works of separation over their toughnesses) and of Camacho & Ortiz (1996: initially rigid, its onset by an effective traction in tension or in compression with friction, the tractions of the onset kept and falling linearly with the opening or the sliding, encoded between the tractions of a step as Papoulia et al. 2003); by name in the mappings of periodic cells | S | Done |

### 4.6 Automata, design and optimization

| ID | Requirement | Prio. | Status |
|---|---|---|---|
| FR-A1 | Binary cellular automata on 2D and 3D lattices and tilings, with many neighbourhoods and rule families | M | Done |
| FR-A2 | Synchronous, asynchronous and sequential updates, with histories of fraction, changes and interfaces | M | Done |
| FR-A3 | Reaction-diffusion (Gray-Scott) with pattern presets | S | Done |
| FR-A4 | Nucleation and growth with Johnson-Mehl-Avrami-Kolmogorov kinetics, and its theory | M | Done |
| FR-A5 | Normal grain growth (Monte Carlo Potts model), reproducible in parallel | S | Done |
| FR-A6 | Aggregation (diffusion-limited, Eden, ballistic) with fractal dimensions | S | Done |
| FR-A7 | Lattice microstructures usable like the other models: any resolution, level sets, labels, storage | M | Done |
| FR-A8 | Formation histories (frames) of the automaton and growth models | S | Done |
| FR-D1 | Tile sets with labelled faces, polarized blocks of combinatorial metamaterials, pipe networks | M | Done |
| FR-D2 | Compatible assemblies by wave function collapse with backtracking, or a proof that none exists | M | Done |
| FR-D3 | Exact counting and exact uniform sampling of compatible assemblies | S | Done |
| FR-D4 | Strut lattices with defects, and the rigidity of their pin-jointed frameworks | M | Done |
| FR-D5 | Generic search algorithms, and the inverse design of automaton rules from descriptors or images | S | Done |
| FR-D6 | Inverse design by a neural adjoint (Lin et al. 2026): a surrogate network of the descriptors of designs of categorical and continuous variables, trained with their symmetries, inverted from many starts through a Gumbel-softmax relaxation of the categories with a penalty that keeps the continuous values where it was trained; the distinct candidates ranked for simulation | S | Done |
| FR-D7 | Designs of patchy polygons (patches of several kinds at the sites of their edges) counted up to rotations, and reflections if asked, by Burnside's lemma, with one representative of each class; checked against the enumeration of the orbits | S | Done |
| FR-D8 | The record of Lin et al. (2026) fetched at run time and checked against its sums: the 10,430 snapshots of patchy tiles read without the authors' code, their design read clockwise from the file names, their descriptors recomputed by the published definitions against the authors', the paper's targets on exact tilings, and the paper's inverse design retrained and set against every run of the record (its best runs bounding any inverse design) | S | Done |
| FR-O1 | Homogenized tensors of periodic voxel cells with graded moduli, and their exact sensitivities | M | Done |
| FR-O2 | Objectives: bulk and shear moduli, Poisson's ratio, conductivity, a target tensor; 3D and planar cells | M | Done |
| FR-O3 | Density filter, Heaviside projection with continuation, orthotropic and cubic symmetry | M | Done |
| FR-O4 | Methods: optimality criteria, moving asymptotes, BESO, hybrid cellular automaton | M | Done |
| FR-O5 | Designs exported as lattice microstructures for meshing and finite element checks; `morphogen optimize` | M | Done |
| FR-O6 | Validation against exact solutions, finite differences and bounds; designs checked for hinges | M | Done |
| FR-O7 | Inverse design of active structures that expand with a stimulus, with exact adjoint sensitivities | S | Done |
| FR-O8 | Plane cells designed for their fracture over random disorder and loading directions | S | Done |
| FR-O9 | Cells of a target conductivity tensor (anisotropic conductors), the targets checked against the bounds of two-phase conductors, their misfits absolute or relative, maxima of the conductivities along axes as constraints | S | Done |
| FR-O10 | Designs of units: the units of a microstructure (the particles of Boolean or Cox models and packings, the fibres of networks, the struts of lattices, the grains of tessellations) kept or removed whole by topology optimization, particles and fibres moved as well (hard cores for particles), grains by their germs and their Laguerre weights (within bounds of their sizes), fibres and struts turned, the design a morphology of the same kind | S | Done |
| FR-O11 | Designs of the intensity of random models: the retention field of an independent thinning of the units of a model (particles, fibres, struts, grains), trained on several realizations of it with exact derivatives (for the mean of their objectives or for their worst, the conditional value at risk; the same realizations throughout or a new batch as the design goes) and checked on realizations it never saw, the design a random model (`thinned`: for Poisson germs an inhomogeneous Boolean model) that draws new realizations at will | S | Done |
| FR-O13 | Shape sensitivities on conforming meshes: the velocity of the nodes of the interfaces under a parameter of the implicit geometry (a uniform offset, the leaves of a tree, the finite differences of a model), on sharp edges and corners as well, held by the boundary conditions; the exact derivatives of the discrete homogenized stiffness and conductivity tensors and of the volumes under it, checked against laminates, the moved meshes and remeshed structures | S | Done |

### 4.7 Laser-architectured sheets

| ID | Requirement | Prio. | Status |
|---|---|---|---|
| FR-L1 | Thermal cycles of moving laser beams on a sheet, on one face or both | M | Done |
| FR-L2 | Metallurgical response: transformation hardening and tempering, carburizing, nitriding and alloying | M | Done |
| FR-L3 | Mechanical properties of each treated point, and presets of studied steels | M | Done |
| FR-L4 | Laser paths: parametric patterns and polylines, with process measures and G-code | M | Done |
| FR-L5 | Tensile test of the architectured specimen by finite elements, with necking | M | Done |
| FR-L6 | Optimization of the laser path for an objective under constraints (`morphogen laser`) | M | Done |
| FR-L7 | Fracture of brittle treated points in the tensile test | M | Done |
| FR-L8 | Cellular design of the treated sheet by automata and topology optimization, under a treatment budget | M | Done |
| FR-L9 | Cell designs turned into laser tracks and treated by the process model | S | Done |
| FR-L10 | Treated structures beyond tension: a compact tension specimen and an L-shaped plate | M | Done |
| FR-L11 | Plastic anisotropy of a treated sheet: Lankford coefficients and Hill's 1948 criterion | M | Done |
| FR-L12 | Alternative materials: hardened boron steel, softened age-hardened aluminium alloys | S | Done |
| FR-L13 | Compensation of the rolling texture of a sheet by the treatment | M | Done |
| FR-L14 | Yld2000-2d for rolled sheets, crack growth through treated sheets, anisotropy set by an architecture | M | Done |

### 4.8 Lattice structures of struts

| ID | Requirement | Prio. | Status |
|---|---|---|---|
| FR-T1 | Finite lattice structures built cell by cell: families of struts per cell (hybrid cells) with their own radii, shared struts merged, gradients of the radii, sizes and materials, removed cells, random radii and nodes, cylindrical, surface and expression mappings, trims by shapes; JSON, 3MF beam lattices and realizations of morphoGen | M | Done |
| FR-T2 | Frames of Timoshenko beams whose joints are stiffened (penalized ends over the lengths set by the angles of the neighbours, rigid ends, none), each strut exact from the flexibility of its ends and middle; conditions on selections of nodes; displacements, forces, stresses, reactions and VTU output | M | Done |
| FR-T3 | The exact sensitivities of the compliance and of any objective, by its adjoint, to the radii, through the lengths of the joints | M | Done |
| FR-T4 | The decomposition of a structure into its cells condensed on their interfaces (Schur complements), solved by preconditioned conjugate gradients or directly, exact to round-off | S | Done |
| FR-T5 | Surrogates of the Schur complements of the cells: a greedy reduced basis of snapshots, its coefficients interpolated in the radii (thin-plate splines, linear, nearest) with their derivatives, saved and read back | S | Done |
| FR-T6 | The radii optimized (one for all, per family, per cell, graded) for the compliance, a displacement or a mechanism under a relative density, by MMA or SLSQP; `morphogen lattice` and its configuration files | M | Done |
| FR-T7 | Rough struts: self-affine surfaces of a root mean square and a Hurst exponent, the volume or the radius kept, voxelized for the FFT solver and homogenized | S | Done |
| FR-T8 | The beam models of a cell against its solid (voxels, FFT), and a tab of the interface for the structures, rough struts and the comparison | S | Done |
| FR-T9 | The linear buckling of finite structures of struts (lattice columns between rigid plates, lattices whose struts are lattice beams, fractal frames): their critical loads and modes, and for each mode the level of the hierarchy that governs it (the structure as a whole, a level of its members, its struts), its coupling with another level, and where it lies (near the ends, at the rims of the end faces, at the lateral faces, in the core, inside, throughout) | M | Done |
| FR-T10 | Struts as built by powder bed fusion, by their angle from the build plate: the stair steps of the layers, the dross under their downward surfaces, dense or in beads of fused powder, the powder particles stuck to them and a residual roughness; their diameters as a scan measures them (volume, caliper, envelope, inscribed, the circles fitted to their sections) and their mechanically equivalent diameter (FFT solver), given to the struts of a structure for its frames of beams, the images of whole structures as built and the offset of the cores that gives a cell its measured density | S | Done |
| FR-T13 | Tolerances of the radii of printed struts: the probability that a lattice structure misses a limit of its compliance or of a displacement, by Monte Carlo over common random numbers with a smoothed indicator and its pathwise derivatives with respect to the tolerances, the mean deviations and the nominal radii, beside the count of failures and the likelihood ratio; by FORM; the tolerances allocated for a target probability (MMA, bisection) | S | Done |

### 4.9 Kirigami sheets

| ID | Requirement | Prio. | Status |
|---|---|---|---|
| FR-K1 | The line notation of kirigami (Hanakata 2026): slits, cracks, polylines, holes and solids (polygons, ellipses, Bézier strips), kerfs and groups of symmetries in the free form, lattices of cells in the lattice form; the canonical string and the geometry key, the same however a design is written | M | Done |
| FR-K2 | The checks of a pattern, each fault located: pieces reaching a clamped end or leaving the sheet, cuts of zero width that meet, cuts into holes, polygons that are not simple, ligaments narrower than a width, the clamped ends cut apart, pieces cut loose | M | Done |
| FR-K3 | Triangular meshes of cut sheets graded to their cuts, tips and hinges, the nodes of the cuts duplicated; gmsh, Abaqus, Nastran, VTK and XDMF files with their groups | M | Done |
| FR-K4 | The mechanics of a cut sheet: the Föppl-von Kármán plate (stiffness, linear buckling, Koiter's post-buckling coefficient, the path by Newton's method) and the geometrically exact membrane held flat (St Venant-Kirchhoff, neo-Hookean), clamped, between rollers or stretched along both axes | M | Done |
| FR-K5 | Cut files for laser cutters (SVG, DXF) written and read back as strings, solids to print (STL), a corpus of published designs, `morphogen kirigami` | S | Done |
| FR-K6 | The geometrically exact Kirchhoff-Love shell of a cut sheet, for rotations of tens of degrees: quadratic elements, the kinks across their edges penalized (C0 interior penalty), the clamped ends held by Nitsche's terms, exact forces and stiffness, the path past the threshold, probes of the tilt, rotation and lift of parts of the sheet | M | Done |
| FR-K7 | The multi-cut actuators of the paper run with the shell (lift, pitch of concave and convex cells, roll, yaw, a chain of pitch cells, a supercell of pitch and roll cells), compared with the paper; paths seeded by any buckling mode or by several, stopped at given stretches, and carried past the folds where the sheet snaps | S | Done |
| FR-K8 | The cut sheets of the Archimedean tilings (Avanzini & Mizzi 2026): the tilings in the periodic cells of the paper, the lengths of the slits from their necks (by the closed form of its Supporting Information, or as the true gap), the slenderness of the ligaments and the conditions of the paper over the domain of designs, finite sheets between clamping pads as patterns with their checks and cut files, and the moduli and Poisson's ratios of the cell in plane stress by finite elements | S | Done |

### 4.10 Composite laminates and pressure vessels

| ID | Requirement | Prio. | Status |
|---|---|---|---|
| FR-C1 | Plies of every kind: unidirectional (constants, the catalog, or a fibre and a matrix of the library by the composite cylinders), cross-ply fabrics (the 0/90 mosaic, crimp), mats random in their plane, orthogonal 3D weaves, metal, ceramic and polymer plates of the library, foams by the scaling laws of Gibson and Ashby; a catalog of plies of sourced values | M | Done |
| FR-C2 | The classical lamination theory: `A`, `B`, `D`, thermal resultants, the transverse shear of the equilibrium of cylindrical bending, the strains and stresses of the plies, free or held curvatures; the criteria of failure (max stress, Tsai-Hill, Tsai-Wu, Hashin, von Mises, principal stress, Mohr-Coulomb, Deshpande-Fleck), the first and the last ply failure, the plies discounted; the panels of the homogenized plates (buckling, vibrations, deflection) | M | Done |
| FR-C3 | The choice of plies and of their stacking by a genetic algorithm: options of plies, angles and positions, load cases with safety factors, objectives (mass, thickness, cost, buckling, strength), constraints (strengths, buckling, stiffness) handled by the rules of Deb, rules of design (symmetry, balance, contiguity, shares of the angles, outer angles, numbers of plies); every stack of a small design enumerated | S | Done |
| FR-C4 | Filament-wound pressure vessels: the netting of the cylinder, geodesic isotensoid domes (meridian, angles, thicknesses, height, volume, area), the design of a vessel (plies, volume, mass of the composite) and the burst of its wall by the failure of its plies; the case of a tank of hydrogen at 700 bar | S | Done |
| FR-C5 | The World-Wide Failure Exercise: its four laminae in the catalog of plies, its six laminates and fourteen cases, the stress-free temperatures of its laminae; the envelopes of the first and the last ply failure in its planes of stresses by any criterion, with or without the residual stresses of the cure; the strengths of its ranking cases predicted and scored as the exercise scored its theories; every test of its envelopes that Soden, Hinton & Kaddour (2002) tabulate (294), with its table and row, scored the same way | S | Done |
| FR-C6 | The compressive strength of a unidirectional ply by the kinking of its fibres: Ramberg & Osgood's shear law (the 0.7 secant) and its fit to a test, Budiansky & Fleck's strength of one angle, the path of the ply turned by the band with fibres softening in compression and the jump of a snap-back, the strength of a law of angles (measured in an image, a law of `orientations`, normal, one angle) by the curves of its angles summed at equal strains, the ply with that `Xc`; laws written with a coefficient of their own, the ply's law from its matrix's, the shear at the secant or the tangent modulus, the strains of a gauge, a band inclined to the fibres (Budiansky & Fleck's β); IM7/8552 in the catalog from NASA's characterization, its shear curves shipped and its law fitted to them, its fibres softening as Murphey et al. measured; checked against the tables of Ueda et al. (2021, 2023) and Ichihara et al. (2026) | S | Done |
| FR-C7 | Delamination: cohesive interfaces between the sublaminates of a laminate of solid-like shells, the lips of its precracks in smoothed contact; the double cantilever beam, the end-notched flexure and the mixed-mode bending test followed past their snap-backs under the control of the dissipation, with their closed forms (corrected beam theory, Russell & Street, Reeder & Crews, the lever of a mode ratio, the toughness of Benzeggagh & Kenane); the tests of AS4/PEEK and T300/977-2 of Camanho & Dávila (2002) against those measured | S | Done |

### 4.11 Panels and shells

| ID | Requirement | Prio. | Status |
|---|---|---|---|
| FR-S1 | The stiffness of a plate varying over a panel: the homogenized plates of a graded architecture interpolated in its parameter, plies of variable angle and thickness by the classical theory of laminates (paths steered after Gürdal and Olmedo, tows thickened by continuous tow shearing, a laminate flat on one face), any function of the points | S | Done |
| FR-S2 | Rectangular panels of such plates by Ritz's method: the conditions of each edge out of its plane and in it (free, held normally, tangentially or both, kept straight, displaced), loads proportional to a factor (shortening, resultants on the edges, temperature, content, pressure, point forces), their static response, fields and resultants | S | Done |
| FR-S3 | Their buckling from the state before it (its membrane forces at every point), and their vibrations, loaded or not | S | Done |
| FR-S4 | Their paths of large deflection (von Kármán) from an imperfection, by the arc-length method (Riks's normal plane, Crisfield's cylindrical length) through limit points and snap-backs | S | Done |
| FR-S5 | Layered shells in three dimensions by Ritz's method of variable kinematics (the orders of each component along each direction; one expansion through the stack or one per layer): the strains of Green and Lagrange, layers of any anisotropy turned by angles varying over the surface, a variable thickness and the offset of the reference surface, supports by penalty on faces, lines and points with prescribed displacements, dead loads; statics, buckling, vibrations and paths in finite rotations, assembled by sum factorization | S | Done |
| FR-S6 | Curved reference surfaces (plane, cylinder, ring, rational B-spline and Bézier patches, any mapping) and the cases of Oliveri and Weaver (2027): tow-sheared panels, the slit ring, the hinged roof, the fan blade; checked against Pagano's exact solution, the elastica, Euler's column, Scordelis and Lo's roof and Marguerre's post-buckling | S | Done |
| FR-S7 | The solid-like shell (Parisch 1995; Remmers, Wells & de Borst 2003): eight nodes on the faces of a sublaminate, four stretches through its thickness, Green–Lagrange strains, transverse shears assumed natural (Bathe & Dvorkin), its plies integrated layer by layer with their 3D orthotropic stiffness, the exact tangent; a flat laminate of any stack split into sublaminates where it may delaminate (`laminates.delamination.LaminatePlate`) | S | Done |

### 4.12 Synthetic images for digital volume correlation

| ID | Requirement | Prio. | Status |
|---|---|---|---|
| FR-X1 | Synthetic grey images of any structure — realizations of the models, voxel images of phases, fluorescent beads at a minimum distance (Poisson-disc sampling): the grey levels of the phases averaged over each voxel (adaptive sub-samples), a Gaussian point spread function given or matched to widefield and confocal microscopes (Airy pattern, paraxial axial intensity, ideal pinhole), beads as point sources integrated over the voxels, recorded in 8 or 16 bits with shot noise and the Gaussian noise of Tong et al. (2026, Eq. 3), or that noise added to a recorded image | S | Done |
| FR-X2 | Deformed images rendered from the exact geometry mapped back through a displacement field (exact inverse of affine maps, Newton's iterations otherwise): translations, rotations, stretches, the sinusoidal field of the paper, fields on grids, and the periodic elastic field of the microstructure under a macroscopic strain by the FFT solver; series of a reference and deformed images, each with its own noise, their ground truth in voxels, the cases of the paper (translations, rotations, stretches, sinusoid), written as its datasets (TIFF stacks, MATLAB and NumPy files, ground truth, metadata) | S | Done |
| FR-X3 | The texture of grey images after the paper's Supplementary Material: the radial autocorrelation by the theorem of Wiener and Khinchin on zero-padded regions, its spread over the directions, the lengths at 1/e, 0.10 and 0.01, the representative volume of the texture by the stability of windows of four regions, the subset of the paper's fit; checked on filtered white noise and on the paper's synthetic beads | S | Done |
| FR-X4 | Displacements measured by subsets (the inverse compositional Gauss-Newton method, affine shape functions, a start by cross-correlation), their bias, noise floor and root-mean-square error (the paper's Eqs. 1-2 and S10), and the noise floor of the subsets in closed form for a white noise in one image or both, checked against the measurements; rendered translations, stretches and elastic fields measured back | S | Done |
| FR-X5 | Digital volume correlation of two images: subsets on a grid matched by the inverse compositional Gauss-Newton method from the affine map of the whole images, a field already measured or given parameters, an integer search by cross-correlation, the subsets without texture, not converged, of low zero-normalized correlation or failing the normalized median test rejected; the compatible field that best fits the subsets in the metric of their Hessians (the fixed point of the augmented Lagrangian of ALDVC with quadratic models of their costs); small and Green-Lagrange strains; series against the reference or image after image, the increments composed; on threads | S | Done |
| FR-X6 | The volumes of the DVC Challenge 2.0 fetched at run time from the NIST Public Data Repository and checked against their SHA-256 sums, read from their archives in morphoGen's axes, the values of the paper's tables and the noise floors of its authors; the lengths of the autocorrelation, the representative volumes of the texture and the noise floors computed again on its synthetic wood, beads and fibres, the noise floor of clipped noise in closed form (its variance and the shift of its mean), the model of wood cells against the wood, the field of the beads measured | S | Done |

## 5. Non-functional requirements

* **NFR-1 Portability.** Windows, macOS (Apple Silicon) and Linux; Python 3.12 to 3.14; binary wheels only, no compiler.
* **NFR-2 Performance.** Moderate volumes on a laptop in seconds to minutes; very large studies on clusters ([performance](performance.md)).
* **NFR-3 Memory.** Compact arrays (uint8 phases, int32 labels, float32 fields); large volumes processed in slabs.
* **NFR-4 Correctness.** Each model checked against its theory; each export checked by a round trip, and by an independent reader where one is installed.
* **NFR-5 Reproducibility.** The same inputs, seed, platform and dependencies give the same output; results record their configuration, seeds and versions.
* **NFR-6 Licences.** GPL-3.0-or-later; no commercial dependency; copyleft tools only as optional external programs.
* **NFR-7 Quality.** Tests on the three systems for every pull request; linting and formatting by ruff; changes reach `main` through pull requests.
* **NFR-8 Documentation.** In English; a Sphinx site built without warnings; snippets run by the tests; figures written by scripts.
* **NFR-9 Usability.** Explicit error messages, sensible defaults, an example configuration for each model, ASCII console output.
* **NFR-10 Stability.** Semantic versioning of the public interface from version 1.0 ([stability](stability.md)).

## 6. Technical choices

* **Language.** Python, with NumPy and SciPy for array work.
* **Compiled kernels.** Numba compiles the remaining loops to multithreaded machine code. Kernels take and return arrays (`morphogen.kernels`), so a later port would not change the rest of the code.
* **Dependencies.** NumPy, SciPy, Numba and PyYAML are required, all under permissive licences. The extras `surface`, `io`, `plot`, `video`, `mesh` (MMG through pymmg), `desktop`, `gpu`, `rhino` and `vimseo` are optional. FEniCSx, MGIS and MFront, optional too, come from conda-forge.
* **Own solvers.** The finite element and FFT solvers, the multigrid preconditioner, the optimizers and the interface server are part of morphoGen.
* **External programs.** Run, never linked: Gmsh, MMG, Neper, MFront, Blender, Code_Aster, OpenFOAM, OpenRadioss and others ([installation](installation.md)).
* **GPU.** CuPy runs the FFT solvers on NVIDIA GPUs in double precision (D3). Finite elements, Macs and machines without an NVIDIA GPU use the CPU kernels.
* **Conventions.**
  * Coordinates are in a unit chosen by the user.
  * Arrays are indexed `[i, j, k]` along (x, y, z), and voxel (i, j, k) is centred at `origin + (i + ½, j + ½, k + ½) h`.
  * Files are written with x varying fastest.
  * Phase 0 is the matrix (pores, void), phase 1 the inclusions, fibres or solid.
  * Tessellation labels are the 0-based germ indices.

## 7. Architecture

A model (parameters and theory) generates a microstructure from a domain and a seed: an
exact description from which voxel images, level sets and conforming meshes are cut.
Measures, solvers and exporters work on these, studies run many realizations for the RVE
statistics, and the API, the command line, the configuration files and the graphical
interface call the same functions ([architecture.md](architecture.md)).
`morphogen.architecture` holds the map of the program — the layers of its packages, the
themes of their modules, the stages of a study — which the help of the command line
(`morphogen map`) and the menus of the interface follow.

## 8. Validation

* Each model is checked against its closed forms by statistical tests whose tolerances come from the theory.
* Published RVE sizes are reproduced (Dirrenberger et al. 2014; Yang et al. 2019).
* Solvers and behaviours are checked against exact solutions, closed forms, an independent finite element code, bounds and finite differences.
* Exports are checked by round trips, and by the target programs where they are installed: a weekly job of the CI installs MFront, MGIS, Code_Aster and CalculiX and runs these checks, among them the inelastic cross-check of a notched bar, solved by morphoGen and by Code_Aster with MFront's brick, equal over the whole histories to the tolerances of their Newton iterations.
* The analysis of parts is checked on benchmarks of NAFEMS (LE1, LE10) and on Cook's membrane, its thermal stresses on NAFEMS LE11 and T1 (plane stress computed in plane strain, the stresses at the nodes averaged within a solid), its conduction of heat and thermal stresses on NAFEMS T3 and T4 and on the thick hollow sphere of Timoshenko and Goodier, each within its tolerance, the error of its meshes estimated by Richardson's extrapolation.
* Simulations are compared with experiments in the terms of ASME V&V 20, the comparison error against the validation uncertainty of the numerics, the inputs and the data: the sections in bending against six notched mortar beams (Carpiuc 2015; Poncelet 2018), and the sections driven by their measured edges against the two mixed-mode crack propagation tests of the same benchmark. Fitted laws are scored on the tests they were not fitted to, a coupon, a strain rate or a range of strain held out, and read only where they keep rising: four hyperelastic laws against eighteen dumb-bells of a polyurethane adhesive (Nowak et al. 2026).
* Images are turned into models and the models tested against them (the global envelope test), on synthetic scans and micrographs of known truth and on the digital rock benchmark of Andrä et al. (2013): its porosities found again, its sphere pack identified, its formation factor against the codes; the orientation of fibres measured in images against the exact directions of wavy long fibres, of Poisson fibres and of their virtual scans.
* Published studies are computed again, with their data, in the case studies: a porous titanium implant, the fatigue of lattices, the scaling laws of lattices, the permeability of packings, a tailored composite wing box whose bending and twist were measured, a closed-cell aluminium foam whose scans and compression tests were published, and fourteen battery electrodes whose tortuosity was imaged and measured.
* The beam models of lattice cells are checked against their solid cells, the errors of Cadart et al. (2026) found again with an independent solid model.
* The references of the benchmarks are extrapolated from series of meshes and checked against the FFT and lattice Boltzmann solvers, Code_Aster, OpenFOAM and the literature (the drag of cubic arrays and random packings of spheres).
* Cut sheets are checked against the single cut of Hanakata (2026): its stiffness, buckling threshold, post-buckling coefficient and path within 2 %; the shell against Euler's elastica to large rotations, against the paper's shell and against the paper's multi-cut actuators.
* Synthetic images for digital volume correlation are checked against closed forms (the widths of the diffraction patterns, the partial volumes of the realizations, the moments of the images of beads, the elastic field of a laminate, the autocorrelation of filtered white noise, the noise floor of subsets) and against the synthetic beads of the DVC Challenge 2.0 (Tong et al. 2026): their autocorrelation lengths, the representative volume of their texture and their noise floor.
* The criteria of multiaxial fatigue are set against the open tests of COST CA23109, of Chen et al. (2024) and of Karolczuk & Kurek (2025): at the fatigue limit, the error indices of ten series (within a few per cent on the hard steel of Nishihara and Kawamoto, a tenth on the unsafe side out of phase for the criteria of the invariants); in finite life, the lives predicted on the curves fitted to each series' own tests (Findley's median within 3 % out of phase, the invariants' three to four times too long); on tubes of a maraging steel built by laser powder bed fusion, in 22 load paths, Findley's median 0.72 out of phase and 1.06 under a mean stress, the criteria of the invariants blind to a mean shear (a torsion from zero lasting 4.4 times less than they predict).
* The criteria of strain are set against the 914 tension–torsion tests under strain control of Chen et al. (2024), each material calibrated on its own uniaxial and torsion tests: Smith, Watson and Topper within a factor 2 for four fifths of the proportional tests, the criteria of shear for about half of the non-proportional ones.
* The critical distances are set against the notched specimens of five materials of COST CA23109 (round bars in tension, torsion and bending, plates in their plane), their fields solved on the meridian or the plane: the papers' stress concentration factors found within 1 to 4 %, Santus et al.'s lengths within 2 %, Susmel & Taylor's power laws within 2 %; with the length found from two notches of the cast iron, its tests of tension and torsion in phase predicted at median ratios of 1.0 to 1.3 by Crossland, Findley and Matake, where the stress at the root gives lives 4 to 17 times too short, a mean shear followed by Findley alone; in 42CrMo4+QT the length of torsion nearly ten times that of tension, in En3B one length serving both; the notched strengths of Ti-6Al-4V at 2 × 10⁶ cycles within 2 to 33 %.
* The GPU gives the results of the CPU; these tests are skipped where no GPU is usable.
* The [page of verification and validation](verification.md) says which questions the checks answer (the code solves its equations right, the error of a computation, the model against experiments), where morphoGen answers each, and what is left out.
* Every formula and its check are in [theory.md](theory.md); the tests are in `tests/`, and their strategy in [architecture.md](architecture.md).

## 9. Distribution and support

* Releases on PyPI (`morphogen`) under GPL-3.0-or-later, each with a DOI on Zenodo ([citing](citing.md)), following [release.md](release.md).
* Installers of *morphoGen JupyterLab* and of the stand-alone application, attached to the GitHub releases.
* The documentation site <https://jdirr.github.io/morphoGen/>, published from `main` at each push.
* Support on a best-effort basis, through the [issues](https://github.com/jdirr/morphoGen/issues) of the repository.

## 10. Roadmap

| Phase | Version | Content | Status |
|---|---|---|---|
| 1 to 3b | 0.1 to 0.6 | Models, measures, RVE statistics, homogenization, automata, design, polycrystals, parallel runs, nonlinear behaviours, GPU, MFront, fracture | Done, 0.1 released on 2026-10-21 |
| 4 | 1.0 | Phases 2a to 3b gathered; stable interface, documentation site, PyPI release, DOI | Done, 2026-11-18 |
| 3c | 1.1 | Long fibres, woven textiles, nested grains, polydisperse sizes, particles and arrays for other codes | Done, 2026-11-25 |
| 3d | 1.2 | Exact morphology on implicit geometry, models from images, couplings in time, periodic plates | Done, 2026-12-01 |
| Next | | Additive manufacturing, CAD, cables, fracture design, biological materials, alloys, generalized continua, lattice structures of struts | In progress |
| Later | | One very large volume across jobs (FR-B4), several scaling regimes (FR-V6), conda-forge (`packaging/conda-forge/`), the JOSS paper (`paper/`) | Planned |

## 11. Decisions

| ID | Decision | Status |
|---|---|---|
| D1 | Licence: GPL-3.0-or-later; the author holds the rights | Decided 2026-10-21; rights confirmed 2026-11-17 |
| D2 | Graphical interface: a local web server of the Python standard library (`morphogen gui`) | Decided (phase 3a) |
| D3 | GPU backend: CuPy on NVIDIA GPUs, optional and chosen per problem; the CPU kernels stay the reference | Decided (phase 3b); GPL compatibility of the optional CUDA libraries to confirm |
| D4 | FFT solver: morphoGen's own, on trilinear voxels with a Fourier preconditioner | Decided (phase 2) |
| D5 | Conforming meshes: MMG, installed from the pymmg wheel | Decided (phase 2) |
| D6 | Statistical analysis written from Dirrenberger et al. (2014), with no earlier code reused | Settled (phase 2) |
| D7 | Validation cases: the boundary conditions and outputs of earlier finite element studies, solved by morphoGen itself | Settled (phase 2) |
| D8 | Tessellations: conforming meshes of polycrystals from their exact cells, remeshed grain by grain by MMG | Decided (phase 2b) |
| D9 | Topology optimization of periodic cells on voxels with the FFT solver; whole parts out of scope | Decided (phase 3a); whole parts to confirm |
| D10 | Combinatorial metamaterials: any block set with labelled faces; users may supply the geometry of the blocks | Decided (phase 3a) |
| D11 | Parallel runs: one record per realization; processes on a machine, job arrays on clusters, optional MPI | Decided (phase 2b) |
| D12 | Large volumes: raw binary files with XDMF or MetaImage headers, written through memory maps | Decided (phase 2b) |
| D13 | Periodic element: macroscopic strains and stresses as unknowns of mixed loadings, solved by condensation | Decided (phase 2c) |
| D14 | Results database: SQLite of the standard library, records as JSON of flattened keys | Decided (phase 2c) |
| D15 | Nested models: a model parameter may be a model; bio-inspired models are morphological | Decided (phase 2c) |
| D16 | Nonlinear periodic element: macroscopic strains as unknowns of the Newton iterations, condensed | Decided (phase 2c) |
| D17 | Finite strains: total Lagrangian; logarithmic strains for elasticity and von Mises; multiplicative crystal plasticity | Decided (phase 2c) |
| D18 | Continuous integration also runs locally (`tools/ci_local.sh`), beside GitHub Actions | In force |
| D19 | Nonlinear FFT solver: Newton-Krylov on the voxels, the volumetric strain averaged per voxel against locking | Decided (phase 2c) |
| D20 | MFront behaviours through MGIS; morphoGen's laws exported as MFront sources | Decided (phase 3b) |
| D21 | FEniCSx solves morphoGen's own finite element problems; optional, on Linux and WSL only | Decided (phase 3b) |

## 12. Glossary and notation

| Symbol | Meaning |
|---|---|
| p, q = 1 − p | volume fraction of phase 1, and of its complement |
| θ | intensity of a Poisson process (germs per unit volume; for Poisson lines θ = L_V / π) |
| L_V | mean fibre length per unit volume |
| C(h) | covariance: P(x ∈ A, x + h ∈ A) |
| A₃, A₃* | integral range, generalized integral range |
| D_Z², D_Z²(V) | point variance of Z, variance of its mean over V |
| K, γ | coefficient and exponent of D_Z²(V) = K V^-γ |
| ε_rel, n | relative error on the mean, number of realizations |
| S_V | specific surface area (interface area per unit volume) |

The terms of the project are defined in the [glossary](glossary.md).

## 13. Change log

| Version | Date | Milestone |
|---|---|---|
| 1.0 to 1.9 | 2026-10-21 to 2026-10-23 | First version, validated on 2026-10-21 (licence D1); phases 2, 3a, 2b and 2c: homogenization, automata, design, optimization, polycrystals, parallel runs, nonlinear behaviours |
| 1.10 to 1.61 | 2026-10-23 to 2026-10-27 | Phase 3b: GPU, MFront, AMITEX_FFTP, FEniCSx, fracture, post-bifurcation, the interface workflow |
| 1.62 to 1.117 | 2026-10-28 to 2026-11-02 | Phase 4 prepared (local CI, release files); Hill plasticity, percolation, learned laws, tilings, fibre networks |
| 1.118 to 1.122 | 2026-11-07 | Laser-architectured sheets (FR-L1 to FR-L14) |
| 1.123 to 1.165 | 2026-11-13 to 2026-11-18 | Multiphysics, 3D everywhere, implicit geometry, contact, damage, fatigue, isogeometric analysis, textures, scale-rich networks, exact meshes; version 1.0.0 released |
| 1.166 to 1.168 | 2026-11-25 | Phase 3c, released as version 1.1.0 |
| 1.169 to 1.252 | 2026-11-27 to 2026-12-01 | Phase 3d, periodic plates, the library of materials, magnetism, hierarchies; version 1.2.0 released |
| 1.253 to 1.297 | 2026-12-01 to 2026-12-03 | Additive manufacturing, CAD, cables, fracture design, biological materials, alloys, generalized continua |
| 2.0 | 2026-12-04 | Simplified: one-line requirements; the history of the phases replaced by these milestones |
| 2.1 | 2026-12-04 | Auxetic structures, food microstructures, properties in every direction, couplings of generalized continua, parts from CAD files (FR-G61 to FR-G68, FR-M12, FR-E25, FR-E26, FR-I13, FR-H63 to FR-H68) |
| 2.2 | 2026-12-04 | Aperiodic tilings as strut lattices (FR-G69) |
| 2.3 | 2026-12-04 | Printing by a process: the limits of ten processes, the checks and fixes of a part, toolpaths and 3MF packages (FR-E27, FR-I14) |
| 2.4 | 2026-12-05 | Interlocked layers of any of the five Platonic solids, flow stresses of metals at high rates and temperatures, the printing limits against the literature, multi-material sandwiches for armour (FR-G59 extended, FR-H69, FR-M13, FR-G70) |
| 2.5 | 2026-12-06 | Behaviours assembled from elementary bricks and their identification on tests, the map of the program and the interface by the stages of a study (FR-H70, FR-I15) |
| 2.6 | 2026-12-06 | The periodic element of a cell of any shape, its couplings and its hypotheses of the plane, periodic meshes of any lattice and their multi-point constraints for other codes (FR-H71, FR-H72, FR-E28, FR-I16) |
| 2.7 | 2026-12-06 | The whole cells of power diagrams of any lattice of space and their tetrahedral meshes, linked node to node (FR-H72 extended) |
| 2.8 | 2026-12-06 | The open-source chain of a structural analysis: Gmsh, CalculiX and ParaView (FR-E29) |
| 2.9 | 2026-12-07 | Benchmarks open to other codes (FR-E30), case studies of published work and tutorials of applications (§8) |
| 2.10 | 2026-12-07 | Lattice structures of struts: built cell by cell, frames of beams with stiffened joints, decomposed into their cells and reduced, their radii optimized; rough struts (FR-T1 to FR-T8) |
| 2.11 | 2026-12-08 | Kirigami sheets written in one line: the notation and the identity of designs, their checks, meshes, plates and membranes, cut files (FR-G71, FR-K1 to FR-K5) |
| 2.12 | 2026-12-08 | The geometrically exact Kirchhoff-Love shell of cut sheets (FR-K6) |
| 2.13 | 2026-12-08 | The buckling of finite lattice structures, and the level of their hierarchy that buckles first, in their bulk or near their boundaries (FR-T9) |
| 2.14 | 2026-12-08 | The multi-cut actuators of the paper computed with the shell (FR-K7) |
| 2.15 | 2026-12-09 | The analysis of parts verified on NAFEMS LE1 and LE10 and on Cook's membrane, with Richardson's extrapolation of its meshes (FR-H73) |
| 2.16 | 2026-12-09 | Simulations compared with experiments in the terms of ASME V&V 20, on six notched mortar beams; the softening laws, the yoke and the fracture energy of RILEM of the sections in bending (FR-H74) |
| 2.17 | 2026-12-09 | Fitted laws scored on held-out coupons, strain rates and ranges of strain, and their range of stability; eighteen dumb-bells of a polyurethane adhesive (FR-H75) |
| 2.18 | 2026-12-09 | The conduction of heat in parts and their thermal stresses, with the conductivity, heat capacity and expansion of the cell; NAFEMS T3 and T4 and a thick hollow sphere (FR-H76) |
| 2.19 | 2026-12-09 | Learned laws that say how far to trust them: test paths held out of the training, the domain of their training strains guarding their points, conformal bands of their stresses over whole paths and their break-even count (FR-H77) |
| 2.20 | 2026-12-09 | Sections of pixels broken under displacements prescribed on their edges; the two mixed-mode crack propagation tests of the CARPIUC benchmark, driven by their measured edges and compared in the terms of V&V 20 (FR-H78) |
| 2.21 | 2026-12-09 | The thermal stresses of parts verified on NAFEMS LE11 and T1; the stresses at the nodes averaged within some solids (FR-H76) |
| 2.22 | 2026-12-09 | Guaranteed bounds of the effective conductivity of voxel media, by temperatures and fluxes integrated exactly, and of the finer media or models behind them through their inner and outer media (FR-H79) |
| 2.23 | 2026-12-09 | A page of verification and validation: the code, the solutions and the models checked, in the terms of the ASME standards, and what is left out |
| 2.24 | 2026-12-09 | Struts as built by powder bed fusion, their dross dense or beaded, and the diameters they bear with, by their angle from the build plate; the circles fitted to their sections, as on scans; the offset for a measured density (FR-T10) |
| 2.25 | 2026-12-11 | Poisson mosaics in any dimension: hyperplanes of any law or normal to the axes, their cells, phases and walls, in closed form and in realizations (FR-G72) |
| 2.26 | 2026-12-12 | Kirigami of the eleven Archimedean tilings: the cut sheets of Avanzini & Mizzi (2026), their geometry in closed form, the conditions of the paper, finite sheets and cut files, and their moduli by finite elements (FR-G73, FR-K8) |
| 2.27 | 2026-12-12 | Composite laminates: plies of every kind, the classical lamination theory, their failure ply by ply, the choice of their plies and stacking by a genetic algorithm, and filament-wound pressure vessels with geodesic isotensoid domes (FR-G74, FR-C1 to FR-C4) |
| 2.28 | 2026-12-12 | From images to models: the Poisson mosaic among the candidates, the models measured through the imaging, the global envelope test, spheres from their sections; the digital rock benchmark of Andrä et al. (2013) and Mechanical MNIST (FR-M14, FR-H80, FR-H81) |
| 2.29 | 2026-12-12 | Panels and shells of variable stiffness and thickness by Ritz's method: the state before buckling, buckling, vibrations and large deflections of panels of graded architectures and steered plies; layered shells in three dimensions of variable kinematics, curved, through finite rotations by the arc-length method; the cases of Oliveri and Weaver (FR-S1 to FR-S6) |
| 2.30 | 2026-12-12 | Checked against the literature: the neck of the Archimedean kirigami by the closed form of its paper's Supporting Information, its Poisson's ratios against the paper's; the Euler density in the envelope test, the functions combined in two steps; Diggle's heather read without R; a volume reconstructed from a section; the digital rock benchmark against its full papers (FR-K8, FR-M14, FR-H80, FR-H82) |
| 2.31 | 2026-12-12 | The World-Wide Failure Exercise: its laminae, laminates and cases, the envelopes of failure of its laminates and the strengths of its ranking cases against its tests (FR-C5) |
| 2.32 | 2026-12-12 | Jeulin's checks of the Boolean hypothesis on the capacities of an image, without simulations: Steiner polynomials, Miles' formulas, infinite divisibility, no negative correlation, with the errors of the block jackknife; Boolean realizations, the heather, the sphere pack and the Fontainebleau sandstone checked (FR-M15) |
| 2.33 | 2026-12-12 | Dense packings of spheres by the force-biased algorithm, the germs of Laguerre tessellations packed densely, the exact statistics of the cells of tessellations, and the Laguerre models of foams of Redenbach (2009) against his tables (FR-G75, FR-M16, FR-H83) |
| 2.34 | 2026-12-12 | Layered fibres: the model of non-woven gas-diffusion layers of Gaiselmann et al. (2012) of straight or curved fibres in layers one diameter thick, its closed forms and its checks against the paper; the law of the geometric tortuosity along the skeleton of a phase (Thiedmann et al. 2009) (FR-G76, FR-M17, FR-H84) |
| 2.35 | 2026-12-12 | The formation factor and the dry moduli of the Fontainebleau sandstone of the digital rock benchmark, whole and by octants, its faces treated as each code of the paper treated them; the spread of the codes explained by their boundaries and discretizations (FR-H80) |
| 2.36 | 2026-12-12 | The tests of the World-Wide Failure Exercise as Soden, Hinton & Kaddour (2002) tabulate them: the 294 tests of its envelopes, scored like its ranking cases, and the ranking strengths checked against them (FR-C5) |
| 2.37 | 2026-12-12 | Synthetic images for digital volume correlation after the DVC Challenge 2.0 of Tong et al. (2026): any structure imaged through the optics and the noise of an instrument, deformed by known fields from its exact geometry, its elastic field among them, written as the paper's datasets with their ground truth; the texture of grey images and the representative volume of the paper; subsets measured by inverse compositional Gauss-Newton and their noise floor in closed form (FR-X1 to FR-X4) |
| 2.38 | 2026-12-12 | Digital volume correlation in morphoGen: local subsets on a grid, their compatible field in the metric of their Hessians, strains and series; the volumes of the DVC Challenge 2.0 fetched from the NIST repository, the paper's texture and noise floors computed again on its synthetic wood, beads and fibres, the noise floor of clipped noise in closed form (FR-X5, FR-X6) |
| 2.39 | 2026-12-13 | The programs and Python packages found, their versions and how to install the others, checked in one place: `morphogen doctor` (FR-I17) |
| 2.40 | 2026-12-13 | The dead leaves and sequential models of Jeulin (2021): packings of the intact grains of the dead leaves, dead leaves of rank m, sequential Cox Boolean models and conditional dead leaves, with the book's theory corrected where it disagrees with the simulations (FR-G77 to FR-G79) |
| 2.41 | 2026-12-13 | Models of Jeulin (2021), chapters 5, 6, 14 and 16: Boolean models on Poisson varieties and of several components, random trees, Poisson polyhedra and random parallelepipeds as grains, the reaction–diffusion systems of chapter 16, Matérn's hard-core processes (FR-G80 to FR-G85) |
| 2.42 | 2026-12-13 | The random tessellations of Jeulin (2021), ch. 7–8: STIT and Cauwe tessellations, zones of influence of L^p and geodesic distances with Johnson–Mehl germs, superpositions of tessellations, with their closed forms checked on realizations (FR-G86 to FR-G89) |
| 2.43 | 2026-12-13 | Jeulin's random functions: the Boolean, dead leaves, sequential alternate and dilution random functions on Poisson points, lines and planes, and the random tessellations they define, with their closed forms against simulations and the book corrected where it errs (FR-G90, FR-G91) |
| 2.44 | 2026-12-13 | The tessellations of random functions of Jeulin (2021) beyond pairs of points (the flower of any set, eroded classes, two scales, watersheds), the three-phase media of current collectors, the images of thick slices, and the rough surfaces of shot peening and electro-discharge texturing (FR-G92 to FR-G94) |
| 2.45 | 2026-12-13 | The random functions of Jeulin (2021) left out at first: multivariate Boolean, dead leaves and dilution functions, hybrid tokens, Cox, hierarchical, Markov jump and restricted functions, the intact functions of the dead leaves function, the cumulants and trivariate law of the dilution function (FR-G95 to FR-G98) |
| 2.46 | 2026-12-13 | Point processes, lattice gases and flooding trees of Jeulin (2021): Strauss, hard-core Gibbs, determinantal, varying and Cox germs of spheres and Voronoi cells, lattice gases of the Schlögl reaction, of the decomposition of species and of aggregation, Walgraef's model, the Weibull law and flooding trees (FR-G99 to FR-G101) |
| 2.47 | 2026-12-13 | The tessellations of Jeulin (2021), ch. 7–8, left out before: STITs started from a tessellation, modified STITs and their trees, hierarchical mosaics, concrete of Poisson polyhedra, Laguerre cells of the L^p metrics and crystals growing at the speeds of their births, the opening size distributions of Poisson polyhedra (Eq. 7.35 corrected) and of Cauwe sections (FR-G102 to FR-G104) |
| 2.48 | 2026-12-13 | The random sets of Jeulin (2021) left out at first: three phases of truncated Gaussian fields, Boolean models in the cells of a tessellation, of random aggregates, of Poisson polyhedra of random intensities and of several components on Poisson varieties, dead leaves of rank m in a finite fall, Cox dead leaves, and the components of the multi-component sequential Cox model (FR-G105 to FR-G107) |
| 2.49 | 2026-12-14 | The lattice gases and point processes of Jeulin (2021) left out at first: multiscale Strauss, soft-core and saturation Gibbs germs, Whittle–Matérn and Cauchy determinantal germs, the germs of spheres for Voronoi and Laguerre cells, the variants of the aggregation lattice gas (disintegration, continuous germination, deposition on a cold plate, multiphase aggregates), scatterers and the coating of a substrate (FR-G108 to FR-G111) |
| 2.50 | 2026-12-14 | The random functions of Jeulin (2021) left out at first: mosaic random functions and sums of Poisson mosaics, multivariate functions of own supports and multivariate alternate functions, sequential Cox Boolean and sequential Cox mosaic random functions, coupled alternate functions and a counterexample to Proposition 13.2 (FR-G112 to FR-G115) |
| 2.51 | 2026-12-14 | The last models of Jeulin (2021): the indentation of sheets and the roughness transfer of rolling, mixtures of particles in thick slices, the probability of a set in one class of a two-scale tessellation and its watershed classes, and the covariance of the Poisson cluster random set (FR-G116 to FR-G119) |
| 2.52 | 2026-12-14 | Tessellations of Jeulin (2021) left out before: STITs started from Voronoi cells or dead leaves (Remark 7.2), León et al.'s boundary rule and edge correction, geodesic Laguerre cells and a less anisotropic lattice distance, concrete packed by sequential absorption (FR-G120 to FR-G122) |
| 2.53 | 2026-12-14 | The random sets of Jeulin (2021) left out at the second round: iterated dead leaves tessellations and the grains they generate, leaves of cubes; composite dead leaves (the dilated boundaries of a tessellation); colour dead leaves whose intensities vary in time; Boolean aggregates of boxes; the third order of the hierarchical Boolean model (FR-G123 to FR-G127) |
| 2.54 | 2026-12-14 | The order of point patterns after Lin et al. (2026): the bond-orientational order of the plane and its laws, ties among the nearest averaged, the exact areas of Voronoi cells, the peaks of g(r), Steinhardt's order of spheres and their crystals, the exact periodic targets of the paper's tilings and the tiling nearest to a pattern (FR-M18) |
| 2.55 | 2026-12-14 | Inverse design by a neural adjoint over categorical and continuous variables (Lin et al. 2026): a surrogate network with written-out gradients, a Gumbel-softmax relaxation, the symmetries of the designs; checked against finite differences, a known optimum and the genetic algorithm of `fit_rule` (FR-D6) |
| 2.56 | 2026-12-14 | Patchy square tiles self-assembled by Langevin dynamics of rigid bodies of beads (Lin et al. 2026), checked against the gradient of their energy, equipartition, diffusion and the melting of a dimer; the designs of patchy polygons counted by Burnside's lemma (FR-G128, FR-D7) |
| 2.57 | 2026-12-14 | The record of Lin et al. (2026): its snapshots and the authors' descriptors fetched and read, the descriptors recomputed (RDF and BO as theirs, their VC not by its published definition), their targets on exact tilings, their inverse design retrained and set against every run (FR-D8) |
| 2.58 | 2026-12-16 | Anderson's acceleration of fixed points, with safeguards: the alternate minimizations of the phase field in 18 to 22 % fewer alternations on voxels, 26 to 36 % fewer in bending, the same strength and fracture energy (FR-H85) |
| 2.59 | 2026-12-16 | The fixed point of a reference medium along loading paths, accelerated: 3.7 to 6.2 times faster than Newton's method on meshes solved by LU, slower with multigrid and on voxels; the work of a path counted (FR-H86) |
| 2.60 | 2026-12-16 | An inelastic cross-check of morphoGen against Code_Aster and MFront on a notched round bar, under cyclic tension and under tension and torsion out of phase, and the errors of two histories over all their steps; a job of the CI, weekly and on demand, that installs MFront, MGIS, Code_Aster and CalculiX from conda-forge and runs the tests that need them; the sources of morphoGen's porous kernels for MFront compile again (FR-H87) |
| 2.61 | 2026-12-16 | The layers of the map are those of the imports: `optimization` among the applications, the materials and behaviours above the computation, the lattices of crystals in the foundations, the meshes of two models imported where they are used; the two exceptions listed with their reasons, the rule kept by a test, and the map drawn with its imports in the page of the architecture (FR-I15) |
| 2.62 | 2026-12-16 | Beams from their cross-sections or from cells periodic along an axis: the stiffness of Euler and Bernoulli with torsion, the centres, Timoshenko's shear checked against the energy of Saint-Venant's flexure of the circle and the rectangle, the thin tube and the channel, heat and mass (FR-H88) |
| 2.63 | 2026-12-16 | The local fields of plates and beams under given loads, written to a .vtu file (FR-H89) |
| 2.64 | 2026-12-16 | OpenSG: its structure genomes of solids, plates and beams written from morphoGen's meshes and read back as its meshes and materials, run and their results read (FR-E31); its test suite fetched and solved by morphoGen: 23 of 27 cases of plates and solids to the eight digits of the references, the four others explained by their discretizations; the cross-check against OpenSG 2.4.0 on the same discrete problems to the digits it prints, the transverse shear of plates another theory (FR-H90) |
| 2.65 | 2026-12-16 | Beams: the strains of the theory of beams at the points of integration, the layer of a section tied along the axis, the energy that the gradients of the moments share with the states of Euler and Bernoulli, the shear centre from the compliance (FR-H88); OpenSG's beam cases solved, the sandwich of 3-node triangles to 1.4 x 10⁻⁸, the six of quadrilaterals and hexahedra explained by their discretizations; the beam in the cross-check, its 6 x 6 OpenSG's to the digits printed (FR-H90) |
| 2.66 | 2026-12-16 | Plates: the strains of Kirchhoff and Love taken at the points of integration, the fluctuations solved for their loads, the stiffness, the bending gradient, the thermal, swelling and field resultants, the local fields, the elastic limits and the prestress of buckling from them (`PlateProblem.fluctuations`); `D` exact on a coarse cell of 4-node tetrahedra of a plate without fluctuation, 10-node tetrahedra unchanged to round-off; the lines of a cell extruded from its section tied (`prismatic`) (FR-H39); OpenSG's plates of 2-D SGs of 3-node triangles to 2.3 x 10⁻⁸ (FR-H90) |
| 2.67 | 2026-12-17 | A case study of a tailored composite wing box, its bend–twist coupling measured: its section ply by ply, the cantilever, the report's closed form (FR-H91) |
| 2.68 | 2026-12-17 | A case study of a closed-cell AlSi10Mg foam, its stiffness from its tomography between platens, against its compression tests and its authors' homogenization; members of remote archives read by range requests (FR-H92) |
| 2.69 | 2026-12-17 | The tortuosity factor of voxel images by the scheme of TauFactor, Bruggeman's fit, Gershgorin's bound in the smoothed aggregation (FR-H93); a case study of fourteen lithium-ion electrodes, their factors computed against those of TauFactor and those measured by impedance (FR-H94) |
| 2.70 | 2026-12-17 | The anisotropy of the foam's tests: its plates whole from their raw scans, isotropic in their plane between bonded platens; their ends as cut, the platens that touch them and the strain that the face of the tests then shows (FR-H95) |
| 2.71 | 2026-12-18 | Persistent homology of images: the diagrams of the sublevel sets of a field or of the signed distance of a phase on the voxels' cubical complex, periodic or not; their curves, landscapes, images, entropy and distances; the measure `persistence` (FR-M19) |
| 2.72 | 2026-12-19 | S–N curves and their fits that keep the run-outs, the characteristic curves, ASTM E739 (FR-H96) |
| 2.73 | 2026-12-19 | The multiaxial criteria in finite life: the life of the points of a cell along a cycle (FR-H97) |
| 2.74 | 2026-12-19 | The criteria against the tests of COST CA23109 and of Chen et al. (2024): their errors at the fatigue limit and their lives (FR-H98) |
| 2.75 | 2026-12-19 | Strain–life: the curve and its fits, the plasticity of the cyclic curve, the criteria of Smith–Watson–Topper, Fatemi–Socie and Brown–Miller on critical planes, rainflow counting (FR-H99) |
| 2.76 | 2026-12-19 | The criteria of strain against the tension–torsion tests under strain control of Chen et al. (2024) (FR-H100) |
| 2.77 | 2026-12-19 | Coupons of FatigueData-AM2022 against the struts of the case study of the fatigue of titanium lattices: their strengths per study and pooled, the lattices predicted from them (FR-H101) |
| 2.78 | 2026-12-19 | The criteria in finite life against the multiaxial tests of an additively manufactured maraging steel, Karolczuk & Kurek (2025): their lives by kind of loading, a mean shear and a quarter of a cycle apart (FR-H102) |
| 2.79 | 2026-12-19 | Critical distances: El Haddad's length, the point, line and volume methods, the inverse searches from one or two notches, the lengths of lives, and the fields of cells read over balls in the fatigue of paths and in configurations (FR-H103) |
| 2.80 | 2026-12-19 | The critical distances against the notched specimens of COST CA23109: round bars in tension, torsion and bending and plates in their plane, the papers' stress concentration factors and lengths found again, the lengths in finite life and the lives of the other notched tests (FR-H104) |
| 2.81 | 2026-12-19 | Braun et al.'s stress concentration factors found to be those of their notches on both edges of the plate, 15 and 13 % above those of the plates they tested (a notch across from a cutout); plates notched on both edges (`symmetric_axis`); the readings along the bisector held within the ligament, where the line method raised on the plates of 316L and the bars of Ti-6Al-4V and En3B (FR-H104) |
| 2.82 | 2026-12-20 | Cells of a target conductivity: the conductivities along the axes or the whole tensor reached by topology optimization, from a morphology of the workspace too (a Cox model's clusters gathered into paths along x); the targets checked against the bounds of two-phase conductors of Lurie and Cherkaev, Murat and Tartar; the conductivities of the designs along each axis and their anisotropy; the objective in the interface (FR-O9) |
| 2.83 | 2026-12-20 | Designs of particles: the topology optimization of a cell whose variables are the particles of a morphology of spheres, each kept or removed whole (their presences, projected; the coverage of the voxels by their union and its exact derivatives), the design a morphology of the spheres kept; the rule of the partly covered voxels checked against finer grids; from configuration files (`design: particles`, `start`) and in the interface, where a Cox model stays a sphere assembly (FR-O10) |
| 2.84 | 2026-12-20 | Designs of units: besides the particles, the fibres of networks (the chain of segments of a curved fibre at once, `fibre_chains`), the struts of lattices and the grains of tessellations (their sum, exact), any group of spheres and segments as one unit; the samples of a unit counted once; the design a morphology of the same kind. `optimization.units` (`UnitOptimization`, `UnitDesign`, `UnitSet`, `unit_coverage`) replaces `optimization.particles`, `design: units` replaces `design: particles` and the trait `units` the trait `particles`; `morphogen optimize` tells the units kept (FR-O10) |
| 2.85 | 2026-12-20 | Units that move: the translations of the particles and fibres of a design of units as design variables beside their presences (a coverage smoothed over a voxel across their surfaces, with exact derivatives), within a travel and by steps of their own (MMA with a move limit for each variable), hard cores for particles; in configuration files and in the interface. Designs of units against designs of voxels of the same volume and feature size (`examples/unit_designs.py`): the largest conductivity along x and a conductor insulated across, units in place, moving and moving apart. `target_conductivity` solves only the load cases it targets (FR-O10) |
| 2.86 | 2026-12-20 | Units that turn: fibres, struts and groups of particles turned rigidly about their centres (a rotation vector per unit within a limit, the derivatives of the smoothed coverage with respect to both ends of each segment and that of a rotation in exponential coordinates; a curved fibre unfolded into one periodic image); in configuration files and in the interface; the fibres of the comparison with voxel designs moving and turning (FR-O10) |
| 2.87 | 2026-12-20 | Grains that move: the germs of the grains of a design of units as design variables (soft cells of compact support over the power distances, with exact derivatives with respect to the germs; Voronoi, Laguerre and grains of seeds), the design the tessellation of the germs moved; a start of grains of one phase at random about the volume fraction; the coverage and the designs of grains of seeds by their cells; in configuration files and in the interface; the grains of the comparison with voxel designs moving (FR-O10) |
| 2.88 | 2026-12-20 | Grains within bounds of their sizes: `size_limit`, one constraint a grain on the logarithm of its volume over its start, with the derivatives of the volumes of the soft cells with respect to all the germs, and the germs of two grains kept apart; the soft cells blurred over a voxel at every face by the distance to it (a smooth partition, no minimum), its derivatives checked to 1e-8; MMA restarts the asymptotes of some variables alone, those of the presences under a size limit; in configuration files and in the interface; the grains of the comparison with voxel designs moving within bounds (FR-O10) |
| 2.89 | 2026-12-21 | Larger bounds of the sizes of grains: the grains of the comparison with voxel designs within a factor of 4 (bimodal at most), the bounds from 1.25 to 8 compared and a bimodal start (Laguerre cells of packed spheres of two radii) whose modes the bounds keep apart; the spacing of the germs a norm of its lacks, whose subproblem MMA solves where its square stalled it; the interface suggests 4 (FR-O10) |
| 2.90 | 2026-12-21 | Relative misfits of the target objectives (`target_error`), each entry against its target, where the absolute least squares weigh small targets little; the insulated conductors of the comparison of designs of units explained by that weighting, not by the soft cells (FR-O9) |
| 2.91 | 2026-12-21 | Maximum conductivities (`max_conductivity`): constraints of MMA bounding the conductivities along some axes from above, beside the targets of the others, in configuration files and in the interface (*At most*); the conductors insulated across of the comparison of designs of units posed as a target along x and maxima across, the volume of every design fixed for each ground set, their designs computed again; the better of two starts of the units in place saved as such (FR-O9, FR-O10) |
| 2.92 | 2026-12-21 | Grains that weigh: the Laguerre weights of the grains of a design of units as design variables (`weights`, `weight_limit`), their derivatives through the soft cells (the faces pushed away by a cell weighing more), the step of each grain bounded by its nearest germ, the design the Laguerre tessellation of the weights found; in configuration files and in the interface; the grains of the comparison with voxel designs moving and weighing (FR-O10) |
| 2.93 | 2026-12-21 | Designs of the intensity of random models (`optimization.intensity`): the retention field of an independent thinning of the units of a model, its values at the nodes of a periodic grid, trained on several realizations by the projection of the designs of units with a random threshold for every unit (the mean coverage at first, the thinned realizations at last), checked on fresh realizations; the model `thinned`, which draws the same realizations from the same seeds; in configuration files and in the interface (FR-O11) |
| 2.94 | 2026-12-21 | Risk-averse designs of intensity (`risk="cvar"`, `alpha`): the conditional value at risk of the objectives of the realizations that train a design, the mean of the worst of them, with exact derivatives, against the mean on the realizations that the designs never saw; in configuration files and in the interface (FR-O11) |
| 2.95 | 2026-12-21 | The orientation of fibres in images by the structure tensor (`analysis.fibre_orientation`): the directions, their orientation tensors, misalignment and tilts, the laws of `orientations` fitted to them, the bounds of a ply; against the exact directions of wavy long fibres, of Poisson fibres and of their virtual scans, the window and the noise found to pull the misalignment in opposite directions (FR-M20) |
| 2.96 | 2026-12-21 | The compressive strength of plies by kinking from the law of their misalignment (`laminates.kinking`): Ramberg & Osgood's shear law and its fit, Budiansky & Fleck's strength of one angle against its brute-force maximum and its elastic-plastic and rigid limits, the curves of a law of angles summed at equal strains; IM7/8552 in the catalog, its shear curves read from the vector figure of NASA/TM-20230001560 and its law fitted to them; the published strengths of Ueda et al. (2021, Table 1; 2023, §4.3) and Ichihara et al. (2026, Table 2) found again, two slips of Ueda et al. (2021) found (FR-C6) |
| 2.97 | 2026-12-21 | Fibres tracked through volume images and the model of the fibres measured (`morphology.fibre_tracking`): the tracks (linked by the assignment of least cost, as Czabaj et al. 2014), their realization, the parameters of `long_fibers` identified about the mean direction of the fibres (as Emerson et al. 2017 turn their scans); against the exact centre lines of wavy long fibres in images of partial volumes and in virtual scans of 2000 and 500 photons (FR-M21) |
| 2.98 | 2026-12-21 | A periodic cell of the fibres measured (`FibreTracks.periodic`): sections cut by the frame put back whole, fibres of centre in the box kept once, drifts over the height taken off, overlaps on the torus removed; a periodic specimen rebuilt within 0.1 and its conductivity within 1.3 %, regions cropped from larger ones (FR-M21) |
| 2.99 | 2026-12-21 | Paths controlled by the energy they dissipate: `CohesiveProblem.run(control=...)` and `BendingSpecimen.run(control=...)` follow snap-backs (FR-H105) |
| 2.100 | 2026-12-21 | The cohesive laws of Xu & Needleman, of van den Bosch et al. and the trapezoid of Tvergaard & Hutchinson (FR-H106) |
| 2.101 | 2026-12-21 | Delamination of laminates: plies as solid-like shells, cohesive interfaces between them, the tests of delamination and their validation against Camanho & Dávila (2002); the path solver of the dissipation control for any system (FR-S7, FR-C7, FR-H105 widened) |
| 2.102 | 2026-12-22 | The control, the laws and the shell checked against their papers (theory §333): the dissipation of Verhoosel et al. (2009) for paths of large rotations (`measure="nonlinear"`, the tests of delamination under it), the tying points of the shell, the attribution of the trapezoid; the laws of Yang & Thouless and of Camacho & Ortiz (FR-H109, §336) |
| 2.103 | 2026-12-21 | Toolpaths written as G-code, a beam switched by commands of one's own and beads pushing the filament of their volume, and G-code read back as the printed paths of its layers (FR-E32) |
| 2.104 | 2026-12-21 | Realizations drawn afresh in designs of intensity (`refresh`): a new batch of realizations every so many iterations, the stochastic approximation of the fracture designs, against the same realizations throughout, for the mean and for the conditional value at risk, on the realizations that the designs never saw; in configuration files and in the interface (FR-O11) |
| 2.105 | 2026-12-21 | TFEL 5.2: the compiled sources keyed by the path and the version of MFront, and compiled in MFront's compatibility mode 5.2.0 from TFEL 5.2 on, recorded in their libraries and their laws; morphoGen's MFront tests and exported sources checked with TFEL 5.1.0 and 5.2.0 (FR-H21) |
| 2.106 | 2026-12-21 | MFront configuration files passed to the compilations (`MORPHOGEN_MFRONT_CONFIGURATION`, TFEL 5.2), the flags of the compiler where `tfel-config` prints NUL bytes (conda-forge's TFEL 5.1.0), and the stress-free expansions of the sources queried (`mfront-query`, TFEL 5.2): the user's expanding laws of finite strains refused for Abaqus, the expansions of materials that their MFront behaviour does not apply warned (FR-H21, FR-E7) |
| 2.107 | 2026-12-21 | Porous plasticity of a Hill matrix (GTN and compaction of Hill's equivalent stress, Benzerga & Besson's anisotropy factor), its update by a closest point projection, and its MFront source as TFEL 5.2's generalised GTN of the brick, checked against it (FR-H107) |
| 2.108 | 2026-12-21 | A cross-check of the mean-field estimates against TFEL/Material (TFEL 5.2's Python bindings): Hill's polarization tensors within 5·10⁻⁹, the self-consistent polycrystals within 1.1·10⁻⁸, Hashin and Shtrikman's bounds to round-off (FR-H108) |
| 2.109 | 2026-12-22 | Fibres found by templates in `track_fibres` (a disc of the fibre's radius, given or found, against its surround; Creveling et al.'s likelihood score as an option), broken tracks stitched, the assignment of the links solved cluster by cluster; the scans of Jeppesen et al. (2021) and Emerson et al. (2017) measured against their papers (`validation.fibre_scans`, `examples/fibre_scans.py`): the medians, spreads and orientation efficiency of Jeppesen et al. within 0.6 % (one mean projected angle of the opposite sign), 99.7 % of Emerson et al.'s marks found, their Table 2 from morphoGen's tracks within 2.2 % (FR-M21 widened; theory notes §327, §337) |
| 2.116 | 2026-12-24 | Sharp edges and named faces of combinations: trees of smooth leaves (`models.trees`: winning margins after Aebersold, Bräunlich and Fuge 2026, signs, dominations), the trees of parts and of combinations of models, meshes cut by each leaf in turn with their faces named (`TetMesh.faces`, `face_leaves`, `leaf_names`, `named_faces`), the surfaces of parts written for printing with their edges and rims restored (`mesh.surface.sharpened`; theory §344; FR-E33) |
| 2.117 | 2026-12-24 | Shape sensitivities on conforming meshes (`optimization.shape`: `shape_velocity`, `tensor_sensitivity`, `volume_sensitivity`, `parameter_speed`, `held_velocity`; theory §345; FR-O13) |
| 2.118 | 2026-12-24 | Tolerances of printed lattices (`lattices.tolerances.ToleranceStudy`: `failure`, `form`, `allocate`; theory §346; FR-T13) |
| 2.119 | 2026-12-24 | Packings of non-convex implicit particles (`models.implicit_particles`: `ImplicitShape`, `overlapping`, `interpenetration`, `pack_particles`, `ImplicitParticleStructure`; theory §347; FR-G129) |
| 2.120 | 2026-12-24 | Meshes of two phases without MMG by isosurface stuffing (`mesh.stuffing.stuffed_mesh`, `dihedral_angles`, `ALPHAS`, `BOUNDS`; the paper's sequential warping, thresholds and parity rule, its angle bounds held off the faces of the box; theory §348; FR-E34) |
| 2.121 | 2026-12-24 | Fillets at the nodes of strut lattices (`StrutLattice(fillet=...)`, `models.fillets.FilletedUnion`, `smooth_minimum`; checked against Latture et al. 2018; theory §349; FR-G130) |

## 14. References

Cited here and in the theory notes, which list the others ([theory.md](theory.md#references)).

* Bironeau, A., Dirrenberger, J., Sollogoub, C., Miquelard-Garnier, G., Roland, S. (2016). Evaluation of morphological representative sample sizes for nanolayered polymer blends. *J. Microscopy* 264, 48–58.
* Dirrenberger, J., Forest, S., Jeulin, D. (2014). Towards gigantic RVE sizes for 3D stochastic fibrous networks. *Int. J. Solids Struct.* 51, 359–376.
* Gilbert, E. N. (1962). Random subdivisions of space into crystals. *Ann. Math. Stat.* 33, 958–972.
* Hanakata, P. Z. (2026). KiriSMILES: a line notation and open platform for kirigami design, simulation, and AI agents. arXiv:2612.00034.
* Jeulin, D. (2011). Variance scaling of Boolean random varieties. Technical report, Centre de Morphologie Mathématique, hal-00618967.
* Kanit, T., Forest, S., Galliet, I., Mounoury, V., Jeulin, D. (2003). Determination of the size of the representative volume element for random composites. *Int. J. Solids Struct.* 40, 3647–3679.
* Lantuéjoul, C. (1991). Ergodicity and integral range. *J. Microscopy* 161, 387–403.
* Matheron, G. (1971). *The Theory of Regionalized Variables and its Applications*. École des Mines de Paris.
* Quey, R., Dawson, P. R., Barbe, F. (2011). Large-scale 3D random polycrystals for the finite element method: generation, meshing and remeshing. *Comput. Methods Appl. Mech. Eng.* 200, 1729–1745.
* Tong, Z., Zhang, Y., Andò, E., Chen, B., Croom, B. P., Dabiri, J. O., Franck, C., Fu, M. K., Jin, H., Kafka, O. L., Kunnoth, S., Nguyen, T. D., Notbohm, J., Patel, M., Sarkar, M., Shaikeea, A. J. D., Zhang, J., Landauer, A. K., Yang, J. (2026). Digital Volume Correlation Challenge 2.0: an open, multimodal benchmark dataset. *Exp. Mech.* doi:10.1007/s11340-026-01385-0; data: NIST Public Data Repository, doi:10.18434/mds2-4129.
* Yang, S., Dirrenberger, J., Monteiro, E., Ranc, N. (2019). Representative volume element size determination for viscoplastic properties in polycrystalline materials. *Int. J. Solids Struct.* 158, 210–219.
