# Models of microstructures

A model holds the parameters of a random set or of a deterministic architecture, with the
closed-form characteristics of the set when they exist (`model.theory()`: volume
fraction, specific surface, covariance, integral range...). `model.generate(domain,
seed)` draws one realization of it in a box, periodic or not; the same seed gives the
same realization. morphoGen has 146 models, listed below by family, and takes the shapes of
[Microgen](https://github.com/3MAH/microgen) (3MAH) through the model `microgen`
([below](#shapes-of-microgen)): `morphogen models`
lists them, `morphogen models <type>` gives the parameters of one, and the
[gallery](gallery.md) shows each with a configuration that generates it. In a
configuration file, a model is the mapping of its `type` and its parameters
([configuration files](running.md#configuration-files)).

```python
import morphogen as mg

model = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3)
micro = model.generate(mg.Domain.cube(20.0, periodic=True), seed=42)  # explicit geometry
print(model.theory()["volume_fraction"], model.theory()["specific_surface"])
```

What a realization is made of, and how it becomes images and meshes, is the subject of
[Geometry, voxels and meshes](geometry.md).

## The models by family

### Point processes and Boolean models

| Model | Description |
|---|---|
| `boolean_spheres` | Boolean model of spheres, constant or random radii (porous and granular media) |
| `penetrable_spheres` | Penetrable spheres with impenetrable cores: Torquato's cherry-pit model, between the Boolean model and hard spheres |
| `boolean_polyhedra` | Boolean model of Poisson polyhedra, the Poisson Boolean model of WC–Co cermets (Jeulin 2021, §6.10.2, §14.2.3), their typical cells sampled exactly; or of random parallelepipeds of independent edges (Poisson parallelepipeds of exponential edges), aligned or turned isotropically; the covariance `q^(2 - exp(-λh))`, the lineal path `q^(1 + λl)`, the specific surface and Euler characteristic in closed form (`morphogen.models.polyhedra`; [theory notes](theory.md) §253); Poisson polyhedra of random intensities, a law of λ (Jeulin 2021, (14.25)) |
| `multi_boolean` | Boolean model of several components (Jeulin 2021, §6.14): Poisson germs each carrying a ball of every component at once, of independent radii, and germs of single balls; the components are dependent Boolean models, the phases each component out of those before it; the fractions, specific surfaces and cross covariances in closed form; on Poisson planes or lines (`variety`): concentric strata and coaxial fibres, coated layers and coated fibres (Jeulin 2021, §6.14.5) (`morphogen.models.multi_boolean`; [theory notes](theory.md) §251) |
| `three_phase_boolean` | Three-phase media by a Boolean random function of flat primary functions of two levels (Jeulin 2021, §9.11.2: current collectors): cores of radius R1 (phase 1) alone or coated by a shell of thickness R2 (phase 2), grains of phase 2 of radius R3, the pores (phase 0) in between, each kind on its own Poisson germs; the fractions, the covariances and the cross covariances of the three phases, and the lineal path functions in closed form (`morphogen.models.three_phase_boolean`; [theory notes](theory.md) §263) |
| `thick_slice` | Grains deposited at random in a thick slice (Jeulin 2021, §15.6: TEM images of nanoparticles): boxes of edges L, l, e, aligned, turned about the beam, at random or about the beam by a Fisher law, or spheres, on Poisson points of the slice; their image in transmission (`projection`), a dilution random function of their chords, with its mean and covariance `θ_A μ² g(h)`, the transitive covariogram of the chords in closed form for aligned boxes and spheres and by the numerical method of §15.6.3 for turned ones (`morphogen.models.thick_slice`; [theory notes](theory.md) §264) |
| `slice_mixture` | Mixtures of several kinds of particles in a thick slice (Jeulin 2021, §15.6.3: the two sizes of boehmite particles of Fig. 15.3): the union of independent thick slices, its image in transmission the sum of their images, its mean the sum of the means and its covariance `θ_A μ² Σ f_i g_i(h)`, the transitive covariograms of the kinds averaged over their frequencies (`morphogen.models.thick_slice`; [theory notes](theory.md) §286) |
| `germ_grain` | Spheres on the germs of an interacting or varying point process (Jeulin 2021, §5.4–5.8, §6.12): a Strauss process (Gibbs, of pair interaction γ within a radius; γ = 0 the hard-core Gibbs process) by a birth–death Metropolis–Hastings chain, its activity from the Poisson–saddlepoint approximation of its intensity, or other Gibbs processes: a multiscale Strauss potential of steps, Ogata and Tanemura's soft core, Geyer's saturation (clustering); a determinantal process of Gaussian, Whittle–Matérn or Cauchy kernel by its spectral algorithm, of exact intensity and pair correlation `1 - (C/ρ)²`; Poisson points of an intensity varying along z; or a Cox process in the phase 1 of a directing model (`morphogen.models.germ_grain`, `morphogen.kernels.point_processes`; the same germs for `voronoi`; [theory notes](theory.md) §268) |
| `thinned` | The units of another model (the spheres of particles, the fibres, the struts, the grains of a tessellation, in a periodic box) each kept with the probability of a retention field at its centre, independently: the thinning of Poisson germs of intensity λ by p(x) keeps Poisson germs of intensity λ p(x), an inhomogeneous Boolean model, and a mosaic's grains of phase 1 with the probability at their germs; the field trilinear between its values at the nodes of a periodic grid, repeating beyond its box; the random models of the designs of intensity, which draw the same realizations from the same seeds (`morphogen.models.thinned`, `morphogen.optimization.intensity`; [theory notes](theory.md) §324) |
| `hierarchical_boolean` | Boolean models of spheres implanted independently in the cells of a random tessellation (Poisson planes, STIT, Cauwe, Voronoi), each at an intensity drawn per cell, a fraction of the cells empty (Jeulin 2021, §6.15.2): clusters of grains at the scale of the cells; the fraction and the covariance from the Laplace transform of the intensity and the probability that two points share a cell (`morphogen.models.hierarchical_boolean`; [theory notes](theory.md) §277) |
| `boolean_aggregates` | Boolean model of random aggregates (Jeulin 2021, §14.2.5): balls cut out of independent realizations of a stationary random set (any model's phase), or the spheres of a Boolean model whose germs fall in balls; the fraction, the covariance of the cut aggregates `q² exp(θ C(h) K_B(h))` and the capacities of balls of the aggregates of spheres, (14.33), and the covariance of the aggregates of spheres (the Poisson cluster random set of exercise 15.12.1), its two-point measure `E μ(A' ⊕ {0, h})` by quadrature (`morphogen.models.aggregates`; [theory notes](theory.md) §277) |
| `box_aggregates` | Boolean aggregates of boxes (Jeulin 2021, exercise 14.3.1): each aggregate the union of the rectangles A' (edges a_x, a_y) implanted on the Poisson germs of a rectangle B' (edges b_x, b_y), the edges parallel, the aggregates on the Poisson points of the plane, extruded through the thickness; or boxes in space (`dimension: 3`). The measure of an aggregate dilated by a box K in closed form, (14.73) in the plane and (14.74) for A' = B', a sum over the ramps of the trapezoidal overlaps along the axes in space; the capacities of boxes and segments and the covariance (`morphogen.models.box_aggregates`; [theory notes](theory.md) §295) |
| `hardcore_spheres` | Non-overlapping spheres by random sequential addition, or dense random packings grown by the Lubachevsky–Stillinger algorithm or pushed apart by the force-biased algorithm of Mościński and Bargieł (`method: force_biased`; up to about 0.64); or Matérn's hard-core processes, Poisson points thinned (Jeulin 2021, §5.4), with their intensities and pair correlation functions ([theory notes](theory.md) §255) |
| `sphere_chains` | Chains of equal spheres along an axis, their axes placed at random in the plane across them: the particles that a field aligned before the matrix set (magnetorheological elastomers cured in a field); one chain in a periodic box is a lattice of chains, cubic in a cube |
| `iterated_dead_leaves` | Dead leaves tessellations iterated (Jeulin 2021, §11.2.9, §14.2.4): the classes of a dead leaves tessellation, non-convex and not even connected, laid as the leaves of the next one, generation after generation; a mosaic of phases on the last tessellation, or a Boolean model of its classes as grains; leaves of generation 0 spheres of random radii or cubes of random sides turned about z (the polycrystalline salt of §11.2.8). The reduced covariogram of the grains of generation k, r_k = r / (2^k − r (2^k − 1)), gives the probability of two points in one class, the covariances of the mosaic and of the Boolean model; on a lattice (`morphogen.models.iterated_leaves`; [theory notes](theory.md) §292) |
| `composite_dead_leaves` | Composite dead leaves (Jeulin 2021, exercises 11.13.4 and 11.13.5): the boundaries of the classes of a dead leaves tessellation of spheres of random radii R dilated by a ball B(δ), the same random set as the dead leaves of composite spheres of radius R + δ whose cores of radius R − δ are the cells (phase 0) and whose shells are the boundaries (phase 1, connected at every volume fraction); the capacities of balls Q(B(r)) = E(R − δ − r)³₊ / E(R + δ + r)³ and of segments, the covariances of the two phases by (11.175) and the specific surface of the cells in closed form; `dilated_boundaries` turns any realization of dead leaves of spheres into its dilated boundaries (`morphogen.models.composite_leaves`; [theory notes](theory.md) §293) |
| `colour_dead_leaves` | Colour dead leaves whose intensities vary in time (Jeulin 2021, §11.4.1–11.4.3): the leaves of each phase, spheres of random radii, fall at a rate growing as a power t^a of the time, a point taking the phase of the first leaf over it (the germination in a melt, (11.34)) or of the last (the coverage, (11.33)); the points that no leaf covers stay liquid (the last phase). The two orders give one tessellation at constant rates and differ otherwise; the fractions (11.36)–(11.37) and the covariances of all the phases, the liquid included ((11.40), and its counterpart for the germination), by quadrature (`morphogen.models.colour_leaves`; [theory notes](theory.md) §294) |
| `dead_leaves_packing` | Random packings of the intact grains of the dead leaves (Jeulin 2021, §11.3): spheres falling on Poisson germs of space and time, kept when no sphere fallen before overlaps them; constant sizes (Matérn's hard-core process of type II, at most 1/8 of space) or sizes shrinking with time and an intensity growing with it (dense packings); the exact volume fraction, numbers and sizes of the grains by number and by volume, and pair correlation of their centres ([theory notes](theory.md) §247) |
| `sequential_cox_boolean` | Sequential Cox Boolean models (Jeulin 2021, §12.2): spheres of two kinds implanted one after the other, the first where the union of the grains (or an initial set) already is, the second outside it, at their own intensities and sizes: aggregates and chains, or repulsion; two variants mixed with a standard Boolean model; the book's first-order theory and a closure on pairs of points within a few per cent of the simulations ([theory notes](theory.md) §249) |

### Fibres and layers

| Model | Description |
|---|---|
| `boolean_cylinders` | Boolean model of finite fibres (cylinders or spherocylinders) of any law of the axes, with its exact covariance along any direction (Peyrega et al. 2009) and integral range; their sections meshed in the plane by their exact contours, flat caps, coatings and shells included |
| `poisson_fibers` | Infinite fibres on Poisson lines (Dirrenberger et al. 2014), isotropic or of any law of directions, with their exact covariance along any direction |
| `boolean_varieties` | Boolean models on Poisson varieties (Jeulin 2021, §6.13, §5.6): Poisson planes dilated by random balls (strata), Poisson lines (fibres; strips in the plane), balls on Poisson points of Poisson lines or planes, or of Poisson lines drawn in Poisson planes (grains aligned in rows, coplanar); the volume fraction, Choquet capacities of balls, specific surface, covariance of the strata and fibres, and the exponent of the variance in closed form (`morphogen.models.varieties`; [theory notes](theory.md) §250) |
| `curved_fibers` | Curved fibres: worm-like chains whose tangents decorrelate along the contour (nonwovens, entangled networks), circular arcs of distributed radii of curvature or helices (crimp); a Boolean model or fibres without overlap; hollow (lumens); their sections meshed in the plane by their exact contours |
| `layered_fibers` | Layers of fibres, the model of non-woven gas-diffusion layers (Thiedmann et al. 2008; Gaiselmann et al. 2012): independent layers one fibre diameter thick, each a Boolean model of horizontal fibres whose courses start at Poisson germs of the layer, straight or curved by three autoregressive processes (straight, left- and right-curved parts; the published fit to a carbon-fibre layer as default), in any of the three axes; plus sampling of long fibres, wrapped courses in periodic boxes; the fibre fraction, specific surface and length densities in closed form ([theory notes](theory.md) §241) |
| `hardcore_fibers` | Non-overlapping fibres (spherocylinders) by random sequential addition, isotropic, aligned or planar, with a minimal gap; hollow (lumens); their sections meshed in the plane by their exact contours |
| `random_walk_fibers` | Bending fibres without overlap at high volume fractions (Altendorf & Jeulin 2011): random walks whose steps follow a von Mises–Fisher law between the main direction of their fibre (isotropic, aligned, planar, Schladitz's beta law, or mixtures of laws, as the orthotropic glass fibres of the 2014 paper) and the previous step, packed by repulsions against springs on the segments and the joints after an initial placement of least overlap (Altendorf, Jeulin & Willot 2014), then drawn into contact by the contact forces of Keilmann, Redenbach & Willot (2026); their sections meshed in the plane by their exact contours |
| `long_fibers` | Long fibres along an axis, the unidirectional composites: their sections a random packing (to 0.8) or a hexagonal or square array with a disorder, the fibres parallel or misaligned by an RMS angle (waving together over correlation lengths along and across them, or each on its own), monodisperse or polydisperse; their sections meshed by their exact contours, the ply's stiffness, conductivities and expansion estimated from them (`homogenization.misaligned`) |
| `kidney_fibers` | Long parallel fibres of kidney-shaped section, the beans of the carbon fibres spun into a coagulating bath: a circular arc thickened on both sides, of a given ratio of its developed length to its thickness and turning by a given angle (a disc and a capsule among them), of the area of a disc of the radius (monodisperse or polydisperse), its direction uniform; packed without overlap up to 0.75 by a Monte Carlo of hard bodies on their exact distances; the area, the perimeter and the specific surface in closed form ([theory notes](theory.md) §384) |
| `cross_linked_fibers` | Entangled cross-linked fibres (Mezeix et al. 2009; Chatti et al. 2018, 2020): straight fibres, infinite on Poisson lines or finite, isotropic or in the Gaussian girdle of moulded fibres, bonded by cross-links (phase 2) at a fraction of their contacts, with the exact mean spacing of the contacts and cross-links |
| `delaunay_network` | Fibre networks on the edges of the periodic Delaunay triangulation of Poisson or hard-core points (Ban et al. 2016), in space or in a plane, cross-linked at every node (15.5 fibres per node in space, 6 in a plane), with the stiffness of their frame of beams |
| `random_laminate` | Layers of random thicknesses with holes through the thin layers (nanolayered films, Bironeau et al. 2016) |
| `woven_textile` | Woven composites: warp and weft tows of elliptic, lenticular or power-ellipse sections along crimped paths, 2D weaves (plain, twill, satin, basket) in plies and 3D weaves (orthogonal, layer-to-layer and through-thickness angle interlocks) of any binding depth, with or without stuffer warps; the variability of the tows along their paths (their centrelines, widths and thicknesses, as measured by tomography), periodic, correlated between neighbours; the tows a partition of their union, each segment with the orientation of its material for anisotropic tows, the tows from their fibres and matrix (composite cylinders), meshed from their exact geometry for the finite elements, each element turned with its tow; nominal fractions, crimps and thickness in closed form |
| `sandwich` | Multi-material sandwiches, armours against impacts and projectiles: plates (metals, ceramics, adhesives), square or hexagonal tiles with their joints, layers of any model (honeycombs, lattices, TPMS, foams) and fibrous media (nonwoven felts, chopped strand mats, 2D and 3D weaves) stacked along an axis, the phases of their materials shared; the share of each phase in the stack, and the closed forms of impacts on its layers ([below](#multi-material-sandwiches)) |
| `composite_laminate` | Multilayer composite laminates: plies of unidirectional composites, fabrics, mats, 3D weaves, metals, ceramics and foams (the catalog of `morphogen.laminates`, or plies given by their values) at their angles, repeated and mirrored, stacked along an axis as slabs of their phases; the classical lamination theory as their theory: thickness, mass per unit area, moduli, `A`, `B`, `D`, the share of each phase; their failure ply by ply, the choice of their plies by a genetic algorithm and filament-wound pressure vessels in [laminates.md](laminates.md) ([theory notes](theory.md) §229 to §231) |
| `strand` | Stranded structures: layers of helical wires about a straight core, laid Z or S, cross-lay (each layer on the envelope of the one below, its wires crossing those below at points) or equal lay (Seale and filler wires in the valleys of the layer below, touching two of its wires), closed side by side or at given radii and lay angles; periodic along the axis of a periodic domain (the lay lengths of each lay made whole numbers of their periods in the cell); the phases by layer or merged; the exact distances to the tubes of the wires; the mechanics of the cell of a strand, its wires beams in contact and friction (Durville), in the runs (`strand_mechanics`) and the interface (tab Cables) |
| `wire_rope` | Ropes of strands (wire ropes, cables of strands): `strands` strands of given layers laid in helices about a core strand (an independent wire rope core, the layers of another strand, or none), on the core or closed side by side, regular or Lang's lay; each wire along a nested helix, a helix about the axis of its strand in the Frenet frame of the helix of that axis; periodic along the axis (the lay of the rope and those of the layers of its strands); the phases of the layers of the core strand, then of the strands |
| `printed_beads` | The inside of parts built by material extrusion: beads of a width and a height, their section rounded, laid in layers along rasters turned from layer to layer (air gaps, overlaps, stagger) or along infill patterns (grid, triangles, trihexagon, cubic, octet, quarter cubic, gyroid) of a given density; the volume fraction of the lines and of the grid exactly; the solid of a toolpath or of a file of G-code by `printing.printed_solid` |
| `coextrusion` | Wires of accumulative drawing and bundling (Cu-Nb conductors): `elements` hexagonal elements (85) stacked and drawn `stages` times, `elements^stages` filaments in a hierarchy of channels (Cu-0 between the filaments, Cu-k between the bundles of stage k, the jacket), at the volume fractions of the phases and the diameter of the wire; co-cylindrical filaments (tubes about cores); a prism along the axis, or twisted stage by stage (`twist`: the lay lengths, the filaments along nested helices). Its multiscale homogenization (textured polycrystals, composite cylinders scale by scale, the size effects of the channels on conduction and strength, the proof stress) in the runs (`coextrusion`) |

### Tessellations and polycrystals

| Model | Description |
|---|---|
| `function_tessellation` | Random tessellations of random functions (Jeulin 2021, ch. 10): the zones of influence of the infimum of a Boolean random function, cones (Voronoi), cones raised by birth times (Johnson–Mehl) or paraboloids lowered by weights (Laguerre), in local metrics of random spheroids and with rough boundaries (radii modulated in random directions), the cells non-convex and possibly non-connected; a growth stopped at a level leaves thick boundaries of exact fraction; the probability of two points in the same cell (the integral over the flowers), and of any set of points in one class of a two-scale tessellation, a Monte Carlo estimate on local germs; the classes may be the catchment basins of the watershed of the function on the whole grid (§10.4.2), its segment erosions included ([theory notes](theory.md) §261) |
| `voronoi`, `laguerre` | Poisson–Voronoi and Laguerre tessellations (Poisson germs, germs of sphere packings — `packing_method: rsa`, `lubachevsky_stillinger` or `force_biased`, Redenbach's models of foams — stealthy hyperuniform germs: disordered but regular cells, or the germs of `germ_grain`: Gibbs, determinantal and Cox processes, §5.7–5.8), the exact statistics of their cells: polycrystals with random orientations, multiphase mosaics, grain-boundary phases |
| `poisson_mosaic` | Poisson mosaics (Matheron 1975): the cells of Poisson planes, Poisson polyhedra, each of a phase drawn independently, with walls of a phase along the planes; normals of any law (isotropic; in a plane: prisms of Poisson polygons), or planes normal to the axes (Poisson cuboids, columns, layers), periodic in a periodic box; the exact covariance (exponential, with or without walls), chords, specific surfaces, Euler characteristics, cells of 6 faces, 12 edges and 8 vertices, the number of cells of a box and its exact count, and the signed distances to the interfaces; the same functions in any dimension (`morphogen.models.poisson_mosaic`; [theory notes](theory.md) §227) |
| `stit_tessellation` | STIT tessellations (Nagel & Weiss 2005), the tessellations stable under iteration: a box divided at random times by random planes, each cell living an exponential time of rate the surface density times its mean width, until time 1 — the STIT of space seen through the box; normals of any law (isotropic; in a plane: prisms of a planar STIT), or the axes; each cell of a phase drawn independently (the STIT mosaic), walls of a phase along the faces (cracks); the cells kept as exact polyhedra: the closed forms shared with Poisson planes (Poisson polyhedra, the exponential covariance, the chords, the number of cells of a box) and those of the arrangement of its cells (Nagel & Weiss 2008: 14 neighbours and 24 nodes per cell, 6 nodes per cell in space), checked on its faces and nodes; started from the cells of a Poisson-Voronoi tessellation or the visible leaves of a dead leaves model, each class divided by its own STIT (Remark 7.2: the one-cell probability, the covariance, the intensity of cells), León et al.'s rule that keeps the cells at the boundary, and their edge-corrected cell statistics (`morphogen.models.stit`; [theory notes](theory.md) §256) |
| `stit_tree` | Random trees of the divisions of a STIT (Jeulin 2021, Remark 7.2): the cells of a STIT of the box are the nodes of a binary tree, its branches tubes from the node of each cell (its root the centre of the box, the others random points of their cells) to those of its two halves, tapering by generations; as many leaves as the STIT has cells, twice as many branches less two ([theory notes](theory.md) §273) |
| `hierarchical_mosaic` | Hierarchical mosaics (Jeulin 2021, §8.9.3): each cell of a tessellation (a STIT, Poisson planes) filled with its own realization of any model whose parameter is drawn for the cell; the covariance `p² + r1(h) (E_θ C_θ(h) − p²)` in closed form, `r1` the probability that two points share a cell ([theory notes](theory.md) §274) |
| `concrete` | Concrete of Poisson polyhedra (Jeulin 2021, §7.7): classes of aggregates, each of typical Poisson polyhedra of a chord intensity sieved by the radius of their largest inscribed ball, packed without overlap, the largest first; the granulometry of the book's fit by the opening size distributions of Poisson polyhedra (the corrected Eq. 7.35); packed by random addition or by the book's sequential absorption (each polyhedron moved to the contact of another) ([theory notes](theory.md) §275) |
| `cauwe_tessellation` | Cauwe tessellations (Cauwe 1973; Matheron 1971): Poisson planes doubled by parallel planes at random distances of any law, or mixed with single planes, the fragments of milled ores; as many cells as Poisson planes of the same surface density, but more short chords: the capacity of convex sets in closed form (Jeulin 2021, Theorem 7.5), the covariance of the mosaic, its lineal path functions and the law of its chords (`morphogen.models.cauwe`; [theory notes](theory.md) §257) |
| `geodesic_voronoi` | Zones of influence of Poisson germs for other distances: the Voronoi cells of the L^p metrics (p = 1: octahedra, ∞: cubes), geodesic tessellations of a medium of speeds of growth (the phases of another model) or of a Gaussian relief (to the catchment basins of the stochastic watershed), Johnson–Mehl germs born at random delays; the probability that two points share a cell from the geodesic flowers of Theorem 7.2, on the lattice of the distances; Laguerre cells of the power of a geodesic metric, exact on the lattice; a 98-neighbour stencil (lengths within 4.9 % of the Euclidean ones, against 12.8 %) (`morphogen.models.geodesic`; [theory notes](theory.md) §258); germs set off by a front that comes within their reach (`trigger`, `front`): the marks of the microcracks ahead of a fast crack, grains born ahead of a columnar front, and the speed that the front gains ([theory notes](theory.md) §438) |
| `superposed_tessellation` | Superpositions of independent tessellations (Jeulin 2021, §7.10.1): the intersections of the cells of Voronoi, Laguerre, Poisson planes, STIT, Cauwe or geodesic tessellations, each class of a phase drawn independently; the probability of a set in one class the product of those of the components: the covariance in closed form, Theorem 7.1 for Voronoi cells (Gilbert's flowers), and STITs or Poisson planes superposed giving the cells of Poisson planes of the summed surface densities (`morphogen.models.superposition`; [theory notes](theory.md) §259) |
| `seeded_laguerre` | Grains grown from ellipsoidal seeds (Hart & Rimoli 2020): seeds of laws of equivalent diameters and of ratios a/b and b/c, their axes at random or aligned with the box, broken down into the spheres of their medial surfaces and placed the largest first within an overlap tolerance; the grain of a seed is the union of the Laguerre cells of its spheres, elongated and turned as the seed, of two or more phases and of crystal orientations; the seeds of each phase of their own laws, amorphous phases merged into one region (a matrix, a glass; a void left out of the meshes); boxes and cubes, or rectangles and squares in the plane (`shape: box`); ellipses in the plane (`dimension: 2`: columnar grains); meshed grain by grain, and verified against their seeds on their exact cells (`exact_grains`, the figures and the tool *Grains and their seeds*; [theory notes](theory.md) §115–§118) |
| `nested_grains` | Grains with subgrains: the germs of a finer tessellation in each grain, the subgrains turned by small angles from the crystal of their grain (low-angle boundaries), laths along an axis of the crystal; or grains filled with another model turned with their crystals (lamellar colonies, precipitates) |
| `ebsd` | Measured polycrystals: windows of an orientation map (EBSD: `.ang` and `.ctf` files), its grains found from the disorientations of its points, each with its mean orientation |
| `laser_grains` | The grains of a metal printed by laser powder bed fusion: each track melts again what lies under its pool, and the liquid solidifies from the crystals at its border, whose tips grow fastest along `<100>` (Gandin & Rappaz 1997); the melt pool, the hatch, the layers and the angle of the tracks of each layer shape the grains and their texture; nuclei in the liquid, powder left unmelted ([theory notes](theory.md) §355); a second phase of its own growth law, the ferrite of austenitic steels, started by the nuclei (`second_growth`, `STEEL_316L`; §395); the melting history of a simulation of the pool in place of its shape (`grow`; §403) |

### Metallic alloys

| Model | Description |
|---|---|
| `precipitates` | Precipitates of a shape — spheres, spheroids, sharp or rounded cuboids, plates, rods, needles, lenses, the Platonic solids and other polyhedra — of a law of equivalent diameters (the law of Lifshitz, Slyozov and Wagner of coarsened precipitates) and of aspect ratios, turned at random, aligned with the crystal of the matrix, on the variants of a family of its planes or directions (θ' on {100}, T1 on {111}, β'' along <100>) or after a law of their axes; placed at random with an exact smallest gap between their surfaces, as a Boolean model, on a lattice with a disorder, in clusters, in rows or in bands; their specific surface, mean width, sections per unit area and mean free path in closed form ([below](#precipitates), [theory notes](theory.md) §176–177) |
| `superalloy` | The γ/γ' structure of nickel-based superalloys: rounded cuboids of γ' on the cubic array of the crystal of the matrix, at a volume fraction or a width of the γ channels, scattered in edge and position a smallest channel apart; rafted after creep into plates across the load (N-type) or rods along it (P-type); tertiary γ' in the channels; the fraction, the channel width and the specific surface in closed form ([below](#the-γγ-structure-of-superalloys), [theory notes](theory.md) §178) |
| `harmonic` | Harmonic structures: powder particles of a law of diameters (a Laguerre tessellation of packed spheres) whose shells of fine grains, of a thickness or a volume fraction, join into a network around cores of coarse grains, each core divided among grains of its own particle; crystal orientations per grain; the cores and the shells two phases with exact implicit functions ([below](#harmonic-structures), [theory notes](theory.md) §179) |
| `steel` | Steels in their prior austenite grains: polygonal ferrite, pearlite (colonies of lamellae of ferrite and cementite of a spacing and a fraction), lath martensite (packets on the close-packed planes of the austenite, blocks of pairs of Kurdjumov–Sachs or Nishiyama–Wassermann variants, sub-blocks, laths, films of retained austenite), upper and lower bainite (sheaves of laths, films or inclined carbides), retained austenite, allotriomorphs; every unit with its crystal ([below](#steels-titanium-alloys-and-widmanstätten-structures), [theory notes](theory.md) §180–181) |
| `titanium` | Titanium alloys in their prior β grains: lamellar colonies and basketweave of α lamellae of the Burgers variants with ribs of β and grain-boundary α, bimodal (primary α among transformed β), equiaxed (intergranular β), α' martensite, β; every unit with its crystal ([theory notes](theory.md) §182) |
| `widmanstatten` | Widmanstätten structures: plates on the habit planes of the variants of a relationship in their parent grains, as sideplates grown from the boundaries (Widmanstätten ferrite) or as the intersecting plates of a family (the octahedrites of iron meteorites), with allotriomorphs ([theory notes](theory.md) §183) |
| `defective_polycrystal` | Polycrystals with defects on their sites: pores and precipitates in the grains (any shape, on the variants of their grain, outside zones free of precipitates), on the boundaries (lenses of a dihedral angle along the normals of the faces), along the triple lines (needles) and at the quadruple points (spheres), without overlap; films and cracks on a fraction of the area of the boundaries, all or those across a direction ([theory notes](theory.md) §184) |
| `dendrites` | Microstructures of solidification: columnar dendrites (trunks at a primary spacing in columnar grains, secondary and tertiary arms along the ⟨100⟩ of their crystal at their spacings), equiaxed dendrites (six primary arms and their branches stopped at the boundaries of their grains), at a solid fraction, the interdendritic space a phase; the columnar cells of rapid solidification with their walls ([below](#dendrites-and-cells-of-solidification), [theory notes](theory.md) §185) |

### Cracked, interlocked and granular media

| Model | Description |
|---|---|
| `cracks` | Pre-cracked media: penny-shaped (oblate spheroids, elliptic or circular), disc or polygonal cracks of a law of diameters (a truncated power law over decades of sizes) and of normals (isotropic, sets of joints of Fisher's law, mixtures), at a crack density, an area per unit volume (P32) or a number, intersecting (a Poisson network) or apart; the clusters of their intersections and their percolation (wrapping around the periodic box), the mean number of intersections against the excluded volume, the moduli of the cracked solid for non-interacting cracks and by the self-consistent scheme of Budiansky and O'Connell ([below](#cracked-and-interlocked-media), [theory notes](theory.md) §186) |
| `interlocking` | Topologically interlocked layers: blocks whose faces over the edges of a square or hexagonal tiling are tilted in turn, so that each block is held by its neighbours (the tetrahedra, cubes and octahedra that interlock among them, whole or cut by the faces of the layer), layers of identical dodecahedra or icosahedra, translates of one another, or osteomorphic blocks in rows whose curved ends, convex and concave in turn, hold each block between its two neighbours; joints, stacked layers; their volumes, contacts, shares and the linear programs that show them held ([below](#cracked-and-interlocked-media), [theory notes](theory.md) §187) |
| `granular` | Discrete assemblies: packings of grains of a law of equivalent diameters and of a shape or a mixture of shapes — spheres, spheroids and ellipsoids, sharp or rounded cuboids, cylinders, plates, rods, lenses, the Platonic solids and other polyhedra, jacks (the knucklebones of the game: three orthogonal arms) and tetrapods — placed at random, packed densely by hard-particle Monte Carlo or on a lattice, turned at random or aligned; their exact volumes, contacts, mean coordination, fabric tensor and orientational order, the reference fractions of jammed and densest packings ([below](#granular-assemblies), [theory notes](theory.md) §188) |
| `layered_pores` | Flat pores whose size and direction change from the bottom to the top of each layer, as in the filaments of a printed concrete: ellipsoids laid without overlap in zones that repeat from layer to layer, each zone with its porosity, its law of diameters, its proportions and its law of directions ([below](#flat-pores-in-layers), [theory notes](theory.md) §489) |

### Random functions and reconstructions

| Model | Description |
|---|---|
| `gaussian_excursion` | Excursions of Gaussian random fields (bicontinuous porous media); three phases by two levels of one field or by the excursions of two independent fields (Jeulin 2021, §4.4, §9.11.3), every covariance and cross covariance a box of the bivariate normal law |
| `dead_leaves` | Dead leaves of spheres or spheroids: mosaics of non-convex grains, families of leaves of their own sizes, finite coverage over a background, of rank m (each point the m-th leaf over it, Jeulin 2021, §11.7), with their exact covariances (Jeulin 1997); of rank m in a finite fall (the points short of m leaves background), and Cox dead leaves whose fall is thinned by the phase of another model (`cox`, `contrast`, Jeulin 2021, §11.2.10) |
| `conditional_dead_leaves` | Conditional dead leaves (Jeulin 2021, §12.4–12.5): spheres of n colours whose germs fall on the uncovered points or on each colour at the intensities of a matrix, each point keeping the first colour over it (germination in a melt) or the last; the grains are the cells of a tessellation, the uncovered points a phase; the fractions and covariances of the phases by the book's first order and by a closure on pairs within 0.02 of the simulations; with `output: components`, the phases are the sets of colours over each point: the overlapping components of the multi-component sequential Cox Boolean model (Jeulin 2021, §12.2.6) ([theory notes](theory.md) §249) |
| `transparent_dead_leaves` | Excursions of the random function of transparent leaves (Galerne & Gousseau 2012), with its exact covariance |
| `boolean_function` | Boolean random functions (Jeulin 2021, ch. 9): the supremum, or the infimum, of primary functions (cones and powers, spheres, cylinders, Gaussians) of random radii and heights on Poisson points, lines or planes; its levels cut the phases, each a Boolean model of the sections of the primary functions; the exact univariate and bivariate laws, the law of the supremum over a ball, the covariances of the excursions ([theory notes](theory.md) §260) |
| `dead_leaves_function` | Dead leaves random functions (Jeulin 2021, §11.5): the last primary function to fall at each point, over a complete or a finite coverage, perfectly simulated backwards; the exact univariate and bivariate laws, the infimum over a ball and the density of summits ([theory notes](theory.md) §260) |
| `alternate_function` | Sequential alternate random functions (Jeulin 2021, ch. 13): bumps deposited and pits dug alternately, the last to fall leaving its trace, perfectly simulated by composing their clamps backwards; the exact univariate and bivariate laws ([theory notes](theory.md) §260) |
| `coupled_alternate` | Coupled sequential alternate random functions (Jeulin 2021, §13.2.2): two functions driven by the same deposits and pits, their roles exchanged (13.7), from the initial values ∓∞ after a finite coverage; the phases the levels of either, of their supremum or of their infimum; the laws (13.9) of both exact; Proposition 13.2 (their supremum a Boolean random function) does not hold, with a counterexample and the law it claims (`morphogen.models.coupled_functions`; [theory notes](theory.md) §284) |
| `dilution_function` | Dilution random functions (Jeulin 2021, ch. 15): the sum of primary functions (shot noise, Laplacians of Gaussians), and the random tokens, the number N of grains over each point, its levels the sets {N ≥ m}; the mean and covariance, the Poisson law of N and its bivariate law, the probability that a ball lies in {N ≥ m} ([theory notes](theory.md) §260) |
| `multivariate_function` | Multivariate random functions (Jeulin 2021, §9.14, §11.6, §13.5, §15.2): germs carrying a primary function of every component about the same centre (a common support, or supports of their own, §11.6.2–11.6.4, a height of each component) and germs of single functions; each component the supremum (Boolean), the last to fall (dead leaves), the sum (dilution) of its functions, or deposits and pits alternately (multivariate sequential alternate functions, (13.28)–(13.30)); the phases the combinations of the levels of the components (`bits`) or the first component above its level (`priority`); the joint law at a point and the cross bivariate laws or covariances exact, no negative correlation between Boolean components (`morphogen.models.multivariate_functions`; [theory notes](theory.md) §266, §282) |
| `hybrid_tokens` | Hybrid tokens of spheres and cylinders (Jeulin 2021, exercise 15.12.3): Poisson spheres and vertical Poisson cylinders of value 1; the points under one sphere and no cylinder, and under one cylinder and no sphere, as phases; their fractions and covariances exact (the book's answer leaves out one token over both points) (`morphogen.models.multivariate_functions`; [theory notes](theory.md) §266) |
| `cox_function` | Cox random functions (Jeulin 2021, §9.12, exercise 15.12.2): a Boolean, dilution or dead leaves function (a finite coverage) whose germs are Poisson of its intensity in the phase 1 of another model (the aggregates) and of a fraction of it outside, the primary functions whole: two-scale functions; their law for functions small beside the aggregates, the exact mean and the variance of a dilution function (`morphogen.models.cox_functions`; [theory notes](theory.md) §267) |
| `hierarchical_function` | Hierarchical Boolean random function (Jeulin 2021, exercise 9.15.2): the classes of a Poisson-Voronoi tessellation, each holding a Boolean function of its own random intensity restricted to it; its law `Φ(E m(r(z)))` and bivariate law exact, `Φ` the Laplace transform of the intensities (`morphogen.models.cox_functions`; [theory notes](theory.md) §267) |
| `markov_jump_function` | Sequential random functions with Markovian jumps (Jeulin 2021, §11.10): independent Gaussian fields falling one after another, each defining the points where it exceeds its level and that no field before it defined, each point keeping that first value; its law `P(Y > z) / p_0`, its bivariate law and the probability that two points share an event exact (`morphogen.models.markov_jump`; [theory notes](theory.md) §267) |
| `restricted_function` | Random functions of a stationary random function restricted to random balls (Jeulin 2021, §14.2.7): independent random-phase fields of a few cosines on Poisson balls, their supremum over a floor (Boolean) or the first over each point (dead leaves); their law and bivariate law exact (`morphogen.models.restricted_functions`; [theory notes](theory.md) §267) |
| `mosaic_function` | Mosaic random functions (Jeulin 2021, §8.2–8.5): the cells of Poisson planes (isotropic, or normal to the axes and periodic in a periodic box), each of a value drawn independently from a law, and the sums of independent Poisson mosaics, their levels as phases; the law at a point, the bivariate laws (8.11)–(8.12), the central covariance (8.14), (8.26), the third-order correlation (8.19), (8.27) and the laws of the supremum and the infimum along a segment (8.28)–(8.29) exact (`morphogen.models.mosaic_functions`; [theory notes](theory.md) §281) |
| `sequential_cox_function` | Sequential Cox Boolean random functions (Jeulin 2021, §12.3, Definition 12.5): the supremum of primary functions (cones, spheres, ...) on the grains of a sequential Cox Boolean model (two kinds of spheres falling inside or outside the union of those already there), a law of heights of each kind, their levels the phases; the book's first order (12.32), and the closure on pairs of the sequential Cox Boolean model carried to the sections (`morphogen.models.sequential_functions`; [theory notes](theory.md) §283) |
| `cox_mosaic_function` | Multi-component sequential Cox mosaic random functions (Jeulin 2021, §12.3.4–12.3.5, Definition 12.6): spheres of up to four kinds carrying cylinders of increasing values, implanted one after the other, each germ kept at the rate that the value of the function at its place sets for its kind: a random mosaic of the values whose phases steer their own growth; the first-order evolution (12.40)–(12.41) and the closed form of the germs falling outside the grains (p. 450) (`morphogen.models.sequential_functions`; [theory notes](theory.md) §283) |
| `sheet_indentation` | A sheet indented by Poisson impacts (Jeulin 2021, exercise 15.12.4): a dilution random function (the sum) of primary functions of zero integral, the difference of two Gaussians or a Mexican hat, a crater and its rim; its covariance `θ a² R² g(h/R)` in closed form, its integral range zero (a hole effect), its cumulants exact; the sheet the points under its height (`morphogen.models.sheets`; [theory notes](theory.md) §285) |
| `roughness_transfer` | The roughness transfer of a rolling mill (Jeulin 2021, §9.10.2): the peaks of a rough cylinder, caps of random heights and radii on Poisson points (a Boolean random function), imprint a sheet increment by increment, the metal pushed into rims `B(r) = k r exp(-β r²)` about each print that the next increment meets; the volume kept, the law of the heights of the cylinder and the contact fraction of a print without rims exact (`morphogen.models.sheets`; [theory notes](theory.md) §285) |
| `reconstruction` | Stochastic reconstruction (Yeong & Torquato 1998): a lattice annealed to the two-point probability and lineal-path function of a Debye medium, a model or an image; or (`method: gradient`, after Seibert et al. 2022) its cells relaxed and descended to the two-point probability at every lag, from the closed forms of a model or from an image, a volume from a planar section (§114) |
| `image` | The microstructure of an image — a tomography, a stack of sections, a section — segmented into its phases (Otsu's thresholds, or its own phases) and described by implicit functions at any point (the iso-surfaces of its interpolated grey levels), in windows at its origin or drawn at random for each realization; a tomography of a particulate composite comes with morphoGen ([theory notes](theory.md) §107) |

### Lattices, foams and TPMS

| Model | Description |
|---|---|
| `tpms` | Ten surfaces: gyroid, Schwarz P and D, Neovius, Schoen's I-WP and F-RD, Fischer–Koch S, the lidinoid, split P and I2-Y; the network on either side of the surface or the sheet, at a level, a volume fraction or a profile of the fraction along an axis (graded TPMS, [theory notes](theory.md) §140) |
| `tpms_layers` | Layers of a TPMS for composites of several materials: the bands of the levels of a surface (the sheet, then the layers on both of its sides) or of a network, at given volume fractions, whose closed bodies tile the box ([theory notes](theory.md) §145) |
| `spinodoid` | Spinodoids (Kumar et al. 2020): the level of a sum of waves of one wavelength in random directions, isotropic or within cones about the axes (lamellar, columnar, cubic), network, sheet or the other network, at a fraction or graded; periodic in periodic boxes; their specific surface by Rice's formula ([theory notes](theory.md) §141) |
| `strut_lattice` | Cubic, BCC, FCC, octet, Kelvin, diamond, pyrochlore, octahedral, rhombic dodecahedral, fluorite, truncated cube, isotruss and Weaire–Phelan lattices, or cells of one's own struts, with solid or hollow struts; cells of one size or of three (§411); reinforced along an axis (bcc-z, fcc-z), curved struts ([theory notes](theory.md) §144); nodes rounded by fillets (§349); rotated and functionally graded lattices (non-periodic samples); their sections meshed in the plane by their exact contours |
| `plate_lattice` | Plate lattices: closed cells walled by plates on the closest-packed planes of the cubic lattices, the {100} (`cubic`), {110} (`bcc`) and {111} (`fcc`, the octet plates) planes and their mixtures (Berger et al. 2017; Tancogne-Dejean et al. 2018), of a thickness or an exact relative density, in the ratio of an isotropic stiffness at low density (`isotropic`, which reaches the Hashin–Shtrikman bounds); turned, shifted and graded; the exact density and specific surface, the stiffness of the membranes at low density, exact meshes of their convex pieces ([below](#plate-lattices)) |
| `random_lattice` | Strut lattices with missing struts and displaced nodes, with their rigidity (Maxwell–Calladine); their sections meshed in the plane by their exact contours |
| `hierarchical_lattice` | Hierarchical lattices of (hollow) tubes: frames of generation G of regular octahedra (Rayneau-Kirkhope, Mao & Farr 2012); their sections meshed in the plane by their exact contours |
| `fractal_sponge` | Menger sponge, Vicsek fractal, Cantor dust and any iterated function system on a cubic grid |
| `open_foam` | Open-cell foams and trabecular bone: struts on the edges of relaxed, elongated Voronoi cells, at a given relative density, with their framework and the stiffness of its frame of beams |
| `level_set_foam` | Open- or closed-cell foams as level sets of the distance fields of packed aligned ellipsoids: Plateau-border struts of controlled curvature thickening towards the nodes, at a given thickness or solid fraction (Degdeg & Dirrenberger); `calibrate_seeds` fits the seeds to measured section radii |
| `scale_rich_network` | Scale-rich networks (Both et al. 2026): ligaments of thicknesses `lambda_0 t^-alpha` grown one after another from points of the voids until they meet, extruded prisms; their thicknesses, lengths and degrees span orders of magnitude (power-law tails `1 + 1/alpha`, 3 and 3); the relative density in closed form (mean field) or solved on each realization, the jamming threshold; uniform, aligned or polarized ligaments, gradients of nucleation, a frame for periodic cells; in 3D (`dimension: 3`), plates that split convex voids into closed cells (areas and degrees of tails 5/2, the density and the jamming threshold in closed form) or beams grown until they touch (open cells, a mean-field density) |

### Aperiodic tilings

| Model | Description |
|---|---|
| `aperiodic_tiling` | Struts along the edges of aperiodic tilings: the thick and thin rhombi of Penrose (de Bruijn's pentagrid), the squares and rhombi of Ammann–Beenker, the golden rhombohedra of the icosahedral tiling (Ammann, Kramer & Neri), the triangles of the pinwheel tiling (Conway & Radin), in all orientations, and the aperiodic monotiles, hats and spectres (Smith, Myers, Kaplan & Goodman-Strauss 2024); windows of the infinite tilings placed uniformly in them (stationary), or the periodic approximants of the quasi-periodic ones for periodic boxes; planar networks, or layers of prisms; the closed forms of the tiles and struts per unit area or volume, the stiffness of the frames of the approximants ([below](#struts-on-aperiodic-tilings)) |

### Auxetic structures

| Model | Description |
|---|---|
| `auxetic_lattice` | Auxetic lattices with the parameter of their mechanism: re-entrant honeycombs (the angle of their ribs; the flexure, hinging and stretching of Masters and Evans), double arrowheads, four-, six- and three-pointed stars joined at their re-entrant vertices, the missing rib lattice, the chiral lattices of rings and tangent ligaments (tetra-, hexa- and trichiral, anti-tetra- and anti-trichiral; the wrap of the ligaments on the turning nodes), and in space the re-entrant lattice of bow-ties in two planes, the double arrowhead and a chiral cubic lattice; the kinematic Poisson's ratios of their mechanisms, the closed forms of their moduli, their frames of beams ([below](#auxetic-structures), [theory notes](theory.md) §192) |
| `rotating_units` | Rigid squares, rectangles, rhombi or triangles joined at their vertices by hinges, along their opening angle: their kinematic Poisson's ratios (-1 for squares and triangles), the moduli of their hinges, their frames of rigid units and necks ([below](#auxetic-structures), [theory notes](theory.md) §193) |
| `perforated_auxetic` | Sheets cut by orthogonal slits or perforated by alternating ellipses or peanuts, at a porosity and an elongation, and cubes cut by orthogonal slots; their exact porosity and their limit of thin ligaments, the rotating squares ([below](#auxetic-structures), [theory notes](theory.md) §193) |
| `pixelated_cell` | Cells of square pixels: a quadrant of `n × n` pixels, solid or void, and its mirror images; the quadrants that make a cell in one piece are listed completely (37 of 3 × 3 pixels, 1,663 of 4 × 4, 292,908 of 5 × 5) and their moduli computed all at once ([below](#pixelated-cells), [theory notes](theory.md) §420) |
| `kirigami` | Sheets cut by a pattern written in one line, the line notation of kirigami (KiriSMILES, Hanakata 2026): slits, polyline cuts and cracks, holes and solids (polygons, ellipses, strips), free or on the lattice of a motif, as a prism of the material (the slits as slots of the kerf of the tool, `cut_width`); its exact share of material and its implicit function; the checks, meshes, plates, shells and cut files of the sheet in [kirigami.md](kirigami.md) ([below](#auxetic-structures), [theory notes](theory.md) §213 to §217) |
| `archimedean_kirigami` | Kirigami of the eleven Archimedean tilings (Avanzini & Mizzi 2026): at each vertex, slits along its edges turned by the same angle, the two slits of each edge parallel with a ligament between them; the cell of the paper's Table 1 set by the edge, the width of the cuts, the ligament and the neck at the free end of each slit; the exact porosity, the lengths of the slits, the slenderness of the ligaments and the conditions of the paper; the cell as a prism of the material, the finite sheet with its cut files, and its moduli by finite elements ([kirigami.md](kirigami.md) §9, [theory notes](theory.md) §228) |

### Automata and growth

| Model | Description |
|---|---|
| `cellular_automaton` | Two-phase structures grown by a cellular automaton from noise: annealing (bicontinuous), majority, conserved volume fraction, any `B/S` rule; on squares or cubes, triangles, hexagons, Penrose rhombi, Ammann–Beenker tiles, prisms, BCC or FCC cells, golden rhombohedra (quasi-periodic tilings in periodic boxes: their periodic approximants) |
| `activator_inhibitor` | Turing patterns of Young's activator–inhibitor automaton (spots, stripes, labyrinths) |
| `reaction_diffusion` | Gray–Scott reaction–diffusion patterns (spots, worms, labyrinths, holes), on the grid or the cells of any tiling; or the reaction–diffusion systems of Jeulin (2021, §16.4) on square lattices (`kinetics`): Schlögl's bistable kinetics, the Brusselator and Maginu's Turing structures, the complex Ginzburg–Landau equation and its propeller and membrane variants, with their homogeneous states and the Turing condition and wavelength of their dispersion relations (`morphogen.automata.kinetics`; [theory notes](theory.md) §254) |
| `lattice_gas` | Planar structures of lattice gases (Jeulin 2021, §16.5.5–16.5.6; Decker & Jeulin 1997): particles of unit speed on a hexagonal lattice, at most one per velocity (six and rest), propagated and redistributed by collisions keeping the mass and momentum of each node; the Schlögl reaction of creation and annihilation (the nodes settle at 0 or 6 particles), the reactive decomposition of several species, the aggregation of a suspension on a seed by the rules A, B and C, with its variants (disintegration, continuous germination, deposition under a vertical force on a cold plate, multiphase aggregates of affinities `p_ij`, scatterers), or the coating of a substrate by droplets of an immiscible gas (`morphogen.models.lattice_gas`, `morphogen.automata.lattice_gas`; [theory notes](theory.md) §269) |
| `nucleation_growth` | Nucleation and growth of grains (JMAK kinetics): Voronoi or Johnson–Mehl polycrystals, partially crystallized structures, faceted grains, Potts coarsening |
| `aggregation` | Diffusion-limited, Eden and ballistic aggregates: fractal clusters and deposits |
| `tile_assembly` | Compatible assemblies of building blocks: polarized blocks (combinatorial metamaterials), pipe networks |
| `patchy_tiles` | Square tiles of 3 x 3 beads with patches at some of their twelve edge sites, self-assembled by Langevin dynamics of rigid bodies as the temperature falls (Lin et al. 2026): DNA-origami superlattices; the paper's schedule or a shorter one, the 1043 designs counted up to rotations (`morphogen.design.patches`; [theory notes](theory.md) §299) |
| `branching` | Vascular trees, roots and corals grown by space colonization, radii by Murray's law |
| `random_tree` | Random trees of a binary branching process (Galton–Watson; Markov with exponential lengths) embedded in space by random walks (normal, directed along z, isotropic), as tubes tapering by generations (Jeulin 2021, §5.9); the generations, extinction and size of the trees and the laws of the distances between nodes in closed form (`morphogen.models.random_tree`; [theory notes](theory.md) §252) |
| `spinodal` | Spinodal decomposition by the Cahn–Hilliard equation (spectral, semi-implicit): bicontinuous or droplet patterns of two phases at a fraction of the lever rule and an age of their coarsening (as `t^(1/3)`), the wavelength of the early decomposition as the unit of length (§113) |

### Bio-inspired structures

| Model | Description |
|---|---|
| `nacre` | Brick-and-mortar stacks of mineral tablets, polygonal or staggered bricks |
| `bouligand` | Twisted plywoods of fibres (arthropod cuticles, fish scales), periodic fibre families |
| `honeycomb` | Prismatic cells: hexagonal, square or random honeycombs; softwood with radial files, growth rings and rays; the honeycombs and wood without rays meshed exactly in their plane, their lumens polygons |
| `osteons` | Haversian bone: osteons with canals and cement lines, remodelled one after another (dead leaves) |
| `tissue_growth` | Bone tissue grown into the pores of a scaffold at a rate proportional to the curvature of its surface where it is concave (Rumpler et al., Bidan et al.): built-in channels of circular, square, triangular, hexagonal or cross-shaped section, spherical cavities, or the pores of any model (honeycombs, TPMS, lattices, osteon canals); the age of the tissue kept, to grade its properties |
| `bone_remodelling` | Trabecular bone shaped by its remodelling (Weinkamer et al., Dunlop et al., Hartmann et al.): packets of bone exchanged at random at the surface of a lattice of bone and marrow, resorbed at random and deposited with a probability set by the mechanical stimulus of their bone neighbours (the linear, step, Frost and linear 2 rules of Dunlop et al. 2009), the strains by the FFT solver under a macroscopic stress; from a dense block, a column or any model; the age and the calcium content of each packet (the BMDD), the history of BV/TV, BS/TV and the remodelling events; the closed forms of the steady state and of a renewal at random |
| `prismatic_layer` | The prismatic layer of mollusc shells (*Pinna nobilis*): calcite prisms in organic walls whose sections normal to the growth axis coarsen as a two-dimensional polycrystal under normal grain growth (threshold dynamics, the interfaces finer than the cells), the height playing the role of time: the mean area grows linearly with the height at a given rate, the smaller prisms lose their sides, taper and end, the distribution of the radius over its mean stays the same; each prism labelled, a crystal of calcite about the growth axis (Bayerlein et al. 2014) |
| `wood_cells` | Wood cells along the grain, tracheids in radial files or hexagonal fibres, whose double walls are a compound middle lamella and the S1, S2, S3 layers of each cell wound at their microfibril angles: a label per layer of each face of each cell, its orientation turning a transversely isotropic layer along its fibrils (right-handed helices, mirrored across each wall); growth rings, bands of ray cells, vessels; exact layer fractions and the axial modulus of the walls in closed form |
| `tesserae` | Tessellated cartilage of sharks and rays: a mat of mineralized tiles (regular hexagons, squares or triangles, Voronoi or Laguerre cells) joined by fibrous joints, each joint a label whose fibres run normal to its edge, over a cartilage core and under the perichondrium; the area fractions and the modified rule of mixtures of Jayasankar et al. (2017) |
| `suture` | Sutures of the turtle shell and the skull: bony plates joined along an interdigitated waveform (zigzag, trapezoid, sine, jigsaw, self-similar teeth) by a seam of collagen, inclined through the plates, the bone graded beside it; the locking of the teeth (Krauss et al. 2009) and two closed forms of the compliance of thin seams |
| `staggered_composite` | Staggered tablets or platelets in a thin compliant matrix, the tension-shear chain of nacre and of the mineralized collagen fibril: running bond, columnar, stepped (the Hodge-Petruska array of collagen) and sheet arrangements with the positional disorder of Abid et al. (2018), end gaps of matrix or of a filler phase, in 2D or in 3D; the exact fractions, the statistics of each realization, its shear-lag modulus (a network of one degree of freedom per tablet, elastic or beyond the yield of its interfaces) and the closed forms of Abid et al. and of Jäger and Fratzl |
| `crossed_lamellar` | Crossed-lamellar structure of mollusc shells: macrolayers 0/90 through the thickness of the shell (the 0/90/0 of the conch), first-order lamellae of random thicknesses with wavy boundaries, laths (second-order lamellae) dipping by +/- the dip in turn from one lamella to the next, organic matter between the lamellae and between the laths; the frame of each lath for anisotropic crystals, the exact fractions, the statistics of each realization and its stiffness as a laminate of laminates |
| `tubules` | Aligned tubules in an intertubular matrix, the hoof wall, horn and dentin: elliptical tubules placed without overlap (random sequential addition), with a fraction graded across the section, each a lumen in a wall of concentric lamellae whose filaments wind in helices; the frame of each sector of each lamella for anisotropic keratin, the exact fractions, the rule of mixtures along the tubules and the nested composite cylinders across them, the short-fibre modulus of Kitchener and Vincent |
| `foam_core_tube` | Foam-core tubes, the porcupine quills, the rachis of feathers and the toucan beak: a cortex of layers of fibres (around the tube, along it or in helices), circular or a rounded rectangle, around a foam of cells closed in the section that grow towards the centre (the Laguerre cells of a random sequential addition), with radial stiffeners; the frame of each sector of each layer for anisotropic keratin, the exact fractions and section moments, the rule of mixtures along the tube, the local buckling of Eq. 9 of Wang et al. and of Karam and Gibson with the foam, the closed-cell foams of Gibson and Ashby |
| `swelling_honeycomb` | Swelling honeycombs, the hygroscopic keels of ice plant seed capsules and the pressurized or swelling honeycombs they inspired: the hexagonal cells of Gibson and Ashby (re-entrant cells, diamond cells), their walls lined or filled by a swelling layer, the height of the cells graded across the section; the exact fractions, the moduli of Gibson and Ashby and the anisotropy of Harrington et al., the cyclic polygons that end the inflation of cells with inextensible walls, the eigenstrains of the Born lattice and the Laplace law of Guiducci et al., Levin's relation of the swelling of filled cells |
| `stereom` | Stereom, the porous calcite skeleton of echinoderms: layers of Primitive-like, Diamond-like and disordered networks stacked across a plate and merging into one connected solid (Jessop et al. 2024), each a nodal network on an oriented lattice displaced by a smooth random field; the solid fraction exact at every height, across the transitions and in graded layers; the correlation and the long-range order of the displaced lattice in closed form; set against the 24 samples and the scan of a sea urchin plate (`validation.sea_urchin`; [theory notes](theory.md) §402) |

### Food microstructures

| Model | Description |
|---|---|
| `coffee_bed` | Ground coffee tamped in the basket of an espresso machine: irregular coarse grains and fines of a bimodal law of sizes (the modes of espresso grinds), packed to the solid fraction of Kawakita's law at the tamping pressure, the fines graded towards the outlet, the grains swollen by water; the fractions, the profile of the fines and the specific surface, and the percolation of water through the puck: connected pores, the permeability by the lattice Boltzmann method against Kozeny and Carman, the localization of the flow, Darcy's flow rate under 9 bar, the extraction of the solubles ([below](#espresso-puck), [theory notes](theory.md) §195) |
| `wheat_endosperm` | The starchy endosperm of wheat: lenticular A-type and near-spherical B-type starch granules of their laws and shares, packed inside the cells of a tessellation walled by thin cell walls, in a protein matrix, vitreous or mealy (air spaces between the granules, granules debonded from the matrix); the fractions, the share of B-type granules by number and the specific surface in closed form, the stiffness by FFT ([below](#wheat-endosperm), [theory notes](theory.md) §196) |
| `chocolate` | Chocolate: sugar crystals, non-fat cocoa and milk solids in cocoa butter at the volume fractions of a recipe (dark, milk, white, or mass fractions and densities), the particles the Laguerre cells of a random packing shrunk about their germs at the exact fraction of each kind, and the bubbles of aerated chocolates |
| `chocolate_bar` | A chocolate bar: a tablet of squares separated by V-grooves of a depth, opening angle and root radius, filled with a chocolate or any model; its section across the grooves snaps in three- or four-point bending by the phase-field cohesive zone model, against the net section and the groove taken as a crack |
| `fruit_tissue` | The parenchyma of apple and pear: polyhedral cells elongated along the radial axis, thin walls, air channels along their edges (rounded cells: Plateau borders) and cavities of whole cells at a porosity, groups of stone cells with thick lignified walls |
| `coconut_endocarp` | The coconut shell: stone cells elongated along the meridians, thick walls, small lumens joined by pit canals, crossed by hollow vascular bundles lined by a sheath of fibres |

### Combinations and nested models

| Model | Description |
|---|---|
| `combination` | Union, intersection, difference and complement of models; inclusions in a matrix, e.g. a polycrystal; nested models (each fills the phase 1 of the previous one); the unions of unions of spheres and segments, and their differences where those removed lie within the first, meshed in the plane by their exact contours |
| `hybrid` | Two models blended across a plane, a cylinder or a sphere (multi-morphology architectures, Yang et al. 2014): a gyroid into a Schwarz P, a strut lattice at the core of a TPMS; any two models with implicit functions, bounded before they are blended ([theory notes](theory.md) §142) |
| `part` | A part ready to print: any two-phase model filling a box, a cylinder, a tube, a sphere or a closed surface read from a file (STL, OBJ, PLY), with a shell along its boundary, the skins of a sandwich and the supports of a beam; TPMS whose cells wrap around the axis of a tube (`cells_around`) ([theory notes](theory.md) §143) |
| `cox_spheres` | Spheres clustered in the phase 1 of another model: Cox models of nanocomposites (particles in aggregates), hard-core or not |
| `coating` | A coating (interphase) around the phase 1 of any model, or a shell inside it: hollow spheres, fibres and struts, core–shell particles |
| `hierarchy` | Models nested in the phases of others at any number of scales, four or five deep: lattices whose struts are lattices, porous walls, fibres of fibrils, grains of lamellae; each level any model, in the frame of the members or grains of the level above; homogenized level by level |
| `graded` | A model of the registry whose number varies across the domain, the functional gradients of biological materials (Liu et al. 2017): linear, power, exponential, stepwise and sigmoidal profiles along an axis or along the radius, each slab or ring a realization of the model at its value, the bands sharing their germs, cells and fields or drawn each on its own; the phases, labels and implicit functions of the bands glued where a phase crosses their faces, the fractions of the bands and the flexural rigidity of radially graded sections (the palm stem, 2^(n+1)/(n+2)) |
| `accumulative_stacking` | The three-dimensional counterpart of the bundling of wires: `stack^3` elements (a ball or a cube of the particle phase in a cube of the matrix) stacked `stages` times, `stack^(3 stages)` particles in a hierarchy of walls (W-0 between the particles, W-k between the stacks of stage k, the can), the sizes from the volume fractions; without a can a periodic sample |

### Shapes of Microgen

[Microgen](https://github.com/3MAH/microgen), developed by the 3MAH team, generates and
meshes microstructures from implicit fields. morphoGen calls it, installed apart (`pip install --pre microgen`), and
copies none of it: its shapes are built and evaluated by Microgen, then voxelized, meshed,
measured and homogenized by morphoGen like its own models
([Other codes](interop.md#libraries-and-programs)). Cite Microgen when you use them
([Citing](citing.md)).

| Model | Description |
|---|---|
| `microgen` | A shape of Microgen that has a field: the TPMS sheets and skeletons of its many surfaces, its spinodoids and primitives |

## Anisotropy

Point processes, tessellations, Gaussian fields, dead leaves, growths and lattices take the
same field `anisotropy: {stretch: [1, 1, 2], euler: [0, 0, 0]}` (or `[1, 1, 2]`): the
realization of the isotropic model mapped by stretches along turned principal axes,
preserving volumes (aligned ellipsoids, elongated cells and grains, anisotropic
covariances); periodic boxes take principal axes along their axes, the Gaussian field any.

## Monodisperse or polydisperse

Every size of the objects of a model is a number (one size) or a distribution (a size per
fibre, strut, sphere, cell or layer: uniform, lognormal, gamma, truncated normal, discrete,
or the radius of a sphere of a law of volumes, `{type: radius_of_volume, volume: {...}}`,
as in Redenbach's foams), the
closed forms of the models taking the moments of the laws; where a volume fraction sets
the size, a law keeps its shape and its scale is solved on each realization.

## Automata and growth

The models `cellular_automaton`, `activator_inhibitor`, `reaction_diffusion`,
`nucleation_growth` and `aggregation` grow their structures on a lattice with the
automata of `morphogen.automata`, which also run on their own:

* Von Neumann, Moore, edge and Euclidean neighbourhoods in 2D and 3D; Life-like
  `B/S` rules, majority, Vichniac's annealing rule, majority at constant volume
  fraction, probabilistic rules, activator–inhibitor rules; synchronous,
  asynchronous and sequential updates.
* Gray–Scott reaction–diffusion, on the grid or on any tiling (finite-volume
  Laplacians).
* Automata on other lattices than the square grid: triangles, hexagons, Penrose
  rhombi (de Bruijn's pentagrid; quasi-periodic), Ammann–Beenker squares and rhombi
  (octagonal, quasi-periodic), the prisms stacking them in 3D, truncated octahedra
  (BCC), rhombic dodecahedra (FCC) and the golden rhombohedra of the icosahedral
  quasi-periodic tiling, rasterized to images cell by cell (`lattice: hexagonal`);
  the periodic approximants of the quasi-periodic tilings for periodic boxes (the same
  tiles in a rectangle or a cube: `approximant: 4`; the cubic approximants 1/1, 2/1,
  3/2... of the icosahedral tiling).
* Nucleation and growth by an event-driven automaton with exact (or faceted,
  oriented) growth fronts, checked against the Avrami law; normal grain growth by
  the Monte Carlo Potts model; diffusion-limited, Eden and ballistic aggregation.
* Lattice structures are exact on their lattice and smooth elsewhere (a level set
  for conforming meshes); non-periodic domains are cut from larger periodic
  simulations, so that their structures do not wrap around. Their formation can be
  watched step by step.

```python
import numpy as np
import morphogen as mg
from morphogen import automata
from morphogen.models import CellularAutomatonModel, NucleationGrowthModel

# an automaton on its own: Vichniac's annealing rule coarsens noise into a
# bicontinuous structure
rng = np.random.default_rng(1)
run = automata.CellularAutomaton("anneal", neighbourhood="moore").run(
    automata.random_state((64, 64, 64), 0.5, rng), steps=30, rng=rng
)
print(run.history["interface"][-1])  # interface density

# as a model: any domain, periodic or not, smooth interfaces off the lattice
micro = CellularAutomatonModel(rule="anneal", steps=30, cell_size=0.5).generate(
    mg.Domain.cube(20.0), seed=1
)

# a partially crystallized structure, and its kinetics against the Avrami law
model = NucleationGrowthModel(nucleation="continuous", nucleation_rate=1e-3, time=6.0)
grains = model.generate(mg.Domain.cube(40.0), seed=2)
print(grains.voxelize().data.mean(), model.theory()["transformed_fraction"])
frames = model.evolution(mg.Domain.cube(40.0), seed=2, frames=20)  # formation
```

## Combinations, nested and bio-inspired models

Models take models as parameters: particles clustered in the aggregates of another model,
coatings and shells around its phase, frames of tubes, fractal sponges. The structures of
biology are models like the others:

```python
# carbon black in rubber: particles in aggregates (a Cox model), with a bound-rubber phase
nano = mg.models.CoxSpheres(
    aggregates={"type": "boolean_spheres", "radius": 0.1, "volume_fraction": 0.25},
    radius=0.012,
    local_fraction=0.35,
    hardcore=True,
    aggregate_phase=2,
)
# hollow spheres, and a hierarchical lattice of hollow tubes (Rayneau-Kirkhope et al.)
shells = mg.models.Coating(
    model={"type": "hardcore_spheres", "radius": 0.1, "volume_fraction": 0.2},
    thickness=0.02,
    side="inside",
)
frames = mg.models.HierarchicalLattice(
    generations=1, cells=3, tube_radius=0.012, wall_thickness=0.004
)
menger = mg.models.FractalSponge(pattern="menger", level=3)
# from biology
nacre = mg.models.Nacre(
    arrangement="brick", tablet_size=1.0, tablet_thickness=0.2, mortar_thickness=0.05
)
plywood = mg.models.Bouligand(fiber_radius=0.03, fiber_spacing=0.08, pitch_angle=15.0)
wood = mg.models.Honeycomb(
    arrangement="wood",
    cell_size=0.4,
    wall_thickness=0.04,
    ring_width=4.0,
    ray_fraction=0.08,  # rays: 3D
)
bone = mg.models.OpenFoam(n_cells=64, volume_fraction=0.15, relaxation=10, anisotropy=1.6)
cortical = mg.models.Osteons(radius=100.0, coverage=0.65, cement_thickness=4.0)
tree = mg.models.BranchingNetwork(n_attractors=3000, step=0.02, murray_exponent=3.0)
print(cortical.theory())  # exact fractions of the four phases (dead leaves)
```

## Biological materials

Twelve models follow the structures of biological materials and the processes that make
them: bone tissue grown into the pores of a scaffold, trabecular bone shaped by its
remodelling, the prismatic layer of shells, the layered walls of wood cells, the
tessellated cartilage of sharks and rays, the sutures of skulls and shells, the staggered
tablets of nacre and of the collagen fibril, the crossed lamellae of mollusc shells,
the tubules of hoof, horn and dentin, the foam-core tubes of quills, feathers and beaks,
the swelling cells of the keels of ice plants, and the stereom of sea urchins; any model
can be graded across a section as they are. Each is checked against the closed forms and the measurements of
the articles it follows (theory notes §158 to §162, §164 to §170, §402); the small-angle
scattering of their images
([measures](measures.md)) gives the T parameter of their particles and the orientation of
their fibres.

### Tissue grown in the pores of scaffolds

Cells cultured on a scaffold lay down tissue in the concave corners of its pores, not on
its flat or convex parts: the surface of the tissue moves into the pore at `rate` times its
curvature where it is concave (theory notes, *Tissue grown in the pores of scaffolds*). In
the plane every convex pore then gains tissue at `2 pi rate` whatever its shape and size,
a cross twice faster at first; in space the speed is set by the sum of the principal
curvatures. The realization has three phases (medium, scaffold, tissue) and keeps the age
of the tissue, the time since its surface passed each point, to grade its properties.

```python
import math

import morphogen as mg
from morphogen.models import TissueGrowth

# the square channels of Bidan et al. (2013), in mm and days: 0.020 mm^2 a day per pore
square = TissueGrowth(
    pore="square",
    pore_size=1.571,
    spacing=2.5,
    rate=0.020 / (2 * math.pi),
    time=21.0,
    lag=4.0,
    cell_size=0.03125,
)
micro = square.generate(mg.Domain(size=(5.0, 5.0, 0.03125), unit="mm"))
print(micro.summary(), square.theory()["tissue_area"])  # 0.34 mm^2 per pore at day 21
age = micro.age_image(shape=320)  # days since the surface passed, NaN elsewhere
frames = square.evolution(micro.domain, frames=8)  # the phases along the culture

# crosses grow twice faster at first; spheres in space; the pores of any model
cross = TissueGrowth(pore="cross", pore_size=1.571, spacing=2.5, rate=0.00318, time=14.0)
spheres = TissueGrowth(pore="sphere", pore_size=0.5, dimension=3, rate=0.00318, time=3.0)
honeycomb = TissueGrowth(
    scaffold={"type": "honeycomb", "cell_size": 1.0, "wall_thickness": 0.1},
    rate=0.00318,
    time=21.0,
    cell_size=0.02,
)
```

```yaml
model:
  type: tissue_growth
  pore: square                 # circle, square, triangle, hexagon, cross; sphere in 3D
  pore_size: 1.571             # mm (perimeter 6.28 mm)
  spacing: 2.5
  rate: 0.00318                # lambda, mm^2/day: 0.020 / (2 pi)
  time: 21.0                   # days
  lag: 4.0
  cell_size: 0.03125
domain:
  size: [5.0, 5.0, 0.03125]
  periodic: true
  unit: mm
outputs:
  directory: out/tissue_growth
  geometry: [json]             # distances, arrival times (ages), kinetics
  image: [vti]
```

The template `tissue_growth` grows bone tissue in the square channels of a hydroxyapatite
scaffold (Bidan et al. 2013).

### Remodelled trabecular bone

`bone_remodelling` evolves a lattice of cells (`cell_size`, 17 µm in the articles), bone or
marrow, by stochastic, mechanically regulated remodelling at its surface (theory notes, *Bone
remodelling*). At each of `steps` steps, the bone cells of the surface are resorbed with the
probability `resorption` and the marrow cells of the surface become bone with a probability
that grows with the stimulus that reaches them from their bone neighbours: the strains of the
lattice under the macroscopic `stress` (a uniaxial stress along `axis`, or six Voigt
components), computed by the FFT solver of morphoGen with the marrow a compliant phase
(`marrow` times as stiff as the bone), turned into a local `stimulus` (the equivalent strain of
the strain energy density, or the volume change) and summed over the neighbours of each site
(`integration`), then into a probability by the `rule` of Dunlop et al. (2009, Table 1; its
constants `slope`, `deposition`, `threshold`, `lazy_zone`). `rule: random` is the control of
Hartmann et al. (2011): every bone cell renewed in place at random, the structure unchanged.
The start is a dense block of random porosity (`initial_fraction`), a column of
`column_diameter` along the load, or the phase 1 of any model (`initial_structure`). A step
lasts `step_time`, by default the turnover (4 years) times the fraction of the bone resorbed at
a step. The realization keeps the age of each packet and its calcium content after a law of
mineralization whose BMDD, for bone renewed at random, is that of healthy adults, and the
history of the remodelling; `evolution` gives the states along it.

```python
import morphogen as mg
from morphogen.models import BoneRemodelling

# trabecular bone of a vertebra (Dunlop et al. 2009; Hartmann et al. 2011), in mm and years:
# cells of 17 um, 1.7 MPa along z, a dense start; the probabilities of the linear rule ten
# times those of the articles (the same balance, ten times fewer steps)
model = BoneRemodelling(
    cell_size=0.017, resorption=0.1, slope=1e-4, steps=200, solve_every=2, smoothing=1.0
)
micro = model.generate(mg.Domain.cube(0.544, unit="mm"), seed=1)  # about 40 s
print(micro.summary())  # BV/TV 0.32 after 76 years, mean age 3.9 years
history = micro.attributes["history"]  # BV/TV, BS/TV (79 to 47 /mm: coarsening), events
ages = micro.age_image()  # years since the deposition of each packet, NaN elsewhere
calcium, density = micro.bmdd()  # the BMDD (wt% Ca)
fabric = mg.analysis.fabric_tensor(micro.voxelize(shape=64))  # main axis z, degree 0.51
frames = model.evolution(micro.domain, seed=1, frames=10)  # (runs the remodelling again)

# prisms along the load (a plane lattice loaded along its extrusion): A_ss of the closed form
prisms = BoneRemodelling(dimension=2, axis=2, stress=-3.0, resorption=0.1, slope=1e-4, steps=400)
p = prisms.generate(mg.Domain(size=(48.0, 48.0, 1.0)), seed=2)
print(prisms.theory()["steady_fraction"])  # 0.199 for flat surfaces; 0.407 with the roughness

# the control: bone renewed at random, exponential ages, the reference BMDD
control = BoneRemodelling(rule="random", resorption=0.02, steps=800, dimension=2)
print(control.theory())  # mean age 4 years, BMDD peak 23.0 wt% Ca, 3.0 wide
```

```yaml
model:
  type: bone_remodelling
  rule: linear                 # step, frost, linear2, random
  resorption: 0.1              # p_res (0.01 in the articles)
  slope: 1.0e-4                # beta per microstrain (1e-5)
  stress: -1.7                 # MPa along axis
  axis: 2
  cell_size: 0.017             # mm
  steps: 200
  solve_every: 2
  turnover: 4.0                # years
  smoothing: 1.0
domain:
  size: [0.544, 0.544, 0.544]
  periodic: true
  unit: mm
seed: 1
voxels:
  shape: [64, 64, 64]
outputs:
  directory: out/bone_remodelling
  geometry: [json]             # cells, ages, calcium content, history
  image: [vti]
analysis: [volume_fraction, thickness, anisotropy]
```

The template `bone_remodelling` remodels the trabecular bone of a vertebra under 1.7 MPa
along the spine (Dunlop et al. 2009; Hartmann et al. 2011).

### Prismatic layers of shells

The outer shell of the fan mussel *Pinna nobilis* is a layer of calcite prisms wrapped in
organic walls about 1 µm thick, whose sections coarsen from the periostracum toward the
nacre as a two-dimensional polycrystal under normal grain growth: the prisms smaller than
their neighbours lose their sides one by one and taper into cones that vanish, the larger
ones widen, and the distribution of the radius over its mean is the same at every height
(Bayerlein et al. 2014). The model `prismatic_layer` grows such a layer by threshold
dynamics with the height as time (theory notes, §"Prismatic layers of mollusc shells"):
the mean area of the sections grows linearly with the height (`coarsening`, an area per
length), a prism of `n` sides changes its area as `K' (n - 6)` (von Neumann and Mullins),
the sections have six sides on average and their triple junctions meet at 120°. The
prisms are labelled from section to section (`labels`, `section(k)`, the height of the
end of each in `ends`) and are crystals of calcite about the growth axis
(`orientations`, `misorientation` for a spread of their c-axes); the walls keep their
thickness at any resolution, even thinner than the cells of the computation.

```python
import morphogen as mg

# the main body of the layer, in micrometres (Bayerlein et al. 2014): a mean radius of
# 24.3 um at the base growing by about 4.5 um per mm, walls of 1 um
layer = mg.models.PrismaticLayer(radius=26.0, coarsening=0.9, wall_thickness=1.0)
domain = mg.Domain(size=(250.0, 250.0, 500.0), periodic=False, unit="um")
micro = layer.generate(domain, seed=2014)
print(micro.summary())  # prisms, sections, mean areas at the base and the top
print(layer.theory(domain))  # mean areas and radius, K' of von Neumann-Mullins
phases = micro.voxelize(voxel_size=1.0)  # 0: organic walls, 1: calcite
prisms = micro.labels(voxel_size=1.0)  # the prisms; micro.orientations: their crystals
lowest = micro.section(0)  # the prisms of the cells of the lowest section
print(micro.ends)  # where each prism ends (NaN: it reaches the top)
```

```yaml
model:
  type: prismatic_layer
  radius: 26.0            # radius of the mean area of the prisms at the base
  coarsening: 0.9         # growth of the mean area per unit height
  wall_thickness: 1.0     # organic walls
  precoarsening: 3.0      # the base already self-similar (1: the first Voronoi cells)
domain:
  size: [250.0, 250.0, 500.0]   # the growth axis along z (model.axis)
  periodic: false
  unit: um
voxels:
  voxel_size: 1.0
outputs:
  labels: [vti]
analysis: [volume_fraction, cells]
```

A periodic domain gives sections periodic in their plane; along the axis the layer
coarsens, so that its top and bottom differ by the coarsening over its height. The
template `prismatic_layer` is the layer of *Pinna nobilis*.

### Wood cells and their layered walls

The cells of wood are prisms along the grain whose walls are fibre composites: cellulose
microfibrils wound around each cell at the microfibril angle, in an S2 layer between a thin
S1 and S3, the cells bonded by a compound middle lamella (Fratzl & Weinkamer 2007; Malek &
Gibson 2017). `wood_cells` offsets each cell layer after layer and makes each layer of each
of its faces a label, whose orientation turns the material of its phase so that its axis 3
runs along the fibrils: the layers given as `Material.hexagonal` (transversely isotropic)
then wind around the cells, and the FFT solver homogenizes the tissue with them. Phases: 0
lumens, 1 compound middle lamella, 2 S1, 3 S2, 4 S3, 5 vessels.

```python
import dataclasses

from morphogen.homogenization import homogenize
from morphogen.models.wood import cell_wall_materials, wall_layer

# spruce latewood: radial files of flattened tracheids (um), the S2 at 10 degrees
model = mg.models.WoodCells(
    cell_size=[15.0, 30.0],  # radial, tangential
    file_shift=0.5,  # the tangential walls of neighbouring files staggered
    middle_lamella=0.5,  # shared by the two cells
    s1_thickness=0.25,
    s2_thickness=2.75,
    s3_thickness=0.25,
    mfa=10.0,  # S2; s1_angle -70, s3_angle 70 by default
)
micro = model.generate(mg.Domain(size=(30.0, 60.0, 0.5)), seed=1)  # prisms along z
image = micro.voxelize(voxel_size=0.25)  # each layer whole voxels thick
labels = micro.labels(grid=image.grid())  # a label per layer of each face of each cell
materials = cell_wall_materials()  # Malek & Gibson 2017 (GPa): S layers hexagonal, axis 3
# along the fibrils; or your own, e.g. {3: wall_layer(59.5, 8.6, 3.3, 0.2, 0.34), ...}
res = homogenize(
    image, materials, properties=["stiffness"], grains=labels, orientations=micro.orientations
)
print(res["stiffness.periodic"]["E3"])  # 26.5 GPa: the axial modulus along the grain
print(micro.axial_modulus(materials))  # 26.5 GPa: the laminate theory of the walls
print(micro.phase_fractions())  # exact (inner parallel polygons of the cells)
# the same tissue against the microfibril angle (closed form; theory notes)
for mfa in (5, 20, 35, 50):  # 27.8, 21.4, 11.2 and 5.7 GPa
    print(mfa, dataclasses.replace(model, mfa=mfa).axial_modulus(materials))
```

Hardwoods take hexagonal fibres, bands of ray cells that run radially (prisms along R,
wound around it) and vessels, elliptic voids along the grain (balsa, after Malek & Gibson
2017):

```yaml
model:
  type: wood_cells
  arrangement: hexagonal
  cell_size: 18.2              # um between flat walls: lumens of side 10 um, walls 0.9 um
  middle_lamella: 0.078        # the layers of Malek & Gibson (Table 3), 0.45 um a side
  s1_thickness: 0.048
  s2_thickness: 0.327
  s3_thickness: 0.036
  mfa: 1.4
  ray_fraction: 0.2            # bands of 3 files, 2 ray cells across, staggered
  ray_width: 3
  ray_cells: 2
  ray_cell_height: 18.0
  ray_stacking: staggered
  vessel_fraction: 0.066       # elliptic voids of 251 x 320.8 um (radial, tangential)
domain:
  size: [1000.0, 1000.0, 36.0]
  periodic: false
voxels:
  voxel_size: 2.0
outputs:
  directory: out/balsa
  name: balsa
analysis: [volume_fraction]
```

Growth rings (`ring_width`) grade the cells from large thin-walled earlywood to small
thick-walled latewood (`latewood_size`, `latewood_wall`), as in `honeycomb`. The template
`wood_cells` homogenizes a block of spruce latewood; the theory notes give the
geometry, the exact fractions, the closed form of the axial modulus and its checks against
the FFT solver, and its fall with the microfibril angle against the measured spruce and
single fibres.

### Tesserae

`tesserae` is a mat of mineralized tiles (phase 1) joined by joints `joint_width` wide
(phase 0) in the plane normal to `axis`: the cells of a tessellation shrunk by half the
joint width, regular (`hexagonal`, `square`, `triangular`, one family of edges along the
first axis of the plane) or random (`voronoi`: hard-core germs; `laguerre`: the power cells
of discs of random radii, tiles of unequal sizes), `tile_size` the square root of the mean
area of the cells. Each joint between two tiles is a label whose orientation turns the
axis of a transversely isotropic material along its collagen fibres, normal to its edge.
Along the axis, from the base of the box, a cartilage core (`core_thickness`, phase 2), the
tiles (`tile_thickness`) and the perichondrium (`perichondrium_thickness`, phase 3), the
outside above (phase 4). The cells and the tiles are exact (distances and polygons: the
joint fraction of a realization is exact); the theory gives the area fractions of the
regular tilings (Table A.1 of Jayasankar et al. 2017) and `rule_of_mixtures` their modified
rule of mixtures (theory notes, "Tesserae"):

```python
from morphogen.homogenization import Material, homogenize
from morphogen.models.tesserae import rule_of_mixtures

# the hexagonal tesserae of a ray, in micrometres
tesserae = mg.models.Tesserae(tiling="hexagonal", tile_size=400.0, joint_width=20.0)
theory = tesserae.theory()  # Table A.1: the side of the tiles 236.6, t / sqrt(A) 0.026
print(theory["joint_fraction"])  # 0.091
print(rule_of_mixtures("hexagonal", theory["tile_side"], 10.0, 35.0, 1.5, 0.05))  # 18.3 GPa
micro = tesserae.generate(mg.Domain(size=(744.4831, 859.6559, 5.0)), seed=1)  # four whole tiles
img, labels = micro.voxelize(voxel_size=5.0), micro.labels(voxel_size=5.0)
joints = Material.hexagonal(0.05, 0.0, 0.0, 1.5, 0.025)  # fibres along the crystal axis c
res = homogenize(
    img,
    {0: joints, 1: Material(young=35.0, poisson=0.3)},
    properties=["stiffness"],
    grains=labels,
    orientations=micro.orientations,
)  # each joint along its fibres
print(res["stiffness.periodic"]["E1"])  # 12.6 GPa: the shear of the oblique joints counts
# irregular tiles of unequal sizes over a core of cartilage, under the perichondrium
skeleton = mg.models.Tesserae(
    tiling="laguerre",
    tile_size=400.0,
    joint_width=20.0,
    size_dispersion=0.4,
    core_thickness=500.0,
    tile_thickness=200.0,
    perichondrium_thickness=20.0,
)
```

```yaml
model:
  type: tesserae
  tiling: hexagonal            # square, triangular, voronoi, laguerre
  tile_size: 400.0             # um: the square root of the area of a cell
  joint_width: 20.0
  core_thickness: 500.0        # cartilage below the tiles (phase 2)
  tile_thickness: 200.0
  perichondrium_thickness: 20.0   # over the tiles (phase 3); the outside above (phase 4)
domain:
  size: [2000.0, 2000.0, 800.0]
  periodic: false
  unit: um
```

The template `tesserae` homogenizes the hexagonal tesserae of a ray, their joints turned by
their fibres (FFT).

### Sutures

A `suture` joins bony plates along a periodic waveform by a seam of collagen `seam_thickness`
thick (phase 1, the bone phase 0): a zigzag (`triangle`), flat-tipped teeth (`trapezoid`,
`plateau`), a cosine (`sine`), interlocking tabs (`jigsaw`, `head_radius`, `neck_width`) or
self-similar teeth over several orders (`hierarchical`, `orders`, `teeth`), of `wavelength`
and `amplitude` (half the depth of the interdigitation) along the axis `line`, extruded
through the thickness of the plates (`axis`) or inclined toward the normal of the suture
(`inclination`), repeated every `spacing`. The distances to the waveform are exact, and the
seam fraction follows from its arc length (theory notes, "Sutures"). `gradient_width` and
`gradient_steps` split the bone beside the seam into bands of their own phases (the
peri-sutural gradient of mineral); the labels are the plates and the pieces of the seam,
whose orientations turn a transversely isotropic seam along its collagen fibres
(`fiber_angle` to the normal of the waveform). `locking_deflection` is the deflection at
which the teeth lock in three-point bending (Krauss et al. 2009), and the realizations give
the compliance of the plates and their sutures by two closed forms for thin seams, which
bound it:

```python
from morphogen.homogenization import Material, homogenize

# the suture of a turtle's carapace (Krauss et al. 2009), in micrometres
suture = mg.models.Suture(wavelength=230.0, amplitude=700.0, seam_thickness=17.25, spacing=2000.0)
print(suture.theory()["interface_ratio"])  # 12.2: area of the interface per unit area
print(suture.locking_deflection(span=10_000.0))  # 70.2 um: the teeth lock in bending
micro = suture.generate(mg.Domain(size=(460.0, 2000.0, 4.0)), seed=1)
bone, seam = Material(young=20.0, poisson=0.3), Material(young=0.5, poisson=0.3)
forms = micro.interface_compliance(bone, seam)  # thin seams: two bounds of the compliance
print(1 / forms["uniform_stress"][1, 1], 1 / forms["uniform_jump"][1, 1])  # 16.66, 16.91 GPa
res = homogenize(micro.voxelize(voxel_size=4.0), {0: bone, 1: seam}, properties=["stiffness"])
print(res["stiffness.periodic"]["E2"])  # 16.74 GPa across the suture by FFT, between them
jigsaw = mg.models.Suture(waveform="jigsaw", amplitude=0.45, seam_thickness=0.04)
fractal = mg.models.Suture(
    waveform="hierarchical", amplitude=0.3, orders=3, teeth=2, seam_thickness=0.01
)
```

```yaml
model:
  type: suture
  waveform: triangle           # trapezoid, sine, jigsaw, hierarchical
  wavelength: 230.0            # the pitch of the teeth (um)
  amplitude: 700.0             # half the depth of the interdigitation
  seam_thickness: 17.25
  gradient_width: 40.0         # graded bone on each side of the seam: phases 2 and 3
  gradient_steps: 2
  fiber_angle: 30.0            # the collagen fibres oblique to the flanks
  spacing: 2000.0              # the width of the plates
  inclination: 0.0             # 35 to 45 degrees through the turtle's shell
domain:
  size: [460.0, 2000.0, 4.0]
  periodic: true
  unit: um
```

The template `suture` homogenizes the turtle suture with its graded bone (FFT).

### Staggered composites

`staggered_composite` stacks rows of tablets along x (the load), `tablet_length` long and
`tablet_thickness` thick, with `interface_thickness` of matrix between the rows and
`end_gap` between the tablets of a row (phase 0 the matrix, phase 1 the tablets, each tablet
a label). The rows form a `running_bond` (offsets 0 and P/2), a `columnar` stack (offsets 0
and (1 - kappa) P, `overlap` kappa), a `stepped` stack (each row kappa P further: with
kappa = 0.2 and gaps of 0.12 P, the Hodge-Petruska array of collagen) or a `sheet` (offsets
at random); `disorder` moves the nodes of the tablets as in Abid et al. (2018, Eq. 19), so
that their aspect ratios spread by `disorder` times their mean. `fill_gaps` makes the end
gaps a phase 2 (the mineral of the gap zones of collagen); `dimension: 3` gives the tablets
a `tablet_width` and puts the lines of tablets on a lattice of the section, each with its
own offset. Unlike `nacre`, whose tablets tile each layer, the model follows the
tension-shear chain along one axis: each periodic realization gives its statistics (Abid's
Eqs. 20 to 22) and its shear-lag modulus, and the theory the closed forms of Abid et al.
(Eqs. 8 and 9) and of Jäger and Fratzl (Fratzl and Weinkamer 2007, Eq. 5) (theory notes,
"Staggered composites"):

```python
from morphogen.homogenization import Material, homogenize
from morphogen.models.staggered import InterfaceLaw

# a statistical volume element of nacre-like tablets (Abid et al. 2018): 60 x 60 tablets of
# aspect ratio 10, Delta rho / rho_bar = 0.05
nacre = mg.models.StaggeredComposite(
    tablet_length=10.0, tablet_thickness=1.0, interface_thickness=0.1, end_gap=0.0, disorder=0.05
)
micro = nacre.generate(mg.Domain(size=(600.0, 66.0, 1.0)), seed=1)
print(micro.statistics())  # aspect ratios 10 on average (exact), spread 0.50
print(micro.shear_lag().ratio)  # 0.984: E / E0, rigid tablets (Fig. 13a of Abid: 0.99)
print(nacre.theory()["modulus_ratio"])  # 1: the regular running bond

# columnar nacre: E / E0 = 4 kappa (1 - kappa) = 0.75 for kappa = 1/4 (Eq. 8)
columnar = mg.models.StaggeredComposite(
    arrangement="columnar",
    overlap=0.25,
    tablet_length=10.0,
    tablet_thickness=1.0,
    interface_thickness=0.1,
    end_gap=0.0,
)
print(columnar.theory()["modulus_ratio"], columnar.theory()["strength_ratio"])  # 0.75, 0.5

# beyond the yield of the interfaces (Abid et al., Fig. 2b): the two-row cell of Fig. 5c
law = InterfaceLaw(
    shear_modulus=100.0, yield_stress=3.5, hardening=6.0, softening_strain=1.5, ultimate_strain=2.0
)
cell = mg.models.StaggeredComposite(
    arrangement="columnar",
    overlap=0.4,
    tablet_length=4.0,
    tablet_thickness=1.0,
    interface_thickness=1 / 9,
    end_gap=0.0,
).regular_cell()
curve = cell.tension(law)
print(curve.peak_stress, curve.ductility)  # 18.0 MPa, r = 0.769 (Eq. 17)

# the mineral platelets of the collagen fibril by FFT, against Eq. 5 (nm, GPa)
platelets = mg.models.StaggeredComposite(
    tablet_length=60.0, tablet_thickness=2.0, interface_thickness=2.0, end_gap=2.0, disorder=0.05
)
domain = mg.Domain(size=(186.0, 184.0, 0.5), unit="nm")
image = platelets.generate(domain, seed=7).voxelize(voxel_size=0.5)
res = homogenize(
    image,
    {0: Material(young=0.26, poisson=0.3), 1: Material(young=100.0, poisson=0.3)},
    properties=["stiffness"],
)
print(res["stiffness.periodic"]["E1"])  # 13.0 GPa
print(platelets.tension_shear(100.0, 0.26, 0.1, domain)["modulus"])  # 9.2 GPa (Eq. 5)
```

`regular_cell()` gives the smallest periodic box of a regular arrangement, its faces on
those of the voxels when the dimensions are whole numbers of voxels, for the FFT solver.
The collagen fibril of the Hodge-Petruska array, its gap zones filled with mineral (the
dimensions of Landis et al., after Buehler et al. 2008, Fig. 44):

```yaml
model:
  type: staggered_composite
  arrangement: stepped         # each row shifted by kappa P: the D-stagger
  overlap: 0.2                 # D = P / 5 = 67 nm
  tablet_length: 294.8         # nm: the molecules (P = 5 D = 335 nm)
  end_gap: 40.2                # the gap zones, 0.12 P; the overlap zones 26.8 nm
  tablet_thickness: 1.23       # the diameter of the molecules
  interface_thickness: 0.24    # between the molecules
  fill_gaps: true              # the mineral of the gap zones: phase 2
seed: 1
domain:
  size: [335.0, 7.35, 0.12]    # one period: five rows
  periodic: true
  unit: nm
voxels:
  voxel_size: 0.12
```

The template `staggered_composite` homogenizes the mineral platelets of the collagen fibril
by FFT and compares them with Eq. 5 of Jäger and Fratzl.

### Crossed-lamellar structures

`crossed_lamellar` builds the crossed-lamellar structure of mollusc shells through the
thickness of the shell (`axis`, z by default). `layers` lists the direction of the
first-order lamellae of each macrolayer from the lower face up (0 along x, 90 along y; the
0/90/0 of the conch by default) and `layer_fractions` their thicknesses. The first-order
lamellae are slabs normal to the shell, of thicknesses drawn from `lamella_thickness`, their
boundaries wavy along the axis with `irregularity`; in each, the laths dip by `dip` to the
shell, in opposite directions from one lamella to the next (phases 1 and 2), so that the
laths of neighbouring lamellae cross at twice the dip (`dip: 60` for the 120 degrees of the
platelet-like structures of bivalves). `lath_thickness` resolves the laths (the second-order
lamellae) as slabs across them, and `interface_thickness` and `lath_interface` put organic
matter (phase 0) between the lamellae and between the laths. Each lath (each lamella without
`lath_thickness`) is a label whose frame turns a crystal or a fibre composite: its axis 3
along the laths, its axis 1 across the first-order lamella. Each realization gives its exact
fractions, its statistics and its stiffness as a laminate of laminates (theory notes,
"Crossed-lamellar structures"):

```python
import numpy as np
from morphogen.homogenization import Material, homogenize

conch = mg.models.CrossedLamellar(  # the conch (Li et al. 2017), in micrometres
    lamella_thickness={"type": "lognormal", "mean": 20.0, "std": 8.0},
    lath_thickness={"type": "lognormal", "mean": 10.0, "std": 4.0},
    irregularity=0.3,
)
micro = conch.generate(mg.Domain(size=(160.0, 160.0, 120.0), unit="um"), seed=3)
print(micro.statistics()["crossing_angle"])  # 90.0 degrees
print(micro.phase_fractions())  # {1: 0.489, 2: 0.511}, exact

# laths of aragonite (GPa, Liu et al. 2005), each turned by its label
aragonite = Material.anisotropic(
    [
        [171.1, 60.3, 27.8, 0, 0, 0],
        [60.3, 110.1, 41.9, 0, 0, 0],
        [27.8, 41.9, 98.4, 0, 0, 0],
        [0, 0, 0, 39.3, 0, 0],
        [0, 0, 0, 0, 24.2, 0],
        [0, 0, 0, 0, 0, 40.2],
    ]
)
image = micro.voxelize(voxel_size=2.0)
res = homogenize(
    image,
    {1: aragonite, 2: aragonite},
    properties=["stiffness"],
    grains=micro.labels(grid=image.grid()),
    orientations=micro.orientations,
)
print(res["stiffness.periodic"]["E1"])  # 112.0 GPa by FFT
shell = micro.laminate_stiffness(aragonite)["shell"]  # the laminate of laminates
print(1.0 / np.linalg.inv(shell)[0, 0])  # 112.5 GPa
```

A single macrolayer through a periodic box takes the dip closest to `dip` at which its laths
repeat along the axis too (a box of height `L_e tan(dip)` keeps it). The laminate of the
lamellae of a macrolayer is exact when they are homogeneous; the stack of the macrolayers
holds when the lamellae are much thinner than them (within 0.2 % of the stiffness for
lamellae four times thinner). Soft matter between the laths makes interphases inclined to
the voxels, which they resolve only over several voxels across.

The template `crossed_lamellar` homogenizes the conch by FFT and compares it with the
laminate of laminates.

### Tubular composites

`tubules` places aligned tubules along `axis` (z by default) in an intertubular matrix
(phase 0): prisms over ellipses of diameters `tubule_size` along the first axis of the section
and `tubule_size / aspect_ratio` along the second, placed without overlap by random sequential
addition until they take `tubule_fraction` of the section (identical tubules jam near 0.547),
`gradient` grading that fraction across the section as the porosity of horn and hoof. Each
tubule is a lumen (phase 2, `lumen_ratio` times smaller) in a wall (phase 1) of `lamellae`
concentric lamellae whose filaments wind at `lamella_angles` from the axis; each lamella is cut
into `sectors`, each a label turned by its filaments, and the filaments of the matrix run at
`matrix_angle` from the axis. Each realization gives its exact fractions, the rule of mixtures
along the tubules (exact for isotropic phases of one Poisson's ratio) and the composite
cylinders nested twice across them (theory notes, "Tubular composites"):

```python
from morphogen.homogenization import Material, homogenize
from morphogen.models.tubules import short_fibre_modulus

# dentin: tubules 1 um across lined by peritubular dentin (2.5 um with it), a fifth of the
# section, in intertubular dentin (Meyers et al. 2008; Zlotnikov et al. 2017), um and GPa
dentin = mg.models.Tubules(tubule_size=2.5, tubule_fraction=0.2, lumen_ratio=0.4, sectors=1)
micro = dentin.generate(mg.Domain(size=(25.0, 25.0, 0.5), unit="um"), seed=1)
materials = {
    0: Material(young=20.0, poisson=0.3),
    1: Material(young=45.0, poisson=0.3),
    2: Material(void=True),
}
print(micro.phase_fractions())  # {0: 0.804, 1: 0.165, 2: 0.031}, exact
print(micro.axial_modulus(materials))  # 23.50 GPa along the tubules
image = micro.voxelize(voxel_size=0.1)
res = homogenize(image, materials, properties=["stiffness"])
print(res["stiffness.periodic"]["E3"], res["stiffness.periodic"]["E1"])  # 23.47, 21.39 GPa
cylinders = micro.cylinder_stiffness(materials)  # 21.50 GPa across (the nested cylinders)

# the filaments of wet horn in their matrix (Wang et al. 2016, Eqs. 10 to 13)
print(short_fibre_modulus(6.1, 0.3, 0.5, 0.53, 3.65, 20.0))  # 1.92 GPa (1.9 printed)
```

The hoof wall of the template `tubules` holds its tubules at half of the section, their
lamellae cross-helical inside and right-handed outside, and the filaments of its matrix
across them: with a keratin made of the filaments and matrix of horn, the FFT solver finds
it 17 % less stiff across the minor axes of its tubules than along them.

### Foam-core tubes

`foam_core_tube` builds a tube along `axis` (z by default), centred in the section of the box:
a cortex (phase 1) of `cortex_thickness` inside a circle of `radius`, or inside a rectangle of
`half_widths` whose corners are rounded with `radius` (the rachis of a feather towards its
tip), around a core of foam. The cortex is made of layers, from the outside inward, of shares
`layer_fractions` of its thickness, whose fibres wind at `layer_angles` from the axis (90:
around the tube, 0: along it; by default, an outer layer around the tube and an inner one
along it, equally thick, and `layer_fractions: [0.2, 0.8]` the thin outer layer of the
rachis); each layer is cut into `sectors` by the direction of its normal, each a label turned
by its fibres. The core is a foam of cells closed in the section and prismatic
along the tube: the Laguerre cells of germs placed by random sequential addition
(`regularity`), `cell_size` wide next to the cortex and `1 + size_gradient` times wider at the
centre (the American porcupine quill), their walls `wall_thickness` thick (phase 2), their
lumens void (phase 0, with the outside of the tube); `cell_size: 0` leaves the core hollow.
`stiffeners` radial walls (phase 2) start on the cortex and reach `stiffener_depth` of the way
to the centre (the African porcupine quill). Each realization gives its exact fractions, the
section moments of its cortex, the rule of mixtures along the tube (exact for isotropic phases
of one Poisson's ratio) and the laminate of an oriented cortex; the module gives the local
buckling of a thin tube, alone or filled with an elastic foam, and the modulus of closed-cell
foams (theory notes, "Foam-core tubes"):

```python
from morphogen.homogenization import Material, homogenize
from morphogen.models.foam_core import foam_filled_buckling, local_buckling_stress

# the quill of the American porcupine (Wang et al. 2016), in micrometres: a/t = 23.3, cells
# 45 um wide next to the cortex and 81 um at the centre, walls of 4 um
quill = mg.models.FoamCoreTube(
    radius=800.0, cortex_thickness=33.6, cell_size=45.0, wall_thickness=4.0, size_gradient=0.8
)
micro = quill.generate(mg.Domain(size=(1600.0, 1600.0, 5.0), unit="um"), seed=1)
print(micro.phase_fractions())  # {0: 0.833, 1: 0.0646, 2: 0.1025}, exact
print(micro.statistics()["n_cells"], micro.statistics()["size_ratio"])  # 698 cells, 1.56
keratin = Material(young=1.0, poisson=0.3)  # GPa, isotropic as in Eq. 9
materials = {0: Material(void=True), 1: keratin, 2: keratin}
print(micro.axial_modulus(materials))  # 0.1671 GPa along the quill (the rule of mixtures)
res = homogenize(micro.voxelize(voxel_size=5.0), materials, properties=["stiffness"], tol=1e-4)
print(res["stiffness.periodic"]["E3"])  # 0.1672 GPa by FFT
a_t = micro.statistics()["radius_to_thickness"]  # 23.3
print(local_buckling_stress(1000.0, a_t))  # 26.0 MPa (Wang et al. 2016, Eq. 9)
print(foam_filled_buckling(1000.0, a_t, 27.4)["stress"])  # 61.5 MPa with a foam of 27.4 MPa
```

The tube lies in the void of the box: free across, its moduli across it vanish, which the FFT
solver reaches slowly (a tolerance of 1e-4 keeps the modulus along the tube to 1e-6). The cells
are closed in the section, open along the tube: along it, the foam is as stiff as the
faces of closed cells, the relative density times the modulus of the walls.

The template `foam_core_tube` homogenizes the quill of the American porcupine by FFT along its
axis, and quotes the local buckling that the foam of the African quill would give its cortex by
Karam and Gibson: 61.5 MPa, against 62.9 MPa measured on the whole quill.

### Swelling honeycombs

`swelling_honeycomb` extrudes along `axis` (z by default) the hexagonal honeycomb of Gibson
and Ashby: walls `length_ratio` times `wall_length` long along the first axis of the section
and inclined walls `wall_length` long at `angle` from the second axis (negative angles:
re-entrant cells; `length_ratio` 0: the diamond honeycomb of Guiducci et al. 2014), all
`wall_thickness` thick (phase 1). The lumens are lined by a swelling layer `lining` thick
(phase 2), the rest of them void (phase 0), or filled by it (`fill`); `gradient` grades the
height of the cells across the section, as from the backing to the ridge of the keel of the
ice plant (`KEEL_GRADIENT`: 20 % lower cells at the backing, Harrington et al. 2011). Each
cell is a label. A periodic box holds whole periods of the honeycomb (`period`), the lattice
stretched to fit it. Each realization gives its exact fractions and its walls; the module gives
the moduli of Gibson and Ashby and the anisotropy of Eq. 1 of Harrington et al., the cyclic
polygons that end the inflation of cells whose walls do not stretch (Guiducci et al. 2015),
the eigenstrains of the Born lattice and the Laplace law of the walls (Guiducci et al. 2014),
and Levin's relation of the swelling of filled cells (theory notes, "Swelling honeycombs"):

```python
import numpy as np
from morphogen.homogenization import Material, homogenize
from morphogen.models.swelling import (
    KEEL_CELLS,
    cell_for_anisotropy,
    cell_from_extents,
    cyclic_polygon,
    levin_expansion,
)

# the wet cells of the keel (Harrington et al. 2011, Table 1), um: the hexagon of their
# lengths whose anisotropy of Gibson and Ashby is the 30 of the article (Eq. 1)
wet = KEEL_CELLS["wet"]
r, angle = cell_for_anisotropy(30.0, wet["Y"] / wet["X"])
h, l, _ = cell_from_extents(wet["X"], wet["Y"], r)
print(f"{r:.3f} {angle:.2f} {h:.2f} {l:.2f}")  # 3.764 42.36 62.15 16.51
keel = mg.models.SwellingHoneycomb(
    wall_length=l, length_ratio=r, angle=angle, wall_thickness=2.0, fill=True
)
theory = keel.theory()
print(f"{theory['anisotropy']:.1f} {theory['volume_fraction']:.4f}")  # 30.0 0.1045
# one period (four cells), the swollen CIL filling them and swelling by a unit strain
micro = keel.generate(mg.Domain(size=(*keel.period, 0.5), unit="um"), seed=1)
image = micro.voxelize(voxel_size=0.5)
materials = {
    1: Material(young=1.0, poisson=0.3),  # walls, GPa
    2: Material(young=0.01, poisson=0.45, expansion=1.0),
}  # the CIL
res = homogenize(image, materials, properties=["stiffness", "thermal_expansion"])
print(np.diag(res["thermal_expansion.periodic"]["tensor"]).round(3))  # [-0.117  2.172  0.121]
print(
    f"{res['stiffness.periodic']['E1']:.4f} {res['stiffness.periodic']['E2']:.4f}"
)  # 0.0699 0.0261
fractions = {k: float(np.mean(image.data == k)) for k in (1, 2)}
compliance = np.linalg.inv(res["stiffness.periodic"]["tensor"])
print(levin_expansion(compliance, materials, fractions)[:3].round(3))  # the same: two phases

# the T tile of Guiducci et al. (2015) inflated with walls of fixed lengths: its cyclic
# hexagon encloses 57 % more
radius, area = cyclic_polygon([1, 1, 3, 1, 1, 3])
print(f"{radius:.4f} {area / 4 - 1:.3f}")  # 1.7808 0.574
```

The walls turn the isotropic swelling of the CIL into an opening of the cells across their
long axis, twice its free swelling, as the keel opens. The template `swelling_honeycomb` gives
the stiffness and the swelling strains of these cells by FFT; a lining that does not fill the
cells swells into their lumens and barely opens them.

### Stereom of echinoderms

The skeleton of sea urchins, starfish and crinoids is stereom, a labyrinth of calcite whose
pores hold the living tissue. Across a plate of the sea urchin *Cidaris rugosa*, Jessop et al.
(2024) found three networks: a sheared Primitive one under the outer face, a Diamond one in the
middle, and a disordered one, coarser and denser, on the inside. `stereom` stacks such `layers`
along `axis`, from the lower face up (the inside of the animal first). A layer is the name of a
type, `primitive`, `diamond` or `disordered`, with the dimensions of the sea urchin in
micrometres, or a mapping of a `type` and of what differs from it:

* `thickness`: the layers without one share what the others leave of the box; in a box that is
  not periodic, the last layer always goes on to the upper face, whatever its thickness;
* `cell_size`, `volume_fraction` (one, or two from its lower to its upper face) and `angle`
  between the axes of the cell (77 degrees in the Primitive network of the sea urchin);
* `disorder` and `correlation`: the root mean square and the length, in cells, of the smooth
  random displacement of the network, 0 for a crystal;
* `planes`, `tilt`, `azimuth`, `twist`: the lattice planes whose normal lies at `tilt` degrees
  from the axis, and the turns about the axis and about that normal (`tilt: null` or
  `twist: null`: at random).

The layers merge over the width `transition`. The solid is one connected network, as the pores,
and its fraction at each height is exactly the one asked, on average over realizations:

```python
import numpy as np

from morphogen.models import Stereom

plate = Stereom(
    layers=(
        {"type": "disordered", "thickness": 180.0},
        {"type": "diamond", "thickness": 200.0},
        {"type": "primitive", "volume_fraction": [0.33, 0.42]},
    ),
    transition=25.0,
)
box = mg.Domain(size=(300.0, 300.0, 600.0), periodic=False, unit="um")
micro = plate.generate(box, seed=5)
print(micro.fraction_at(np.array([90.0, 180.0, 280.0, 600.0])).round(3))  # [0.48 0.395 0.31 0.42]
print(round(plate.theory(box)["volume_fraction"], 4))  # 0.3848
print(round(micro.voxelize(voxel_size=3.0).data.mean(), 4))  # 0.3851: one realization

# a Diamond network alone, and what the displacements leave of its long-range order
network = Stereom(layers=({"type": "diamond", "disorder": 0.1},))
print(round(network.theory()["long_range_order"], 3))  # 0.306 = exp(-12 pi^2 0.1^2)
```

In a periodic box the lattices are strained to fit it (`lattice_error` in the summary of the
realization): give it several cells, or none of its strain by aligning a cubic cell with it
(`tilt: 0`, `twist: 0`, `angle: 90`, `planes: [1, 0, 0]`). Against the samples of the paper and
the scan of the plate, measured alike (`morphogen.validation.sea_urchin`), the model has the
surface, the widths of the trabeculae and the conduction of the three stereoms within 12 %; its
pores are 4 to 14 % too narrow, and its small cubes more ordered than those of the scan (theory
notes §402). The template `stereom` makes the plate above.

### Functional gradients

`graded` makes any model of the registry vary across the domain: one of its numbers
(`parameter`: a volume fraction, a size, a thickness, an angle) follows a `profile` of `t`, from
0 at the lower face to 1 at the upper face along `axis`, or from the axis to `radius` in rings
(`radial`), between the `values` at both ends: `linear`, `power` (`exponent`), `exponential`,
`steps` (one value per step) or `sigmoid` (an interface at `centre` of `width`). The domain is
cut into `bands` slabs or rings of equal width, each a realization of the model at the value of
the profile at its middle, restricted to its band; `seeds: shared` (the default) keeps the
germs, cells and fields of the model from band to band where the parameter does not change
them (the struts of a foam thicken, a TPMS keeps its cells), `independent` draws each band on
its own. A point takes the phase and the label of its band, the labels offset band by band
with their orientations; the implicit functions of the phases are those of the bands, glued
along the faces where a phase crosses them. `band_fractions` measures the phases of each band
on voxels, `phase_fractions` gives the fractions expected of the bands, and `bending_gain` the
flexural rigidity of a radially graded section over that of a uniform one of the same radius
and mass, which the palm stem raises 2.5-fold (theory notes, "Graded models"):

```python
from morphogen.models.graded import power_law_rigidity_ratio

# the stem of a palm (Liu et al. 2017, Fig. 14a): a gyroid whose solid fraction grows as the
# square of the radius, 0.6 (r / R)^2, in 8 rings around z
stem = mg.models.Graded(
    model={"type": "tpms", "surface": "gyroid", "cell_size": 1.0, "volume_fraction": 0.3},
    parameter="volume_fraction",
    profile="power",
    values=[0.0, 0.6],
    bands=8,
    radial=True,
)
micro = stem.generate(mg.Domain(size=(16.0, 16.0, 1.0)), seed=1)
rings = micro.band_fractions(shape=(151, 151, 9))[1]  # the rings, on 9.4 voxels per cell
print(stem.band_values().round(3))  # [0.002 0.021 0.059 0.115 0.19 0.284 0.396 0.527]
print(rings.round(3))  # [0.002 0.022 0.058 0.115 0.191 0.284 0.397 0.528]
print(micro.bending_gain(2.5, densities=rings))  # 2.456: EI / EI_uniform, E as rho^2.5
print(power_law_rigidity_ratio(2.5))  # 2.514 = 2^3.5 / 4.5, as the rings thin

# the tubules of a hoof wall, denser towards its outer face (Liu et al. 2017, Fig. 7d)
hoof = mg.models.Graded(
    model={"type": "tubules", "tubule_size": 220.0, "aspect_ratio": 1.57, "lumen_ratio": 0.25},
    parameter="tubule_fraction",
    profile="steps",
    values=[0.25, 0.35, 0.45],
    axis=0,
)
wall = hoof.generate(mg.Domain(size=(3000.0, 3000.0, 5.0), unit="um"), seed=1)
print(wall.phase_fractions())  # {0: 0.65, 1: 0.328, 2: 0.022}
bands = wall.band_fractions(voxel_size=10.0)
print(bands[1] + bands[2])  # [0.235 0.342 0.435]: the tubules of each band
print(wall.n_labels, wall.orientations.shape)  # 3513 labels and their orientations
```

The bands are cut where they meet: independent bands put a plane of interfaces on each face,
over about half of it, while bands that share their seed differ there only where their
parameter changes the structure. The template `graded` grades a porous solid, the excursion of
one Gaussian field, as the stem of the palm: its 16 rings give 2.44 times the flexural rigidity
of a uniform stem of the same mass, 2.50 for the staircase of the profile.

## Food microstructures

Six models follow the microstructures of foods: ground coffee tamped in an espresso basket,
and the water that percolates through it; the starchy endosperm of wheat; chocolate, a dense
suspension of particles in fat, and the bar it is moulded into, which snaps along its grooves;
the flesh of apple and pear, a parenchyma of cells and air spaces; and the coconut shell, a
dense tissue of stone cells crossed by vascular bundles. Each is checked against its closed
forms (theory notes §195 to §199) in `tests/test_food_particles.py` and
`tests/test_food_tissues.py`; `examples/food_particles.py` and `examples/food_tissues.py` run
them.

### Espresso puck

`coffee_bed` builds the bed of ground coffee in the basket of an espresso machine ([theory
notes](theory.md) §195). Ground coffee has two families of grains: coarse grains, whose volume
distribution peaks near 300 to 400 um in espresso grinds, and fines below 100 um, fragments of
the cell walls whose peak lies at 25 to 50 um (Cameron et al. 2020; Mo et al. 2023). The laws
`coarse_diameter` and `fines_diameter` are by number, `fines_fraction` the share of the fines in
the volume of the grains (27.5 and 29.2 % below 100 um for two espresso grinds, Mo et al.
2023). The grains are `irregular` (random convex polyhedra, `prototypes` shapes of `vertices`
points, their axes between `flatness` and 1) or `sphere`. Tamping sets the solid fraction of the
dry bed by the law of Kawakita, `phi = phi_0 / (1 - a b P / (1 + b P))` at the
`tamping_pressure` `P` (kPa); the parameters `loose_fraction`, `kawakita_a` and `kawakita_b`
are inputs whose defaults are assumptions (no fit of the law to ground coffee was found);
`solid_fraction` replaces the law. The coarse grains are packed by hard-particle Monte Carlo,
the fines added in the voids between them. `migration` grades the fines along z, the axis of
the puck: their number density at the outlet (the lower face) over that at the inlet. `swelling`
scales the grains about their centres by the relative increase of their diameters on wetting;
the swollen grains overlap at their contacts. The grains are the phase 1, the pores the phase
0; lengths in micrometres.

```python
import morphogen as mg
from morphogen.homogenization.packed_beds import bed_flow, darcy_flow, extraction

puck = mg.models.CoffeeBed(migration=2.0, swelling=0.08)  # the defaults of espresso grinds
bed = puck.generate(mg.Domain.cube(2200.0, periodic=True), seed=1)
bed.summary()  # coarse grains and fines, their fractions, the fines in the lower half
puck.theory()  # Kawakita's fraction, specific surface, Sauter diameter, Kozeny-Carman
bed.fines_profile(8)  # the fines along z over their mean, from the outlet
bed.specific_surface()  # exact for a dry bed
# the percolation of water along z: connected pores, tortuosity, the permeability of the
# voxels (lattice Boltzmann) against Kozeny and Carman, the localization of the flow, Darcy's
# flow rate under 9 bar through a bed of 8.4 mm (a smaller box: the flow is costly)
small = mg.models.CoffeeBed(
    coarse_diameter={"type": "normal", "mean": 300.0, "std": 60.0, "low": 150.0, "high": 420.0},
    fines_diameter={"type": "normal", "mean": 70.0, "std": 15.0, "low": 40.0, "high": 100.0},
    grain_shape="sphere",
)
image = small.generate(mg.Domain.cube(1000.0, periodic=True), seed=1).voxelize(voxel_size=10.0)
flow = bed_flow(image, pores=0, axis=2)  # flow["permeability_m2"], flow["channelling_index"]
darcy_flow(1e-15, height=0.0084, pressure=9e5)  # the flow rate of a permeability (SI units)
run = extraction([20e-6, 175e-6], [0.15, 0.65], darcy_velocity=1e-3, time=30.0)
```

`bed_flow` measures the porosity, the share of the pores in their largest connected part,
whether they join the faces across the axis, the specific surface of the pores, their geometric
tortuosity, the permeability of the voxels by the lattice Boltzmann method and that of Kozeny
and Carman, `e^3 / (5 S_V^2)`, of the measured porosity and surface; then the localization of
the flow: the share of the flux carried by the fastest tenth of the pore volume (the
channelling index), the fraction of the pore volume that carries half of the flux, the Gini
coefficient of the flux and the participation number of the kinetic energy; and Darcy's flow
rate through a bed of a given height under 9 bar. `extraction` follows the dissolution of the
solubles of two families of grains into the water that flows through the bed, after Cameron et
al. (2020).

### Wheat endosperm

`wheat_endosperm` builds the starchy endosperm of the wheat grain ([theory notes](theory.md)
§196): A-type starch granules, lenticular (`a_aspect_ratio`, their thickness over their rim
diameter), and B-type granules, spherical, of their laws of equivalent diameters by number
(`a_diameter`, `b_diameter`), the B-type ones `b_fraction` of the starch by volume, the starch
`starch_fraction` of the endosperm. The defaults follow the volume distributions of the
cultivar Claire (McNelly et al. 2024): 22.2 % of the starch in B-type granules, which are then
92 % of the granules by number (more than 90 %, McNelly et al. 2024). The granules fill the
cells of a tessellation (`cell_size`) walled by cell walls (`wall_thickness`): the A-type ones
are grown in their cells by hard-particle Monte Carlo, the B-type ones placed and grown in the
space left, each inside its cell. A vitreous endosperm has a continuous protein matrix; a
mealy one has air spaces of a `porosity` where the matrix is farthest from the granules and the
walls, and a `debonded_fraction` of the granules separated from the matrix by a `gap` (the gaps
add to the air spaces). The
phases: 0 the pores, 1 the starch, 2 the protein, 3 the cell walls; a granule is a label.

```python
import morphogen as mg
from morphogen.homogenization import Material, homogenize

vitreous = mg.models.WheatEndosperm(cell_size=50.0, starch_fraction=0.55)
mealy = mg.models.WheatEndosperm(cell_size=50.0, porosity=0.05, debonded_fraction=0.2)
endosperm = mealy.generate(mg.Domain.cube(120.0, periodic=True), seed=1)
endosperm.summary()  # cells, granules of each type, starch fractions, the coating of the pores
endosperm.phase_fractions()  # starch, A-type, B-type, protein, walls, pores
mealy.theory()  # fractions, B-type granules by number, specific surface of the starch
image = endosperm.voxelize(voxel_size=1.0)
materials = {  # moduli in GPa: assumptions
    0: Material(void=True),
    1: Material(young=7.0, poisson=0.3),  # starch
    2: Material(young=3.0, poisson=0.35),  # protein
    3: Material(young=3.0, poisson=0.35),  # cell walls
}
stiffness = homogenize(image, materials, properties=["stiffness"])
```

The porosity of a mealy endosperm softens it: the stiffness falls with the air spaces, the
proxy of the hardness of the grain that `examples/food_particles.py` computes for a few
porosities.

### Chocolate

`chocolate` takes a `recipe` (`dark`, `milk`, `white`), or the `masses` of sugar, fat (cocoa
butter and milk fat), non-fat cocoa solids and non-fat milk solids with their `densities`, and
an `air_fraction` of bubbles: the volume fractions of the phases follow (phase 0 the fat, 1 the
sugar, 2 the cocoa solids, 3 the milk solids, 4 the air). The particles of each kind have their
law of equivalent diameters (`sugar_size`, `cocoa_size`, `milk_size`), the bubbles theirs
(`bubble_size`). A realization places the bubbles and the germs of the particles by random
sequential addition, takes the Laguerre cells of their spheres and shrinks the cell of each
particle about its germ, so that each kind takes exactly its fraction: the particles are convex
polyhedra that never touch, with films of fat between them, and the bubbles whole spheres.

```python
from morphogen.models.chocolate import Chocolate

# a micro-aerated milk chocolate (Bikos et al. 2021), in micrometres
choc = Chocolate(recipe="milk", air_fraction=0.1)
micro = choc.generate(mg.Domain.cube(150.0, periodic=True), seed=1)
print(choc.theory()["sugar_fraction"])  # 0.326 of sugar by volume
print(micro.phase_fractions())  # the particles at their fractions, 0.093 of air (5 bubbles)
print(micro.particle_sizes()[1].mean())  # the sugar crystals, 20.5 um on average
```

### The chocolate bar and its snap

`chocolate_bar` is a tablet of `pieces` squares of side `piece_size` and `thickness`, centred
in the domain, the V-grooves between the squares on its `face`, of `groove_depth`,
`groove_angle` (the opening of the V) and `groove_radius` (the rounded root); a `filling` model
fills it (its phases shifted by one: air is phase 0), or the bar is a homogeneous chocolate
(phase 1). The volume of the bar is exact. `micro.snap(...)` breaks its section across the
grooves, turned grooves down, in three- or four-point bending centred on a groove: the
supports under the middles of the squares one and a half squares from it, the nose on the
groove (or the noses under the middles of the squares beside it). The section is a pixel image
broken by the phase-field cohesive zone model (Wu 2017) of `morphogen.fracture.bending`, whose
peak force does not depend on the regularization length; the result keeps the closed forms of
the groove: the net section at the strength, and the groove taken as a crack of linear elastic
fracture mechanics.

```python
from morphogen.models.chocolate import ChocolateBar

bar = ChocolateBar(
    pieces=(4, 2),
    piece_size=20.0,
    thickness=8.0,
    groove_depth=3.0,
    groove_angle=90.0,
    groove_radius=0.25,
)  # millimetres
micro = bar.generate(mg.Domain(size=(84.0, 44.0, 12.0), periodic=False))
res = micro.snap(pixel=0.25)  # the chocolate of CHOCOLATE: 450 MPa, 9 J/m2, 2 MPa
print(res.peak, res.info["net_section_force"], res.info["crack_force"])  # N per mm of width
print(res.crack_statistics())  # the crack from the root of the groove, its deviation
```

The section of a bar filled with bubbles or inclusions breaks the same way, its materials
given by phase (`None` for the voids):

```python
aerated = ChocolateBar(
    pieces=(4, 2),
    piece_size=20.0,
    thickness=8.0,
    groove_depth=3.0,
    groove_radius=0.25,
    filling={"type": "hardcore_spheres", "radius": 0.5, "volume_fraction": 0.15},
)
micro = aerated.generate(mg.Domain(size=(84.0, 44.0, 12.0), periodic=False), seed=1)
from morphogen.models.chocolate import CHOCOLATE

res = micro.snap({0: None, 1: CHOCOLATE, 2: None}, pixel=0.25)
```

### Fruit tissues

`fruit_tissue` builds the parenchyma of a fruit: cells of `cell_size` elongated by
`elongation` along the radial `axis` (Laguerre cells of a random packing mapped by a stretch
that keeps volumes), walls of `wall_thickness` (phase 1) around the cell contents (phase 2), and
air spaces (phase 0) at a `porosity`: channels along the edges of the cells, where three
rounded cells leave a concave triangle (the radius of the rounding solved for the porosity),
and a `cavity_share` of the porosity in cavities of whole cells. Groups of stone cells of
`cluster_size` take `sclereid_fraction` of the volume, their cells of `sclereid_size` with
lignified walls of `sclereid_wall` (phase 3) around lumens (phase 4), without air between them.

```python
from morphogen.models.fruit import FruitTissue, turgid_tissue_moduli

# apple cortex: 23 % of air (Verboven et al. 2008), half in cavities, cells elongated radially
apple = FruitTissue(
    cell_size={"type": "lognormal", "mean": 150.0, "std": 40.0},
    wall_thickness=2.0,
    porosity=0.23,
    cavity_share=0.5,
    elongation=1.6,
)
micro = apple.generate(mg.Domain.cube(800.0, periodic=True), seed=1)
print(micro.porosity())  # 0.23
# pear cortex: 5.1 % of air in channels around every cell, groups of stone cells
pear = FruitTissue(
    cell_size={"type": "lognormal", "mean": 70.0, "std": 15.0},
    wall_thickness=1.5,
    porosity=0.051,
    sclereid_fraction=0.08,
    cluster_size=150.0,
    sclereid_size=25.0,
    sclereid_wall=8.0,
)
# the stiffness of a turgid tissue: walls stretched by the cells, and the turgor (MPa)
print(turgid_tissue_moduli(300.0, 0.3, 0.02, turgor=0.3, liquid_fraction=0.75))
```

The air network is measured on the voxels (`analysis.connectivity.connected_components`), and
the diffusion of a gas through it by the FFT solver (`homogenize(image, materials,
properties=["diffusivity_tensor"])`, the diffusivity of the gas in air in phase 0 and in water
in the cells).

### Coconut endocarp

`coconut_endocarp` fills the shell with stone cells of `cell_size`, elongated by `elongation`
along the `axis` of the vascular bundles (the meridian), their walls of `wall_thickness` (phase
1, the wall between two lumens) around small lumens (phase 0), joined across the walls by pit
canals of `pit_diameter` with the probability `pit_probability` for each pair of neighbouring
cells. The bundles are prisms along the axis over ellipses of `bundle_size` by `bundle_size /
bundle_aspect`, placed without overlap at `bundle_fraction` of the section: hollow channels
(phase 3) lined by a sheath of fibres of `sheath_thickness` (phase 2). The fractions of the
channels and sheaths are exact.

```python
from morphogen.models.coconut import CoconutEndocarp

shell = CoconutEndocarp(
    cell_size=22.0,
    elongation=2.2,
    wall_thickness=14.0,
    pit_diameter=1.0,
    bundle_size=340.0,
    bundle_aspect=2.43,
    bundle_fraction=0.066,
    sheath_thickness=20.0,
)  # the young shell (Gludovatz et al. 2017), um
micro = shell.generate(mg.Domain(size=(1000.0, 1000.0, 80.0), periodic=True), seed=1)
print(micro.bundle_fractions(), micro.fractions(200_000))
```

## Hierarchies: models in models, four or five scales deep

A `hierarchy` stacks levels from the largest scale to the smallest (theory notes §137):
the first is a model in the domain, each next one a model in a periodic cell that fills
a phase of the level above (`fills`, phase 1 by default) — any model, at its own scale
(`scales`: the size of its units in those of the level above), oriented in the level
above by its `frames`: `global`, `members` (along the struts and fibres of the level
above, each member its own frame), `grains` (the orientation of each grain of a
polycrystal, of each segment of the yarns of a woven textile — fibres along its tows —,
or of each leaf of dead leaves) or `random`. `branches` fill the other phases of the
levels with other models, hierarchies too (a tree: the tows of a fabric made of fibres
and its matrix of a porous resin), and `maps` (or the `phases` of a branch) rename the
phases of their models as phases of the hierarchy. `generations` repeats the last level, `ratio` times smaller each
time: a self-similar, fractal structure. Rayneau-Kirkhope's lattices replace each strut
by a frame of struts (`hierarchical_lattice`); a hierarchy fills each strut with a
lattice running along it, as the nanolattices of Meza et al. do:

```python
octet = {"type": "strut_lattice", "cell": "octet", "cell_size": 1.0, "strut_radius": 0.1}
cubic = {"type": "strut_lattice", "cell": "cubic", "cell_size": 1.0, "strut_radius": 0.15}
lattices = mg.models.Hierarchy(
    models=[octet, cubic], scales=[0.05], frames=["members"], generations=3, ratio=0.2
)  # four levels: cells of 1, 0.05, 0.01 and 0.002
structure = lattices.generate(mg.Domain.cube(1.0, periodic=True), seed=1)
print(lattices.theory()["volume_fraction"], structure.sizes())
phases = structure.phases_at([[0.25, 0.25, 0.5]])  # every level resolved at any point
zoom = structure.window((0.2, 0.2, 0.45), (0.3, 0.3, 0.55))  # a part of the domain
image = structure.voxelize(grid=mg.domain.Grid.for_domain(zoom, shape=100))
```

Four or five levels do not fit in one voxel image: an image resolves the levels whose
cells span eight voxels or more (`depth` chooses), the finer ones keeping the phase they
fill, and `window` voxelizes a part of the domain at a finer resolution. Their effective
law comes level by level from the smallest (`morphogen.homogenization.hierarchy.
homogenize_levels`, the method `levels` of a configuration, template `hierarchy`): the
stiffness of each cell is the material of the phase it fills in the level above, turned
along each member — exact for laminates of laminates, and wherever the scales separate.
A hierarchy of lattices of struts buckles level by level
(`morphogen.homogenization.hierarchy_buckling.level_buckling`: the frame of beams of each
level, its struts of the moduli of the lattice inside them, under the stress of the
struts above), and `optimal_levels` takes the solid fractions of its levels that make it
buckle under the largest stress — with tubes at its last level (`wall_thickness`), the
ratio of their walls too, against the local buckling of the walls (Rayneau-Kirkhope, Mao
& Farr 2012).

## Woven textiles

`woven_textile` sweeps the sections of the tows along the crimped paths of their weave
([theory notes](theory.md) §96, §110): 2D weaves (`plain`, `twill`, `satin`, `basket`) in
plies, and 3D weaves of straight warp layers between straight weft layers tied by binders.
The binding depth of a 3D weave, `binder_depth`, is the number of weft layers that a binder
ties together (Boussu, Cristian & Nauman 2015): through the thickness by default for
`orthogonal` (`layers + 1`), 2 for `layer_to_layer`; an orthogonal weave of shallower
binders sends the binders of the columns in turn between the layers, an angle interlock of
depth `D` has `layers + 2 - D` binders per column. `stuffers: false` leaves out the
straight warps of the angle interlocks: the binders, of the sizes of the warps by default,
are then the only warp yarns.

The tows of real fabrics wander about their idealized paths, and their sections change
along them (Vanaerschot et al. 2013, from the tomography of a twill laminate):

```python
import morphogen as mg

model = mg.models.WovenTextile(
    weave="twill",
    warp_spacing=2.0,
    yarn_width=1.6,
    yarn_thickness=0.3,
    deviation_in_plane=0.05,  # mm, the standard deviation of the centrelines across the tows
    deviation_through=0.02,  # through the thickness
    width_variation=0.08,  # coefficients of variation of the widths and thicknesses
    thickness_variation=0.1,
    size_correlation=-0.5,  # a tow pressed flatter is wider
    correlation_length=[3.0, 2.0],  # mm, along the tows: the centrelines, the sections
    neighbour_correlation=0.6,  # neighbouring tows of a ply wander together
)
micro = model.generate(mg.Domain(size=(16.0, 16.0, 1.0), periodic=True), seed=1)
print(micro.summary()["deviation_in_plane"], micro.summary()["interpenetration"])
```

Each quantity is a stationary Gaussian process along the direction of the tows (the
position of the slices of a tomography), of a gaussian covariance (smooth paths) or an
exponential one (`variation_covariance`), periodic over the box so that the tows close on
themselves across its faces; the sizes are lognormal, of the mean of their tow. The
deviations move the nodes of the centrelines, the frames of the sections turn with them,
and the half sizes vary linearly between the nodes, in the point-wise functions of the
phases from which the textile is meshed. The summary gives the deviations, the
coefficients of variation and the correlation realized; the theory, the fractions of the
mean varying sections along the lengthened paths. A tow, aligned fibres in the matrix,
can be given by its constituents and the fibre fraction in the tows, the transversely
isotropic material of the composite cylinder assemblage, turned along the paths like any
tow (`morphogen.homogenization.unidirectional`):

```yaml
homogenization:
  materials:
    0: {young: 3.5, poisson: 0.35}            # epoxy (GPa)
    1:
      unidirectional:
        fibre: {hexagonal: [18.08, 6.54, 4.97, 232.05, 15.0]}  # carbon: E_L 230, E_T 16 GPa
        matrix: {young: 3.5, poisson: 0.35}
        fibre_fraction: 0.6
```

## Multi-material sandwiches

`sandwich` stacks layers of several materials along an axis (`axis`, z by default), the
armours against impacts and projectiles ([theory notes](theory.md) §205): a hard strike
face of ceramic tiles that blunts the projectile, plates of metal, cores that crush and
spread the load, fibrous layers that stop what passes by the tension of their fibres, and
the adhesives between them. `layers` lists them from the lower face of the box up (raised
by `offset`), each a mapping of its `thickness` and of its kind:

* a **plate** (no other key): the slab all of the phase of the layer;
* **tiles** (`tiles: square` or `hexagonal`): tiles whose centres lie `tile_size` apart (the
  side of the squares, the width across flats of the hexagons, joints included), separated
  by joints `joint` wide of the phase `matrix`, shifted in the plane by `offset`; they fill
  `((tile_size - joint) / tile_size)^2` of the plane, and a periodic box holds whole tiles
  (along the second axis of the plane, a whole number of `sqrt(3) tile_size` for hexagons);
* a **model** (`model`: a mapping with its `type`): any model of morphoGen realized in the
  box of the layer (the plane of the box, `box` thick, centred on the layer) — honeycombs,
  strut and plate lattices, TPMS, foams — its phase 0 the phase `matrix` of the layer, its
  others the phase of the layer, or the phases that `phases` maps them to;
* a **fabric** (`fabric`): `felt` (a nonwoven felt of curved fibres, mostly in its plane),
  `mat` (a chopped strand mat of straight strands without overlap, in its plane), `woven`
  (plies of a 2D weave) or `woven_3d` (a 3D weave), the other keys of the layer passed to
  its model (`curved_fibers`, `hardcore_fibers`, `woven_textile`): the `radius` and the
  `volume_fraction` of the fibres of felts and mats, the sizes of the yarns of weaves.

The phase of each layer is its rank from 1 (`phase` gives another one: layers of one
material share it), `matrix` is 0 by default, and the box beyond the stack is `outside`
(0). The theory gives the thickness of the stack and the share of each phase in it, from
the tiling, the plates and the theories of the models of the layers. The template
`armour_sandwich` is a hybrid armour of six layers:

```yaml
model:
  type: sandwich
  layers:                 # from the back face up
    - {name: felt, fabric: felt, thickness: 1.5, phase: 4, radius: 0.1, volume_fraction: 0.2}
    - {name: woven aramid, fabric: woven, thickness: 1.0, phase: 4, layers: 2,
       warp_spacing: 1.0, yarn_width: 0.9, yarn_thickness: 0.2}
    - {name: octet core, thickness: 2.0, phase: 3,
       model: {type: strut_lattice, cell: octet, cell_size: 2.0, volume_fraction: 0.15}}
    - {name: aluminium plate, thickness: 1.0, phase: 3}
    - {name: adhesive, thickness: 0.3, phase: 2}
    - {name: alumina tiles, tiles: square, tile_size: 4.0, joint: 0.3, offset: [2.0, 2.0],
       thickness: 2.5, phase: 1, matrix: 2}     # the joints: the adhesive
domain:
  size: [8.0, 8.0, 8.3]   # whole tiles and repeats of the weave
  periodic: true
  unit: mm
```

`morphogen.dynamics.armour` gives the closed forms by which the layers of an armour are
first compared: the areal density of a stack or of a realization, the impedances of the
layers, the shares of a stress wave transmitted and reflected at their interfaces and the
stress of an impact, the strain and the transverse wave of a yarn struck across (Smith et
al. 1958) and the velocity at which it breaks, Cunniff's figure of merit of fibres, and the
residual velocity of a projectile that perforates (Lambert & Jonas 1976; Recht & Ipson
1963):

```python
import yaml

import morphogen as mg
from morphogen.dynamics import armour

config = yaml.safe_load(open("armour_sandwich.yaml"))  # morphogen template armour_sandwich
model = mg.model_from_config(config["model"])
micro = model.generate(mg.Domain(size=(8.0, 8.0, 8.3), periodic=True, unit="mm"), seed=1)
image = micro.voxelize(voxel_size=0.05)
# densities in kg/m3 of the phases (alumina, adhesive, aluminium, aramid): 13.8 kg/m2
print(armour.areal_density(image, {1: 3900.0, 2: 1100.0, 3: 2700.0, 4: 1440.0}))

z_ceramic = armour.impedance(370e9, 3900.0, 0.22)  # E (Pa), density, Poisson's ratio
z_metal = armour.impedance(70e9, 2700.0, 0.33)
print(armour.transmission(z_ceramic, z_metal))  # (0.58, -0.42): a tension sent back
c = armour.wave_speed(90e9, 1440.0, wave="bar")  # the strain wave along a yarn: 7.9 km/s
print(armour.critical_velocity(0.035, c))  # 870 m/s: the yarn breaks at the impact beyond
print(armour.residual_velocity(900.0, 600.0, plug_ratio=0.2))  # 559 m/s
```

The realization is evaluated point by point, its layers of models by their own point
queries. Each phase has its implicit function — the distances to the faces of the plates and
to the tiles, the functions of the models of the layers, glued across the faces where a
phase continues, as the struts of a core on its skin ([theory notes](theory.md) §205) —,
from which the exact meshes are cut; explicit simulations of impacts on it run with
OpenRadioss ([explicit dynamics](dynamics.md)), its metals by the laws of Johnson and Cook
and of Zerilli and Armstrong.

## Precipitates

`precipitates` places particles of a shape in a matrix ([theory notes](theory.md)
§176–177): their sizes are equivalent diameters (`diameter`, any law; `{type: lsw, mean:
...}` the law of Lifshitz, Slyozov and Wagner of precipitates coarsened by Ostwald
ripening), their proportions an `aspect_ratio` (a plate or a lens: thickness over
diameter; a rod or a needle: length over diameter) or relative semi-axes (`axes`), the
cuboids rounded by an `exponent`. They are turned at random, `aligned` with the crystal of
the matrix (`crystal`, Bunge angles) or put on the variants of a family of its planes or
directions — the third axis of each, the normal of a plate or the axis of a needle, along
one of them — and placed at random at least `gap` apart (their distances exact, by the
algorithm of Gilbert, Johnson & Keerthi), as a Boolean model, on a `lattice` with a
`disorder`, in clusters, in rows or in bands:

```python
import morphogen as mg

# theta-prime plates on the {100} planes of a turned aluminium crystal (micrometres)
plates = mg.models.Precipitates(
    shape="plate",
    aspect_ratio=0.05,  # thickness over diameter
    diameter={"type": "lsw", "mean": 0.045},  # equivalent diameters, coarsened
    volume_fraction=0.03,
    orientation="{100}",
    crystal=[20.0, 35.0, 10.0],
    gap=0.005,  # the smallest distance between two plates
)
micro = plates.generate(mg.Domain.cube(1.0, periodic=True), seed=1)
spacing, gaps = micro.nearest()  # centre to centre, surface to surface (exact)
print(micro.summary(), gaps.min())
print(plates.theory())  # S_V, mean width, sections per area, mean free path...
# needles along <100> in clusters, rounded cubes on a lattice, spheres in bands
needles = mg.models.Precipitates(
    shape="needle",
    diameter=0.02,
    volume_fraction=0.01,
    orientation="<100>",
    placement="clustered",
    cluster_radius=0.08,
    cluster_size=10,
)
cubes = mg.models.Precipitates(
    shape="cuboid",
    exponent=8,
    diameter=0.1,
    volume_fraction=0.2,
    orientation="aligned",
    placement="lattice",
    disorder=0.1,
)
bands = mg.models.Precipitates(
    diameter=0.03,
    volume_fraction=0.05,
    placement="bands",
    spacing=0.2,
    band_width=0.05,
)
```

The realization is a structure of particles (`ParticleStructure`): its labels are the
precipitates then the matrix, each with its phase and orientation (the matrix that of its
crystal), so that the crystals of an FFT simulation turn with them; its phases have
implicit functions at any point for the exact meshes.

## The γ/γ' structure of superalloys

`superalloy` arrays rounded cuboids of γ' along the cube axes of the crystal of their
matrix ([theory notes](theory.md) §178): an `edge` (a number or a law), a `volume_fraction`
or a `channel_width` (the one sets the other: `f = (e/P)³ Γ(1 + 1/p)³ / Γ(1 + 3/p)` for the
period `P = e + w`), the `exponent` of their rounding, a `disorder` of their positions and the
smallest channel `min_channel` between two of them:

```python
import morphogen as mg

single = mg.models.Superalloy(
    edge={"type": "lognormal", "mean": 0.45, "std": 0.045},  # micrometres
    volume_fraction=0.6,
    exponent=8,
    disorder=0.3,
    min_channel=0.01,
    tertiary_fraction=0.005,  # tertiary gamma prime in the channels (phase 2)
    tertiary_diameter=0.02,
)
print(single.theory())  # channel width, period, specific surface, mean free path
micro = single.generate(mg.Domain.cube(2.5, periodic=True), seed=1)
print(micro.summary())  # cuboids, realized fractions, cells and offset of the array
# rafted after creep under a load along z: plates three periods wide across it
rafted = mg.models.Superalloy(edge=0.45, channel_width=0.08, rafting="N", raft_length=3)
# a turned crystal in a window: the array along its cube axes
turned = mg.models.Superalloy(edge=0.45, volume_fraction=0.6, crystal=[30.0, 20.0, 10.0])
window = turned.generate(mg.Domain.cube(2.0, periodic=False), seed=1)
```

## Harmonic structures

`harmonic` draws the harmonic structures of metals sintered from milled powders
([theory notes](theory.md) §179): the particles of the powder (`particle_diameter`, a
number or a law), the shell of fine grains of each (`shell_thickness`, or the
`shell_fraction` of the volume), and the sizes of the fine and coarse grains:

```python
import morphogen as mg

model = mg.models.Harmonic(
    particle_diameter={"type": "lognormal", "mean": 100.0, "std": 15.0},  # micrometres
    shell_fraction=0.4,
    fine_grain_size=8.0,
    coarse_grain_size=30.0,
)
micro = model.generate(mg.Domain.cube(300.0, periodic=True), seed=1)
print(micro.summary())  # particles, grains, shell thickness and fraction, 2 t S_V
image = micro.voxelize(shape=128)  # 1: the cores of coarse grains, 2: the network of shells
grains = micro.labels(shape=128)  # the coarse grains, then the fine ones
orientations = micro.orientations  # one crystal per grain
```

## Steels, titanium alloys and Widmanstätten structures

`steel`, `titanium` and `widmanstatten` fill the grains of a parent phase (the prior
austenite, the prior β) with the products of their transformations ([theory notes](theory.md)
§180–183): each parent grain takes a constituent by volume, divided into colonies of
lamellae, packets of laths or plates on the habit planes of the variants of an orientation
relationship (`morphogen.variants`: Kurdjumov–Sachs, Nishiyama–Wassermann, Burgers). Every
unit — a grain, a lamella of a colony, a lath, a film, a plate — is a label with its phase and
its crystal, so that an FFT simulation of crystal plasticity turns each with its own
orientation:

```python
import morphogen as mg

# a dual-phase steel: ferrite and lath martensite (micrometres)
dp = mg.models.Steel(
    grain_size={"type": "lognormal", "mean": 20.0, "std": 4.0},
    fractions={"ferrite": 0.8, "martensite": 0.2},
    packet_size=6.0,
    block_width=1.5,
    sub_block_width=0.75,
    lath_width=0.2,
    film_thickness=0.02,  # retained austenite between the laths
)
steel = dp.generate(mg.Domain.cube(60.0, periodic=True), seed=1)
print(dp.theory())  # the fractions of the phases
labels = steel.labels(shape=200)  # grains, laths, films: one crystal each
crystals = steel.orientations  # Bunge angles of the labels
# pearlite, bainite: colonies of lamellae, sheaves with films or inclined carbides
ferrite_pearlite = mg.models.Steel(
    fractions={"ferrite": 0.7, "pearlite": 0.3}, interlamellar_spacing=0.2, cementite_fraction=0.12
)
lower_bainite = mg.models.Steel(fractions={"bainite": 1.0}, bainite="lower")
# titanium: colonies of alpha lamellae of the Burgers variants, ribs of beta, alpha at the
# prior beta boundaries; bimodal, basketweave, equiaxed, martensite
ti = mg.models.Titanium(
    microstructure="lamellar",
    grain_size=150.0,
    colony_size=50.0,
    alpha_thickness=4.0,
    beta_thickness=1.0,
    boundary_alpha=3.0,
)
# Widmanstätten ferrite growing from allotriomorphs; the octahedral plates of a meteorite
sideplates = mg.models.Widmanstatten(
    pattern="sideplates", growth_length=30.0, allotriomorph_thickness=4.0
)
octahedrite = mg.models.Widmanstatten(
    pattern="intersecting", grain_size=100.0, plate_thickness=1.0, spacing=5.0
)
# a polycrystal damaged by creep: cavities on the boundaries, carbides on the triple lines,
# plates outside their free zones, microcracks on the boundaries across the load
damaged = mg.models.DefectivePolycrystalModel(
    grain_size=40.0,
    defects=[
        {
            "kind": "pores",
            "site": "faces",
            "diameter": 4.0,
            "fraction": 0.004,
            "dihedral_angle": 120,
        },
        {"kind": "precipitates", "site": "edges", "diameter": 3.0, "fraction": 0.002},
        {
            "kind": "precipitates",
            "site": "bulk",
            "shape": "plate",
            "aspect_ratio": 0.15,
            "diameter": 2.0,
            "fraction": 0.01,
            "orientation": "{100}",
            "pfz": 3.0,
        },
        {"kind": "cracks", "fraction": 0.15, "thickness": 1.0, "normal": [0, 0, 1], "angle": 30},
    ],
)

from morphogen import variants

T, planes = variants.variants("KS")  # the 24 variants and their {111} of the austenite
print(variants.disorientation_angle("KS", *variants.variant_pairs("KS")[0]))  # 10.53
```

## Dendrites and cells of solidification

`dendrites` draws the dendrites of solidification as clumps of capsules along the ⟨100⟩ of
their crystals ([theory notes](theory.md) §185), the interdendritic space (the eutectic, the
segregated last liquid) as the phase 0: columnar dendrites of a primary spacing λ1 in columnar
grains, equiaxed dendrites grown from nuclei until they meet, or the cells of rapid
solidification:

```python
import morphogen as mg

columnar = mg.models.Dendrites(
    morphology="columnar",
    primary_spacing=100.0,  # micrometres
    secondary_spacing=25.0,
    tertiary_spacing=8.0,
    grain_size=250.0,  # columnar grains across the axis
    axis=2,  # the growth direction
    solid_fraction=0.7,  # the radii of all the arms scaled to it
)
cast = columnar.generate(mg.Domain.cube(300.0, periodic=True), seed=1)
print(cast.summary())  # dendrites, arms, radius scale, solid fraction
equiaxed = mg.models.Dendrites(morphology="equiaxed", secondary_spacing=15.0, grain_size=120.0)
cells = mg.models.Dendrites(
    morphology="cellular", primary_spacing=1.0, wall_thickness=0.1, grain_size=20.0
)  # the cells of laser powder-bed fusion
```

## Cracked and interlocked media

`cracks` draws the cracks of rocks, concretes and ceramics as flat bodies in a matrix
([theory notes](theory.md) §186): oblate spheroids (`spheroid`, the penny-shaped cracks of the
mechanics of cracked solids, elliptic for an `elongation` below 1), `disc` or `polygon`
(the polygonal fractures of discrete fracture networks), of a law of diameters and an
aperture (`aspect_ratio`, over the diameter), their normals of a law of axes, at a crack
density, an area per unit volume or a number, as a Poisson network (`placement: poisson`,
the cracks intersect) or apart (`separated`, at least `gap` apart). The cracks are the phase
0, the matrix the phase 1; a crack is a label.

```python
import morphogen as mg

rock = mg.models.Cracks(
    shape="spheroid",
    diameter={"type": "power_law", "exponent": 3.0, "low": 0.1, "high": 0.35},
    aspect_ratio=0.05,  # the aperture over the diameter
    crack_density=0.3,  # (2 / π V) Σ A² / P, N <a³> / V for circular cracks
)
micro = rock.generate(mg.Domain.cube(1.0, periodic=True), seed=1)
micro.summary()  # crack density, P32, porosity, intersections, clusters, percolation, moduli
rock.theory()  # the same in closed form, and the self-consistent moduli
label, sizes, wraps = micro.clusters()  # the clusters and the axes they wrap around
joints = mg.models.Cracks(
    shape="polygon",
    sides=6,
    p32=1.5,
    diameter={"type": "power_law", "exponent": 3.5, "low": 1.5, "high": 4.5},
    normals={
        "type": "mixture",
        "weights": [0.4, 0.3, 0.3],
        "laws": [
            {"type": "von_mises_fisher", "kappa": 40, "axis": [0, 0, 1]},  # bedding
            {"type": "von_mises_fisher", "kappa": 25, "axis": [1, 0, 0]},
            {"type": "von_mises_fisher", "kappa": 25, "axis": [0.5, 0.866, 0]},
        ],
    },
)
```

The summary of a realization gives its crack density, its area of cracks per unit volume, its
porosity, the mean number of intersections of a crack (against the excluded volume of the
theory for a Poisson network), the shares of the isolated cracks and of the largest cluster,
the axes along which the network percolates, and the Young's, shear and bulk moduli of the
cracked solid over those of the matrix for non-interacting cracks (`poisson_ratio` of the
matrix); `CrackNetwork.effective_moduli` gives them for another Poisson's ratio. The sizes of
`{type: power_law, exponent, low, high}` (any model that takes a law of sizes) follow a
truncated power law.

`interlocking` builds the layers of topologically interlocked blocks ([theory
notes](theory.md) §187), held by a frame about them: `tilted` blocks over a `square` or
`hexagonal` tiling of a `tile_size` (the distance between neighbouring centres), their faces
tilted by `tilt` in turn around the tile, cut by the two faces of the layer (`thickness`);
the five Platonic solids, `tetrahedron`, `cube`, `octahedron`, `dodecahedron` and
`icosahedron`, a layer of one of them each, whole or cut (the tetrahedra on the square tiling,
each a quarter turn of its neighbours; the others on the hexagonal tiling, a threefold axis
across the layer, translates of one another, held by six of their faces); or `osteomorphic`
blocks of a length, `width` and curved ends of an `amplitude`, in rows in the bond of bricks.
`joint` opens joints between the blocks, `layers` stacks layers (each shifted by half a tile),
`offset` shifts the tiling over the box. The blocks are labels of the phase 1, the joints and
the space about them the phase 0.

```python
tetrahedra = mg.models.Interlocking(block="tetrahedron", tile_size=1.0, joint=0.02)
tetrahedra.theory()  # block volume, contact on half of each face, 2/3 of the slab, held
dodecahedra = mg.models.Interlocking(block="dodecahedron", joint=0.02)  # template platonic_solids
dodecahedra.theory()  # (15 - √5)/20 of each face against a neighbour touches it, 61 % of the slab
panel = mg.models.Interlocking(
    block="tilted", tiling="hexagonal", tilt=20.0, thickness=0.5, joint=0.02, layers=2
)
layer = panel.generate(mg.Domain((3.0, 3.4641016151377544, 1.0), periodic=True), seed=1)
bones = mg.models.Interlocking(
    block="osteomorphic", tile_size=1.0, width=0.5, thickness=0.4, amplitude=0.12, joint=0.02
)
```

A periodic box spans whole periods of the tiling (squares: twice the tile along x and y;
hexagons: the tile along x and √3 times it along y; osteomorphic blocks: their length and
twice the width of the rows); layers that fill a periodic box are shifted by half a layer,
so that its faces cut their middles.

## Granular assemblies

`granular` packs grains of convex shapes or of arms ([theory notes](theory.md) §188): a
`shape` of `morphogen.models.particles` (`sphere`, `spheroid`, `ellipsoid`, `cuboid`, `cube`,
`plate`, `rod`, `needle`, `lens`, the Platonic solids and other polyhedra) of an
`aspect_ratio` or relative `axes`, `jack` (three orthogonal arms through the centre, the
knucklebones of the game) or `tetrapod` (four arms along the directions of a tetrahedron) of
an `arm_ratio`, or a `mixture` of shapes in shares; their sizes are equivalent diameters of
any law. The grains are the phase 1, each a label; the void between them the phase 0.

```python
import morphogen as mg

spheres = mg.models.Granular(
    shape="sphere",
    diameter={"type": "lognormal", "mean": 1.0, "std": 0.2},
    packing="dense",  # hard-particle Monte Carlo: grown to their sizes
    volume_fraction=0.55,
)
bed = spheres.generate(mg.Domain.cube(10.0, periodic=True), seed=1)
bed.summary()  # fraction, mean coordination, fabric eigenvalues, order
rows, z = bed.coordination(0.02)  # the contacts and the number of each grain
solids = mg.models.Granular(
    mixture=[
        {"shape": k} for k in ("tetrahedron", "cube", "octahedron", "dodecahedron", "icosahedron")
    ],
    volume_fraction=0.45,
)
jacks = mg.models.Granular(shape="jack", arm_ratio=0.25, volume_fraction=0.2)
crystal = mg.models.Granular(packing="lattice", lattice="fcc", volume_fraction=0.7)
flakes = mg.models.Granular(shape="spheroid", aspect_ratio=0.3, orientation="aligned")
```

`packing: random` places the grains one after another where they overlap none (loose, up to
the jamming of the addition near 0.38 for spheres); `dense` grows them by hard-particle Monte
Carlo until they reach their sizes or jam — near 0.55 for spheres with this protocol, below
the random close packing of 0.64 that slower compressions reach; the summary gives the
smallest scale reached (1 when every grain has its size); `lattice` puts them on the sites of
a `cubic`, `bcc`, `fcc` or `hexagonal` lattice at the spacing of the fraction, with a
`disorder`. `orientation: aligned` keeps the axes of every grain along those of the box. A box
that is not periodic is a window of the periodic packing, its grains cut by its faces. The
summary measures the contacts (grains closer than `contact_gap` times their mean diameter),
the mean coordination, the share of the grains without contact, the eigenvalues of the fabric
tensor and its component along z, and the nematic order of the axes; the theory gives the
fraction of the maximally random jammed packing and of the densest known packing of a single
shape, and the isostatic coordination.

## Flat pores in layers

`layered_pores` gives the pores of a material laid layer after layer ([theory notes](theory.md)
§489). A `layer_height` and `zones` say where a pore lies: each zone takes its part of the `height`
of every layer, from the bottom up, and may have a `porosity`, a law of equivalent `diameter`,
relative semi-`axes` and an `orientation` of its own, those of the model otherwise. A pore lies flat:
its first semi-axis follows the orientation, its last is as close to the vertical as the first
allows. The pores are the phase 0, the matrix the phase 1.

The zones below are those that Zhang et al. (2027) found in a printed concrete: pores along the
filament `x` in the middle half of a layer, coarser ones across it below and above. The sizes and
the order are examples.

```python
import morphogen as mg


def directions(axis, order):
    """Directions in the plane of the layers, more often near an axis."""
    return {"type": "planar_von_mises", "direction": axis, "order": order}


coarse = {"type": "uniform", "low": 1.0, "high": 2.0}
fine = {"type": "uniform", "low": 0.7, "high": 1.3}
concrete = mg.models.LayeredPores(
    layer_height=10.0,
    porosity=0.02,
    axes=(2.0, 1.0, 0.6),
    zones=[
        {"height": 0.35, "diameter": coarse, "orientation": directions([0, 1, 0], 0.5)},
        {"height": 0.50, "diameter": fine, "orientation": directions([1, 0, 0], 0.5)},
        {"height": 0.15, "diameter": coarse, "orientation": directions([0, 1, 0], 0.5)},
    ],
)
wall = concrete.generate(mg.Domain(size=(20.0, 20.0, 20.0), periodic=True), seed=1)
print(wall.summary())  # the porosity and the number of pores of each zone
print(concrete.theory())  # porosity, pores and area of their surfaces per unit volume
```

`order` runs from 0, any direction of the plane alike, to 1, all along `direction`; it is the order
that [`orientation_profile`](measures.md#the-pores-of-a-stack-of-layers-by-their-height) measures on
a scan. Any other law of directions will do, also out of the plane. A periodic box must be a whole
number of layers high; `axis` puts the layers across another axis. The template is
`printed_concrete_pores`.

## Strands and ropes

`strand` lays wires in layers about a straight core ([theory notes](theory.md) §148):
`layers` from the axis out, each `wires` wires of one `radius` (or `diameter`) laid in
helices of `lay_length` (or `lay_angle`, degrees) in the `direction` Z (right-handed) or S.
A layer lies on the envelope of the one below (cross-lay: its wires cross those below at
points), or, of the lay of the layer below and twice its wires or as many, in its valleys
(equal lay: Seale and filler strands, its wires touching two below along lines); it closes
side by side when its wires touch before, and a `helix_radius` places it anywhere (the
overlaps reported). In a periodic domain the lay lengths are made periodic along the axis,
each lay a whole number of its periods (the wires of a layer of `n` wires repeat after a
period over `n`); `Strand.cell_length` gives the shortest such cell.

```python
import morphogen as mg

strand = mg.models.Strand(
    layers=[
        {"wires": 1, "radius": 2.675},
        {"wires": 6, "radius": 2.59, "lay_length": 228.44},
        {"wires": 12, "radius": 2.59, "lay_length": 456.88, "direction": "S"},
    ]
)
length = strand.cell_length()  # 38.07: one period of both layers
micro = strand.generate(mg.Domain(size=(27, 27, length), periodic=True))
micro.summary()  # radii, lay angles, statuses, metal area
```

`wire_rope` lays `strands` strands of `strand` layers about a core strand (`core:
strand`, the same strand; the layers of another; or `none`), each wire along a nested
helix — a helix about the axis of its strand in the Frenet frame of the helix of that axis
— regular lay when the outer layer of the strands runs the other way, Lang's lay when it
runs the same way. Its cell (`WireRope.cell_length`) repeats the rope after a whole number
of the periods of its strands, each strand the next one.

The mechanics of a strand ([theory notes](theory.md) §149–151) treats its wires as beams
whose sections deform, in contact and Coulomb's friction (the elements of contact of
Durville, on the intermediate geometries of the pairs of wires), in its cell periodic along
its axis under the strains of a beam (Saadat & Durville 2023): its tangent stiffness in
tension, torsion and bending against the thin-rod theory, and its bending under tension
with friction, the wires sticking then sliding:

```python
from morphogen.beams.elements import Material
from morphogen.homogenization.strands import strand_mechanics

res = strand_mechanics(
    micro.geometry,
    Material(210e3, 0.3),
    friction=0.2,
    tension=1e-3,
    curvature=1e-4,
    steps=5,
    cycle=True,
)
res.tangent  # d(N, M1, M2, M3) / d(axial strain, curvatures, twist)
res.thin_rods  # tension and torsion by the thin rods (Costello)
res.bounds  # Papailiou's bounds of the bending stiffness
res.curve  # the moment against the curvature: the hysteresis of the slips
```

In a run, the section `strand_mechanics:` of a configuration does the same for each
realization (the template `strand`, [configuration](configuration.md)), and the tab
Cables of the interface for a strand of the workspace.

## Printed beads

A part built by material extrusion is lighter and softer than its material by the place that
its beads leave between them. `printed_beads` lays beads of `width` and `height`, their
section rounded (`rounding` 1: half-round sides; 0: sharp, no gap between neighbours), along
the lines of an infill `pattern` ([theory notes](theory.md) §373 and §374). The `lines` turn
by the `angles` from layer to layer, at a density `infill` or an air `gap` from edge to edge;
the other patterns are `grid`, `triangles`, `trihexagon`, `cubic`, `quarter_cubic`, `octet`
and `gyroid`. `cell` gives the smallest periodic box.

```python
import morphogen as mg
from morphogen.homogenization import VOID, Material, homogenize
from morphogen.homogenization.gaps import gap_sample
from morphogen.homogenization.postprocess import engineering_constants

raster = mg.models.PrintedBeads(width=0.5, height=0.25, gap=0.25, angles=(45, -45))
beads = raster.generate(raster.cell(unit="mm"))
print(raster.theory()["volume_fraction"])  # 0.595: 2/3 less the rounded corners
phases = {0: VOID, 1: Material(young=2300.0, poisson=0.36)}  # MPa
sample = gap_sample(beads, phases, voxel_size=0.05)
found = homogenize(**sample, properties=("stiffness",))
print(engineering_constants(found["stiffness.periodic"]["tensor"])["G12"])  # in the plane, MPa

cubes = mg.models.PrintedBeads(width=0.45, height=0.2, pattern="cubic", infill=0.2)
print(cubes.cell().size)  # the cubes repeat after 48 layers
```

Rounded beads that touch part along a gap thinner than any voxel. An image alone closes it,
which makes the beads look bonded too widely: the stiffness across them comes out too large, by
10 to 30 % in solid layers (rounding 0.5, 8 to 32 voxels per layer), and by more in open infills.
`gap_sample` keeps these gaps, and so do the runs of a configuration by the FFT (`method: fft`,
linear elasticity and conduction, the void empty). Take 8 voxels or more per layer: the moduli
across the beads are within some 7 % at 8 voxels and 3 % at 16, and a contact thinner than a
voxel is cut.

Beads that touch are bonded over the flats of their sections. `bonded_width` (between layers)
and `bonded_height` (between the beads of a layer) set other bonds, those seen on a
micrograph for instance: larger, they fill the gap beside the contact; smaller, they leave the
rest of the contact open, which only `gap_sample` sees. `with_voids` then finds the rounding
that leaves the voids of the part:

```python
fused = mg.models.PrintedBeads(width=0.5, height=0.25, bonded_width=0.4, bonded_height=0.15)
print(fused.with_voids(0.04).rounding)  # rounder than beads bonded over their flats alone
```

`BeadStructure` takes beads given by their segments, and
[`printing.printed_solid`](printing.md#toolpaths) those of a toolpath or of a file of G-code,
with their perimeters. A bar holds its contour as well as its infill: against the
tests of Forés-Garriga et al. (2020), the moduli of the sparse bars come within 19 % on
average with it, nearly all too soft, and several times too low from the cell of the rasters
alone (§375). Wider bonds at the same weight stiffen the sparse bars printed upright by 12 to
15 %, those lying flat by 1 to 12 % and do not change those on their edge.

## Wires of accumulative drawing and bundling

`coextrusion` stacks the section of a wire drawn and bundled `stages` times ([theory
notes](theory.md) §156): a filament of niobium in its channel of copper Cu-0, `elements`
such hexagons (85: a hexagonal patch less its six corners; 7, 19, 37, 55, 61, 91…) in the
channel Cu-1 of a hexagon of the next stage, and so on, the last patch in the jacket:
`elements**stages` filaments. The `fractions` of the filaments and of the channels Cu-0 …
Cu-n fix the sizes of the stacking for the `diameter` of the wire (by default the smallest
side of the box across its `axis`); `core` makes the filaments tubes about cores of copper
(co-cylindrical wires). Phases: 0 outside the wire, 1 the filaments, `2 + k` the channels
Cu-k (the last one the jacket), `n + 3` the cores. The wire is a prism along its axis: a box
thin along it is enough. Its phases have implicit functions, distances in the section to the
outlines of the patches and to the discs (exact near the interfaces), which the conforming
meshes cut and the sections sample on their plane.

```python
import morphogen as mg
from morphogen.homogenization.coextrusion import hierarchical_wire, polycrystal_material
from morphogen.library import material

model = mg.models.Coextrusion(
    stages=2, elements=85, fractions=(0.447, 0.152, 0.175, 0.226), diameter=0.29
)
micro = model.generate(mg.Domain(size=(0.3, 0.3, 0.003), periodic=False, unit="mm"))
micro.summary()  # 7225 filaments 2.28 µm across; channels 0.319, 2.98 and 17.4 µm wide

# the polycrystals H0: <110> niobium, <111> and <100> copper, grains of aspect 10
niobium = material("niobium_crystal", "GPa")
copper = material("copper_crystal", "GPa")
nb = polycrystal_material(niobium, [(1.0, (1, 1, 0), 10.0)], aspect=10.0)
cu = polycrystal_material(copper, [(0.8, (1, 1, 1), 10.0), (0.2, (1, 0, 0), 10.0)], aspect=10.0)
wire = hierarchical_wire(nb, cu, model.fractions)  # the scales H1, H2 and the wire S
wire.constants()["S"]  # E1, nu12, K23, mu12, mu23 (GPa); the thermal conductivities
```

In a run, the section `coextrusion:` of a configuration homogenizes the wire with the
textures of each phase, the electrical conductivities of its channels narrowed by the
scattering of the electrons on their walls, their strengths and the proof stress of the
wire (the template `coextruded_wire`, [configuration](configuration.md)).

**Twisted wires.** `twist` gives the lay lengths of the stages, the wire first ([theory
notes](theory.md) §157): over its lay length, each patch turns once about the centre of its
element (the patch of the wire about its axis, each patch below about the centre of its
hexagon), right-handed for a positive length. The filaments follow nested helices, each
section keeps the volume fractions of the straight wire, and a twisted patch must stay in the
circle inscribed in its hexagon (a share of 0.75 of it for the whole patches, 0.81 for 85).
The box must then be long along the axis, and its images are computed slice by slice.

```python
model = mg.models.Coextrusion(
    stages=2, elements=19, fractions=(0.38, 0.2, 0.22, 0.2), twist=(2.0, 0.5)
)
micro = model.generate(mg.Domain(size=(1.0, 1.0, 2.0), periodic=False))
micro.summary()["helix_angle_0"]  # 57.1 degrees at the rim of the patch of the wire
```

## Accumulative stacking

`accumulative_stacking` carries the bundling into three dimensions ([theory
notes](theory.md) §157): a particle (`particle`: a ball or a cube) in a cube of the matrix is
an element; `stack x stack x stack` elements stacked in a wall make an element of the next
stage, and so on `stages` times, `stack**(3 * stages)` particles in a hierarchy of walls: W-0
between the particles, W-k between the stacks of stage k, the last one the can of the sample.
The `fractions` of the particles and of the walls W-0 … W-n fix the sizes for the side of the
sample (`size`, by default the smallest side of the box); a can of fraction 0 leaves the
stacks filling the cube, a periodic sample in a cubic box. Phases: 0 outside the sample, 1
the particles, `2 + k` the walls W-k, whose implicit functions are exact signed distances
(the conforming meshes, the sections on the plane).

```python
model = mg.models.AccumulativeStacking(
    stages=3, stack=2, fractions=(0.05, 0.19, 0.30, 0.46, 0.0), particle="ball"
)
micro = model.generate(mg.Domain.cube(1.0))
micro.summary()  # 512 balls 0.057 across; walls 0.021, 0.048 and 0.093 thick
```

The template `accumulative_stacking` homogenizes this periodic sample by FFT (balls of
niobium in walls of copper).

## Plate lattices

The plates of `plate_lattice` lie on the closest-packed planes of the cubic lattices,
through the nodes of the cubic cell: the {100} planes of the simple cubic lattice
(`cubic`: the faces of cubic cells), the {110} planes of the bcc lattice (`bcc`) and the
{111} planes of the fcc lattice (`fcc`: the faces of the tetrahedra and octahedra of the
octet truss, the octet plates of Berger et al. 2017), alone or mixed (`cubic+fcc`,
`cubic+bcc`, `cubic+bcc+fcc`...). Every plate is an infinite slab about its plane, the
plates cross at their junctions and wall closed cells; at low density they carry the load
as membranes, the stiffest isotropic architectures there are (Tancogne-Dejean et al.
2018):

```python
# the cubic and octet plates of Berger et al. (2017) at 10 %, in the ratio of thickness of
# an isotropic stiffness at low density (the octet plates 3 sqrt(3) / 8 as thick)
plates = mg.models.PlateLattice(cell="cubic+fcc", volume_fraction=0.1, isotropic=True)
print(plates.thicknesses)  # (0.01385, 0.00899): solved from the exact density
print(plates.theory())  # exact density and specific surface, first-order density
cell = plates.generate(mg.Domain.cube(1.0, periodic=True))
c = plates.membrane_stiffness(young=110e3, poisson=0.34)  # 6 x 6, Voigt (low density)

from morphogen.homogenization.postprocess import anisotropy

print(anisotropy(c)["zener_ratio"])  # 1: isotropic, at the upper Hashin-Shtrikman bounds

# the stiffness of the cell by finite elements on the exact mesh of its plates
from morphogen.homogenization import VOID, Material, homogenize
from morphogen.mesh import conforming_mesh

mesh = conforming_mesh(cell, size=0.2, phases="solid", order=2)  # its convex pieces
out = homogenize(mesh, {0: VOID, 1: Material(young=110e3, poisson=0.34)}, properties=["stiffness"])
# one family, a thickness, a list of thicknesses (with volume_fraction: their ratios); a
# shifted, turned or graded lattice (non-periodic samples)
cubic = mg.models.PlateLattice(cell="cubic", plate_thickness=0.05)
mixed = mg.models.PlateLattice(
    cell="cubic+bcc+fcc", plate_thickness=[2, 1, 1], volume_fraction=0.15
)
graded = mg.models.PlateLattice(
    cell="fcc",
    thickness_gradient=[0.01, 0.05],
    gradient_axis=2,
    rotation=[45, 0, 0],
    offset=[0.5, 0.5, 0.5],
)
```

The theory notes (§125) give the closed forms of the density, the stiffness of each family
and the design map of the isotropic mixtures (`12 f_cubic = 3 f_bcc + 8 f_fcc` for the
volume fractions of the families, whatever Poisson's ratio).

## Scale-rich networks

The networks of Both et al. (2026) grow ligaments one after another, each thinner than
the previous one, until they meet; in the plane:

```python
from morphogen.homogenization.postprocess import directional_modulus

# Both et al. (2026): 500 ligaments of thicknesses lambda_0 t^-0.6 at 40 % relative density
model = mg.models.ScaleRichNetwork(n_ligaments=500, decay=0.6, volume_fraction=0.4)
plane = mg.Domain(size=(1.0, 1.0, 1 / 512), periodic=False)  # one voxel thick
net = model.generate(plane, seed=1)
print(model.theory(plane))  # lambda_0 of the density, the jamming threshold...
print(net.metadata["summary"])  # ligaments, density, degrees, geometric anisotropy
print({k: v.exponent for k, v in net.statistics().items()})  # power-law tails
# aligned, polarized (tangential for the first 20 %), graded nucleation; a frame for a
# periodic cell (FFT, Bloch waves)
aligned = mg.models.ScaleRichNetwork(volume_fraction=0.4, angles=[0, 90])
swirl = mg.models.ScaleRichNetwork(
    volume_fraction=0.4, pole=[0.5, 0.5], pole_angle=90, polarized_fraction=0.2
)
cell = mg.models.ScaleRichNetwork(volume_fraction=0.4, frame=0.006).generate(plane, seed=1)
# the elastic anisotropy E_min / E_max of a stiffness tensor C, in plane strain
# eta = directional_modulus(C, np.linspace(0, np.pi, 361)).min() / ....max()
```

In 3D, the plates or the beams of Fig. 6a of Both et al. (2026) fill the box:

```python
cube = mg.Domain(size=(1.0, 1.0, 1.0), periodic=False)
# plates: closed cells
plates = mg.models.ScaleRichNetwork(dimension=3, n_ligaments=2000, decay=0.5, volume_fraction=0.3)
cells = plates.generate(cube, seed=1)
print(plates.theory(cube))  # first plate area, lambda_0, jamming, tails 5/2...
print(cells.volume_fraction, cells.areas[:5], cells.degrees().mean())
# beams: open cells, struts
beams = mg.models.ScaleRichNetwork(
    dimension=3, element="beams", n_ligaments=500, decay=0.3, volume_fraction=0.15
)
struts = beams.generate(cube, seed=1)
segments = struts.segments()  # the beams as capsules (meshing, STL)
# layers, vertical walls, shells about a pole, a gradient along z
layers = mg.models.ScaleRichNetwork(
    dimension=3, volume_fraction=0.3, orientation={"type": "aligned", "direction": [0, 0, 1]}
)
shells = mg.models.ScaleRichNetwork(
    dimension=3,
    volume_fraction=0.3,
    pole=[0.5, 0.5, 0.5],
    pole_angle=90,
    nucleation_gradient=[1, 4],
    gradient_axis=2,
)
image = cells.voxelize(shape=128)
# the elastic anisotropy E_min / E_max of a 3D stiffness C (homogenization.postprocess):
# e = spatial_modulus(C, sphere_directions()); eta = e.min() / e.max()
```

`examples/scale_rich_networks.py` reproduces the laws of the paper and the anisotropy of
its networks, `examples/scale_rich_networks_3d.py` those of plates and beams.

## Struts on aperiodic tilings

The struts of `aperiodic_tiling` lie along the edges of tilings that cover the plane or
space without any period. The quasi-periodic tilings of the automata (Penrose rhombi,
Ammann–Beenker tiles, golden rhombohedra) come from de Bruijn's dual method; their
offsets are drawn on their torus and the tiling translated with them, so that the window
of a domain is a uniformly placed window of the infinite tiling (stationary realizations,
[theory notes](theory.md) §202). Periodic domains take their periodic approximants
(`approximant`: an order), the same tiles in a rectangle or a cube that the box holds a
whole number of times; `period()` gives its size. The pinwheel triangles (legs 1 and 2)
come from Conway's substitution, turned at random: their orientations are infinitely many.
The aperiodic monotiles of Smith, Myers, Kaplan and Goodman-Strauss (2024) come from the
substitutions of their clusters: the hat (eight kites, with one reflected hat in 1 + τ⁴)
and the spectre (fourteen equal edges, never reflected), windows of large supertiles,
turned at random. The tilings by substitution have no periodic approximant: their
domains are not periodic.

```python
import morphogen as mg

# a window of a Penrose lattice in the plane (a slice one voxel thick)
penrose = mg.models.AperiodicTiling(tiling="penrose", edge=1.0, radius=0.06)
micro = penrose.generate(mg.Domain(size=[12.0, 12.0, 0.025], periodic=False), seed=1)
print(micro.metadata["summary"]["tiles_thick"], micro.metadata["summary"]["tiles_thin"])
print(penrose.theory()["strut_length_per_area"])  # 2.462 per edge: P / 2a

# the cubic approximant 1/1 of the icosahedral tiling at 10 %, two periods per axis, and
# the stiffness of its frame of beams (in units of the modulus of the struts)
model = mg.models.AperiodicTiling(
    tiling="icosahedral", edge=1.0, volume_fraction=0.1, approximant=1, frame_stiffness=True
)
cell = model.generate(mg.Domain(size=2 * model.period(), periodic=True), seed=1)
print(cell.metadata["summary"]["frame_C11"], cell.metadata["summary"]["frame_C44"])

# a Penrose tiling stacked in layers of prisms (decagonal), the pinwheel triangles, and
# the aperiodic monotiles: hats (their reflected ones counted) and spectres
prisms = mg.models.AperiodicTiling(tiling="penrose", radius=0.05, dimension=3)
pinwheel = mg.models.AperiodicTiling(tiling="pinwheel", radius=0.05)
hats = mg.models.AperiodicTiling(tiling="hat", edge=1.0, radius=0.06)
window = hats.generate(mg.Domain(size=[16.0, 16.0, 0.025], periodic=False), seed=1)
print(window.metadata["summary"]["tiles_direct"], window.metadata["summary"]["tiles_mirror"])
spectres = mg.models.AperiodicTiling(tiling="spectre", edge=1.0, radius=0.06)
```

The command line takes them as the other models: `morphogen template aperiodic_tiling`
writes the configuration of the icosahedral approximant, `morphogen template
penrose_lattice` that of the planar window, `morphogen template hat_lattice` that of a
window of hats.

## Auxetic structures

An auxetic structure widens when stretched: a mechanism of its cell moves it in every
direction at once ([theory notes](theory.md) §192 and §193). Each model exposes the parameter
of its mechanism, so that a configuration is swept along it at fixed ribs, and its theory
gives the periods of its cell, the kinematic Poisson's ratios along the mechanism
(`nu12_kinematic`: the contraction along the second axis under a stress along the first;
`nu13_kinematic` and `nu31_kinematic` in space) and, where they are known in closed form,
the small-strain ratios and moduli over the modulus of the solid (`E1`, `E2`, `nu12`,
`nu21`, `G12`). The cells of the plane are prisms along `axis`; a periodic domain holds whole
cells (`cell_domain` gives one). The frame of beams of a realization
(`micro.frame()`, which `network_frame` takes as well) gives the stiffness of any lattice at
low density: ribs of rectangular sections per unit depth in the plane, struts of circular
sections in space, rigid nodes and units; the voxels and the implicit functions give it at
finite density (FFT, finite elements on conforming meshes).

* `auxetic_lattice`: `re_entrant` (inclined ribs `rib_length` at `angle` from the first
  axis, negative for re-entrant cells, ribs `length_ratio` times longer along the second),
  `double_arrowhead` (nested chevrons sharing their tips, `length_ratio` the inner over the
  outer ribs), `star_3`, `star_4`, `star_6` (stars whose re-entrant vertices are joined by
  links `length_ratio` edges long, `angle` the half angle of their points), `missing_rib`
  (crosses turned alternately by `angle`, their arms meeting at their ends), the chiral
  lattices `tetrachiral`, `hexachiral`, `trichiral`, `anti_tetrachiral` and
  `anti_trichiral` (rings of `node_radius` and ligaments tangent to them, `wrap` the turn of
  the nodes that winds the ligaments), and in space `re_entrant_3d`, `double_arrowhead_3d`
  and `chiral_3d` (`thickness` the diameter of the struts).
  `corner_radius` rounds the inner corners of the plane cells made of straight ribs, as a drawing
  gives them ([theory notes](theory.md) §427). `morphogen.models.ribs` cuts specimens of them:
  `lattice_ribs` keeps the whole ribs between two grips, `rib_piece` makes the part
  ([how to pull it](properties.md#specimens-between-two-grips)).
* `rotating_units`: `squares`, `rectangles` (`aspect`), `rhombi` (`rhombus_angle`) and
  `triangles` of side `size`, turned alternately from their closed tiling by half the
  `opening`, joined by hinges of `hinge_width`.
* `perforated_auxetic`: `slits` (cuts of `slit_width` stopping a `ligament` short of their
  neighbours), `ellipses` (`aspect`) and `peanuts` (`shape`, the coefficient of `r = r0 (1 +
  shape cos 2φ)`) at a `porosity`, alternately along the two axes of a square array of
  `cell_size`, and the `slots` of cubes: three families of slots through the cell, the slits
  of the three planes.
* `kirigami`: a sheet of `length` by `width` (by default the domain across `axis`),
  centred in the domain, cut by the pattern of a `string` of the line notation of kirigami
  ([kirigami.md](kirigami.md)): the rectangle less its holes and the slots of its cuts, the
  cuts of zero width as slots of `cut_width` (the kerf of the tool; finer voxels than it),
  a slot that starts on a free edge run `overcut` beyond it, the solids added back; in a
  domain that is not periodic, its convex pieces of at most eight vertices give the
  implicit function and `theory()` the exact share of the material.
* `archimedean_kirigami`: the cell of a `tiling` (`3.3.3.3.3.3`, `4.4.4.4`, `6.6.6`,
  `3.3.3.3.6`, `3.3.3.4.4`, `3.3.4.3.4`, `3.4.6.4`, `3.6.3.6`, `3.12.12`, `4.6.12`,
  `4.8.8`, in any order, with powers or by name) of `edge` `l`, its slits `cut_width` wide
  turned by `asin((ligament + cut_width)/edge)` about their vertex, counterclockwise for
  `handedness` 1, each as long as keeps the `neck` from the nearest cut that is not
  parallel to it; the prism of the cell along `axis`, its slots as capsules: exact
  implicit functions. `theory()` gives the periods, the angle, the exact porosity, the
  lengths of the slits, the slenderness of the ligaments, the narrowest wall and whether the
  design meets the conditions of the paper. The sheet itself
  (`model.sheet`, `morphogen.kirigami.archimedean`) gives the finite sheets, their cut
  files and the moduli of the cell ([kirigami.md](kirigami.md), §9).

```python
import morphogen as mg
from morphogen.homogenization.networks import frame_stiffness

lattice = mg.models.AuxeticLattice(cell="re_entrant", angle=-30.0, length_ratio=2.0, thickness=0.05)
lattice.theory()  # periods, kinematic ratios (-1, -1), E1, E2, nu12, nu21, G12
micro = lattice.generate(lattice.cell_domain((3, 2)), seed=1)
frame_stiffness(micro.frame()).engineering()  # the Masters and Evans forms, exactly
chiral = mg.models.AuxeticLattice(cell="hexachiral", node_radius=0.25, thickness=0.02, wrap=20.0)
chiral.period  # smaller than without wrap: the ligaments wind on the nodes
squares = mg.models.RotatingUnits(unit="squares", opening=30.0, hinge_width=0.02)
squares.theory()["nu12_kinematic"]  # -1
sheet = mg.models.PerforatedAuxetic(pattern="ellipses", porosity=0.15, aspect=6.0)
sheet.theory()["porosity"]  # 0.15, exact
cut = mg.models.Kirigami(string="P8x16S1/2O0[H12@0,0;V12@0,1/2]N9E4", cut_width=0.2)
cut.theory(mg.Domain((72.0, 64.0, 2.0), periodic=False))["volume_fraction"]  # 0.96770, exact
```

The frames of thin ribs reproduce the closed forms: the re-entrant honeycomb exactly (the
model of flexure and stretching of Masters and Evans is that of its beams), the double
arrowhead and the rotating units along their mechanisms, the hexachiral and anti-tetrachiral
lattices at -1 and the moduli of their rigid nodes within 0.5 %. They also show what the
paths of the parameters do not: the tetrachiral lattice shears under a stress along its axes
and its ratio vanishes, the trichiral one is not auxetic and the anti-trichiral one only for
large nodes (as measured by Alderson et al. 2010), the stars are auxetic for sharp points
only, and the missing rib lattice of thin ribs has the ratio -0.6 at every turn of its
crosses. At finite density, the finite elements of the plane of the re-entrant honeycomb
(t/l = 0.1) and of perforated sheets give their ratios: from 0.08 for circular holes to -0.41
for ellipses of aspect 6 at a porosity of 0.15, and -0.91 to -0.99 for slits whose ligaments
thin from 0.16 to 0.04 of their spacing, toward the -1 of the rotating squares; the FFT gives
-0.50 for the slotted cube in every direction. `examples/auxetics.py` draws the Poisson's ratio
of each family along the parameter of its mechanism, closed forms against frames and finite
elements.

### Pixelated cells

`pixelated_cell` is a cell of square pixels: a quadrant of `n × n` pixels, solid or void, and its
mirror images across its sides ([theory notes](theory.md) §420). The quadrant is written row by
row from the top, `"1000/1111/0001/0001"`. Few bits, a cell that prints without support, and a list
that can be complete: `morphogen.design.pixel_quadrants` gives every cell in one piece whose
pixels do not meet at corners alone, once each (37 of 3 × 3 pixels, 1,663 of 4 × 4, 292,908 of 5 × 5).
Many of them are auxetic.

`pixel_moduli` computes their moduli all together, so that a whole design space is ranked in
seconds, here for the force that a cube of each cell passes on under a striker:

```python
import morphogen as mg
from morphogen.design import format_quadrant, pixel_quadrants
from morphogen.dynamics import Striker, drop_screen
from morphogen.homogenization import pixel_moduli

quadrants = pixel_quadrants(4)  # the 1,663 cells
moduli = pixel_moduli(quadrants, 0.45, plane="strain")  # over the modulus of the solid
stiffness = 50e6 * moduli["E2"] * 0.05  # N/m: cubes of 50 mm, a solid of 50 MPa
drops = drop_screen(stiffness, Striker(mass=2.0, speed=1.0), [(0.6, 2e-3)])
best = drops["peak_force"].argmin()
print(format_quadrant(quadrants[best]), drops["peak_force"][best])  # N

cell = mg.model_from_config(
    {"type": "pixelated_cell", "quadrant": format_quadrant(quadrants[best]), "pixel": 1.0}
)
micro = cell.generate(cell.cell_domain(), seed=1)
```

The moduli are those of small strains. They tell where to look; the few cells that remain go
through [a model of the drop](dynamics.md#drop-tests).

## Templates

`morphogen template` lists the example configurations, and the [gallery](gallery.md)
shows each with its image. Among them, nested and bio-inspired structures:
`hierarchy` (an octet truss of cubic lattices of cubic lattices, three levels homogenized
one after the other), `nested_grains` (27 grains of about twenty subgrains turned by 1 to 3°),
`cox_nanocomposite`, `coated_spheres`, `hierarchical_lattice`, `menger_sponge`, `nacre`,
`bouligand`, `wood`, `osteons`, `trabecular_bone`, `vascular_tree`. Fibres and lattices:
`hardcore_fibers`, `curved_fibers`, `random_walk_fibers` (bending fibres packed by forces
to 0.35), `contact_fibers` (the same drawn into contact, Keilmann et al. 2026),
`long_fibers` (a unidirectional composite at 0.6 misaligned by 3°), `woven_textile` (a 3D
orthogonal carbon/epoxy composite, its tows turned along their paths, its stiffness by
finite elements on the conforming mesh of its exact geometry), `armour_sandwich` (a hybrid
armour: alumina tiles on an aluminium plate, an octet core, woven aramid and a felt), `cross_linked_fibers` (entangled carbon fibres bonded by epoxy, Chatti et al.),
`delaunay_network` (a fibre network on the edges of a Delaunay triangulation, Ban et
al.), `plate_lattice` (the isotropic cubic and octet plates of Berger et al. at 10 %, its
stiffness by finite elements on the exact mesh of its plates), `graded_lattice` (an octet lattice graded and turned, with its STL surface for
additive manufacturing), `microgen` (a sheet of Schoen's I-WP surface built by
Microgen, 3MAH). Dead leaves and Torquato's models: `sequential_dead_leaves`,
`transparent_dead_leaves`, `dense_packing`, `penetrable_spheres`, `reconstruction`,
`hyperuniform_cells`. Jeulin's random functions: `boolean_function`, `dead_leaves_function`,
`alternate_function`, `dilution_function`, and the tessellation `function_tessellation`.
