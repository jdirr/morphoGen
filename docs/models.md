# Models of microstructures

A model holds the parameters of a random set or of a deterministic architecture, with the
closed-form characteristics of the set when they exist (`model.theory()`: volume
fraction, specific surface, covariance, integral range...). `model.generate(domain,
seed)` draws one realization of it in a box, periodic or not; the same seed gives the
same realization. morphoGen has 66 models, listed below by family, and takes the shapes of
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
| `hardcore_spheres` | Non-overlapping spheres by random sequential addition, or dense random packings grown by the Lubachevsky–Stillinger algorithm (up to about 0.64) |
| `sphere_chains` | Chains of equal spheres along an axis, their axes placed at random in the plane across them: the particles that a field aligned before the matrix set (magnetorheological elastomers cured in a field); one chain in a periodic box is a lattice of chains, cubic in a cube |

### Fibres and layers

| Model | Description |
|---|---|
| `boolean_cylinders` | Boolean model of finite fibres (cylinders or spherocylinders) of any law of the axes, with its exact covariance along any direction (Peyrega et al. 2009) and integral range; their sections meshed in the plane by their exact contours, flat caps, coatings and shells included |
| `poisson_fibers` | Infinite fibres on Poisson lines (Dirrenberger et al. 2014), isotropic or of any law of directions, with their exact covariance along any direction |
| `curved_fibers` | Curved fibres: worm-like chains whose tangents decorrelate along the contour (nonwovens, entangled networks), circular arcs of distributed radii of curvature (as in PuMA) or helices (crimp); a Boolean model or fibres without overlap; hollow (lumens); their sections meshed in the plane by their exact contours |
| `hardcore_fibers` | Non-overlapping fibres (spherocylinders) by random sequential addition, isotropic, aligned or planar, with a minimal gap; hollow (lumens); their sections meshed in the plane by their exact contours |
| `random_walk_fibers` | Bending fibres without overlap at high volume fractions (Altendorf & Jeulin 2011): random walks whose steps follow a von Mises–Fisher law between the main direction of their fibre (isotropic, aligned, planar, Schladitz's beta law, or mixtures of laws, as the orthotropic glass fibres of the 2014 paper) and the previous step, packed by repulsions against springs on the segments and the joints after an initial placement of least overlap (Altendorf, Jeulin & Willot 2014), then drawn into contact by the contact forces of Keilmann, Redenbach & Willot (2026); their sections meshed in the plane by their exact contours |
| `long_fibers` | Long fibres along an axis, the unidirectional composites: their sections a random packing (to 0.8) or a hexagonal or square array with a disorder, the fibres parallel or misaligned by an RMS angle (waving together over correlation lengths along and across them, or each on its own), monodisperse or polydisperse; their sections meshed by their exact contours, the ply's stiffness, conductivities and expansion estimated from them (`homogenization.misaligned`) |
| `cross_linked_fibers` | Entangled cross-linked fibres (Mezeix et al. 2009; Chatti et al. 2018, 2020): straight fibres, infinite on Poisson lines or finite, isotropic or in the Gaussian girdle of moulded fibres, bonded by cross-links (phase 2) at a fraction of their contacts, with the exact mean spacing of the contacts and cross-links |
| `delaunay_network` | Fibre networks on the edges of the periodic Delaunay triangulation of Poisson or hard-core points (Ban et al. 2016), in space or in a plane, cross-linked at every node (15.5 fibres per node in space, 6 in a plane), with the stiffness of their frame of beams |
| `random_laminate` | Layers of random thicknesses with holes through the thin layers (nanolayered films, Bironeau et al. 2016) |
| `woven_textile` | Woven composites: warp and weft tows of elliptic, lenticular or power-ellipse sections along crimped paths, 2D weaves (plain, twill, satin, basket) in plies and 3D weaves (orthogonal, layer-to-layer and through-thickness angle interlocks) of any binding depth, with or without stuffer warps; the variability of the tows along their paths (their centrelines, widths and thicknesses, as measured by tomography), periodic, correlated between neighbours; the tows a partition of their union, each segment with the orientation of its material for anisotropic tows, the tows from their fibres and matrix (composite cylinders), meshed from their exact geometry for the finite elements, each element turned with its tow; nominal fractions, crimps and thickness in closed form |
| `strand` | Stranded structures: layers of helical wires about a straight core, laid Z or S, cross-lay (each layer on the envelope of the one below, its wires crossing those below at points) or equal lay (Seale and filler wires in the valleys of the layer below, touching two of its wires), closed side by side or at given radii and lay angles; periodic along the axis of a periodic domain (the lay lengths of each lay made whole numbers of their periods in the cell); the phases by layer or merged; the exact distances to the tubes of the wires; the mechanics of the cell of a strand, its wires beams in contact and friction (Durville), in the runs (`strand_mechanics`) and the interface (tab Cables) |
| `wire_rope` | Ropes of strands (wire ropes, cables of strands): `strands` strands of given layers laid in helices about a core strand (an independent wire rope core, the layers of another strand, or none), on the core or closed side by side, regular or Lang's lay; each wire along a nested helix, a helix about the axis of its strand in the Frenet frame of the helix of that axis; periodic along the axis (the lay of the rope and those of the layers of its strands); the phases of the layers of the core strand, then of the strands |

### Tessellations and polycrystals

| Model | Description |
|---|---|
| `voronoi`, `laguerre` | Poisson–Voronoi and Laguerre tessellations (Poisson germs, germs of sphere packings, or stealthy hyperuniform germs: disordered but regular cells): polycrystals with random orientations, multiphase mosaics, grain-boundary phases |
| `seeded_laguerre` | Grains grown from ellipsoidal seeds (MicroStructPy: Hart & Rimoli 2020): seeds of laws of equivalent diameters and of ratios a/b and b/c, their axes at random or aligned with the box, broken down into the spheres of their medial surfaces and placed the largest first within an overlap tolerance; the grain of a seed is the union of the Laguerre cells of its spheres, elongated and turned as the seed, of two or more phases and of crystal orientations; the seeds of each phase of their own laws, amorphous phases merged into one region (a matrix, a glass; a void left out of the meshes); boxes and cubes, or rectangles and squares in the plane (`shape: box`); ellipses in the plane (`dimension: 2`: columnar grains); meshed grain by grain, and verified against their seeds on their exact cells (`exact_grains`, the figures and the tool *Grains and their seeds*; [theory notes](theory.md) §115–§118) |
| `nested_grains` | Grains with subgrains: the germs of a finer tessellation in each grain, the subgrains turned by small angles from the crystal of their grain (low-angle boundaries), laths along an axis of the crystal; or grains filled with another model turned with their crystals (lamellar colonies, precipitates) |
| `ebsd` | Measured polycrystals: windows of an orientation map (EBSD: `.ang` and `.ctf` files), its grains found from the disorientations of its points, each with its mean orientation |

### Metallic alloys

| Model | Description |
|---|---|
| `precipitates` | Precipitates of a shape — spheres, spheroids, sharp or rounded cuboids, plates, rods, needles, lenses, the Platonic solids and other polyhedra — of a law of equivalent diameters (the law of Lifshitz, Slyozov and Wagner of coarsened precipitates) and of aspect ratios, turned at random, aligned with the crystal of the matrix, on the variants of a family of its planes or directions (θ' on {100}, T1 on {111}, β'' along <100>) or after a law of their axes; placed at random with an exact smallest gap between their surfaces, as a Boolean model, on a lattice with a disorder, in clusters, in rows or in bands; their specific surface, mean width, sections per unit area and mean free path in closed form ([below](#precipitates), [theory notes](theory.md) §171–172) |
| `superalloy` | The γ/γ' structure of nickel-based superalloys: rounded cuboids of γ' on the cubic array of the crystal of the matrix, at a volume fraction or a width of the γ channels, scattered in edge and position a smallest channel apart; rafted after creep into plates across the load (N-type) or rods along it (P-type); tertiary γ' in the channels; the fraction, the channel width and the specific surface in closed form ([below](#the-γγ-structure-of-superalloys), [theory notes](theory.md) §173) |
| `harmonic` | Harmonic structures: powder particles of a law of diameters (a Laguerre tessellation of packed spheres) whose shells of fine grains, of a thickness or a volume fraction, join into a network around cores of coarse grains, each core divided among grains of its own particle; crystal orientations per grain; the cores and the shells two phases with exact implicit functions ([below](#harmonic-structures), [theory notes](theory.md) §174) |
| `steel` | Steels in their prior austenite grains: polygonal ferrite, pearlite (colonies of lamellae of ferrite and cementite of a spacing and a fraction), lath martensite (packets on the close-packed planes of the austenite, blocks of pairs of Kurdjumov–Sachs or Nishiyama–Wassermann variants, sub-blocks, laths, films of retained austenite), upper and lower bainite (sheaves of laths, films or inclined carbides), retained austenite, allotriomorphs; every unit with its crystal ([below](#steels-titanium-alloys-and-widmanstätten-structures), [theory notes](theory.md) §175–176) |
| `titanium` | Titanium alloys in their prior β grains: lamellar colonies and basketweave of α lamellae of the Burgers variants with ribs of β and grain-boundary α, bimodal (primary α among transformed β), equiaxed (intergranular β), α' martensite, β; every unit with its crystal ([theory notes](theory.md) §177) |
| `widmanstatten` | Widmanstätten structures: plates on the habit planes of the variants of a relationship in their parent grains, as sideplates grown from the boundaries (Widmanstätten ferrite) or as the intersecting plates of a family (the octahedrites of iron meteorites), with allotriomorphs ([theory notes](theory.md) §178) |
| `defective_polycrystal` | Polycrystals with defects on their sites: pores and precipitates in the grains (any shape, on the variants of their grain, outside zones free of precipitates), on the boundaries (lenses of a dihedral angle along the normals of the faces), along the triple lines (needles) and at the quadruple points (spheres), without overlap; films and cracks on a fraction of the area of the boundaries, all or those across a direction ([theory notes](theory.md) §179) |
| `dendrites` | Microstructures of solidification: columnar dendrites (trunks at a primary spacing in columnar grains, secondary and tertiary arms along the ⟨100⟩ of their crystal at their spacings), equiaxed dendrites (six primary arms and their branches stopped at the boundaries of their grains), at a solid fraction, the interdendritic space a phase; the columnar cells of rapid solidification with their walls ([below](#dendrites-and-cells-of-solidification), [theory notes](theory.md) §180) |

### Cracked, interlocked and granular media

| Model | Description |
|---|---|
| `cracks` | Pre-cracked media: penny-shaped (oblate spheroids, elliptic or circular), disc or polygonal cracks of a law of diameters (a truncated power law over decades of sizes) and of normals (isotropic, sets of joints of Fisher's law, mixtures), at a crack density, an area per unit volume (P32) or a number, intersecting (a Poisson network) or apart; the clusters of their intersections and their percolation (wrapping around the periodic box), the mean number of intersections against the excluded volume, the moduli of the cracked solid for non-interacting cracks and by the self-consistent scheme of Budiansky and O'Connell ([below](#cracked-and-interlocked-media), [theory notes](theory.md) §181) |
| `interlocking` | Topologically interlocked layers: blocks whose faces over the edges of a square or hexagonal tiling are tilted in turn, so that each block is held by its neighbours (the tetrahedra, cubes and octahedra that interlock among them, whole or cut by the faces of the layer), or osteomorphic blocks in rows whose curved ends, convex and concave in turn, hold each block between its two neighbours; joints, stacked layers; their volumes, contacts, shares and the linear programs that show them held ([below](#cracked-and-interlocked-media), [theory notes](theory.md) §182) |
| `granular` | Discrete assemblies: packings of grains of a law of equivalent diameters and of a shape or a mixture of shapes — spheres, spheroids and ellipsoids, sharp or rounded cuboids, cylinders, plates, rods, lenses, the Platonic solids and other polyhedra, jacks (the knucklebones of the game: three orthogonal arms) and tetrapods — placed at random, packed densely by hard-particle Monte Carlo or on a lattice, turned at random or aligned; their exact volumes, contacts, mean coordination, fabric tensor and orientational order, the reference fractions of jammed and densest packings ([below](#granular-assemblies), [theory notes](theory.md) §183) |

### Random functions and reconstructions

| Model | Description |
|---|---|
| `gaussian_excursion` | Excursions of Gaussian random fields (bicontinuous porous media) |
| `dead_leaves` | Dead leaves of spheres or spheroids: mosaics of non-convex grains, families of leaves of their own sizes, finite coverage over a background, with their exact covariances (Jeulin 1997) |
| `transparent_dead_leaves` | Excursions of the random function of transparent leaves (Jeulin 1997), with its exact covariance |
| `reconstruction` | Stochastic reconstruction (Yeong & Torquato 1998): a lattice annealed to the two-point probability and lineal-path function of a Debye medium, a model or an image; or (`method: gradient`, as MCRpy) its cells relaxed and descended to the two-point probability at every lag, from the closed forms of a model or from an image, a volume from a planar section (§114) |
| `image` | The microstructure of an image — a tomography, a stack of sections, a section — segmented into its phases (Otsu's thresholds, or its own phases) and described by implicit functions at any point (the iso-surfaces of its interpolated grey levels), in windows at its origin or drawn at random for each realization; a tomography of a particulate composite comes with morphoGen ([theory notes](theory.md) §107) |

### Lattices, foams and TPMS

| Model | Description |
|---|---|
| `tpms` | Ten surfaces: gyroid, Schwarz P and D, Neovius, Schoen's I-WP and F-RD, Fischer–Koch S, the lidinoid, split P and I2-Y; the network on either side of the surface or the sheet, at a level, a volume fraction or a profile of the fraction along an axis (graded TPMS, [theory notes](theory.md) §140) |
| `tpms_layers` | Layers of a TPMS for composites of several materials: the bands of the levels of a surface (the sheet, then the layers on both of its sides) or of a network, at given volume fractions, whose closed bodies tile the box ([theory notes](theory.md) §145) |
| `spinodoid` | Spinodoids (Kumar et al. 2020): the level of a sum of waves of one wavelength in random directions, isotropic or within cones about the axes (lamellar, columnar, cubic), network, sheet or the other network, at a fraction or graded; periodic in periodic boxes; their specific surface by Rice's formula ([theory notes](theory.md) §141) |
| `strut_lattice` | Cubic, BCC, FCC, octet, Kelvin, diamond, pyrochlore, octahedral and rhombic dodecahedral lattices, or cells of one's own struts, with solid or hollow struts; reinforced along an axis (bcc-z, fcc-z), curved struts ([theory notes](theory.md) §144); rotated and functionally graded lattices (non-periodic samples); their sections meshed in the plane by their exact contours |
| `plate_lattice` | Plate lattices: closed cells walled by plates on the closest-packed planes of the cubic lattices, the {100} (`cubic`), {110} (`bcc`) and {111} (`fcc`, the octet plates) planes and their mixtures (Berger et al. 2017; Tancogne-Dejean et al. 2018), of a thickness or an exact relative density, in the ratio of an isotropic stiffness at low density (`isotropic`, which reaches the Hashin–Shtrikman bounds); turned, shifted and graded; the exact density and specific surface, the stiffness of the membranes at low density, exact meshes of their convex pieces ([below](#plate-lattices)) |
| `random_lattice` | Strut lattices with missing struts and displaced nodes, with their rigidity (Maxwell–Calladine); their sections meshed in the plane by their exact contours |
| `hierarchical_lattice` | Hierarchical lattices of (hollow) tubes: frames of generation G of regular octahedra (Rayneau-Kirkhope, Mao & Farr 2012); their sections meshed in the plane by their exact contours |
| `fractal_sponge` | Menger sponge, Vicsek fractal, Cantor dust and any iterated function system on a cubic grid |
| `open_foam` | Open-cell foams and trabecular bone: struts on the edges of relaxed, elongated Voronoi cells, at a given relative density, with their framework and the stiffness of its frame of beams |
| `level_set_foam` | Open- or closed-cell foams as level sets of the distance fields of packed aligned ellipsoids: Plateau-border struts of controlled curvature thickening towards the nodes, at a given thickness or solid fraction (Degdeg & Dirrenberger); `calibrate_seeds` fits the seeds to measured section radii |
| `scale_rich_network` | Scale-rich networks (Both et al. 2026): ligaments of thicknesses `lambda_0 t^-alpha` grown one after another from points of the voids until they meet, extruded prisms; their thicknesses, lengths and degrees span orders of magnitude (power-law tails `1 + 1/alpha`, 3 and 3); the relative density in closed form (mean field) or solved on each realization, the jamming threshold; uniform, aligned or polarized ligaments, gradients of nucleation, a frame for periodic cells; in 3D (`dimension: 3`), plates that split convex voids into closed cells (areas and degrees of tails 5/2, the density and the jamming threshold in closed form) or beams grown until they touch (open cells, a mean-field density) |

### Automata and growth

| Model | Description |
|---|---|
| `cellular_automaton` | Two-phase structures grown by a cellular automaton from noise: annealing (bicontinuous), majority, conserved volume fraction, any `B/S` rule; on squares or cubes, triangles, hexagons, Penrose rhombi, Ammann–Beenker tiles, prisms, BCC or FCC cells, golden rhombohedra (quasi-periodic tilings in periodic boxes: their periodic approximants) |
| `activator_inhibitor` | Turing patterns of Young's activator–inhibitor automaton (spots, stripes, labyrinths) |
| `reaction_diffusion` | Gray–Scott reaction–diffusion patterns (spots, worms, labyrinths, holes), on the grid or the cells of any tiling |
| `nucleation_growth` | Nucleation and growth of grains (JMAK kinetics): Voronoi or Johnson–Mehl polycrystals, partially crystallized structures, faceted grains, Potts coarsening |
| `aggregation` | Diffusion-limited, Eden and ballistic aggregates: fractal clusters and deposits |
| `tile_assembly` | Compatible assemblies of building blocks: polarized blocks (combinatorial metamaterials), pipe networks |
| `branching` | Vascular trees, roots and corals grown by space colonization, radii by Murray's law |
| `spinodal` | Spinodal decomposition by the Cahn–Hilliard equation (spectral, semi-implicit): bicontinuous or droplet patterns of two phases at a fraction of the lever rule and an age of their coarsening (as `t^(1/3)`), the wavelength of the early decomposition as the unit of length (§113) |

### Bio-inspired structures

| Model | Description |
|---|---|
| `nacre` | Brick-and-mortar stacks of mineral tablets, polygonal or staggered bricks |
| `bouligand` | Twisted plywoods of fibres (arthropod cuticles, fish scales), periodic fibre families |
| `honeycomb` | Prismatic cells: hexagonal, square or random honeycombs; softwood with radial files, growth rings and rays; the honeycombs and wood without rays meshed exactly in their plane, their lumens polygons |
| `osteons` | Haversian bone: osteons with canals and cement lines, remodelled one after another (dead leaves) |

### Combinations and nested models

| Model | Description |
|---|---|
| `combination` | Union, intersection, difference and complement of models; inclusions in a matrix, e.g. a polycrystal; nested models (each fills the phase 1 of the previous one); the unions of unions of spheres and segments, and their differences where those removed lie within the first, meshed in the plane by their exact contours |
| `hybrid` | Two models blended across a plane, a cylinder or a sphere (multi-morphology architectures, Yang et al. 2014): a gyroid into a Schwarz P, a strut lattice at the core of a TPMS; any two models with implicit functions, bounded before they are blended ([theory notes](theory.md) §142) |
| `part` | A part ready to print: any two-phase model filling a box, a cylinder, a tube, a sphere or a closed surface read from a file (STL, OBJ, PLY), with a shell along its boundary, the skins of a sandwich and the supports of a beam; TPMS whose cells wrap around the axis of a tube (`cells_around`) ([theory notes](theory.md) §143) |
| `cox_spheres` | Spheres clustered in the phase 1 of another model: Cox models of nanocomposites (particles in aggregates), hard-core or not |
| `coating` | A coating (interphase) around the phase 1 of any model, or a shell inside it: hollow spheres, fibres and struts, core–shell particles |
| `hierarchy` | Models nested in the phases of others at any number of scales, four or five deep: lattices whose struts are lattices, porous walls, fibres of fibrils, grains of lamellae; each level any model, in the frame of the members or grains of the level above; homogenized level by level |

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
fibre, strut, sphere, cell or layer: uniform, lognormal, truncated normal, discrete), the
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

## Precipitates

`precipitates` places particles of a shape in a matrix ([theory notes](theory.md)
§171–172): their sizes are equivalent diameters (`diameter`, any law; `{type: lsw, mean:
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
    shape="needle", diameter=0.02, volume_fraction=0.01, orientation="<100>",
    placement="clustered", cluster_radius=0.08, cluster_size=10,
)
cubes = mg.models.Precipitates(
    shape="cuboid", exponent=8, diameter=0.1, volume_fraction=0.2,
    orientation="aligned", placement="lattice", disorder=0.1,
)
bands = mg.models.Precipitates(
    diameter=0.03, volume_fraction=0.05, placement="bands", spacing=0.2, band_width=0.05,
)
```

The realization is a structure of particles (`ParticleStructure`): its labels are the
precipitates then the matrix, each with its phase and orientation (the matrix that of its
crystal), so that the crystals of an FFT simulation turn with them; its phases have
implicit functions at any point for the exact meshes.

## The γ/γ' structure of superalloys

`superalloy` arrays rounded cuboids of γ' along the cube axes of the crystal of their
matrix ([theory notes](theory.md) §173): an `edge` (a number or a law), a `volume_fraction`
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
([theory notes](theory.md) §174): the particles of the powder (`particle_diameter`, a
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
§175–178): each parent grain takes a constituent by volume, divided into colonies of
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
    packet_size=6.0, block_width=1.5, sub_block_width=0.75, lath_width=0.2,
    film_thickness=0.02,  # retained austenite between the laths
)
steel = dp.generate(mg.Domain.cube(60.0, periodic=True), seed=1)
print(dp.theory())  # the fractions of the phases
labels = steel.labels(shape=200)  # grains, laths, films: one crystal each
crystals = steel.orientations  # Bunge angles of the labels
# pearlite, bainite: colonies of lamellae, sheaves with films or inclined carbides
ferrite_pearlite = mg.models.Steel(fractions={"ferrite": 0.7, "pearlite": 0.3},
                                   interlamellar_spacing=0.2, cementite_fraction=0.12)
lower_bainite = mg.models.Steel(fractions={"bainite": 1.0}, bainite="lower")
# titanium: colonies of alpha lamellae of the Burgers variants, ribs of beta, alpha at the
# prior beta boundaries; bimodal, basketweave, equiaxed, martensite
ti = mg.models.Titanium(microstructure="lamellar", grain_size=150.0, colony_size=50.0,
                        alpha_thickness=4.0, beta_thickness=1.0, boundary_alpha=3.0)
# Widmanstätten ferrite growing from allotriomorphs; the octahedral plates of a meteorite
sideplates = mg.models.Widmanstatten(pattern="sideplates", growth_length=30.0,
                                     allotriomorph_thickness=4.0)
octahedrite = mg.models.Widmanstatten(pattern="intersecting", grain_size=100.0,
                                      plate_thickness=1.0, spacing=5.0)
# a polycrystal damaged by creep: cavities on the boundaries, carbides on the triple lines,
# plates outside their free zones, microcracks on the boundaries across the load
damaged = mg.models.DefectivePolycrystalModel(
    grain_size=40.0,
    defects=[
        {"kind": "pores", "site": "faces", "diameter": 4.0, "fraction": 0.004,
         "dihedral_angle": 120},
        {"kind": "precipitates", "site": "edges", "diameter": 3.0, "fraction": 0.002},
        {"kind": "precipitates", "site": "bulk", "shape": "plate", "aspect_ratio": 0.15,
         "diameter": 2.0, "fraction": 0.01, "orientation": "{100}", "pfz": 3.0},
        {"kind": "cracks", "fraction": 0.15, "thickness": 1.0, "normal": [0, 0, 1],
         "angle": 30},
    ],
)

from morphogen import variants

T, planes = variants.variants("KS")  # the 24 variants and their {111} of the austenite
print(variants.disorientation_angle("KS", *variants.variant_pairs("KS")[0]))  # 10.53
```

## Dendrites and cells of solidification

`dendrites` draws the dendrites of solidification as clumps of capsules along the ⟨100⟩ of
their crystals ([theory notes](theory.md) §180), the interdendritic space (the eutectic, the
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
cells = mg.models.Dendrites(morphology="cellular", primary_spacing=1.0, wall_thickness=0.1,
                           grain_size=20.0)  # the cells of laser powder-bed fusion
```

## Cracked and interlocked media

`cracks` draws the cracks of rocks, concretes and ceramics as flat bodies in a matrix
([theory notes](theory.md) §181): oblate spheroids (`spheroid`, the penny-shaped cracks of the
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
    shape="polygon", sides=6, p32=1.5,
    diameter={"type": "power_law", "exponent": 3.5, "low": 1.5, "high": 4.5},
    normals={"type": "mixture", "weights": [0.4, 0.3, 0.3], "laws": [
        {"type": "von_mises_fisher", "kappa": 40, "axis": [0, 0, 1]},  # bedding
        {"type": "von_mises_fisher", "kappa": 25, "axis": [1, 0, 0]},
        {"type": "von_mises_fisher", "kappa": 25, "axis": [0.5, 0.866, 0]},
    ]},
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
notes](theory.md) §182), held by a frame about them: `tilted` blocks over a `square` or
`hexagonal` tiling of a `tile_size` (the distance between neighbouring centres), their faces
tilted by `tilt` in turn around the tile, cut by the two faces of the layer (`thickness`);
the Platonic `tetrahedron`, `cube` and `octahedron`, whole or cut; or `osteomorphic` blocks
of a length, `width` and curved ends of an `amplitude`, in rows in the bond of bricks.
`joint` opens joints between the blocks, `layers` stacks layers (each shifted by half a tile),
`offset` shifts the tiling over the box. The blocks are labels of the phase 1, the joints and
the space about them the phase 0.

```python
tetrahedra = mg.models.Interlocking(block="tetrahedron", tile_size=1.0, joint=0.02)
tetrahedra.theory()  # block volume, contact on half of each face, 2/3 of the slab, held
panel = mg.models.Interlocking(block="tilted", tiling="hexagonal", tilt=20.0,
                               thickness=0.5, joint=0.02, layers=2)
layer = panel.generate(mg.Domain((3.0, 3.4641016151377544, 1.0), periodic=True), seed=1)
bones = mg.models.Interlocking(block="osteomorphic", tile_size=1.0, width=0.5,
                               thickness=0.4, amplitude=0.12, joint=0.02)
```

A periodic box spans whole periods of the tiling (squares: twice the tile along x and y;
hexagons: the tile along x and √3 times it along y; osteomorphic blocks: their length and
twice the width of the rows); layers that fill a periodic box are shifted by half a layer,
so that its faces cut their middles.

## Granular assemblies

`granular` packs grains of convex shapes or of arms ([theory notes](theory.md) §183): a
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
    mixture=[{"shape": k} for k in ("tetrahedron", "cube", "octahedron", "dodecahedron",
                                    "icosahedron")],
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
finite elements on the conforming mesh of its exact geometry), `cross_linked_fibers` (entangled carbon fibres bonded by epoxy, Chatti et al.),
`delaunay_network` (a fibre network on the edges of a Delaunay triangulation, Ban et
al.), `plate_lattice` (the isotropic cubic and octet plates of Berger et al. at 10 %, its
stiffness by finite elements on the exact mesh of its plates), `graded_lattice` (an octet lattice graded and turned, with its STL surface for
additive manufacturing), `microgen` (a sheet of Schoen's I-WP surface built by
Microgen, 3MAH). Dead leaves and Torquato's models: `sequential_dead_leaves`,
`transparent_dead_leaves`, `dense_packing`, `penetrable_spheres`, `reconstruction`,
`hyperuniform_cells`.
