# Architecture

This page describes how morphoGen is built: its layers, its packages, its data model,
its main algorithms, its tests and its performance. It is written for those who change
the code. The [configuration reference](configuration.md) describes the configuration
files, the commands and the files of a run. The [API reference](api.md) and the
docstrings describe every module and function. The [theory notes](theory.md) give the
formulas, and the [specification](specification.md) gives the requirements.

## 1. Overview

morphoGen is a Python library with two front ends: the command line (`morphogen`, in
`cli/`) and the interface in the browser (`morphogen gui`, in `gui/`). Both call the
functions that a Python script calls.

The library falls into nine layers, from the foundations to the front ends. The map
of the program, `morphogen.architecture`, keeps them, and `morphogen map` prints them
with what each package does (`morphogen map homogenization`: the modules of a package,
by theme). A test keeps this table in step with that map.

| Layer | Packages and modules | Role |
|---|---|---|
| Foundations | `domain`, `image`, `units`, `primitives`, `seeding`, `distributions`, `orientations`, `texture`, `variants`, `theory`, `symmetry`, `settings`, `stopping`, `gpu` | boxes, grids and voxel images; the units of length; random numbers, laws of sizes and directions; symmetries, crystals and their textures; threads, devices and stops |
| Generation | `models`, `automata`, `design`, `iga`, `kernels` | the models of microstructures and their realizations, the processes that grow them, their design, and the compiled kernels behind them |
| Geometry and files | `mesh`, `io`, `viz` | meshes of the realizations, files of images, meshes and geometries, figures |
| Measures | `analysis`, `morphology`, `imaging` | measures of voxel images and of the exact geometry, segmentation, models fitted to images, synthetic images for digital volume correlation |
| Computation | `homogenization`, `fracture`, `contact`, `beams`, `continua`, `micromorphic`, `coupling`, `learning` | apparent properties and the solvers behind them, loading paths, waves, plates, fracture, contact, beams, generalized continua, couplings, behaviours learned from data |
| Materials and behaviours | `library`, `behaviours` | the materials of the phases by name, their constitutive behaviours assembled from bricks and identified on tests, on the material points of the computation |
| Studies | `config`, `pipeline`, `parallel`, `rve`, `results`, `benchmarks`, `interop`, `architecture`, `doctor` | configuration files, runs of realizations (processes, job arrays, MPI), statistics of volume elements, databases of results, the benchmarks open to other codes, the exchanges with other programs and libraries, the map of the program and the programs and packages it finds |
| Applications | `optimization`, `structures`, `lattices`, `printing`, `laser`, `kirigami`, `laminates`, `shells`, `dynamics`, `validation` | complete studies of one application: the optimization of cells and parts, parts from CAD files, lattice structures of struts, additive manufacturing, laser-treated sheets, kirigami sheets, composite laminates and pressure vessels, panels and shells of variable stiffness, explicit dynamics, simulations compared with experiments |
| Front ends | `cli`, `gui` | the command line and the interface in the browser, which call the functions that a script calls |

A study goes through stages, and the command line lists its commands by stage
(`morphogen --help`), as the interface groups its tabs under the same headings
(create, characterize, simulate, export and compare):

* **Create a microstructure** (list and describe the models, generate realizations, grow, design and optimize them): `models`, `template`, `run`, `view`, `alloy`, `fit-rule`, `optimize`, `hops`; in the interface, *Create*
* **Characterize it** (measure images and realizations, find the model of an image, textures, percolation, the stiffness of frames): `analyze`, `identify`, `texture`, `percolation`, `frame-stiffness`; in the interface, *Characterize*
* **Give the materials their behaviours** (the library of materials, behaviours of bricks and their identification on tests, Z-mat and MFront, behaviours learned from data): `materials`, `behaviour`, `zmat`, `mfront`, `learn`; in the interface, *Materials & behaviours*
* **Simulate** (apparent properties, the periodic element of cells of any shape, properties in every direction, waves, compression and indentation, parts from CAD files, lattice structures of struts, printability, laser-treated sheets, kirigami sheets, dynamics): `homogenize`, `periodic`, `directional`, `bands`, `compress`, `indent`, `structure`, `lattice`, `printability`, `laser`, `kirigami`, `radioss`; in the interface, *Simulate*
* **Export and compare** (convert images, meshes and geometries, run other programs on them, CAD files, the benchmarks that compare codes, the analysis of parts checked on published references): `export`, `amitex`, `calculix`, `code-aster`, `opensg`, `openfoam`, `cad`, `benchmark`, `verify`; in the interface, *Export & compare*
* **Run studies and gather their results** (split runs and job arrays, their status and merge, RVE scaling laws, databases of results and Ashby charts): `submit`, `status`, `merge`, `fit`, `db`, `ashby`
* **Interfaces and settings** (the interface in the browser or in a window, the versions and settings, the programs and packages found, the map of the program): `gui`, `desktop`, `info`, `doctor`, `map`

From Python, `import morphogen as mg` loads every package (2 s), so that no function called in a
thread has one to load, and reaches the names of the interface (`mg.Domain`, `mg.models`,
`mg.homogenization`...). A command such as `morphogen status` loads only what it uses
(`morphogen._lazy`; `tests/test_architecture.py` keeps both so).

**Imports between layers.** The layers are those of the imports. A module imports, when
it is imported, only the packages of its layer and of the layers below; a lower layer
reaches a higher one only from inside a function, when that function is called (the
models of parts and of particles take their surfaces from `mesh` that way). The packages
of one layer may import each other (`io` and `mesh` do), but no cycle of imports joins
packages of different layers. `architecture.imports()` reads these imports from the
sources, and a test keeps the rule (`tests/test_architecture.py`). One import at the top
of a module breaks it, for its reason (`architecture.EXCEPTIONS`):

| Importer | Imported | Why |
|---|---|---|
| `models` (Generation) | `kirigami` (Applications) | the models kirigami and archimedean_kirigami cut the patterns of the application (its notation, its Archimedean tilings), which imports no other package |

The pairs of packages joined upwards inside functions are listed too, each with what it is
for (`architecture.DEFERRED`), and the same test compares the list with the sources. Before
adding one, see whether the code that is called belongs to a lower layer.

The map draws the layers, their packages and the imports at the top of their modules.
Point at a package to see what it imports and what imports it, and its role
(`architecture.map_svg()`; [the map alone](_static/architecture_map.svg)):

<object data="_static/architecture_map.svg" type="image/svg+xml" class="architecture-map"
        style="width: 100%; aspect-ratio: 1200 / 810;"
        aria-label="The layers of morphoGen, their packages and the imports between them">
  <img src="_static/architecture_map.svg" alt="The layers of morphoGen and their imports">
</object>

A study flows through these layers as follows.

```text
configuration file --> config --> pipeline --> parallel: processes, job arrays, MPI ranks
                                     |
                                     | one item per realization, each with its own seed
                                     v
Model --generate(domain, seed)--> Microstructure: exact geometry, nothing discretized
                                     |
            +------------------------+-------------------------+
            | voxelize               | implicit functions      | to_dict
            v                        v                         v
       VoxelImage               TetMesh, TriMesh            JSON file
       measures, FFT solver     FE solvers, other codes
            |                        |
            +------------+-----------+
                         v
   records --> results tables, run.json --> rve (statistics, sizes), results (database)
```

1. `config.load_config` reads a configuration file (YAML, JSON or TOML) and checks it.
   It returns a `RunConfig`: the model, the domain, the voxels or the mesh, the measures,
   the homogenization and the outputs. The files of the other commands (`laser`, `lattice`,
   `optimize`, `structure`, `learn`) have their own loaders; `config.FILE_KINDS` lists the
   kinds of files, the section that tells each and its command. A wrong value is a
   `ConfigError` that names its key and what is expected: a loader never converts a value
   with a bare `dict`, `list` or `float`, but with the converters of `config/_checks.py`
   (`_mapping`, `_items`, `_float`, `_integer`, `_file`...), and the objects that it builds
   with `as_number` and `as_numbers` of `_utils`, or `read_numbers` for the arguments of a
   function. YAML is read and written by `_utils.read_yaml` and `write_yaml`, for which `70e9`
   is a number (PyYAML takes it for a text). A mapping given from Python is made that of a file
   first, once for every kind (`_utils.with_lists`: tuples, arrays, sets, numbers of NumPy).
2. `pipeline.run` lists the realizations as items. Each item has a seed derived from the
   seed of the run (`seeding`), so the results do not depend on how the items are spread.
   `parallel` runs the items in processes, in the tasks of a job array or on MPI ranks.
   `parallel.realization(cfg, k)` gives the domain and the seed of the item `k`, to the
   runs and to the commands and the interface that show a realization.
3. For each item, `model.generate(domain, seed)` returns a microstructure: the exact
   description of one realization (centres and radii, fibre axes, germs, Fourier modes).
4. The pipeline turns it into what the study needs: a voxel image (`voxelize`), a
   conforming or exact mesh (`mesh`), or the values of its implicit functions at points.
5. `analysis` and `morphology` measure it. `homogenization` computes its apparent
   properties and follows its loading paths.
6. Each item writes a record. The pipeline writes the results tables from the records,
   and `run.json` with the configuration, the versions and the timing: one function for a
   run at once, for a task and for the merge of the tasks (`pipeline._write_run`). In RVE
   studies, `rve` fits the statistics and writes the report. `results` adds the run to a
   database when the configuration asks for it. `_utils.to_jsonable` and `json_text` write
   in JSON what it has not (a path, a date, an array, a material).

## 2. Package layout

The repository:

```text
src/morphogen/       the package
tests/               the test suite (§5)
docs/                this documentation; the scripts of its figures in gallery/, tutorials/
examples/            scripts of complete studies and benchmarks
benchmarks/          the results that the codes sent for the benchmarks, their references
changes/             the entries of the change log since the last release, a file each
tools/               refresh.py: the files written from the code, written again; changelog.py;
                     ci_local.sh: the jobs of the continuous integration on one machine
packaging/           conda-forge recipe, desktop application, JupyterLab installers
paper/               the paper that presents morphoGen
.github/workflows/   continuous integration, documentation site, builds and releases
```

The package, one line per subpackage and per important module. The
[API reference](api.md) and the docstrings give the details. Names that start with an
underscore are private ([stability of the interface](stability.md)).

```text
src/morphogen/
  __init__.py         the names of "import morphogen as mg": Domain, VoxelImage, export...
  domain.py           Domain (box, periodicity, unit) and Grid (its voxels)
  image.py            VoxelImage: a 3D array with spacing, origin, periodicity, metadata
  units.py            the names of the units of length and their metres, the unit of a sample
  primitives.py       spheres and segments, with their periodic images
  seeding.py          reproducible random numbers: seeds derived from the seed of a run
  distributions.py    laws of positive scalars: radii, lengths, weights
  orientations.py     laws of fibre axes; random crystal orientations
  variants.py         orientation relationships of phase transformations, and their variants
  texture.py          crystallographic textures, disorientations, pole figures
  symmetry.py         symmetry groups of periodic cells, their irreducible representations
  theory.py           closed forms of stochastic geometry shared by the models
  config/             configuration files: a module per section, their checks, RunConfig
  pipeline.py         runs of configurations: batches, RVE and window studies, outputs
  parallel.py         processes, job arrays, MPI; records, merge, job scripts
  results.py          database of the runs (SQLite) and Ashby charts
  architecture.py     the map of the program: layers, packages, themes, stages (morphogen map)
  doctor.py           the optional packages and the programs found (morphogen doctor)
  settings.py         number of threads; BLAS on one thread beside the compiled kernels
  stopping.py         the steps of long computations: where they stop, how far they are
  gpu.py              the device of the FFT solvers: CPU or NVIDIA GPU (CuPy)
  _public.py          the public names, for the API reference and its test
  _lazy.py            what a command loads: the packages that it uses, on their first use
  _jit.py             njit and prange: Numba, its caches follow what a kernel compiles in
  _platform.py        settings of the process that depend on the operating system
  templates/          example configurations (morphogen template <name>)
  kernels/            compiled Numba kernels: arrays in, arrays out
    raster.py         rasterization and signed distances of unions of spheres and segments
    rsa.py            random sequential addition of spheres and spherocylinders
    packing.py        dense packings of hard spheres (Lubachevsky–Stillinger)
    convex.py         convex particles: implicit and support functions, GJK distances
    shapes.py         distances of capsules, rings, polygons and holes of periodic cells
    ...               other kernels: dead leaves, fibres, textiles, seeds, watershed
  models/             the models and the kinds of their realizations
    base.py           Model, Microstructure, param, the registries of models and kinds
    union.py          PrimitiveUnion: unions of spheres and segments
    tessellation.py   Tessellation: Voronoi and Laguerre cells
    lattice_field.py  LatticeField: a phase per cell of a regular lattice
    tiling_field.py   TilingField: a phase per cell of another tiling
    particles.py      ParticleStructure: convex particles and their clumps
    shapes.py         ShapeStructure: solids minus holes in a cell; the beams of the cell
    implicit.py       helpers of the implicit functions of the phases
    pieces.py         smooth pieces of unions, for meshes that follow sharp edges
    affine.py         the affine anisotropy of any model
    combination.py    set operations of models; inclusions in a matrix
    nested.py         models placed in or around the phases of others
    hierarchy.py      models nested at any number of scales
    ...               one module per family of models (see models.md)
  automata/           cellular automata, reaction-diffusion, growth; on lattices and tilings
  design/             tile assemblies, constraint solvers, rigidity of frameworks, search
  optimization/       topology optimization of periodic cells (MMA); active structures
  iga/                isogeometric analysis of NURBS patches; shape optimization
  mesh/               meshes
    tetra.py          TetMesh: 4-node or 10-node tetrahedra of a box
    conforming.py     conforming_mesh: tetrahedra that follow the interfaces of the phases
    exact.py          meshes of the exact geometry, without a background grid
    octree.py         adaptive octrees of a box and their tetrahedra
    polyhedra.py      exact cells of Voronoi and Laguerre tessellations
    polycrystal.py    meshes of polycrystals, grain by grain
    regularize.py     removal of the small features of cell complexes
    curved.py         10-node elements whose nodes lie on the interfaces
    triangles.py      TriMesh: meshes of the plane
    voxel.py          hexahedral meshes of voxel images
    surface.py        triangle surfaces by marching cubes
  analysis/           measures of voxel images: covariance, chords, percolation...
    measures.py       the named measures of configurations and of the command line
  morphology/         measures on the exact geometry; segmentation; models fitted to images
  imaging/            synthetic images for DVC: optics, deformations, series, texture, subsets (imaging.md)
  homogenization/     apparent properties and their solvers
    core.py           boundary conditions, loadings, solutions; mixed loadings condensed
    apparent.py       the entry points: make_problem, homogenize
    _properties.py    the table of the properties of homogenize, and how each is computed
    materials.py      materials of the phases, turned by the orientations of the grains
    fe.py             finite elements on tetrahedral meshes
    solvers.py        direct, multigrid and Krylov solvers of the FE systems
    amg.py            smoothed-aggregation algebraic multigrid
    fft.py            FFT solver of periodic voxel images
    gpu.py            the FFT solvers on the GPU
    xfem.py           extended finite elements: interfaces that cut a regular grid
    plane.py          finite elements of the plane
    nonlinear.py      loading paths: the periodic element, time steps, Newton's method
    paths.py          macroscopic loadings that vary in time, and the responses to them
    behaviours.py     behaviours of the integration points: von Mises and Hill plasticity
    crystal.py        crystal plasticity
    porous.py         porous plasticity
    laws.py           viscoelasticity, hyperelasticity, damage
    finite.py         finite strains: behaviours and total Lagrangian elements
    behaviours.cu     CUDA kernels of the behaviours on the GPU
    mfront.py         MFront behaviours in the solvers
    zmat.py           material files of Z-mat
    postprocess.py    engineering constants, anisotropy, normalized values
    directional.py    properties in every direction: moduli, waves, tensors, their extremes
    packed_beds.py    flow through packed beds: permeability, channelling, extraction
    bounds.py         bounds of effective properties
    ...               one module per further physics: waves, plates, flow, acoustics...
  fracture/           cohesive zones, cracks in 3D, phase field, debonding, sections in bending
  contact/            contact, self-contact and friction of the surfaces of a mesh
  beams/              beams of deformable sections in contact and friction
  continua/           generalized continua: elements, plasticity, homogenization, couplings
  micromorphic/       micromorphic continua: the microfoam model, micromorphic damage
  coupling/           diffusion, oxidation, ageing, hygromorphs, thermo-chemo-elasticity
  learning/           behaviours learned from data: data, networks, training, trust, MFront sources
  rve/                statistics and scaling laws of RVE studies; window method; reports
  benchmarks/         the benchmarks open to other codes: definitions, inputs, results, checks
  validation/         simulations compared with experiments (ASME V&V 20), and their data
  io/                 files: images, meshes, geometries, inputs and results of other codes
    export.py         export: one entry point, the format chosen by the suffix
    cad.py            CAD files (STEP, IGES, BREP, meshes) read and meshed in tetrahedra
  interop/            arrays of other libraries; Microgen, Blender, CAD programs, VIMSEO...
    hosts/            files run inside Fusion and Rhino, not imported by morphoGen
  structures/         parts from CAD files computed with the homogenized architecture
  lattices/           lattice structures of struts: cells, joints, moduli and strength (lattices.md)
  printing/           additive manufacturing: processes, printability, toolpaths, 3MF (printing.md)
  library/            materials by name: values, units and sources (data/*.yaml)
  behaviours/         behaviours assembled from bricks, and their identification
    bricks.py         the bricks (elasticities, criteria, flows, hardenings, Kelvin units)
    rheology.py       formulas of springs, dashpots and sliders, and their drawings
    engine.py         the compiled implicit integration of every assembly
    points.py         the points of the solvers: Material(bricks=...)
    experiments.py    tests of a material point: tension, cycles, creep, data files
    calibration.py    identification of the parameters (calibrate) and bricks (discover)
  viz/                figures, sections, surfaces, videos; PNG without plotting libraries
  cli/                the command line: morphogen <command>, the table of its commands
    runs.py, ...      the commands by subject: the options and the function of each
    samples.py        what several commands share: the sample and its materials, the outputs
  gui/                the interface: local server, JSON actions, page, 3D viewer, window
    tools/            the tools of the tabs: run(params, ctx), registered by @tool
  laser/              sheets architectured by localized laser treatment (laser.md)
  kirigami/           cut sheets written in one line: notation, checks, meshes, plates, shells (kirigami.md)
  laminates/          plies, laminates, their failure and stacking, pressure vessels (laminates.md)
  shells/             panels and shells of variable stiffness by Ritz's method (shells.md)
    fields.py         stiffness fields of plates: graded architectures, laminates of steered plies
    panel.py          rectangular panels: pre-buckling, buckling, vibrations, von Karman paths
    solid.py          layered shells in 3D of variable kinematics, curved, in finite rotations
    continuation.py   the arc-length method (Riks, Crisfield)
  dynamics/           explicit dynamics with OpenRadioss: inputs, runs, results
```

## 3. Data model

### 3.1 Domain and grids

`Domain(size, origin=(0, 0, 0), periodic=True, unit="")` is the box
`[origin, origin + size)`.

* A periodic domain is a torus: grains, fibres and cells wrap around its faces, so that
  a sample tiles space.
* A non-periodic domain is a window of the infinite random medium. The models draw
  their germs in the domain dilated by the largest grain, so the window has no edge
  effect.

`domain.grid(shape)` splits a domain into equal voxels (a `Grid`). Give one of:

* `shape=n`: n voxels along the longest edge, the voxels as cubic as possible;
* `shape=(nx, ny, nz)`;
* `voxel_size=h`: the shape is rounded and the spacing adjusted, so that the grid
  covers the domain exactly.

Conventions shared by all modules:

* Coordinates are in the unit of the domain (`Domain.unit`), kept in the metadata. What
  needs its metres (the files of parts, the limits of a process, laws in SI units) takes
  them from `morphogen.units`, the one table of the units of length: `unit_of(sample)`
  names the unit, `length_unit(name)` gives its metres. An option that names a unit is by
  default that of the domain.
* Arrays are indexed `[i, j, k]` along (x, y, z). Voxel (i, j, k) is centred at
  `origin + (i + 1/2, j + 1/2, k + 1/2) * spacing`.
* Files store x varying fastest.
* Each model names its phases (`Model.phases`). In two-phase models, phase 0 is the
  matrix (pores, void) and phase 1 the inclusions, fibres or solid.
* The labels of a tessellation are the 0-based indices of its germs.

### 3.2 Models

A model holds parameters only. Models are frozen dataclasses, registered under a name
(`boolean_spheres`, `voronoi`...). Each parameter is declared with
`param(default, doc=..., kind=..., unit=...)`. This metadata drives the parsing of
configurations (`Model.from_config`), the command `morphogen models`, the documentation
and the forms of the interface. The constructor converts plain values by the `kind` of
each parameter: a number or a mapping becomes a distribution, a string an orientation
distribution, a mapping with a `type` key a nested model.

Class attributes tell what the model is and what its realizations support:

* `family`: the family of models (`FAMILIES` of `models/base.py`) under which the page
  [Models](models.md) and the menu of the interface put it;
* `phases`: the names of the phase indices;
* `supports_periodic`: false for models that cannot be periodic (infinite fibres);
* `has_level_set`: one level set, that of phase 1, describes the realizations, which have one
  other phase at most (a property, read from `active_phases()` unless the model says false);
* `level_set_of_phase_1`: the realizations have the level set of their phase 1, whatever their
  other phases, which is what a union or a difference asks of its components (true for a model of
  more phases that says so; a structure that holds another model says what it says);
* `next_phase`: the phase from which the inclusions put in the structure are numbered by default:
  the one after those of its kind, that an option may take away (a superalloy without tertiary
  precipitates counts three); they take the first that it does not have (`free_phases`);
* `meshed_by_grains`: the realizations are meshed grain by grain (tessellations);
* `count_label`, with `expected_count(domain)`: the objects counted in RVE sizes;
* `oriented`: the realizations always give the orientations of their labels (`orientations`:
  crystals, blocks, fibres), which the DAMASK files take;
* `path_parameters`: the parameters that are files, read from the folder of the
  configuration.

`active_phases()` gives the phases that a realization can contain with the parameters of
the model, by default the class attribute `phases`: a model whose parameters add phases
(`phase_fractions`, a coating) overrides it. The pipeline checks the materials of a
configuration against it, and the names of the phases of a realization (`phase_names`)
are these. `theory(domain)` gives the characteristics
known in closed form, which the tests and the reports compare with the measures. The
catalogue of the models is in [Models](models.md); `morphogen models <name>` prints the
phases and the parameters of one.

**Adding a model:**

1. In a module of `models/`, subclass `Model` as a frozen dataclass. Give it a `name`,
   its `phases` and its parameters, declared with `param`.
2. Implement `generate`: return an existing kind of microstructure when possible, or a
   new kind (§3.3).
3. Implement `theory`, and `_validate` if the parameters need checks (raise `ValueError`
   with an explicit message).
4. Give the class its `family`, decorate it with `@register` and import it in
   `models/__init__.py`.
5. Add the model to `CONFIGS` in `tests/test_models_base.py`, beside its nearest relative:
   the tests of the round trips and of the implicit geometry of every model then run on it.
   Test it against its theory.
6. Add a template in `templates/` with its card in the gallery (`FAMILIES` in
   `docs/gallery/make_gallery.py`), its row in [Models](models.md) under the heading of its
   family, beside its nearest relative in both, its formulas in a [theory note](theory.md) of
   its own, and its entry of the change log in `changes/`.

### 3.3 Microstructures

A microstructure is one realization: its domain, model, seed, metadata and explicit
geometry (centres and radii, fibre axes, germs and weights, Fourier modes, surfaces).
Nothing is discretized. Every kind implements:

* `voxelize(shape | voxel_size | grid, supersampling=1)`: the phase image (uint8), or
  the partial volume fraction of phase 1 (float32) with `supersampling³` samples per
  voxel. The base class makes both from `_phases_on(grid)`, the phases at the centres of
  the voxels of a grid, which is what a kind writes. The image of a part of the box, a plane
  or a block of its voxels (`grid.plane(axis, index)`, `grid.part(first, end)`), is that part
  of the image of the whole, and so are the functions of its phases: the sections, the files
  written slab by slab and the layers of a toolpath are made of such parts. A block knows the
  grid that it is cut from (`grid.whole`, `grid.first`), whose size of voxels and centres it
  keeps to the last digit; a voxel whose centre lies on a boundary, to the rounding of the
  coordinates, may still fall on either side of it. A grid lies in the box: beyond the faces
  of a periodic one, many kinds show only the images of their objects that reach it
  (`models.implicit.in_the_box` takes the voxels to their places in the box, and `phases_at`
  the points);
* `implicit_phases()` and `phase_level_set(phase, ...)`: an implicit function per phase
  on a grid, negative inside the phase and zero on its boundary; `level_set` is that of
  phase 1;
* `phase_level_sets_at(points, reach)` and `level_set_at`: the same functions at any
  point, exact signed distances within `reach` when the kind knows them; `lipschitz`
  bounds their slope. The exact meshes and the curved elements use them;
* `implicit_pieces(depth)`: the smooth pieces of unions of primitives, for meshes that
  follow sharp edges;
* `contains(points)`: whether points lie in phase 1;
* `solid_phases`: the phases of the part that it is when it is printed or exported as one
  closed surface: the phase 1, unless the kind says others (all the wires of a strand);
* `phases_at(points)`: the phase of any point, those of a periodic box in all its periods:
  by `contains` (the phases 0 and 1), as the phase of the least of `phase_level_sets_at`,
  or by a lookup of its own; the structures without any are read in an image of their
  voxels, made once. The crack meshes, the toughness of a phase, the exact measures, the
  ball-shaped windows and the levels of a hierarchy all read the phases there
  (`models.implicit.phases_of`, which takes a function of points too);
* `to_dict()` and `Microstructure.from_dict()`: a JSON description with the model, the
  domain, the seed and the geometry. Regeneration from it is exact, and a structure whose
  model a later version refuses is still read, without this model;
* `summary()`: counts and sizes.

Tessellations also give `labels(...)` (an image of germ indices), `cell_of(points)`,
`cell_complex()` (the exact cells) and `cell_table()` (germs, weights, phases, Euler
angles). `has_labels` tells which kinds have labels, and `label_phases` gives the phase of
each value of `labels()`, None when they have no phase of their own (`cell_phases` is that of
the cells, which are parts of grains in `seeded_laguerre`); the pipeline then measures their
cells. `LatticeField` and `TilingField` hold the realizations of the lattice models: a
phase per cell of a regular lattice or of a tiling, with optional labels, orientations
and a continuous field. They are exact on their lattice and interpolated elsewhere.
Models with a formation history implement `evolution(domain, seed, frames)`, whose last
frame is the realization of `generate`.

**Adding a kind of microstructure:** subclass `Microstructure`, set its `kind` and
decorate it with `@register_kind`. Implement `_phases_on`, `_geometry` and
`_from_geometry` (the JSON round trip), and the implicit functions above. Set
`pointwise = True` if each voxel is computed from its centre alone: the views then draw its
sections on their plane (`viz/sections.py`). A kind that looks at the voxels around says how
far (`_neighbourhood(grid)`), one made of other structures as far as they do
(`neighbourhood_of`); one that says nothing makes its whole image, and its parts are cut from
it. A kernel that puts objects on the voxels takes the list of them that come to the
grid, with every periodic image (`models.implicit.images_on`): the same for the box and
a part of it. A kind without distances of its own subclasses `VoxelFunctions` instead:
its functions are the distances between its voxels, those around a part of the box and
across the faces of a periodic one included, and between the pixels of a plane made
alone (`models.implicit.function_of_voxels`). `tests/test_phases_at.py` holds every
registered kind to this contract on coarse grids, planes and blocks included: name the
case that makes the new one in its table `KINDS`, unless it has the name of its model,
and in `GRIDS` too when its functions are those of its voxels (in `IMAGES`, when it has
no `contains` either). The band of the functions is that of the grid,
`models.implicit.band_of(grid)`: four times its largest spacing, but for the thickness
of an image one voxel through the box, which resolves nothing. `tests/test_implicit.py`
checks the implicit functions of every model on finer grids.

### 3.4 Images

`VoxelImage(data, spacing, origin, periodic, name, metadata)` holds a 3D array of shape
(nx, ny, nz): phases (uint8), labels (int32), partial volumes or level sets (float32).

* `origin` is the lower corner of voxel (0, 0, 0), not its centre.
* `periodic` makes the measures wrap around the faces.
* `metadata` (model, domain, seed, version, phase names) follows the image into `.npz`
  files and run manifests.
* A planar image is one voxel thick (`image.layer()` takes one from a volume).

`io.export` and `io.save_image` choose the format from the suffix of the path. The
formats are listed in [Other codes and file formats](interop.md).

### 3.5 Meshes

`TetMesh(nodes, elements, phase, lower, upper, periodic, metadata, cell, orientations,
...)` holds the 4-node or 10-node tetrahedra of the box `[lower, upper]`, one phase per
element.

* The 10-node elements follow the VTK and Abaqus C3D10 order: the corners, then the
  mid-edge nodes of edges 01, 12, 02, 03, 13, 23. They are isoparametric: a mid-edge
  node off the middle of its edge curves the edge.
* Meshes of polycrystals give the grain of each element (`cell`) and the Euler angles of
  the grains (`orientations`). Meshes that follow sharp edges list them (`sharp`,
  `sharp_pieces`).
* `face_nodes`, `boundary_faces`, `periodic_pairs` and `matching_faces` describe the
  faces of the box. `quadratic`, `linear` and `subset` change the elements. `volumes`,
  `quality`, `phase_fractions` and `summary` measure the mesh.
* The metadata of a mesh of some of the phases keep the fractions of the others
  (`left_out`). Which phases to mesh when some are voids is one function
  (`mesh._phases.phases_to_mesh`), which the runs, the commands, the interface and the other
  studies read.

`conforming_mesh(micro, size=..., method="auto")` builds a `TetMesh` from a
microstructure. It meshes the exact geometry when the kind knows it (`mesh.exact`),
otherwise the implicit functions sampled on a grid; MMG cuts and remeshes. Tessellations
are meshed grain by grain from their exact cells (`mesh.polycrystal`). The other meshes are `TriMesh`
(3-node or 6-node triangles of the plane), `VoxelMesh` (hexahedra of voxels) and
`SurfaceMesh` (triangle surfaces).

### 3.6 Homogenization problems

`make_problem(sample, materials, physics, bc)` chooses the solver from the type of the
sample:

| Sample | Problems | Boundary conditions |
|---|---|---|
| `TetMesh` | `FEElasticProblem`, `FEThermalProblem` (`solver="fenicsx"`: FEniCSx) | `kubc`, `mixed`, `subc`, `periodic`, `antipodal` |
| `VoxelImage` | `FFTElasticProblem`, `FFTThermalProblem`, on the CPU or the GPU | `periodic` |
| `LevelSetSample` | `XFEMElasticProblem`, `XFEMThermalProblem` | `periodic` |
| `TriMesh` | `PlaneElasticProblem`, `PlaneThermalProblem` | periodic, kinematic or static |

`materials` maps each phase to a `Material`: isotropic (`young`, `poisson`,
`conductivity`), a crystal (`Material.cubic`, `.hexagonal`, `.anisotropic`) or a void,
with the nonlinear behaviours of the loading paths. Crystals are turned by the
orientations of the grains: those of a polycrystal mesh, or `grains` and `orientations`
for a voxel image.

`problem.solve(loading, fields=False)` takes a `Loading` (`Loading.strain`, `.stress`,
`.gradient`, `.flux`) and returns a `Solution`: the macroscopic strain and stress (or
gradient and flux), the energy, the per-phase means and standard deviations of the
fields, the solver data and, with `fields`, the element fields. A problem reuses its
assembled system and its preconditioner for every loading of its boundary condition.
`homogenize(sample, materials, bcs=..., properties=..., paths=...)` builds on it: the
apparent moduli and tensors as `Apparent` records, named loadings, and loading paths
with nonlinear behaviours (`NonlinearFEProblem`, `NonlinearFFTProblem`,
`NonlinearXFEMProblem`).

`PeriodicElement(mesh, materials, physics, plane=...)` (`homogenization/periodic_element.py`)
is the periodic element of a mesh of any shape of one cell, a `TetMesh` or a `TriMesh`
whose nodes `mesh/periodic.py` links to their translates by the periods of the lattice:
`effective()` gives its condensed law, `solve(loading)` its response to any mix of
gradients and fluxes (elasticity, transport, couplings), and `path(path)` a loading path
with the behaviours of the nonlinear solvers.

**Adding a linear solver:**

1. Subclass `MacroscopicLoadings` (`homogenization/core.py`) and set `physics` and
   `bc`. The constructor sets `empty` (a sample without material), `has_voids` (parts of it
   carry nothing) and an empty cache `_units`. `_connections()` gives the projector on the
   macroscopic strains that a sample with voids holds, by one of the functions of
   `homogenization/connections.py`. The property `held` keeps it, the mixed loadings read it,
   and `borne(law)` gives an apparent law its exact zeros along the others.
2. Implement four methods:
   * `_field(x, dt)`: the field for the macroscopic components that the condition
     prescribes (`x`) and a change of temperature (`dt`);
   * `_dual(state, x, dt)`: the averages of the dual field;
   * `_evaluate(...)`: the `Solution` of a loading;
   * `_empty_solution(...)`: the `Solution` of a sample without material.

   The inherited `solve` then caches the unit solutions and condenses mixed loadings
   (`superpose`).
3. Dispatch to the new problem in `make_problem` (`homogenization/apparent.py`).
   `homogenize`, the pipeline and the interface then use it.
4. Test it against exact solutions (homogeneous media, laminates, Hill's lemma) and
   against another solver on the same sample.

**Adding a property of `homogenize()`:** an entry of a table and a function, both in
`homogenization/_properties.py`.

1. Write the function that computes the property from a `Run`: the sample under one
   boundary condition, its materials, the options of `homogenize()`, and the problems that
   the properties share, each built once (`run.problem("elastic")`, `run.plate`).
2. Add its `Property` to `TABLE`: the physics of its problem, the kinds of samples and the
   boundary conditions that it takes, the options that are its own, the names of its scalar
   results. `homogenize()` walks the table, and the lists of the properties (`PROPERTIES`,
   `TENSORS`, `PLATES`...) are read in it. The configurations read in it the options to
   pass, the names that a study may ask for, and what a sample or a condition does not
   give; the pipeline reads the columns of the results. The properties of a whole cell (plates,
   magnetization curves, magnetic domains) are computed in the order of the table.
3. An option of its own is a parameter of `homogenize()`, a field of `Run` and a field of
   `HomogenizationSpec` (`config/_specs.py`; `config/_properties.py` reads it) of the same
   name; give the key a value in a template or in `tests/configurations.yaml`, whose keys the
   tests misspell, leave empty and replace in turn. The command `morphogen homogenize` offers the
   properties of a list of its own (`PROPERTIES` in `cli/homogenize.py`), as its help loads no
   solver: add the name there too, but for a property of a whole cell.
4. `tests/test_properties.py` compares every entry with what `homogenize()` gives, refuses
   and names: give it the smallest sample of the new property.

The nonlinear solvers share the time steps and the Newton iterations of `_PathSolver`
(`homogenization/nonlinear.py`). A new discretization gives the behaviours of its
integration points (`_point_behaviours`) and its discretization (`_discretization`: the
measures of strain, the nodal forces, the solver of the tangent). The behaviours
themselves are described in [Behaviours along loading paths](behaviours.md).

A solver that goes by steps, along a loading path or in time, calls
`stopping.step(fraction, message)` at each step that it attempts. A job of the interface
stops there when asked to, and shows how far the solver is between the start and the end of
the stage that its tool gives (`ctx.progress(fraction, message, until=...)`), without any
callback in the signature of the solver; outside a job the call does nothing.
`tests/test_steps.py` runs each of these solvers with a stop already asked for, and fails for
one without its case.

### 3.7 Commands

A command is a function `<command>_options(parser)`, which declares its options, and a function
`cmd_<command>(args)`, which runs it and returns the exit status. Both are in a module of `cli/`
with those of its subject; the options that several commands share are in `cli/samples.py`.

**Adding a command:**

1. Write the two functions. They call the functions of the library that a script calls, and
   import what computes inside `cmd_<command>`: the help of the command line loads no solver.
2. Add its line to `COMMANDS` (`cli/__init__.py`) and its name to its stage in `STAGES`
   (`architecture.py`), beside its nearest relatives, then run `python tools/refresh.py`.
3. Add its row to the table of the [commands](configuration.md#command-line), and its entry of
   the change log in `changes/`.
4. A mistake of the user raises a `ValueError` that names what is wrong: the command line writes
   it on one line, without a traceback, and returns 2.

## 4. Algorithms

The formulas, their assumptions and their checks are in the theory notes. Each item
gives its sections there.

**Generation**

* Unions of spheres and segments: the primitives sit in the cells of a uniform grid
  (compressed sparse rows), so a point tests only the candidates of its cell. Voxels run
  in parallel over x slices; a periodic box adds the images of the primitives that cross
  its faces ([theory notes](theory.md) §1).
* Poisson fibres: isotropic lines that hit the ball around the dilated box, clipped to
  that box. This is the exact restriction of the infinite model
  ([theory notes](theory.md) §2).
* Random sequential addition: a sequential kernel with cell lists. The candidates come
  in batches from the NumPy generator, so every draw is reproducible. Non-periodic
  samples are cut from a larger periodic box ([theory notes](theory.md) §3). Dense
  packings follow the event-driven Lubachevsky–Stillinger algorithm
  ([theory notes](theory.md) §38).
* Tessellations: each voxel goes to its nearest germ (a k-d tree, toroidal when
  periodic). Laguerre cells are the Voronoi cells of the germs lifted to 4D.
  Grain-boundary phases use the distances to the planes of the nearest lifted germs
  ([theory notes](theory.md) §4, §22).
* Gaussian fields: a finite sum of Fourier modes drawn from the spectrum, evaluated by
  an inverse FFT or a separable sum. A realization has the same values at any resolution
  ([theory notes](theory.md) §5).
* TPMS and strut lattices: closed-form level sets in compiled kernels. A quantile or a
  root finder gives the level or the radius of a target fraction
  ([theory notes](theory.md) §6, §7).
* Dead leaves fall in batches until a check grid is covered; a kernel gives each voxel
  its first covering leaf. Random laminates are intervals along an axis, their holes a
  k-d tree of discs ([theory notes](theory.md) §23).
* Convex particles: implicit and support functions, distances by the GJK algorithm,
  placement and packing ([theory notes](theory.md) §176).
* Cellular automata: neighbour counts by parallel loops or FFT convolutions. On
  tilings, the neighbourhoods are sparse lists; quasi-periodic tilings fill periodic
  boxes through their approximants ([theory notes](theory.md) §14).
* Nucleation and growth: an event-driven automaton on a heap of arrival times; Potts
  sweeps run in parallel over colour classes ([theory notes](theory.md) §15).
  Aggregation: a sequential kernel for diffusion-limited, Eden and ballistic growth
  ([theory notes](theory.md) §16).
* Combinatorial design: wave function collapse with backtracking, transfer matrices for
  exact counts and uniform sampling, the rigidity of frameworks by SVD
  ([theory notes](theory.md) §17).

**Geometry and meshes**

* Exact cells: each cell is the intersection of the half-spaces of the bisector planes
  of nearby germs (Qhull). The cells form a `CellComplex` whose facets two pieces share
  exactly ([theory notes](theory.md) §19).
* Polycrystal meshes: the complex is regularized, split into cones over its facets and
  remeshed grain by grain by MMG. Periodic faces match through a constrained Delaunay
  triangulation of their traces ([theory notes](theory.md) §19, §24).
* Conforming meshes on a grid: the implicit function is sampled on a Kuhn
  triangulation of the box, then MMG cuts the interface and remeshes (`mmg3d -ls`).
  Periodic faces stay matching ([theory notes](theory.md) §11, §75).
* Exact meshes: faceted structures are meshed from their convex pieces, the others from
  their level set at points on an adaptive octree, with the interface nodes moved onto
  it ([theory notes](theory.md) §94).
* Curved elements put the nodes of 10-node elements on the interfaces
  ([theory notes](theory.md) §76). Meshes can follow the sharp edges where primitives
  meet ([theory notes](theory.md) §80).
* Measures: the specific surface by the Cauchy–Crofton formula over 3 or 13 directions
  ([theory notes](theory.md) §8), percolation by the forest-fire algorithm
  ([theory notes](theory.md) §55), the measures of the exact geometry without voxels
  ([theory notes](theory.md) §104).

**Solvers**

* Finite elements: CSR matrices assembled in compiled kernels; constraints and
  periodicity as a prolongation `T` (the reduced matrix `T^T K T`). Small systems use a
  sparse LU factorization, large ones conjugate gradients with smoothed-aggregation
  multigrid; 10-node elements add a two-level preconditioner ([theory notes](theory.md)
  §11).
* FFT solver: trilinear voxel elements applied without assembly, and conjugate
  gradients preconditioned by a homogeneous reference medium, inverted by FFT
  ([theory notes](theory.md) §12). The same scheme runs on the GPU
  ([theory notes](theory.md) §35).
* Mixed loadings: the unknown macroscopic components are condensed from the unit
  solutions ([theory notes](theory.md) §25).
* Loading paths: implicit integration at the points with consistent tangents, Newton
  iterations, time steps cut when they fail; GMRES solves the nonsymmetric tangents
  ([theory notes](theory.md) §31 to §34).
* Extended finite elements cut a regular grid along the interfaces
  ([theory notes](theory.md) §63); structures of the plane have their own triangles
  ([theory notes](theory.md) §119).
* Topology optimization: the graded operator applied without assembly, warm-started
  conjugate gradients, sensitivities from mutual energies, MMA updates
  ([theory notes](theory.md) §18).
* RVE sizes: the variance of the apparent properties against the volume, fitted by a
  scaling law ([theory notes](theory.md) §9, §13).
* Fracture, contact, generalized continua, waves, plates and couplings: the title of
  each section of the theory notes names its modules (for example §46, §82, §171).

**Runs**

* Parallel runs: each realization is an item with its own seed. A pool of processes,
  started by `spawn`, runs the items; each item writes a JSON record (`records/`). The
  tasks of a split run take every n-th item, and `merge` gathers the records.
* Interface: a `ThreadingHTTPServer` on 127.0.0.1 serves the page and a JSON API. Long
  tools run as jobs in threads, which the page polls.

## 5. Tests

The suite is in `tests/`: one file or more per subject, shared fixtures in
`conftest.py` and `helpers.py`. [Development](development.md) gives all the commands; in
short:

```bash
python -m pytest -n auto -m "not slow"   # the fast tier
python -m pytest -n auto                 # both tiers
ruff check src tests tools examples docs benchmarks
ruff format --check src tests tools examples docs benchmarks
python tools/refresh.py                  # the files written from the code, written again
```

* **Tiers.** The marker `slow` (declared in `pyproject.toml`, `--strict-markers`) marks
  the tests of about 15 s or more. Mark a new test `slow` when it takes that long.
  Deprecation warnings raised by morphoGen fail the tests.
* **Parallel runs.** pytest-xdist gives each process one file at a time, the longest
  files first (`conftest.py`, from the times of `durations.json`), and its share of the
  threads, which `MORPHOGEN_TEST_THREADS` sets. `--shard K/N` runs the part K of N of the
  files, for jobs side by side: the continuous integration shares the tests that way.
* **What the tests check.** Results against exact solutions, closed forms and brute
  force, not against earlier outputs of the code. The statistical tests compare each
  model with its theory, with fixed seeds and tolerances of a few standard deviations
  derived from that theory. The tests of the solvers use homogeneous media, laminates
  and bounds.
  No test compares bits across platforms: floating-point details may flip a voxel that
  lies exactly on a boundary.
* **Optional checks.** Tests skip when a program or a package is missing: MMG, a GPU,
  the programs that morphoGen drives, and the independent readers of the exported
  files. Stand-ins (`fake_openradioss.py`, `fake_code_aster.py`, `fake_openfoam.py`)
  check the inputs, runs and outputs without the real programs.
* **The interface.** Its tests check what its tools pass to the library and return, on
  small problems. The tests of the library check the physics.
* **What the user gives.** `test_cli_options.py` checks that every command declares the
  options that it reads. `test_choices.py` compares the choices of the commands, of the
  forms and of the configurations with the constants of the library: a list that differs
  from one on purpose goes in its table, with the reason. `test_config_cli.py` puts wrong
  values in the templates: each is refused by its name.
* **The documentation.** `test_tutorial.py`, `test_cases.py`, `test_howto.py` and
  `test_physics_guide.py` run the snippets of the pages, the tutorials and case studies
  at smaller sizes. `test_benchmarks.py` checks the definitions, references and results
  files of the benchmarks. `test_gallery.py` checks that every template has its card.
  `test_public_api.py` keeps the list of public names (`tests/public_api.txt`).
* **The structure.** `test_architecture.py` keeps the layers, the map and what a command
  loads; `test_jit.py` the caches of the compiled kernels; `test_theory_notes.py`,
  `test_changelog.py` and `test_doc_pages.py` the rules that keep branches written side by
  side apart. The job `structure` of the continuous integration runs them first, with the
  choices of the front ends and the list of the keys that the tests give
  (`test_every_key_is_tried`), in a few minutes.
* **Continuous integration** (`.github/workflows/ci.yml`) runs ruff, builds the
  documentation with its warnings as errors, and runs the tests against the built wheel
  on Linux, Windows and macOS. The slow tier runs in the jobs of one of them (Ubuntu,
  Python 3.14), a part of the tests each. `tools/ci_local.sh` runs the same jobs on a
  development machine.

## 6. Performance notes

Measured timings are in [Performance](performance.md).

* **Compiled kernels.** The hot loops are Numba kernels that take and return arrays.
  They compile on first use (a few seconds) and stay cached on disk (`cache=True`).
  Numba ties a cache to the file of its kernel alone; the `njit` of `morphogen._jit`,
  which every module takes, ties it also to the kernels and the constants of the other
  modules that are compiled in, so that a change of theirs compiles it again.
* **Threads.** `morphogen.set_num_threads(n)`, `--threads n` or the key `threads` of a
  configuration sets the threads of the kernels and of SciPy. In the Krylov solvers, the
  loading paths and the many small dense problems, BLAS runs on one thread
  (`settings.blas_on_one_thread`), so that it does not take the cores of the kernels.
  While other processes keep the cores busy (`amg.crowded`), the short calls run on the
  calling thread: a parallel kernel that a loop in Python calls has `@_alone_when_crowded`
  above its `@njit(parallel=True)`, and the same result to the bit for any number of
  threads.
* **Processes.** Realizations are independent. `-j` runs them in processes that share
  the threads; `--task-id` and `--n-tasks` split a study over the tasks of a job array.
* **Memory.** The outputs take most of it: 1 byte per voxel for phases, 4 bytes for
  labels and fields. Tessellations are labelled in slabs. `io.voxelize_to_file` writes
  images larger than memory slab by slab (2²⁴ voxels at a time by default): the same
  voxels as those of an image made at once (section 3.3).
* **Meshes and solvers.** MMG runs on one thread: about 0.2 to 0.5 ms per element of a
  conforming mesh. A finite element problem keeps its assembled system and its
  multigrid hierarchy for every loading of a boundary condition.
* **GPU.** With `device: gpu`, the FFT solvers and the integration of the behaviours run
  on an NVIDIA GPU through CuPy. The first solve compiles the CUDA kernels; CuPy caches
  them on disk. Finite elements run on the CPU.
* **Windows.** Windows may throttle a process that it deems in the background. The
  command line, the processes of a run, the tests and the documentation build opt out
  (`_platform.full_speed`). A new entry point that computes for long should call it too.
