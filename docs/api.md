# API reference

The Python interface of morphoGen, written from its docstrings. Each package lists its
public names, those of its `__all__` (`from morphogen.homogenization import Material`),
linked to the module that defines them, then its modules; each module documents what it
defines. The commands and the keys of the configuration files are described in the
[configuration reference](configuration.md). The graphical interface (`morphogen.gui`),
the compiled kernels (`morphogen.kernels`) and the functions behind the commands
(`morphogen.cli`) are not part of it. Which of these names stay stable from one version
to the next is the subject of [](stability.md).

## The package at a glance

`import morphogen as mg` gives the domains and images (`mg.Domain`, `mg.VoxelImage`),
the models (`mg.models`, `mg.model_from_config`, `mg.list_models`), `mg.export` and the
packages used most (`mg.analysis`, `mg.mesh`, `mg.io`, `mg.library`, `mg.homogenization`,
`mg.rve`...);
the others are imported by name (`from morphogen import fracture`). The packages follow
the steps of a study:

| Step | Package | What it holds |
|---|---|---|
| Generate | [`morphogen.models`](api/morphogen.models.rst) | the 145 models of microstructures and the shapes of Microgen (3MAH), their realizations and their theory |
| | [`morphogen.automata`](api/morphogen.automata.rst) | cellular automata and lattice growth processes, on grids and tilings |
| | [`morphogen.design`](api/morphogen.design.rst) | tile assemblies, strut frameworks and their rigidity, searches of design spaces, inverse design by a neural adjoint |
| | [`morphogen.optimization`](api/morphogen.optimization.rst) | topology optimization of periodic cells by inverse homogenization, and the inverse design of active structures |
| | [`morphogen.iga`](api/morphogen.iga.rst) | isogeometric analysis of NURBS geometries and their shape optimization |
| Describe | [`morphogen.mesh`](api/morphogen.mesh.rst) | conforming, exact and voxel meshes |
| | [`morphogen.io`](api/morphogen.io.rst) | images, meshes, geometries and the inputs of other codes (Abaqus, AMITEX_FFTP, CalculiX, Code_Aster, OpenFOAM, OpenSG...), read and written, and runs of CalculiX drawn by ParaView |
| | [`morphogen.interop`](api/morphogen.interop.rst) | other libraries and programs: the arrays of JAX, PyTorch and CuPy, Microgen (3MAH), Blender, the tools of alloy design, VIMSEO (the credibility of the simulations) |
| | [`morphogen.viz`](api/morphogen.viz.rst) | sections, figures, 3D views and videos |
| Measure | [`morphogen.morphology`](api/morphogen.morphology.rst) | mathematical morphology on the implicit geometry: the probes of the realizations, the exact Minkowski functionals of unions of spheres and of their sections, the segmentation of images, the model of an image |
| | [`morphogen.analysis`](api/morphogen.analysis.rst) | the morphological measures of images, percolation, stereology |
| | [`morphogen.theory`](api/morphogen.theory.rst) | the closed forms of stochastic geometry used by the models |
| | [`morphogen.texture`](api/morphogen.texture.rst) | crystallographic textures and orientation maps |
| | [`morphogen.imaging`](api/morphogen.imaging.rst) | synthetic images for digital volume correlation: structures imaged through the optics and noise of an instrument, deformed by known fields, with their ground truth; virtual X-ray tomography by TomoJAX; the texture of grey images; the noise floor of subsets |
| Compute | [`morphogen.library`](api/morphogen.library.rst) | the library of materials: metals, crystals, ceramics, glasses, polymers, elastomers, fibres and fluids by their names, their values, sources and units |
| | [`morphogen.behaviours`](api/morphogen.behaviours.rst) | behaviours assembled from elementary bricks (elasticities, criteria, flows, hardenings, Kelvin units, dashpots) and rheological formulas, their Prony series, the tests of a material point, the identification of the parameters and of the bricks on data |
| | [`morphogen.homogenization`](api/morphogen.homogenization.rst) | apparent properties, materials and behaviours, loading paths, the solvers, the domains of strength by limit analysis, the soft and stiff modes of a stiffness |
| | [`morphogen.fracture`](api/morphogen.fracture.rst) | cohesive zones, cracks and their growth, the phase field |
| | [`morphogen.contact`](api/morphogen.contact.rst) | contact, self-contact and friction of the surfaces of a mesh |
| | [`morphogen.continua`](api/morphogen.continua.rst) | generalized continua: Cosserat, microstretch, microstrain, micromorphic and second gradient media, their crystal plasticity and their homogenization |
| | [`morphogen.micromorphic`](api/morphogen.micromorphic.rst) | micromorphic continua: the microfoam model, micromorphic damage |
| | [`morphogen.coupling`](api/morphogen.coupling.rst) | transient diffusion, oxidation, ageing, hygromorphs, and the thermo-chemo-elastic fields in time |
| | [`morphogen.learning`](api/morphogen.learning.rst) | behaviours learned from data, and how far to trust them |
| | [`morphogen.symmetry`](api/morphogen.symmetry.rst) | symmetry groups of periodic cells, for the patterns after buckling |
| | [`morphogen.gpu`](api/morphogen.gpu.rst) | the choice of the device of the FFT solvers |
| Study | [`morphogen.rve`](api/morphogen.rve.rst) | the statistical size of the representative volume element |
| | [`morphogen.results`](api/morphogen.results.rst) | the database of the results and the Ashby charts |
| | [`morphogen.benchmarks`](api/morphogen.benchmarks.rst) | the benchmarks shared with other codes: their definitions, the inputs of other codes, morphoGen's solutions, the results files and their checks against the references; the images and the scores of the benchmark of descriptors |
| | [`morphogen.validation`](api/morphogen.validation.rst) | simulations compared with experiments (ASME V&V 20: the comparison error and the validation uncertainty), fitted laws scored on held-out tests and their range of stability, and the experimental data: six notched mortar beams in three-point bending, five mixed-mode crack propagation tests (the measured edges, forces and torques), the surfaces of seventeen printed steel lattices scanned by tomography against their design (`printed_lattices`), the published datasets of Materials Commons read file by file (`materials_commons`), the interfaces of a mixture that coarsens (`coarsening`), eighteen dumb-bells of a polyurethane adhesive in tension, the struts, cells and lattices of a sintered polyamide 12, the loading paths of a fibre composite and the network that learned them, sheets of printed polycarbonate at three angles from their beads, the cast and printed concretes of an interlaboratory study (`printed_concrete`), printed bow-tie cells and the marks that measure their Poisson's ratio (`printed_auxetics`), graded lattices of tensegrity-inspired cells in compression (`tensegrity_lattices`) |
| | [`morphogen.config`](api/morphogen.config.rst), [`morphogen.pipeline`](api/morphogen.pipeline.rst), [`morphogen.parallel`](api/morphogen.parallel.rst) | configuration files, their runs, in parallel and on clusters |
| Applications | [`morphogen.printing`](api/morphogen.printing.rst) | additive manufacturing: the limits of its processes, the printability of parts and their fixes, their surfaces, beams, slices and toolpaths as STL and 3MF |
| | [`morphogen.laser`](api/morphogen.laser.rst) | metal sheets architectured by localized laser treatment |
| | [`morphogen.kirigami`](api/morphogen.kirigami.rst) | kirigami written in one line: the notation, checks, meshes, plates, shells and cut files |
| | [`morphogen.snapping`](api/morphogen.snapping.rst) | soft sheets with holes loaded in stages through their snaps, the contact of the edges of their holes, the energy of a cycle and the regime read from a path, the confined biholar sheet and its design |
| | [`morphogen.structures`](api/morphogen.structures.rst) | parts from CAD files computed with the homogenized behaviour of an architecture, or filled with it; the conduction of heat in them and their thermal stresses |
| | [`morphogen.lattices`](api/morphogen.lattices.rst) | lattice structures of struts built cell by cell, their frames of beams with stiffened joints, decomposed into their cells and reduced, their radii optimized, rough struts, struts as built by powder bed fusion and the diameters they bear with, their buckling level by level (lattices of lattice beams, fractal frames), the layouts of trusses by linear programming on ground structures (parts and periodic cells), cells drawn from tensegrities, lattices of several kinds of cells zone by zone, joints fitted on solid cells, tensegrities under prestress and their form-finding |
| | [`morphogen.shells`](api/morphogen.shells.rst) | panels whose stiffness and thickness vary over them (graded architectures, tow-steered and tow-sheared laminates): their pre-buckling state, buckling, vibrations and large deflections by Ritz's method; layered shells in three dimensions, curved (Bézier and NURBS patches), of variable kinematics, through finite rotations and snap-backs by the arc-length method |
| | [`morphogen.dynamics`](api/morphogen.dynamics.rst) | drop tests, explicit dynamics with OpenRadioss |
| Foundations | [`morphogen.domain`](api/morphogen.domain.rst), [`morphogen.image`](api/morphogen.image.rst), [`morphogen.primitives`](api/morphogen.primitives.rst) | boxes and grids, voxel images, spheres and segments |
| | [`morphogen.distributions`](api/morphogen.distributions.rst), [`morphogen.orientations`](api/morphogen.orientations.rst), [`morphogen.seeding`](api/morphogen.seeding.rst) | laws of sizes and of orientations, reproducible random numbers |
| | [`morphogen.settings`](api/morphogen.settings.rst), [`morphogen.stopping`](api/morphogen.stopping.rst) | threads, and the stop of long computations |
| | [`morphogen.architecture`](api/morphogen.architecture.rst) | the map of the program: its layers of packages, the themes of their modules, the stages of a study and their commands |
| | [`morphogen.doctor`](api/morphogen.doctor.rst) | the programs and Python packages that morphoGen uses when they are installed: those found, where and their versions, how to install the others |

## Modules

```{toctree}
:maxdepth: 2

api/morphogen
```
