# morphoGen

:::::{container} hero

::::{container} hero-tagline
Virtual microstructures for the mechanics and physics of materials.
::::

::::{container} hero-text
morphoGen generates random and architected media from models of stochastic geometry,
describes them exactly, measures them against theory, computes their properties up to
their fracture, and tells how large a volume must be to represent them. A Python
package, a command line and a graphical interface in the web browser; free software
(GNU GPL v3 or later).
::::

::::{container} hero-buttons
[New to microstructures?](introduction.md) [Get started](installation.md)
[Tutorials](tutorials.md) [User guide](guide.md) [Gallery of examples](gallery.md)
::::

:::::

:::{container} strip
[![a Boolean model of spheres](_static/gallery/boolean_spheres.png)](gallery.md#point-processes-and-boolean-models)
[![a Voronoi polycrystal](_static/gallery/voronoi.png)](gallery.md#tessellations)
[![the excursion of a Gaussian field](_static/gallery/gaussian_excursion.png)](gallery.md#dead-leaves-gaussian-fields-and-reconstructions)
[![fibres packed without overlap](_static/gallery/random_walk_fibers.png)](gallery.md#fibres-and-layers)
[![a lattice of struts](_static/gallery/strut_lattice.png)](gallery.md#foams-and-lattices)
[![a gyroid](_static/gallery/tpms.png)](gallery.md#tpms-and-spinodoids)
[![trabecular bone](_static/gallery/trabecular_bone.png)](gallery.md#bio-inspired)
[![a pattern of reaction and diffusion](_static/gallery/reaction_diffusion.png)](gallery.md#automata-and-tilings)
:::

## The steps of a study

:::::{container} cards

::::{container} card
**[Generate](models.md)**

145 models of random and architected media: Boolean models, packings, fibres,
tessellations, Gaussian fields, dead leaves, automata and growths, spinodal decomposition,
strut and plate lattices, aperiodic tilings, foams, triply periodic surfaces, woven
textiles, strands and wire ropes, wires of accumulative drawing and bundling (straight or
twisted) and their stacking in three dimensions, bio-inspired structures and biological
materials (tissue grown in scaffolds, remodelled trabecular bone, the prisms of shells,
wood cells, tesserae, sutures, staggered tablets, crossed lamellae, tubules, foam-core
tubes, swelling cells; any model graded), images segmented into their phases; periodic or
not, combined, nested;
hierarchical structures of any models four or five levels deep, chains or trees; and
the shapes of Microgen (3MAH).
::::

::::{container} card
**[Describe exactly](geometry.md)**

A realization is a description (centres, axes, cells) with an implicit function for each
phase: sections, surfaces and conforming meshes are cut from it at any resolution, not
from voxels.
::::

::::{container} card
**[Measure](measures.md)**

Fractions, specific surface, covariance, chords, tortuosity, percolation thresholds,
stereology, textures..., each beside the closed form of its model when there is one; on
the implicit geometry itself, exactly; the model of an image identified.
::::

::::{container} card
**[Image for digital volume correlation](imaging.md)**

Any structure imaged as a tomograph or a microscope would, deformed by known fields — its
own elastic field among them — with the ground truth, written as the datasets of the DVC
Challenge 2.0; the texture of the images and the noise floor of the subsets.
::::

::::{container} card
**[Compute properties](properties.md)**

Elastic, thermal, electrical, dielectric, magnetic and diffusive properties, their weak
and strong couplings, thermo-chemo-elastic fields in time, harmonic regimes, waves, flow
and sound, the magnetic domains of ferromagnets and their magnetostriction, hierarchies
level by level and the buckling of their levels: an FFT
solver on voxels (CPU or GPU), finite elements on conforming meshes — in
space, or in the plane of the structures that do not vary along an axis —, extended finite
elements. The phases take their materials from a [library](library.md) of metals,
crystals, ceramics, polymers, fibres and fluids, by their names.
::::

::::{container} card
**[Follow behaviours](behaviours.md)**

Plasticity, crystal plasticity, viscoelasticity, hyperelasticity, damage and MFront laws
along loading paths, in small or finite strains; macroscopic laws identified, reduced or
learned from the responses.
::::

::::{container} card
**[Break](fracture.md)**

The phase field of fracture on voxel images, cohesive zones, cracks of any surface and
front, the toughness of composites and the onset of cracks, ductile growth; contact,
self-contact and friction; high-cycle fatigue.
::::

::::{container} card
**[Size the representative volume](rve.md)**

The statistics of Kanit et al. (2003) for every property: the variance against the
volume, the integral range, the volume and the number of realizations for a precision.
::::

::::{container} card
**[Design](design.md)**

Periodic cells optimized for their homogenized properties, parts designed for the conduction of
heat, their stiffness, their strength or their frequencies, active structures designed for
the shapes they take along a stimulus, compatible assemblies of building blocks, lattices
with defects and their rigidity, holes shaped on their exact geometry, patterns after
buckling.
::::

::::{container} card
**[Printing](printing.md)**

The limits of additive manufacturing processes with their sources, the printability of a
part (thin walls, closed cavities, overhangs, struts), the part made printable, and its
surface, beams, slices and toolpaths written as STL and 3MF.
::::

:::::

## Applications and tools

:::::{container} cards

::::{container} card
**[Architecture metal sheets](laser.md)**

Localized laser treatments: the thermal cycles of the tracks, the phases they leave, the
tensile test of the specimen, the path optimized for strength and ductility.
::::

::::{container} card
**[Compute parts from CAD files](structures.md)**

A part read from its STEP, IGES or CATIA file, meshed, computed with the homogenized
stiffness of an architecture, the local stresses of its cells at the most loaded points,
then filled with it for printing.
::::

::::{container} card
**[Lattice structures of struts](lattices.md)**

Structures built cell by cell from hybrid cells and graded radii, frames of beams whose
joints are stiffened, solved cell by cell with reduced cells, their radii optimized;
rough struts, and the beams against their solid cells.
::::

::::{container} card
**[Kirigami written in one line](kirigami.md)**

A cut sheet from one line of the notation of kirigami: checked, keyed, meshed with its cuts
free to open, pulled as a plate until it buckles out of its plane, as a shell whose parts
turn by tens of degrees, or as a membrane whose rotating units open; cut files for the
laser and back.
::::

::::{container} card
**[Soft sheets that snap](snapping.md)**

Rubber sheets with holes squeezed, pressed and followed through their snaps, with the edges
of their holes in contact when they close; the energy of a cycle, the regimes, holes
chosen for a given energy.
::::

::::{container} card
**[Composite laminates and pressure vessels](laminates.md)**

Plies of composites, fabrics, mats, 3D weaves, metals, ceramics and foams stacked by the
classical lamination theory, their failure ply by ply, their stacking chosen by a genetic
algorithm, and filament-wound tanks with geodesic isotensoid domes.
::::

::::{container} card
**[Panels and shells](shells.md)**

Panels whose stiffness and thickness vary over them — graded architectures, steered and
sheared plies — buckling from the forces their stiffness distributes, and past it; layered
shells in three dimensions, curved, of variable kinematics, through finite rotations and
snap-backs.
::::

::::{container} card
**[Crush and impact](dynamics.md)**

Drop tests, estimated at once or on a model of the specimen; explicit dynamics with
OpenRadioss: crushing, tension, shear and impact at the rates of crashes and shocks.
::::

::::{container} card
**[Work your way](running.md)**

Python functions, configuration files run from the command line (in parallel, on
clusters), or the forms of the [graphical interface](interface.md): the same
computations, the same files.
::::

::::{container} card
**[Exchange](interop.md)**

Meshes, images, behaviours and results for Abaqus and CalculiX, AMITEX_FFTP, MFront,
Z-set, Gmsh, Neper, DAMASK, FEniCSx and ParaView; particles for LMGC90, LAMMPS and YADE,
scenes for Blender, arrays for JAX and PyTorch, shapes for Microgen (3MAH).
::::

:::::

## A first study

A model, a realization, its voxels, a measure against theory and three apparent
properties, in a second:

```python
import morphogen as mg
from morphogen.homogenization import Material, homogenize

model = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3)
micro = model.generate(mg.Domain.cube(8.0, periodic=True), seed=1)  # centres and radii
image = micro.voxelize(shape=32)  # 32³ voxels: phase 0 (matrix), phase 1 (spheres)
theory = model.theory()
print(mg.analysis.volume_fraction(image), theory["volume_fraction"])  # 0.29 for 0.3

phases = {
    0: Material(young=3.0, poisson=0.35, conductivity=0.2),  # a polymer: GPa, W/(m K)
    1: Material(young=70.0, poisson=0.22, conductivity=1.0),  # glass
}
properties = ["bulk_modulus", "shear_modulus", "conductivity"]
out = homogenize(image, phases, properties=properties)
print({name: result.value for name, result in out.items()})  # 5.89, 2.59 (GPa), 0.33
```

The same from a configuration file, or from forms:

```bash
morphogen template homogenization_spheres -o study.yaml  # an example to start from
morphogen run study.yaml                                 # realizations and properties
morphogen gui                                            # the interface, in the browser
```

## Where to go next

| To... | read |
|---|---|
| discover what morphoGen computes, with no prior knowledge | [morphoGen for newcomers](introduction.md) |
| install morphoGen | [Installation](installation.md) |
| learn it by a study | the [tutorials](tutorials.md): a whole study, the size of the representative volume, a rubber, exact geometry, isogeometric analysis, contact and damage, fracture, textures, the interface; applications to a battery electrode, a sound absorber, a thermal paste |
| see what morphoGen does on published cases | the [case studies](cases.md): sizing a titanium implant, the fatigue of lattices, the scaling laws of lattices, the permeability of packed beds, fracture and fitted laws against tests, a composite wing box, an aluminium foam, battery electrodes, printed concrete, printed auxetic cells |
| compare another code with morphoGen | the [benchmarks](benchmarks.md): their definitions, inputs, references and results files |
| choose what to measure on an image, or compare a descriptor of yours | the [benchmark of descriptors](benchmarks.md#descriptors-of-random-structures) |
| go through the steps of a study | the [user guide](guide.md), a page for each step |
| get a quick answer | the [recipes](howto.md) and the [questions and troubles](faq.md) |
| know what is computed, and by which solver | the [guide to the physics](physics.md) |
| start from an example | the [gallery](gallery.md): a card per template, with its image and its configuration |
| find a key of a configuration or a command | the [configuration reference](configuration.md) |
| look up a function or a class | the [API reference](api.md) |
| read the formulas and how they are checked | the [theory notes](theory.md) |
| check what a word means here | the [glossary](glossary.md) |
| see what changed | the [change log](changelog.md) |

```{toctree}
:caption: Getting started
:maxdepth: 2
:hidden:

For newcomers <introduction>
installation
tutorials
Gallery of examples <gallery>
Recipes <howto>
faq
```

```{toctree}
:caption: User guide
:maxdepth: 2
:hidden:

Overview <guide>
models
geometry
measures
Images for DVC <imaging>
Library of materials <library>
properties
Guide to the physics <physics>
behaviours
Behaviours of bricks <bricks>
Generalized continua <continua>
fracture
rve
design
printing
```

```{toctree}
:caption: Case studies and benchmarks
:maxdepth: 2
:hidden:

Case studies <cases>
Benchmarks <benchmarks>
Verification and validation <verification>
```

```{toctree}
:caption: Applications
:maxdepth: 2
:hidden:

Laser-architectured sheets <laser>
Parts from CAD files <structures>
Lattice structures <lattices>
Kirigami sheets <kirigami>
Soft sheets that snap <snapping>
Composite laminates <laminates>
Panels and shells <shells>
dynamics
```

```{toctree}
:caption: Running studies
:maxdepth: 2
:hidden:

running
interface
interop
```

```{toctree}
:caption: Reference
:maxdepth: 2
:hidden:

api
configuration
Theory notes <theory>
Z-mat material files <zmat>
glossary
performance
```

```{toctree}
:caption: Project
:maxdepth: 1
:hidden:

citing
changelog
stability
development
release
architecture
Specification <specification>
references
licence
```
