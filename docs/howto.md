# Recipes: how do I...

Short answers to frequent questions, each a snippet to copy. They follow each other in
one Python session, on small sizes so that all of them run in half a minute (the tests
of morphoGen run them); the [tutorials](tutorials.md) walk through whole studies and the
[guide to the physics](physics.md) explains what the solvers compute.

```python
import numpy as np
import morphogen as mg
from morphogen.homogenization import Material, homogenize
```

## Geometry

### ... get the same realization again?

A realization is a function of its model, its domain and its seed. The realizations of
a run take the seeds derived from the seed of its configuration, and the geometry itself
(centres, radii, cells...) is saved and read back exactly:

```python
from morphogen.seeding import derive_seed

model = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.2)
domain = mg.Domain.cube(8.0, periodic=True)
micro = model.generate(domain, seed=derive_seed(7, 0))  # the realization 0 of the seed 7
again = model.generate(domain, seed=derive_seed(7, 0))
assert np.array_equal(micro.voxelize(shape=24).data, again.voxelize(shape=24).data)
mg.io.save_microstructure(micro, "spheres.json")
same = mg.io.load_microstructure("spheres.json")  # voxelized or meshed at any resolution
```

### ... build a model from the keys of a configuration?

Every model has a name and parameters, those of the `model` section of a configuration
file and of the forms of the interface:

```python
from morphogen.models import get_model, model_from_config

print(len(mg.list_models()))  # 39
print([p["name"] for p in get_model("hardcore_spheres").parameters()])
packing = model_from_config({"type": "hardcore_spheres", "radius": 1.0, "volume_fraction": 0.2})
```

### ... put inclusions in a matrix that has its own structure?

Models combine (union, intersection, difference, inclusions in a matrix) and nest
(coatings, particles clustered in aggregates):

```python
both = model_from_config(
    {
        "type": "combination",
        "operation": "inclusions",  # each model after the first is a phase in the first
        "models": [
            {"type": "voronoi", "n_cells": 8, "boundary_thickness": 0.3},
            {"type": "hardcore_spheres", "radius": 0.8, "volume_fraction": 0.1},
        ],
    }
)
print(both.active_phases())  # 0: grain boundaries, 1: cells, 2: the inclusions
mixed = both.generate(domain, seed=1)
print(mixed.implicit_phases())  # each phase has its implicit function: [0, 1, 2]
```

### ... study a planar section instead of the volume?

One layer of voxels through the middle of the volume: a plane strain for the solvers of
voxels, on far fewer voxels. In a configuration: `voxels: {shape: 64, section: z}`.

```python
image = micro.voxelize(shape=32)
section = image.layer(axis=2)  # the middle layer normal to z, one voxel thick
print(image.shape, section.shape)  # (32, 32, 32) (32, 32, 1)
```

### ... start from a measured orientation map (EBSD)?

An `.ang` (EDAX/TSL) or a `.ctf` (Oxford Instruments/HKL) file is read with its
orientations in the axes of its image; its grains are the sets of neighbouring points
less than a threshold apart, each with its mean orientation, and their polycrystal goes
to every solver. Here the map that comes with morphoGen:

```python
from morphogen import texture
from morphogen.io import ebsd

measured = ebsd.read_ebsd(ebsd.example_map())  # or the path of a file: "my_map.ang"
grains = measured.grains(threshold=5.0, min_size=5)
figure = texture.pole_figure(grains.orientations, (1, 0, 0), weights=grains.areas)
print(grains.count, round(figure.maximum, 1))  # 56 grains; {100} poles 5.7 times random
crystals = grains.microstructure()  # the grains as columns through one layer of cells
shape = (64, 48, 1)  # the points of the map
by_grain = {"grains": crystals.labels(shape).data, "orientations": crystals.orientations}
nickel = {1: Material.cubic(246.5, 147.3, 124.7)}
moduli = homogenize(crystals.voxelize(shape), nickel, properties=["bulk_modulus"], **by_grain)
print(moduli["bulk_modulus.periodic"].value)  # (C11 + 2 C12) / 3 = 180.37, exactly
```

In a configuration, `model: {type: ebsd, file: my_map.ctf, window: random}` takes a
window of the map for each realization (the template `ebsd`). An `.ang` file has its
orientations in axes that depend on a setting of the acquisition (`setting: 1` to `4`):
[theory](theory.md), §92. `morphogen texture my_map.ctf -o texture/` prints the numbers
of the map and writes its tables and figures (the map with its grain boundaries, pole
figures, the disorientations of the boundaries).

Where a block was sectioned and mapped layer by layer, `morphogen.io.dream3d` reads the volume
that DREAM.3D wrote (version 6; h5py is needed), whole or by a box and a step:
`read_dream3d("block.dream3d", box=((0, 100), (0, 100), (20, 120)), step=2)`. Its method
`grains(5.0, min_size=8, fill=True)` finds the grains, with their volumes, their `intercepts` and
their `microstructure()` for the solvers ([theory](theory.md), §354).

The grains of a printed metal can also be grown from its scan (the model `laser_grains`, the
template of the same name; lengths in micrometres):

```python
import morphogen as mg
from morphogen.models import LaserGrains

scan = LaserGrains(
    width=133,
    depth=38,
    length=782,
    speed=800,
    cooling_rate=9.35e5,
    hatch=100,
    layer=20,
    angles=(0, 90),
    nuclei=1e-4,
    run_in=100,
)
built = scan.generate(mg.Domain((100, 100, 100), periodic=False, unit="um"), seed=0)
print(len(built.orientations), built.attributes)
```

An austenitic steel can solidify as ferrite, which turns into austenite before the next track.
`STEEL_316L` holds the growth laws of both phases and the nuclei of 316L; phase 2 of the result
is the metal that solidified as ferrite, which etching shows, and the solvers take the same
crystal for both phases ([theory](theory.md), §395):

```python
from morphogen.models.laser_grains import STEEL_316L

steel = LaserGrains(
    **STEEL_316L,
    width=180,
    depth=115,
    length=590,
    speed=750,
    cooling_rate=4.4e5,
    hatch=75,
    layer=50,
    angles=(0,),
    rotation=67,
    cell=5,
    run_in=50,
)
part = steel.generate(mg.Domain((100, 100, 100), periodic=False, unit="um"), seed=0)
print(part.attributes["second_phase"])  # the share of ferrite
```

Where a simulation of the pool gives the melting and the cooling of each point, in the files that
ExaCA reads, the grains grow from that history instead of a pool of given shape
([theory](theory.md), §403):

```python
from morphogen.io import read_melting_history

history = read_melting_history("layer.csv", x=(0, 200), y=(0, 200))  # a part of it, in um
print(history.tracks())  # the width, depth, length, speed and cooling rate of each track
part = LaserGrains(**STEEL_316L, layer=50).grow(history, seed=0)  # or a list, layer by layer
```

A map is a section: where the third dimension matters, a polycrystal of space takes the
texture of the map, each cell the orientation of a grain drawn with its area:

```python
textured = mg.models.Voronoi(
    n_cells=200,
    crystal_orientations=True,
    texture={"type": "measured", "file": "ebsd_map.ctf", "spread": 2.0},
)
polycrystal = textured.generate(mg.Domain.cube(10.0), seed=1)
poles = texture.pole_figure(polycrystal.orientations, (1, 0, 0))
print(round(poles.at([0, 0, 1]), 1))  # the cube component of the map: 5.7 times random
```

The grains of a printed part computed by ExaCA are read as a volume, with their
orientations: [measures](measures.md#grain-structures-computed-by-exaca).

### ... draw the marks of microcracks, or grains that a front sets off?

Ahead of a fast crack in PMMA, a microcrack opens when a front, that of the crack or of another
microcrack, comes within some distance of its germ. The option `trigger` of `geodesic_voronoi`
draws the cells of such germs, from a law of distances if it is one:

```python
from morphogen.models import GeodesicVoronoi
from morphogen.models.triggered import front_speed

marks = GeodesicVoronoi(  # 27.5 microcracks per mm2, set off at 32 micrometres
    metric="lp", intensity=27.5e-6, trigger=32.0, front="x", phase_fractions=[1.0], dimension=2
)
broken_face = marks.generate(mg.Domain((1000, 1000, 10), periodic=False, unit="um"), seed=1)
regions = broken_face.labels((200, 200, 1)).data  # each voxel in its mark, 0: the first front
print(regions.max() + 1, broken_face.attributes["front_speed"])  # faster than each microcrack
print(front_speed(27.5e-6, 32.0, dimension=2))  # that of a wide crack: 1.18
```

### ... get a surface for a printer or a CAD tool?

The zero level of the implicit function of a phase, closed on the faces of the box:

```python
from morphogen.mesh.surface import surface_mesh

surface = surface_mesh(micro.level_set(shape=48), closed=True)
mg.io.save_mesh(surface, "spheres.stl")
print(len(surface.faces), surface.volume() / domain.volume)  # near the volume fraction
```

### ... mesh only the solid of a porous medium?

```python
solid = mg.mesh.conforming_mesh(micro, size=1.0, phases="matrix")  # the spheres are pores
print(solid.n_elements, solid.phase_fractions())  # the matrix alone: phase 0
```

`phases="solid"` keeps phase 1 when phase 0 is the void; a configuration does it by
itself when a material is `void` (`mesh: {phases: auto}`).

## Properties

### ... get the whole stiffness tensor and its engineering constants?

```python
materials = {0: Material(young=3.0, poisson=0.35), 1: Material(young=70.0, poisson=0.22)}
stiffness = homogenize(image, materials, properties=["stiffness"])["stiffness.periodic"]
print(stiffness["tensor"].shape, stiffness["E1"], stiffness["nu12"], stiffness["G23"])
print(stiffness["universal_anisotropy"])  # 0 for an isotropic tensor
```

The tensor is in Voigt notation 11, 22, 33, 23, 31, 12 with engineering shears;
`stiffness["compliance"]` is its inverse in the same notation.

### ... prescribe stresses instead of strains?

A loading names the components it prescribes, as strains or as stresses; the others are
free of stress. A uniaxial stress along x:

```python
out = homogenize(image, materials, properties=[], loadings={"pull": {"stress": {"11": 1.0}}})
response = out["pull.periodic"].components()  # the macroscopic strains E.. and stresses S..
print(response["E11"], response["S22"])  # 1 / E1, and a zero lateral stress
```

### ... compute a conductivity, a permittivity, a diffusivity?

The same problem with the coefficient of each phase for the physics:

```python
conducting = {
    0: Material(young=3.0, poisson=0.35, conductivity=0.2, permittivity=3.0),
    1: Material(young=70.0, poisson=0.22, conductivity=30.0, permittivity=10.0),
}
out = homogenize(image, conducting, properties=["conductivity", "permittivity_tensor"])
print(out["conductivity.periodic"].value, out["permittivity_tensor.periodic"]["tensor"][0, 0])
```

### ... get the conductivity of a polymer filled with graphene, nanotubes or carbon black?

Its particles hardly touch: the electrons tunnel through gaps of a few nanometres, which no
grid of voxels resolves. The network of the exact distances between the particles does
([theory notes](theory.md) §491). Here, platelets 1 µm wide and 0.1 µm thick (lengths in µm,
conductances in siemens):

```python
from morphogen.homogenization.particle_networks import ParticleNetwork, network_study

platelets = mg.models.Granular(
    shape="spheroid", aspect_ratio=0.1, diameter=0.1 ** (1 / 3), volume_fraction=0.1
)
box = mg.Domain.cube(4.0, periodic=True)
network = ParticleNetwork(platelets.generate(box, seed=1))
print(network.critical_gaps())  # the gaps to cross along x, y and z: about 0.08 µm
film = network.conductivity(0.01, conductance=1e-5)  # a tunnelling length of 10 nm
print(film.mean * 1e6, "S/m;", film.junctions, "junctions")
spread = network_study(platelets, box, [0.005, 0.01], realizations=4, conductance=1e-5)
print(spread.critical_gap(), spread.decades(1))  # means and standard errors
```

The same from a configuration: `morphogen particle-network film.yaml --length 0.005 0.01
--realizations 4`. Spheres, rods, spherocylinders, polyhedra and curved fibres do as well, and
several models at once (`ParticleNetwork([a, b])`).

### ... know whether two fillers together do better than each of them alone?

Measured values by composition, the contents of the two fillers and the repeats. Each filler
alone must be there at the same total content ([theory notes](theory.md) §492):

```python
from morphogen.homogenization import hybrid_study, synergy

measured = {  # weight %, S/m
    (5, 0): [2.1, 2.9, 2.4],
    (8, 0): [11.0, 14.0, 12.5],
    (0, 5): [0.5, 0.7, 0.4],
    (0, 8): [7.8, 10.5, 9.1],
    (3, 2): [6.5, 9.0, 7.1],
}
(test,) = synergy(measured, names=("platelets", "carbon black"))
print(test.text())  # better than both at 5 %: a synergy, of interaction index 0.7
```

The same test on computed hybrids, whose particles are packed and joined by their gaps:

```python
fillers = [
    {"shape": "spheroid", "aspect_ratio": 0.1, "diameter": 1.0},
    {"shape": "sphere", "diameter": 0.5},
]
study = hybrid_study(
    fillers, mg.Domain.cube(5.0, periodic=True), [(0.06, 0.04)], length=0.02, realizations=3
)
print(study.tests[0].text())
```

`morphogen synergy table.csv` tests a table, and `morphogen synergy hybrids.yaml --length 0.02`
computes hybrids.

### ... tell the resistance of the electrodes from that of the material?

Read it at two spacings of the electrodes or more ([theory notes](theory.md) §493):

```python
from morphogen.homogenization import electrode_contacts

readings = {10.0: [5.3, 5.0, 5.5], 20.0: [8.2, 8.6, 8.1], 40.0: [14.3, 14.9, 15.1]}  # mm: ohm
apart = electrode_contacts(readings, section=6.0)  # mm²
print(apart.text())  # contacts of 2 ohm: 39 % of the resistance read at 10 mm
print(apart.resistivity.value, apart.resistivity.low, apart.resistivity.high)  # ohm mm
```

On the command line: `morphogen electrodes readings.csv --section 6`.

### ... take the materials of the phases from a library?

The [library of materials](library.md) gives the phases its metals, crystals, ceramics,
polymers, fibres and fluids by their names, with their elastic constants, density,
conductivity, expansion and the other values of the computations, in the units chosen:

```python
from morphogen import library

print(library.names("fibre"))  # carbon_as4, carbon_t300, e_glass, s2_glass
glass_epoxy = {0: library.material("epoxy", "GPa"), 1: library.material("e_glass", "GPa")}
expansion = homogenize(image, glass_epoxy, properties=["thermal_expansion"])
print(expansion["thermal_expansion.periodic"]["tensor"][0, 0])  # 1/K, between 4.9e-6 and 58e-6
glass = library.entry("e_glass")  # its values, their sources and its note
print(glass.value("tensile_strength", "MPa"), glass.sources, glass.note)
```

In a configuration, `materials: {units: GPa, 0: epoxy, 1: e_glass}`; on the command line,
`--material 0=epoxy 1=e_glass --units GPa`; `morphogen materials` lists the library.

### ... know between which bounds a property must lie?

```python
from morphogen import analysis
from morphogen.homogenization import bounds

limits = bounds(analysis.phase_fractions(image), materials)["bulk_modulus"]
print(limits["reuss"], limits["hs_lower"], limits["hs_upper"], limits["voigt"])
```

### ... homogenize columnar grains, or a section, in the plane?

A structure that does not vary along z — the grains of seeds of the plane, a section — is
meshed by triangles in its plane and solved there, in generalized plane strain (or plane
strain, `plane="strain"`): the stiffness of the structure in space.

```python
from morphogen.models.seeded import SeededLaguerre

sheet = SeededLaguerre(dimension=2, diameter=0.6, crystal_orientations=True).generate(
    mg.Domain(size=(3.0, 3.0, 0.1), periodic=True), seed=1
)
plane = mg.mesh.plane_mesh(sheet, size=0.2)  # the triangles of its exact columnar grains
copper = {1: Material.cubic(168.4, 121.4, 75.4)}
out = homogenize(plane, copper, bcs=["periodic", "kubc"], properties=["shear_modulus"])
print(out["shear_modulus.periodic"].value, out["shear_modulus.kubc"].value)
cut = mg.mesh.plane_mesh(micro, size=1.0, z=4.0)  # the section of the spheres at z = 4
```

### ... compute the permeability of a bed of fibres?

The pores between straight fibres along z are meshed with the fibres in their plane — the
discs of the fibres exact (the contours of misaligned ones), the elements graded from the gaps
between them — and the Stokes
flows across the fibres and along them give the permeability tensor of Darcy's law (the
[tutorial of the fibres](tutorial_fibres.md)):

```python
from morphogen.homogenization import plane_permeability
from morphogen.models.long_fibers import LongFibers

bed = LongFibers(radius=0.1, volume_fraction=0.5, min_gap=0.01).generate(
    mg.Domain(size=(1.0, 1.0, 0.2), periodic=True), seed=1
)
bed_mesh = mg.mesh.plane_mesh(bed, size=0.05, order=2)  # the pores and the fibres
dry = {0: Material(void=True), 1: Material(young=230.0, poisson=0.2)}  # the pores, phase 0
flow = plane_permeability(bed_mesh, dry)
print(flow["k11"], flow["k22"], flow["k33"])  # across the fibres, and along them
```

### ... estimate the properties of a ply of misaligned fibres?

The section of a ply, meshed in its plane by the exact contours of its fibres, is solved as
that of straight fibres along z: its transverse moduli are the ply's where the fibres wave
little, its axial ones are not. Turned along the segments of the fibres, its tensors give
those of the ply: the bounds of Voigt and Reuss, and the layers of fibres that wave
together (`misaligned: true` among the keys of `homogenization` records them in a run, for
the stiffness, the conductivities and the thermal expansion; [theory](theory.md) §119):

```python
from morphogen.homogenization.postprocess import engineering_constants
from morphogen.homogenization.unidirectional import fibre_directions, misaligned_stiffness

wavy = LongFibers(radius=0.1, volume_fraction=0.5, min_gap=0.01, misalignment=4.0).generate(
    mg.Domain(size=(1.0, 1.0, 3.0), periodic=True), seed=1
)
ply_mesh = mg.mesh.plane_mesh(wavy, size=0.1, order=2)  # the exact contours of the fibres
epoxy_carbon = {0: Material(young=3.5, poisson=0.35), 1: Material(young=230.0, poisson=0.2)}
straight = homogenize(ply_mesh, epoxy_carbon, properties=["stiffness"])["stiffness.periodic"]
ply = misaligned_stiffness(straight["tensor"], *fibre_directions(wavy))
print(straight["E3"], [engineering_constants(ply[k])["E3"] for k in ("voigt", "layers", "reuss")])
```

### ... compute the stiffness of a plate, or the flow through a perforated sheet?

A plate periodic in its plane is solved on its cell through its thickness, its faces free:
`plate_cell` stacks layers over the mesh of its plane. The cell gives its stiffness of
Kirchhoff and Love, its conductance and, with holes through it, their permeance (the flux
through a unit area for a unit drop of pressure and a unit viscosity) and their inertance
(the [tutorial of plates](tutorial_plates.md)):

```python
from morphogen.homogenization.plates import plate_cell, plate_permeance, plate_stiffness
from morphogen.models.union import PrimitiveUnion
from morphogen.primitives import Segments

box = mg.Domain(size=(1.0, 1.0, 1.0), periodic=True)
hole = PrimitiveUnion(
    box,
    segments=Segments(np.array([[0.5, 0.5, -0.2]]), np.array([[0.5, 0.5, 1.2]]), np.array([0.15])),
)
screen = plate_cell(mg.mesh.plane_mesh(hole, size=0.15, order=2), [0.0, 0.3])
perforated = {0: Material(young=200.0, poisson=0.3), 1: Material(void=True)}
plate = plate_stiffness(screen, perforated)
print(plate["A"][0, 0], plate["D"][0, 0])  # the membrane and bending stiffness
sieve = plate_permeance(screen, perforated)
print(sieve["permeance"], sieve["resistance"])  # through the hole: Sampson's, then its tube
```

### ... know how much sound a panel lets through?

A panel between two rooms holds the sound back by its mass (the mass law) until its waves
of bending coincide with the sound along it; its plate gives its mass (from the densities
of its materials), its bending and its transverse shear, and `panel_transmission` the
transmission loss of the infinite panel, `band_loss` and `weighted_reduction` its weighted
sound reduction index `Rw` ([theory](theory.md) §124). A laminated glass, two panes of
3 mm bonded by 0.76 mm of PVB, soft and damping: its interlayer shears, its panes bend about
their own middles (`faces`), and its coincidence leaves the bands of `Rw`:

```python
from morphogen.homogenization.acoustics import band_loss, panel_transmission, weighted_reduction
from morphogen.homogenization.plates import transmission_parameters
from morphogen.mesh.triangles import rectangle_mesh

square = rectangle_mesh(shape=(2, 2), order=2)  # a laminate: a square of the plane, stacked
levels = np.concatenate([np.linspace(0.0, 3.0, 5), np.linspace(3.0, 3.76, 5)[1:],
                         np.linspace(3.76, 6.76, 5)[1:]])  # fmt: skip
pane = plate_cell(square, levels, phases=[0] * 4 + [1] * 4 + [0] * 4)  # glass, PVB, glass
layers = {0: Material(young=70.0, poisson=0.22, density=2500.0),  # GPa, kg/m^3
          1: Material(young=0.01, poisson=0.45, density=1070.0)}  # fmt: skip
si = transmission_parameters(plate_stiffness(pane, layers, shear=True), unit=1e-3,
                             stress_unit=1e9)  # fmt: skip
panes = 2 * 70e9 / (1 - 0.22**2) * 0.003**3 / 12  # the panes about their own middles (N m)


def heard(f):  # a diffuse field to 78°, the glass and the PVB damped apart
    return panel_transmission(f, **si, faces=panes, loss=(0.005, 0.5), incidence="diffuse",
                              limit=np.radians(78))["transmission"]  # fmt: skip


rw, _ = weighted_reduction(band_loss(heard))
print(round(si["mass"], 1), rw)  # 15.8 kg/m², Rw = 34 dB (one pane of 6.76 mm: 30 dB)
```

### ... choose between voxels, a conforming mesh and extended finite elements?

The FFT solver on voxels for speed and large volumes (periodic conditions; on an NVIDIA
GPU with `device="gpu"`); finite elements on a conforming mesh for accurate interfaces,
the kinematic, static and mixed boundary conditions, and cracks; extended finite elements
(`LevelSetSample`) for two-phase structures without a mesher. The three take the same
materials and give the same results as they refine:

```python
from morphogen.homogenization import LevelSetSample

mesh = mg.mesh.conforming_mesh(micro, size=1.0)
names = ("voxels", "mesh", "cut grid")
samples = (micro.voxelize(shape=24), mesh, LevelSetSample.of(micro, 10))
for name, sample in zip(names, samples, strict=True):
    out = homogenize(sample, materials, bcs=["periodic"], properties=["bulk_modulus"])
    print(name, out["bulk_modulus.periodic"].value)
```

### ... get the storage and loss moduli of a composite, and its relaxation in time?

A phase with a `viscoelasticity` (Prony series of its shear and bulk moduli: pairs of a
relative modulus and a time) has complex moduli at each angular frequency, and the
composite a complex stiffness; fitted at frequencies that span the relaxation, it gives
the composite its own Prony series:

```python
from morphogen.homogenization.harmonic import dynamic_stiffness, effective_viscoelasticity

damped = {
    0: Material(young=3.0, poisson=0.35, viscoelasticity={"shear": [[0.6, 0.1]]}),
    1: Material(young=70.0, poisson=0.22),
}
coarse = micro.voxelize(shape=16)  # the harmonic problems: one per frequency
dma = dynamic_stiffness(coarse, damped, np.logspace(-1, 2, 7))  # rad/s, two per decade
print(dma.storage[:, 3, 3], dma.loss[:, 3, 3])  # G' and G'' of the shear 23
relaxing = effective_viscoelasticity(dma)  # the composite as a viscoelastic Material
print(relaxing.viscoelasticity, relaxing.fit["shear"].error)
```

In a configuration, `properties: [dynamic_stiffness]` and `frequencies: [...]` give the
storage and loss moduli and the loss factors at each frequency (`shear_storage_1`,
`shear_loss_1`, `shear_tan_delta_1`...).

### ... make a viscoelastic material of the curves of a dynamic test (DMA)?

From the storage and loss moduli at each frequency; the check tells whether any linear
viscoelastic solid can have them ([theory notes](theory.md) §494):

```python
from morphogen.homogenization import DynamicTest

test = DynamicTest(
    frequencies=[0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0],  # Hz
    storage=[1510.0, 1590.0, 1685.0, 1770.0, 1855.0, 1930.0, 2005.0],  # MPa, in tension
    loss=[118.0, 125.0, 122.0, 116.0, 111.0, 104.0, 98.0],
)
print(test.check().text(), test.local_ratio())  # they agree
polymer = test.material(bulk=4200.0)  # or poisson=0.4, constant
print(polymer.young, polymer.viscoelasticity)
```

`read_dynamic_test("dma.csv")` reads the file of a machine, and `morphogen dma dma.csv --bulk
4200 -o polymer.yaml` writes the material of a configuration.

### ... compute the magnetization curve of a composite of iron particles?

A saturating phase has a `magnetization`: its law (Langevin's by default), its initial
susceptibility and its saturation (A/m); a phase without one is not magnetic. The curve
comes from the conforming mesh of the periodic cell:

```python
from morphogen.homogenization.magnetics import magnetization_curve

iron = Material(
    young=200e9, poisson=0.29, magnetization={"susceptibility": 50.0, "saturation": 1.6e6}
)
resin = Material(young=3e9, poisson=0.35)
one = mg.models.SphereChains(radius=1.0, chains=1, gap=1.0, min_gap=0.0)
particle = mg.mesh.conforming_mesh(  # a periodic cell of one sphere: 15 % of iron
    one.generate(mg.Domain.cube(3.0, periodic=True), seed=1), size=1.5, min_size=0.5
)
fields = [[0.0, 0.0, h] for h in (1e4, 1e5, 1e6)]  # applied mean fields along z (A/m)
curve = magnetization_curve(particle, {0: resin, 1: iron}, fields)
print(curve.susceptibility(), curve.magnetizations[:, 2])  # chi0, and M along z (A/m)
```

In a configuration, `properties: [magnetization_curve]` and `applied_fields: [...]`.

### ... compute the magnetostriction and the stiffening of an elastomer in a field?

The displacement and the magnetic potential are solved together at finite strains: the
strains of a free rod of the material along the field (`magnetostriction`), and the
shear modulus of a film between the plates of a rheometer, the field across it
(`field_stiffening`: its relative change is the magnetorheological effect):

```python
from morphogen.homogenization.magnetoelastic import field_stiffening, magnetostriction

rubber = Material(young=0.9e6, poisson=0.45, hyperelasticity={"model": "neo_hookean"})
mre = {0: rubber, 1: iron}
rod = magnetostriction(particle, mre, [1e5, 2e5])  # applied fields along z (A/m)
print(rod.stretches[:, 2] - 1.0)  # the strain along the field: the rod shortens
rheometer = field_stiffening(particle, mre, [1e5, 2e5])
print(rheometer.natural, rheometer.relative)  # the modulus without a field, its change
```

`specimen="film"` for a thin film across the field, `test="tension"` for the rod
stretched along it; in a configuration, `properties: [magnetostriction,
field_stiffening]` with `applied_fields` and `specimen` (the template
`magnetorheological_elastomer`). The [tutorial](tutorial_mre.md) compares chains of
iron spheres with a cubic lattice.

### ... build a structure of several scales, and get its stiffness?

A `hierarchy` nests any models in the phases of others, each in a periodic cell at its own
scale, in the frame of the members or the grains of the level above; its effective law
comes level by level, from the smallest:

```python
from morphogen.homogenization.hierarchy import homogenize_levels

octet = {"type": "strut_lattice", "cell": "octet", "cell_size": 1.0, "strut_radius": 0.1}
cubic = {"type": "strut_lattice", "cell": "cubic", "cell_size": 1.0, "strut_radius": 0.15}
lattices = mg.models.Hierarchy(models=[octet, cubic], scales=[0.1], frames=["members"])
nested = lattices.generate(mg.Domain.cube(1.0, periodic=True), seed=1)
print(nested.phases_at([[0.25, 0.25, 0.5]]), nested.sizes())  # every level, at any point
aluminium = {0: Material(void=True), 1: Material(young=70.0, poisson=0.33)}
law = homogenize_levels(nested, aluminium, shape=16)  # the cubic cell, then the octet truss
print(law.effective.entries()["E1"], law.levels[1].entries()["E3"])  # the whole, a strut
```

Which level buckles first, when every level is a lattice of struts along the struts above:

```python
from morphogen.homogenization.hierarchy_buckling import level_buckling

stability = level_buckling(nested, 70.0, 0.33)  # under a compression along z
print(stability.weakest, [level.factor for level in stability.levels])  # its critical stresses
```

In a configuration, the model `hierarchy` and the method `levels` (the template
`hierarchy`); the [tutorial](tutorial_hierarchy.md) goes four levels deep, and finds the
hierarchies that buckle last (`optimal_levels`). Other phases take other models with
`branches` (a tree), each `{model, fill, level, scale, cell, frame, phases}`; a branch
may be a hierarchy itself.

### ... see the magnetic domains of a microstructure, and its hysteresis loop?

A ferromagnetic phase (`Ferromagnet`: its saturation, its exchange stiffness and its
anisotropy along the crystal axes of each grain) on voxels finer than its exchange
length: the domains relaxed at each field of a loop (micromagnetics):

```python
from morphogen.homogenization.micromagnetics import Ferromagnet, hysteresis, loop_fields

cobalt = Ferromagnet(saturation=1.4e6, exchange=3.0e-11, anisotropy=4.5e5)  # A/m, J/m, J/m³
nano = mg.models.Voronoi(n_cells=4, crystal_orientations=True)
crystals = nano.generate(mg.Domain.cube(20e-9, periodic=True), seed=1)  # 20 nm
domains = hysteresis(
    crystals.voxelize(shape=8),  # voxels of 2.5 nm (the exchange length of cobalt: 4.9 nm)
    {1: cobalt},
    loop_fields(1e6, 8),  # from 1 MA/m to -1 MA/m along z, and back
    grains=crystals.labels(shape=8).data,
    orientations=crystals.orientations,
)
print(domains.coercivity, domains.remanence)  # A/m, and Mr / Ms
print(domains.states[4].shape)  # the magnetization of the voxels at zero field
```

`Micromagnet.llg` follows the domains in time (the Landau-Lifshitz-Gilbert equation, at a
`temperature` too); the tool *Magnetic domains* of the interface draws them along the
loop, and the [tutorial](tutorial_domains.md) draws the domains of a platelet and a
reversal in time. A magnetostrictive phase (`Ferromagnet(..., magnetostriction=(λ100,
λ111))`) gives each state its strain — `domains.magnetostriction`, the strain along the
field along the loop —; `hysteresis(..., stress=σ)` applies a stress (the Villari effect)
and `elasticity=(young, poisson)` makes the domains interact by their strains.
`reversal_curves(image, magnets, amplitude, steps, ...)` gives the first-order reversal
curves, and their `distribution()` the FORC diagram. In a configuration: `properties:
[hysteresis]` (or `reversal_curves`), a material `{ferromagnet: {saturation, exchange,
anisotropy, magnetostriction}}` and the options `micromagnetics: {amplitude, steps,
length_unit, stress, elastic}` (the template `homogenization_magnet`).

## Behaviours

### ... write a loading path?

Times, increments and components in a line, or as a mapping; strains `E`, stresses `S`,
the components not named free of stress:

```python
from morphogen.homogenization import LoadingPath

tension = LoadingPath.parse("t=0,1 n=10 E11=0,0.01")
cycle = LoadingPath.parse("t=0,1,2,3 n=5 E11=0,0.01,-0.01,0.01")
creep = LoadingPath.from_spec(
    {"times": [0, 1, 100], "increments": [5, 10], "stress": {"11": [0, 50, 50]}}
)
print(len(cycle.schedule()), creep.strain_controlled)
```

A component may pass from strain to stress control, and back: `-` (`None` in a mapping) where
its values do not prescribe it, `hold` for the value reached.

```python
let_go = LoadingPath.parse("t=0,10,20,21 n=10,1,2 E11=0,0.01,0.01,-")  # pulled, held, released
relaxed = {
    "times": [0, 1, 100],
    "strain": {"11": [0, None, "hold"]},
    "stress": {"11": [0, 50, None]},
}
relaxed = LoadingPath.from_spec(relaxed)  # a stress of 50, then the strain that it has given
print(let_go.staged, relaxed.controlled(0)[0], relaxed.controlled(1)[0])
```

### ... try a behaviour without a microstructure?

At a material point: homogeneous strain and stress, the free components solved for.

```python
from morphogen.homogenization import simulate_point

alloy = Material(
    young=70e3, poisson=0.33, plasticity={"yield": 100.0, "isotropic": [{"Q": 80.0, "b": 20.0}]}
)
point = simulate_point(alloy, cycle)
print(point.stress[5, 0], point.stress[10, 0], point.plastic[-1])  # it yields, both ways
```

### ... give a phase a hyperelastic law, and follow it in finite strains?

```python
rubber = Material(hyperelasticity={"model": "neo_hookean", "mu": 0.5, "bulk": 5.0})
stretch = LoadingPath.parse("t=0,1 n=5 E11=0,0.5")
large = simulate_point(rubber, stretch, kinematics="finite")
print(large.stress[-1, 0], large.cauchy[-1, 0], large.log_strain[-1, 0])  # nominal, true
filled = {0: rubber, 1: Material(young=50.0, poisson=0.3)}
out = homogenize(
    micro.voxelize(shape=8), filled, properties=[], paths={"pull": stretch},
    nonlinear={"kinematics": "finite"},
)  # fmt: skip
print(out["pull.periodic"].stress[-1, 0] / large.stress[-1, 0])  # stiffer than the rubber
```

The laws: `neo_hookean`, `mooney_rivlin`, `polynomial`, `yeoh`, `arruda_boyce`,
`eight_chain`, `gent`, `van_der_waals`, `fung`, `ogden`, `holzapfel`, `blatz_ko`,
`hyperfoam`; `fit_hyperelasticity` fits them to tests
([a rubber, from its tests to its tearing](tutorial_rubber.md)).

### ... break a cell?

The phase field: a toughness for the phases that break and a regularization length of
two voxels at least. Here a section pulled until it breaks:

```python
from morphogen.fracture import phase_field_fracture

fracture = {"toughness": {0: 1e-4}, "length": 2 * 8.0 / 16, "model": "AT1"}
plane = micro.voxelize(shape=16).layer()
pull = LoadingPath.parse("t=0,1 n=10 E11=0,0.02")
broken = phase_field_fracture(plane, materials, fracture, pull)
print(broken.strength(), broken.stress[-1, 0], broken.crack_surface[-1])
```

`kinematics="finite"` runs it in finite strains (hyperelastic or elastic phases).

### ... find the toughness of a composite?

The least energy of a crack through its cell for each normal, from the toughness of its phases
and of their interfaces, between two bounds:

```python
from morphogen.fracture import effective_crack_energy

cracks = effective_crack_energy(
    micro.voxelize(shape=24), {0: 1.0, 1: 10.0}, ["x", "z"], interfaces=0.8
)
print({normal: (c.lower, c.upper) for normal, c in cracks.items()})
```

In a configuration, the property `crack_energy` ([Fracture](fracture.md#effective-crack-energy)).

### ... find what drives a crack through a plane, and how wide its specimens must be?

A crack held in a plane needs more than the mean toughness of the plane: its front is stopped by
the tough places. The planes of an image, then strips of several widths cut in them:

```python
from morphogen.fracture import CrackFrontProblem, front_toughness, toughness_size

tough = {0: 1.0, 1: 2.0}  # the spheres twice as tough
fronts = front_toughness(micro.voxelize(shape=24), tough, ["z"], planes=4)
for way, front in fronts.items():  # zx: a crack normal to z that grows along x
    print(way, front.average, front.mean.mean())  # under a dead load, and what it spends
wide = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3).generate(
    mg.Domain((32.0, 32.0, 8.0), periodic=True), seed=1
)
image3 = wide.voxelize(shape=(128, 128, 32))
planes = [CrackFrontProblem.from_image(image3, tough, index=i) for i in (0, 16)]
specimens = toughness_size(planes, [1, 2, 4, 8], stiffness=(0.0, 1.0))  # a dead load, a beam
print(specimens.limit, specimens.size(0.1, stiffness=1.0))  # wide; the width of one, to 10 %
```

Spheres more than some eight times as tough as the rest (in energy) stay behind the front as
bridges:

```python
from morphogen.fracture import BridgedFrontProblem

bridged = BridgedFrontProblem.from_image(micro.voxelize(shape=32), {0: 1.0, 1: 20.0}).solve()
print(bridged.toughness, bridged.zone)  # the load, and the length that the bridges hold
```

### ... find the load at which a notch, a hole or a pore cracks?

From the strength and the toughness together (the coupled criterion): the crack appears over a
length of its own.

```python
from morphogen.fracture import CrackOnsetProblem, hole_path, notch_onset
from morphogen.mesh import plane_mesh

modulus = 70e3 / (1 - 0.22**2)  # a glass, in MPa and micrometres: 100 MPa and 8 J/m2
print(notch_onset(90.0, 100.0, 8.0, modulus).load)  # the intensity of the field of the notch
print(hole_path(50.0, modulus).onset(100.0, 8.0, stress="mean"))  # a hole of 0.1 mm in a plate
pores = mg.get_model("long_fibers")(radius=1.0, volume_fraction=0.2, min_gap=0.2)
porous = pores.generate(mg.Domain((8.0, 8.0, 4.0), periodic=True), seed=1)
silica = {0: Material(young=70e3, poisson=0.22), 1: Material(void=True)}
holes = plane_mesh(porous, size=0.8, order=2)
problem = CrackOnsetProblem(holes, silica, stress=(0.0, 1.0, 0.0), lines=2)  # (default 8 lines)
for size, crack in zip((1.0, 100.0), problem.size_effect((1.0, 100.0), 100.0, 8.0)):
    print(size, crack.load, crack.onset.length)  # pores of 1 and 100 micrometres
```

In a configuration, the properties `crack_front` and `crack_onset`
([Fracture](fracture.md#a-crack-front-held-by-tough-places)).

## Studies

### ... find the size of the representative volume from results I already have?

The variance of a property over realizations of several volumes, fitted as
`D²(V) = K V^-γ`, gives the volume for a relative error with a number of realizations:

```python
from morphogen import rve

rng = np.random.default_rng(0)
volumes = np.repeat([64.0, 216.0, 512.0], 200)  # 200 realizations of three volumes
values = 5.0 + rng.standard_normal(volumes.size) * np.sqrt(4.0 / volumes)  # K = 4, gamma = 1
law = rve.fit_statistics(rve.ensemble_statistics(volumes, values), gamma=1.0)
print(law.K, law.gamma)  # near 4, with gamma imposed (free without it)
print(rve.rve_table(law, values.mean())[0])  # the volume for 1 % with one realization
```

`morphogen fit results.csv` does the same from a table of any origin; the tutorial
[how large is a representative volume?](tutorial_rve.md) goes through the method.

### ... run many realizations, on my machine or on a cluster?

```bash
morphogen run study.yaml -j 8                 # 8 processes on this machine
morphogen run study.yaml -j 8 --resume        # after an interruption: only what is missing
morphogen status out/study                    # the realizations done and missing
morphogen submit study.yaml --scheduler slurm --tasks 20 --time 02:00:00
morphogen merge out/study                     # gather the results of the tasks
```

### ... keep every result, and compare architectures on a chart?

```bash
morphogen run study.yaml --db results.db      # the run joins a database (SQLite)
morphogen db list --db results.db
morphogen ashby --db results.db --x solid_fraction --y stiffness.periodic.E1.relative -o chart.png
```

## Other codes

### ... send a mesh and its materials to Abaqus or CalculiX?

```python
mg.io.save_mesh(mesh, "composite.inp", materials=materials)  # element sets, sections, materials
mg.io.write_periodic_equations("composite_equations.inp", mesh)  # the periodic constraints
mg.io.save_mesh(mg.mesh.voxel_mesh(image), "voxels.inp")  # hexahedra, a set per phase
```

### ... run AMITEX_FFTP on an image?

```python
files = mg.io.write_amitex("amitex", image, materials, paths={"tension": tension}, name="spheres")
print(sorted(p.name for p in files.files)[:3])  # the fields, the XML files and the script
```

`morphogen amitex read amitex/ --name spheres` reads the results of the run back.

### ... get the MFront source of a behaviour?

```python
mg.io.write_mfront(alloy, "laws/Alloy.mfront")  # for Abaqus, Cast3M, code_aster, AMITEX_FFTP
```

### ... give the particles of a phase to a code of discrete elements?

One phase without its matrix: a closed surface per particle (a connected part of the
phase: here the clusters of the overlapping spheres), whole across the faces of a
periodic box (a cluster that winds around it is cut by them), or the exact spheres of
the models of spheres and fibres:

```python
bodies = mg.io.particles(micro, phase=1, shape=48)  # clusters of overlapping spheres
print(len(bodies), sum(p.whole for p in bodies))  # whole, but one winding around the box
mg.io.write_particles("grains.stl", micro, shape=48)  # one solid each (or separate=True)
mg.io.write_particles("grains.data", micro)  # the exact spheres for LAMMPS or LIGGGHTS
mg.io.write_particles("grains.txt", micro, format="yade")  # for YADE's ymport.text
mg.io.write_particles("grains.msh", micro, shape=48, exact=False)  # the clusters, for LMGC90
mg.io.write_particles("bodies.msh", micro, elements="tetrahedra")  # each sphere filled
```

`morphogen export spheres.json grains.stl --particles 1` does the same from the command
line (`grains.msh --tetrahedra` for the tetrahedra, `--element-size h` to remesh the
surfaces), and the box *Particles (DEM)* of the tab Export in the interface. LMGC90's
pre-processor makes a rigid body of each particle of a Gmsh file:

```text
from pylmgc90 import pre

bodies, mats, mods = pre.avatars(), pre.materials(), pre.models()
stone = pre.material(name="STONE", materialType="RIGID", density=2700.0)
rigid = pre.model(name="rigid", physics="MECAx", element="Rxx3D", dimension=3)
mats.addMaterial(stone)
mods.addModel(rigid)
mesh = pre.readMesh("grains.msh", 3)
for entity, part in mesh.separateMeshes(dim=2, entity_type="geometricalEntity").items():
    bodies.addAvatar(pre.surfacicMeshToRigid3D(part, model=rigid, material=stone,
                                               color="BLUEx"))
```

(`dim=3` and `volumicMeshToRigid3D` for the tetrahedra; `pre.buildMeshedAvatar` makes
deformable bodies of them); their contactors are polyhedra (`POLYR`), whose contacts
between non-convex particles `PRPRx_UseNcDetection` detects.

### ... let Blender's physics settle the particles?

The particles become rigid bodies dropped in a box; Blender runs the scene, and the
packing comes back as a microstructure:

```python
from morphogen.interop import blender

scene = blender.write_blender("settle", micro, frames=200)  # scene.json and its script
print(scene.particles, scene.kinds)  # the spheres of the model, Bullet's own spheres
```

`blender --background --python settle/morphogen_blender.py` (or a Python with the module
`bpy`: `blender.run_blender(scene, python=...)`) runs it, and
`blender.read_blender(scene)` gives the settled spheres in the box up to the top of the
packing; `blender.settle(micro, folder="settle")` does the three.

### ... take a microstructure to Blender, for its fluids?

Each phase becomes a closed surface from the mesh conforming to its interfaces, and the
fluid of Blender (Mantaflow) is set up around them: its domain along the axis of the
flow, the phases its obstacles, an inflow and an outflow:

```python
from morphogen.interop import blender

stream = blender.write_blender_scene(
    "tunnel", micro, fluid="gas", axis=0, surfaces="implicit", shape=48
)
print(stream.objects, stream.route)  # phase_1, marching cubes (surfaces="mesh": conforming)
```

By default (`surfaces="mesh"`) the surfaces are the boundaries of the conforming mesh,
from the exact geometry: minutes for the overlapping spheres above, whose sharp edges the
mesh follows; `surfaces="implicit"` takes the marching cubes of the implicit function on
voxels (`shape`), in a fraction of a second. `blender --background --python
tunnel/morphogen_blender_scene.py` writes `tunnel/scene.blend` (with `bake=True`,
Mantaflow bakes the flow too), and `blender.read_blender_flow("tunnel")` reads the
velocity it caches back as voxel images (`.images()`, for `mg.io.vtk.write_vti`). The STL
files of the phases are those that OpenFOAM's snappyHexMesh takes.

### ... hand a realization to JAX, PyTorch or a spectral phase-field solver?

An image gives its voxels by DLPack, without a copy; a phase becomes a diffuse
interface, the initial condition of Allen–Cahn or Cahn–Hilliard equations (Exponax):

```python
from morphogen.interop import arrays

u = arrays.phase_field(micro, phase=1, shape=32)  # tanh(-d / (sqrt 2 epsilon)), float32
print(arrays.spectral_grid(u))  # the arguments of Exponax's steppers
shared = np.from_dlpack(u)  # jax.numpy.from_dlpack(u), torch.from_dlpack(u) alike
print(np.shares_memory(shared, u.data), arrays.state(u).shape)  # no copy; (1, 32, 32, 32)
```

`arrays.to_jax(u)` gives the JAX array on the same buffer (aligned on 64 bytes, as XLA
wants it), `arrays.realizations(model, domain, seeds, shape=32)` an ensemble of initial
conditions for `jax.vmap`, and `arrays.from_dlpack(state, like=u, channel=0)` a field of
the solver back as an image, to measure or homogenize.
