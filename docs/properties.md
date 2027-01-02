# Apparent properties

The apparent properties of a volume element are its responses to macroscopic loadings
under boundary conditions: kinematic (KUBC), mixed (MBC), periodic (PBC) and static
(SUBC). morphoGen computes them by finite elements on conforming meshes (in space, or in the
plane of the structures that do not vary along an axis: columnar grains, sections, fibres),
by an FFT solver on voxel images, or by extended finite elements on a grid cut by the
interfaces, for
elasticity and for the other physics of heterogeneous materials. The
[guide to the physics](physics.md) goes through each problem, its solver and the name of
its property; this page shows the main uses.

## Solvers

* Finite elements (4-node tetrahedra, or 10-node isoparametric ones whose curved edges
  follow the interfaces, and the sharp edges where spheres, fibres or their coatings
  overlap: the elements of the analyses of a configuration, by default):
  KUBC, mixed (MBC), periodic (PBC) and
  static (SUBC) conditions; bulk and shear moduli, conductivity, stiffness and
  conductivity tensors; energy estimates, per-phase field statistics, isotropy
  criteria, local fields for ParaView. Algebraic multigrid solvers (no compiled
  dependency), about 10⁵–10⁶ unknowns on a laptop.
* FFT solver of voxel images (periodic), for tessellations and any image, linear or
  nonlinear: loading paths are solved by Newton–Krylov iterations (conjugate gradients
  preconditioned in Fourier space, the tangent applied without assembly) on voxels
  that do not lock under plastic flow (B-bar, F-bar). With CuPy, the FFT solvers run on
  an NVIDIA GPU (`device: gpu`, `--device gpu`), the loading paths with their
  integration points: on a laptop, 5 to 7 times faster for linear problems, 1.6 to 2.8
  times along crystal plasticity paths and 2.4 to 3.5 along porous ones.
* Extended finite elements (`method: xfem`, `LevelSetSample`): a regular grid cut by
  the interfaces of the morphology, without a mesher and without the stairs of the
  voxels; elasticity, transport and loading paths.
* Finite elements of the plane (3- and 6-node triangles, `TriMesh`): the structures
  invariant across their plane — the columnar grains of seeds of the plane, the section
  of long fibres — in generalized plane strain (the stiffness of the structure in space)
  or plane strain, and in conduction; KUBC, periodic and static (SUBC) conditions on the
  sides of the rectangle.

Which one to choose is the subject of a [recipe](howto.md) and of the
[guide to the physics](physics.md#8-dependence-on-the-mesh-and-how-to-control-it).

## Elasticity and conduction

```python
import morphogen as mg
from morphogen.homogenization import VOID, Material, homogenize

micro = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3).generate(
    mg.Domain.cube(20.0, periodic=True), seed=42
)
image = micro.voxelize(shape=128)

mesh = mg.mesh.conforming_mesh(micro, size=0.5)  # tetrahedra following the spheres
materials = {
    0: Material(young=1.0, poisson=0.3, conductivity=1.0),
    1: Material(young=20.0, poisson=0.3, conductivity=10.0),
}
results = homogenize(
    mesh,
    materials,
    bcs=["kubc", "mixed", "periodic"],
    properties=["bulk_modulus", "shear_modulus", "conductivity"],
)
print(results["bulk_modulus.kubc"].value)

# porous media: mesh only the solid (phases="solid"), and give the pores a VOID
# voxel images (e.g. tessellations) are solved by FFT, under periodic conditions:
results = homogenize(image, materials, properties=["stiffness"])
stiffness = results["stiffness.periodic"]
print(stiffness["tensor"])  # C: Voigt 11 22 33 23 31 12, engineering shears
print(stiffness["compliance"])  # S = C^-1 in the same notation: S44 = 1/G23, S66 = 1/G12
print(stiffness["E1"], stiffness["nu12"], stiffness["G23"])  # its engineering constants
```

Every output of a stiffness gives its compliance beside it, in the same notation:
`results.csv` has the columns `stiffness.<bc>.C11` ... `C66` and `stiffness.<bc>.S11`
... `S66` (upper triangles) and `run.json` states their notation; `morphogen homogenize`,
`frame-stiffness`, `amitex read` and `optimize` print both (their JSON has `compliance`
and `notation` beside the stiffness), and the tools of the interface show both as tables
with their .csv. TFEL (MFront) and Abaqus order their shears 12, 13, 23: morphoGen's
`C44` (plane 23) is their `C66`.

## Polycrystals

Crystals have a cubic, hexagonal or any stiffness and conductivity, turned by the
orientation of each grain, in both solvers; the bulk modulus of cubic polycrystals comes
out exact, and the shear modulus within the Hashin–Shtrikman bounds.

```python
from morphogen.homogenization import Material, homogenize

# a copper polycrystal: 50 grains with random orientations, meshed grain by grain
grains = mg.models.Voronoi(n_cells=50, crystal_orientations=True).generate(
    mg.Domain.cube(1.0, periodic=True), seed=1
)
mesh = mg.mesh.conforming_mesh(grains, size=0.08, min_feature=0.02)
copper = Material.cubic(168.4, 121.4, 75.4)
results = homogenize(
    mesh,
    {1: copper},
    bcs=["kubc", "periodic", "subc"],
    properties=["bulk_modulus", "shear_modulus"],
)
print(results["bulk_modulus.subc"].value)  # (C11 + 2 C12) / 3 = 137.07, exactly

mg.io.save_mesh(mesh, "grains.inp")  # element sets and orientations per grain
mg.io.write_periodic_equations("grains_equations.inp", mesh)
mg.io.save_mesh(mesh, "grains.xdmf")  # FEniCSx, with phase, grain and face tags
mg.io.write_damask(
    "grains", grains.labels(shape=64), grains.orientations, materials={1: copper}
)  # DAMASK grid and material.yaml

# combinations: alumina inclusions and an amorphous boundary phase in the polycrystal
model = mg.models.Combination(
    operation="inclusions",
    models=(
        mg.models.Voronoi(n_cells=50, crystal_orientations=True, boundary_thickness=0.01),
        mg.models.HardcoreSpheres(radius=0.05, volume_fraction=0.05),
    ),
)
print(model.active_phases())  # {1: 'cells', 0: 'grain boundaries', 2: 'inclusions ...'}
```

Features smaller than `min_feature` (short cell edges, thin caps of cells on the faces
of the box) are removed before meshing; `min_feature=0` meshes the exact cells. Without
MMG, or for voxel workflows, the same polycrystals are homogenized by FFT on their
images with the grain labels (`homogenize(image, materials, grains=labels,
orientations=grains.orientations)`).

## Structures of the plane

A structure that does not vary along z — the columnar grains of a tessellation whose germs
lie in one plane, the section of long fibres along z, a layer whose fields do not vary
through its thickness — is meshed in its plane and solved there ([theory](theory.md) §119):

```python
from morphogen.homogenization import Material, homogenize
from morphogen.models.seeded import SeededLaguerre

# grains grown from elliptical seeds, columnar through the box: their exact polygons
sheet = SeededLaguerre(dimension=2, aspect_ratio=2.0, crystal_orientations=True).generate(
    mg.Domain(size=(3.0, 3.0, 0.1), periodic=True), seed=3
)
mesh = mg.mesh.plane_mesh(sheet, size=0.1, order=2)  # triangles, matching sides
results = homogenize(
    mesh,
    {1: Material.cubic(168.4, 121.4, 75.4)},
    bcs=["kubc", "periodic", "subc"],
    properties=["stiffness"],
    plane="generalized",  # the anti-plane fluctuation free; "strain": plane strain
)
print(results["stiffness.periodic"]["tensor"])  # the 6 x 6 stiffness of the sheet in space

mg.io.save_mesh(mesh, "sheet.inp")  # CPE6 elements, the sets of the grains and sides
section = mg.mesh.plane_mesh(micro, size=0.5, z=10.0)  # the section of the spheres above
```

The mesh in space of the same grains (`conforming_mesh`) is their exact polygons extruded
through the box (`TriMesh.extruded`, three tetrahedra per prism): its periodic problems are
those of the plane. The loading paths of a mesh of the plane (plasticity, crystal plasticity)
are followed on its layer in space (`TriMesh.layer`), periodic across it, under periodic
conditions. In a configuration, `mesh: {plane: auto}` (the default) meshes the
columnar grains of seeds of the plane in their plane, `plane: true` the section of any
structure at `mesh.z`, and `homogenization.plane` chooses the hypothesis;
`morphogen homogenize` takes `--plane` and `--z`.

### Specimens between two grips

A tested sheet is a few cells between two grips, and a camera reads its Poisson's ratio between a few
marks. `PlaneSpecimen` pulls the sheet in plane stress, in small or large displacements, and gives the
ratio between the same marks; `PlaneCell` gives it in the infinite lattice, with the homogenized
moduli ([theory notes](theory.md) §428):

```python
import numpy as np

import morphogen as mg
from morphogen.homogenization import Material, PlaneCell, PlaneSpecimen
from morphogen.mesh.triangles import section_mesh
from morphogen.models.ribs import lattice_ribs, rib_piece

lattice = mg.models.AuxeticLattice(
    rib_length=1.0, angle=-30.0, length_ratio=2.0, thickness=0.2, corner_radius=0.05
)
centre = np.array([0.75, 0.25]) * lattice.period  # of a cell
window = {"lower": centre - [0.87, 1.5], "upper": centre + [0.87, 1.5]}
part = rib_piece(lattice_ribs(lattice, **window), 0.2, corner_radius=0.05, **window)
mesh = section_mesh(part, size=0.1, phases="solid", order=2)
polymer = Material(young=2000.0, poisson=0.35)
pulled = PlaneSpecimen(mesh, polymer).elongate([0.1, 0.2, 0.3], large=True)
corners = centre + np.array([[-0.866, 1.0], [0.866, 1.0]])
apexes = centre + np.array([[0.0, -0.5], [0.0, 0.5]])
print(pulled.forces, pulled.poisson(corners, apexes), pulled.largest_strain())

cell = section_mesh(lattice.generate(lattice.cell_domain(1)), size=0.1, phases="solid", order=2)
infinite = PlaneCell(cell, polymer)
print(infinite.poisson(corners, apexes))  # between the marks
print(infinite.moduli()["nu21"])  # homogenized
```

The two last ratios differ by the lengths that they refer to: say which one a number is. The
[printed bow-tie cells](case_printed_auxetics.md) show what the places of the marks change.

## Periodic plates

A plate periodic in its plane — a sandwich panel over a honeycomb core, a laminate, a plate
with holes, a lattice cut by its faces — is solved on the cell of one period through its
whole thickness, its faces along z free: its stiffness of Kirchhoff and Love, the matrices
`A`, `B` and `D` of its resultants under its membrane strains and curvatures, and the
strains and curvatures of the free plate under a change of temperature
([theory](theory.md) §122). The classical theory of laminates is its exact case:

```python
from morphogen.homogenization import Material, plate_cell, plate_stiffness

# a sandwich: skins of aluminium over the exact honeycomb core of the mesh of the plane
core = mg.mesh.plane_mesh(honeycomb, size=0.2, order=2)  # the walls and the lumens
cell = plate_cell(core, [0.0, 0.05, 0.55, 1.05, 1.1], phases=[1, None, None, 1])
plate = plate_stiffness(
    cell, {0: Material(void=True), 1: Material(young=70.0, poisson=0.33, expansion=23e-6)}
)
print(plate["A"], plate["D"], plate["bending"]["E1"])  # B: nothing but round-off here
print(plate["thermal_curvatures"])  # a bimetal curves; one material with holes does not
```

`plate_stiffness(cell, materials, shear=True)` gives its transverse shear too, by the
theory of the bending gradient of Lebée and Sab ([theory](theory.md) §123): the moments
that vary along the plate leave the stresses of their unit values out of balance, and the
stresses that balance them on the cell make the compliance of the gradient of the bending
moment (`bending_gradient`, 6 x 6), of which the shear forces keep the stiffness of
Reissner and Mindlin (`shear_stiffness`, `Q = F gamma`: `5/6 G h` for a homogeneous plate,
the transverse shear stiffness of a shell section) and the rest the warping (`warping`, its
share of the compliance: zero for homogeneous plates, a few percent for most laminates).
`morphogen.io.write_abaqus_section(path, plate)` writes the plate as the section of the
shells of a structure in Abaqus (`*SHELL GENERAL SECTION` of its stiffness, and
`*TRANSVERSE SHEAR STIFFNESS` of its shear; `outputs.shell_section` in a run). With the
densities of its materials, the plate has its mass per unit area and its rotary inertia
(`mass`, `rotary_inertia`), and `homogenization.acoustics.panel_transmission` gives the
sound it lets through as a panel ([theory](theory.md) §124: the mass law, the coincidence
of its bending waves with the sound, the shear of a sandwich panel):

```python
from morphogen.homogenization.acoustics import panel_transmission
from morphogen.homogenization.plates import transmission_parameters

panel = plate_stiffness(cell, materials, shear=True)  # densities in kg/m^3, mm and GPa
si = transmission_parameters(panel, unit=1e-3, stress_unit=1e9)
tl = panel_transmission(frequencies, **si, loss=0.01, incidence="diffuse")["loss"]  # dB
```

`acoustics.band_loss` averages it over the bands of a third of an octave from 100 Hz to
3150 Hz and `acoustics.weighted_reduction` rates the panel by its weighted sound reduction
index `Rw` (ISO 717-1); `plates.panel_sound` does both from the plate, and in a
configuration the property `plate_sound` (`homogenization.sound`: the units) gives `mass`,
`critical1`, `critical2`, `Rw` and `TL100` ... `TL3150`, RVE properties as the others.

`plate_conductance(cell, materials)` gives the conduction of the same cell: its sheet
conductance along its plane, its faces insulated, and its conductance across it, its faces
at given temperatures (thermal vias through a board, the insulation of a panel; any
transport phenomenon with `physics`). `plate_bowing(cell, materials)` gives the bowing of
the plate under a unit difference of temperature between its faces, their mean unchanged:
the temperature of the conduction across it expands its phases, and the free plate
stretches and curves (`strains`, `curvatures`; `alpha / h` for a homogeneous plate); with
`physics="diffusion"`, under a difference of the content of an absorbed species, its phases
swelling (a humid face and a dry one).

`plate_permeance(cell, materials)` gives the flux of a fluid through its holes — its void
phases, through its layers of the plane — for a unit drop of pressure across it: the
permeance of a sieve, a filter or a perforated panel, from the creeping flow through the
plate stacked between layers of fluid, its elements graded toward the edges of the holes
(within a few percent of Sampson's hole and its tube in series). Its layers may be screens
of the plane and gaps of a void phase between them (screens in series), and a layer may map
the phases of the plane (`plate_cell(plane, heights, [None, {1: 0}])`: the holes of phase 1
filled in the second layer; screens whose holes are staggered); `plate_plane(cell)` gives
back the mesh of the plane under the cell. `plate_inertance(cell, materials)` gives the
potential flow through the same holes, which sound drives once the viscous layers are thin:
its length, the mass per unit area of the fluid it moves over the density (the tortuosity
and the end corrections of the holes). `panel_parameters` turns both into the parameters of
the plate as a layer of an equivalent fluid, and `homogenization.acoustics.perforated_panel`
gives the absorption of a micro-perforated panel over a cavity (`maa_panel`: Maa's model).

The stresses of the cell are linear in the resultants: `plate_strength(cell, materials,
strengths={phase: yield stress})` gives the elastic domain of the plate (the criteria of von
Mises, Tresca or Rankine), the first yield of any resultants and where it happens, the
elastic limit of each resultant alone and the sections of the domain (module
`homogenization.plate_strength`).

Compressed in its plane, the plate buckles: `plate_buckling(cell, materials, [N11, N22,
N12])` gives the load factors of the Bloch modes of its cell along its plane (the
wrinkling and the dimpling of the faces of a sandwich, the buckling of the walls of its
core), `laminate_buckling` those of a laminate exactly, and `homogenized_buckling` the
global buckling of the homogenized plate, its bending and its transverse shear in series
(module `homogenization.plate_buckling`). Heated, or swollen by an absorbed species, and
held in its plane between edges that do not move (`temperature=`, `content=`,
`held="plane"`), the plate buckles under the membrane forces of its expansions, its cell
under the stresses of their mismatch too: the factors are then the critical changes of
temperature or of content. A rectangle of the homogenized plate, its edges simply
supported, clamped or free, is a panel (module `homogenization.panels`, the method of
Ritz): `panel_buckling` gives its buckling under membrane forces or held and heated,
`panel_frequencies` its natural frequencies, prestressed or not, and `panel_deflection`
its deflection under a uniform pressure, with as many polynomials along each edge as the
half-waves of its modes, of those of its load and of the modes asked need, more along a long
panel, under a compression with a tension across it and for its higher modes (`panel_orders`,
theory.md §132).

When a material swells (`Material(swelling=...)`), the strains and curvatures of the free
plate per unit content come too (`swelling_strains`, `swelling_curvatures`): hygromorphs,
whose layers may be patterned (a layer of soft stripes that swell bends the plate across
them).

`homogenize(cell, materials, properties=["plate_stiffness"])` gives the same under
`"plate_stiffness.periodic"`; in a configuration, `mesh.plate` stacks the layers over the
mesh of the plane, and the results are named as those of laminates (`A11` ... `D66`,
`membrane_E1`, `bending_E1`, `kappa1` ...), those of `plate_shear` `F11`, `F12`, `F22`,
`G13`, `G23` and `warping`, those of `plate_strength` the elastic limits `N11` ... `Q2`
(`homogenization.strength`: the criterion and the strengths of the phases), those of
`plate_collapse` the limit loads `N11` ... `M12` of each resultant alone, its phases
perfectly plastic, and their reserves over the elastic limits `reserve_N11` ...
(`homogenization.collapse`: the strengths of the phases and the resultants), with yield
`lines` the plastic moments of the lines normal to x and to y `yield_moment_x`,
`yield_moment_y` and their extremes over the angles, with a `panel` its collapse pressure
by Johansen's yield lines `panel_collapse` (theory.md §134), those of
`plate_buckling` the lowest load factor at each corner of the path `G`, `X`, `M` and the
lowest local minimum `local` (`homogenization.buckling`: the membrane forces, by default a
unit compression along x, or the changes of temperature and of content and the holds, the
path, its points and the modes), those of `plate_panel` the load factors of a panel
`buckling`..., its angular frequencies `omega1`... and its deflection per unit pressure
`deflection` (`homogenization.panel`: its size, its edges, its loading), those of
`plate_bowing` `N1`..., `M1`..., `alpha1`...,
`kappa1`... and `G`, those of `plate_permeance` `permeance`,
`resistance`, `open_area` and `thickness`, those of `plate_inertance` `length`,
`conductivity`, `tortuosity` and `end_correction`.

## Beams: cross-sections and cells periodic along an axis

A beam whose structure repeats along its axis, or the same in every section, is solved on
its cell, periodic along the axis and free elsewhere ([theory](theory.md) §305). From a mesh
of the plane of its cross-section, solved as one layer, or from the cell of one period in
space, it gets the stiffness of Euler and Bernoulli with Saint-Venant's torsion, the
centres, and with `shear=True` Timoshenko's stiffness:

```python
from morphogen.homogenization import Material, beam_stiffness, section_stiffness

section = mg.mesh.plane_mesh(tube_wall, size=0.05, order=2)  # a mesh of the plane
beam = section_stiffness(section, {1: Material(young=200.0, poisson=0.3)}, shear=True)
print(beam["stiffness"])  # (N, M1, M2, M3) = S (e, k1, k2, k3): EA, GJ, EI2, EI3
print(beam["tension_centre"], beam["shear_centre"], beam["timoshenko"])
# a strut with periodic notches: the cell of one period, the beam along x
cell = beam_stiffness(strut_cell, materials, axis=0, shear=True)
```

The generalized strains are the extension, the twist and the two curvatures, in the order of
the mechanics of structure genome; Timoshenko's adds the two transverse shear strains after
the extension. The shear stiffness is that of the energy of Saint-Venant's flexure, Poisson's
effect included: 5/6 G A for a rectangle of Poisson's ratio zero, `6 (1 + ν)² / (7 + 14ν +
8ν²) G A` for a disc, `G A / 2` for a thin tube. An anisotropic section (plies at an angle,
a crystal turned out of the plane) couples the shear forces with the extension, the twist
and the bending: its 6 x 6 is that of OpenSG on the same triangles, to the digits it prints
([theory](theory.md) §307). With the densities of the materials, the beam has its mass per
unit length and its inertia (`mass`, 6 x 6), and with their expansions its thermal
resultants and the strains of the free beam heated.

The cells of plates and beams also give their local fields under given loads, their
dehomogenization ([theory](theory.md) §306): `problem.fields(resultants=..., shear=...,
temperature=...)` of a `PlateProblem` or a `BeamProblem` returns the strain, the stress and
the energy of each element, and `write_cell_fields(path, mesh, fields)`
(`morphogen.homogenization.plates`) writes them with the von Mises stress to a `.vtu` file.

## Macroscopic loadings and thermal expansion

Loadings prescribe any mix of macroscopic strain and stress components (uniaxial stress,
plane strain...): the periodic element solves them exactly by condensation of the
macroscopic unknowns, for every boundary condition and both solvers. The phases expand
with the temperature, which gives the thermal stresses and the apparent thermal
expansion tensor (Levin's relation and bounds).

```python
from morphogen.homogenization import Loading, homogenize

materials = {
    0: Material(young=2800.0, poisson=0.39, expansion=95e-6),  # epoxy
    1: Material(young=89000.0, poisson=0.3, expansion=5.5e-6),  # glass
}
results = homogenize(
    image,
    materials,
    properties=["stiffness", "thermal_expansion"],
    loadings={
        "tension": {"stress": {"33": 100.0}},  # the rest free
        "plane": Loading.parse("E11=0.001 E33=0"),
        "heating": {"temperature": 100.0},
    },
)
print(results["thermal_expansion.periodic"]["tensor"])
print(results["tension.periodic"].components())  # E11 ... E12, S11 ... S12, energy
```

## The largest stress over all the loadings

The loads of an architectured part are rarely known when its cell is chosen.
`worst_stress` gives, at each voxel or element, the largest von Mises stress that any
macroscopic stress of unit norm (`Σ : Σ = 1`) can cause, and the loading that causes it:
an eigenvalue problem of size 6 per point after the six solutions of the stiffness, no
loading being sampled (Panetta, Rahimian & Zorin 2017;
[theory](theory.md) §412):

```python
import morphogen as mg
from morphogen.homogenization import Material, worst_stress

box = mg.Domain.cube(1.0, periodic=True)
titanium = {0: Material(void=True), 1: Material(young=114e3, poisson=0.34)}  # MPa
for cell in ("octet", "kelvin"):  # 20 % of solid
    lattice = mg.models.StrutLattice(cell=cell, volume_fraction=0.2).generate(box, seed=1)
    worst = worst_stress(lattice.voxelize(32), titanium)
    print(cell, worst.quantile(0.95), worst.peak())  # per unit macroscopic stress
print(worst.loading())  # the macroscopic stress that loads the most stressed voxel the most
print(worst.limit(900.0, q=0.95))  # MPa: 95 % of the solid below its yield stress, any loading
```

The peak of a cell with sharp nodes grows with the resolution, as the elastic stress of a
re-entrant corner has no limit: compare cells by a quantile. Rounded nodes (`fillet`) on a
conforming mesh lower the peak by a factor of two or three, but it takes a fine mesh to
settle. In a configuration, `properties: [worst_stress]`, whose results
`worst_stress.peak`, `.q99`, `.q95` and `.mean` are statistics of volume elements like the
others; with `fields: true`, the value and the loading of each point go to a file for
ParaView. On the command line, `morphogen homogenize ... --property worst_stress`; in the
interface, the tool of the linear tensors.

## The phases of a composite, alone and together

An interpenetrating composite is often judged against the sum of its phases tested alone: the
lattice without its filler, the filler without its lattice. `phase_interaction` computes both
ends, each phase alone (the others replaced by voids) and the composite perfectly bonded, and
tells where a test falls between them ([theory](theory.md) §472):

```python
from morphogen import library
from morphogen.homogenization import phase_interaction

sheet = mg.models.TPMS(surface="gyroid", variant="sheet", cell_size=6.0, wall_thickness=0.795)
cell = sheet.generate(mg.Domain.cube(6.0, periodic=True)).voxelize(32)  # mm, 40 % of PLA
laws = {1: library.material("pla_printed", "MPa"), 0: library.material("tpu_95a_printed", "MPa")}
found = phase_interaction(cell, laws, parts={"lattice": 1, "filler": 0}, tol=1e-6)
print(found.moduli("x"))  # MPa: lattice 359, filler 14, their sum 373, bonded 526 (+41 %)
print(found.amplification["filler"]["x"])  # 9.5: its energy, over its own alone
print(found.place(420.0, "x").report())  # 31 % of the way from the phases alone ...
```

The phases never add up to less in the composite than alone, whatever their shapes: a gain is
no sign of a good interface by itself, and a test below the sum says that the phases of the
composite are not those that were tested alone. `physics="thermal"` (or another transport)
does the same for conduction. In a configuration, `properties: [phase_interaction]`, whose
results `phase_interaction.E1`, `.E1_sum` and `.E1_gain` (and along the axes 2 and 3) are
statistics of volume elements like the others; on the command line, `morphogen homogenize ...
--property phase_interaction`; in the interface, the tool of the linear tensors.

## Phases that are not bonded

Between the phases apart and the perfect bond, an interface gives some of the stiffness: a soft
or porous layer, phases that slide, a contact that resists heat. `Interface` ties the phases of a
conforming mesh by springs, of a stiffness per area along the normal and the tangents of their
interface, or keeps them apart by a contact resistance ([theory](theory.md) §473):

```python
from morphogen.homogenization import Interface, Material, homogenize
from morphogen.mesh.conforming import conforming_mesh

mesh = conforming_mesh(sheet.generate(mg.Domain.cube(6.0, periodic=True)), size=1.2, order=2)
poor = Material(young=9.4, poisson=0.48)  # a layer ten times softer than the filler
for law in (Interface(), Interface.layer(0.1, poor), Interface(tangential=0.0)):
    found = homogenize(mesh, laws, properties=["stiffness"], interfaces=law)
    print(found["stiffness.periodic"]["E1"])  # MPa: bonded 502; the layer, 447; sliding, 440
```

(the composite of the previous section). Infinite stiffnesses, the default, let nothing move;
`tangential=0` lets the phases slide; `resistance` is that of the heat, the current or the
diffusion, a length over a conductivity. A mapping of pairs of phases gives each interface its
law: `interfaces={"0-1": {"normal": 2000.0}, "0-2": {"resistance": 1e-3}}`, as in a
configuration (`homogenization: interfaces:`); on the command line, `--imperfect
0-1=normal:2000,tangential:200`; in the interface, the tool of the linear tensors. It serves the
moduli and the tensors of elasticity, of thermal expansion and of the transports, and
`phase_interaction`, on meshes and not on voxel images. The springs resist opening and closing
alike: interfaces that open, touch, rub and break along a loading path are
those of [another tool](fracture.md#interfaces-that-debond).

## The periodic element of a cell of any shape

The periodic element has the macroscopic strain, or its dual stress, among the degrees
of freedom of the mesh of one cell: a box, the cells of an oblique lattice of the plane
or of space, or the whole grains of a periodic polycrystal (a raspberry), whose boundary
is not that of a box. The nodes of the boundary are linked to their translates by the periods of the
lattice, the multi-point constraints `u(x + n a) - u(x) = E n a`; each component of a
loading is a strain or a stress, the others free of stress, and the effective law is
condensed exactly ([theory](theory.md) §207). The same element couples fields: a
`physics` of transport (`thermal`, `electrical`...) or a coupling (`piezoelectric`,
`piezomagnetic`, `magnetoelectroelastic`, `magnetoelectric`, `thermoelectric`), loaded by
gradients and fluxes (`"E11=0.01 S22=0 G3=-1e5"`, `G` the gradient of the electric
potential, `D` the electric displacement). In the plane, `plane` is `"strain"`,
`"stress"` or `"generalized"`; with behaviours, `element.path(...)` follows a loading
path (§31).

```python
import morphogen as mg
from morphogen.homogenization import Material, PeriodicElement
from morphogen.mesh import random_germs, whole_cell_mesh

# the whole Voronoi cells of 16 germs repeated by an oblique lattice of the plane
lattice = [[1.0, 0.1], [0.35, 0.8]]  # its periods, by rows
cells = whole_cell_mesh(random_germs(16, lattice, seed=1), lattice, size=0.05, order=2,
                        phases=[0, 1] * 8)  # fmt: skip
materials = {
    0: Material(young=70e3, poisson=0.33, expansion=23e-6),  # aluminium
    1: Material(young=400e3, poisson=0.2, expansion=4e-6),  # a ceramic
}
element = PeriodicElement(cells, materials, plane="stress")
law = element.effective()  # the stiffness (11, 22, 12) and the thermal expansion
print(law.matrix, law.tensors()["thermal_expansion"])
tension = element.solve("S11=100")  # a uniaxial stress, the others free
print(tension["E11"], tension["E22"], tension.phases[1]["flux"])  # and in the ceramic
heating = element.solve("dT=100")  # free of stress: the thermal strains
mg.io.write_periodic_equations("cell_equations.inp", cells)  # the MPC of Abaqus, CalculiX

# a raspberry: the whole grains of a periodic copper polycrystal, in space
grains = mg.models.Voronoi(n_cells=20, crystal_orientations=True).generate(
    mg.Domain.cube(1.0, periodic=True), seed=1
)
raspberry = mg.mesh.conforming_mesh(grains, size=0.15, cells="whole")
copper = PeriodicElement(raspberry, {1: Material.cubic(168.4, 121.4, 75.4)})
print(copper.solve("S11=0.1 S22=0 E12=0").components())  # a mixed loading

# the whole Laguerre cells of 12 germs repeated by a lattice of hexagonal prisms
prisms = [[1.0, 0.0, 0.0], [0.5, 0.866, 0.0], [0.0, 0.0, 1.2]]
germs = random_germs(12, prisms, seed=2)
cells3d = whole_cell_mesh(germs, prisms, size=0.15, weights=[0.0, 0.002] * 6,
                          phases=[0, 1] * 6)  # fmt: skip
print(PeriodicElement(cells3d, materials).effective().matrix)  # tetrahedra, MMG
```

The equations written for the cell of an oblique lattice tie each node to its image and to
one reference node per period, `REF_k`, displaced by `E a_k`; a stress is applied by the
forces `V S b_k` on these nodes, `b_k` the dual basis of the periods, given in the file.
`mg.mesh.mesh_links(mesh)` gives the links of any periodic mesh (`periodic_links(nodes,
periods)` those of any nodes), and `mg.io.write_periodic_pairs` writes them as a table.
On the command line, `morphogen periodic` meshes a geometry (whole grains by default) or
reads a mesh, and prints its law and its responses:

```bash
morphogen periodic grains.json --material 1=copper_crystal --units GPa --size 0.15 \
    --loading "S11=0.1" "dT=100" --links links.csv --equations equations.inp
morphogen periodic section.json --plane stress --material 1=aluminium --units GPa \
    --size 0.05 --path "pull: t=0,1 n=5 E11=0,0.002"   # columnar grains, a loading path
morphogen periodic grains.json --periods "1,0,0;0.5,0.866,0;0,0,1.2" --size 0.15 \
    --material 1=copper_crystal --units GPa   # its germs repeated by hexagonal prisms
```

## Other physics

One homogenization module covers the mechanical, thermal, electrical, electromagnetic,
chemical, diffusive, optical and acoustic problems of heterogeneous materials, static and
dynamic, with their couplings:

* Transport of a scalar potential: thermal and electrical conduction, dielectrics,
  magnetostatics and diffusion share the solvers, the bounds and the RVE studies
  (`conductivity`, `electrical_conductivity`, `permittivity`, `permeability`,
  `diffusivity`, scalars and tensors; isotropic or crystalline phases, inert phases).
* Weak couplings: thermal expansion, hygroscopic and chemical swelling (`swelling`),
  the poroelasticity of Biot (`poroelastic`: drained stiffness, tensor and modulus of
  Biot of any solid, undrained response of Gassmann and Skempton); transient diffusion,
  oxidation and ageing (`morphogen.coupling`).
* Strong couplings, their fields solved together on voxel images: piezoelectric,
  piezomagnetic, magneto-electro-elastic (product properties), magnetoelectric and
  thermoelectric composites, with the constants of their effective laws (`d33`, `k_t`,
  `ZT`...).
* Harmonic regimes, on voxel images and on the tetrahedral meshes of periodic cells:
  storage and loss moduli of viscoelastic composites (`dynamic_stiffness`; their
  relaxation spectrum and their macroscopic viscoelastic material, `prony_series` and
  `effective_viscoelasticity`), complex conductivity and permittivity of leaky dielectrics
  (`complex_conductivity`: Maxwell–Wagner polarization), effective complex refractive
  index (`refractive_index`).
* Nonlinear magnetostatics: the magnetization curve of composites of saturating
  ferromagnetic phases (`magnetization_curve` at the `applied_fields`; the `magnetization`
  of a material: Langevin, tanh, arctan, Fröhlich–Kennelly), on the tetrahedral mesh of
  the whole cell.
* Micromagnetics: the magnetic domains of ferromagnetic phases on voxel images (the
  `ferromagnet` of a material: its saturation, exchange stiffness and anisotropy along
  the crystal axes of each grain) and their hysteresis loop (`hysteresis`, with the
  options `homogenization.micromagnetics`): its coercive field and remanence, which RVE
  studies can take (`hysteresis.coercivity`), and the domains at each step; for a
  magnetostrictive phase (`magnetostriction`: `λs` or `λ100`, `λ111`), its strain along
  the field along the loop (the butterfly: `hysteresis.magnetostriction`...), under a
  uniform applied `stress` (the Villari effect); their first-order reversal curves
  (`reversal_curves`) and their FORC distribution: the coercive and the interaction
  fields of its peak and the irreversible share of the magnetization
  (`reversal_curves.coercivity_peak`...).
* The effective crack energy (`crack_energy`, with the options
  `homogenization.crack_energy`): the toughness of a composite of brittle phases for each
  normal of the crack, the least energy of a crack through the periodic voxel image, between
  two bounds, from the `toughness` of the phases (of the cleavage planes of the grains too)
  and of their `interfaces`. It needs no elastic moduli; RVE studies can take it
  (`crack_energy.energy`, `crack_energy.energy_x`; [Fracture](fracture.md#effective-crack-energy)).
* The toughness of the planes of the cell for cracks that stay in them (`crack_front`, with the
  options `homogenization.crack_front`): what a load must supply to drive a front past the tough
  places that hold it, for each normal and direction of growth, beside the mean toughness of the
  plane; what a specimen of a given stiffness measures; the toughness of a wide specimen and the
  width of one that measures it to a given error. With `bridges: true`, the fronts go round the
  places that are too tough to break at once, and leave them behind as bridges. No elastic moduli
  either (`crack_front.toughness`, `crack_front.toughness_zx`;
  [Fracture](fracture.md#a-crack-front-held-by-tough-places)).
* The load of the first crack of a section with pores (`crack_onset`, with the options
  `homogenization.crack_onset`; the finite elements of the meshes of the plane): the crack that
  leaves the edge of a pore once it meets both the strength and the toughness of the solid, of one
  phase or of several, its length, its place and its angle, for any macroscopic stresses and several
  sizes of the cell (`crack_onset.load_y`;
  [Fracture](fracture.md#the-onset-of-a-crack-at-a-notch-a-hole-or-a-pore)).
* Magnetoelastic coupling at finite strains (magnetorheological elastomers): the
  magnetostriction of a free rod along the field or of a thin film across it
  (`magnetostriction`, `specimen`) and the shear modulus of the film between the plates
  of a rheometer in each field, its relative change and the normal stress on the plates
  (`field_stiffening`), on the same mesh, the fields along one axis; in Python, the
  responses of the cell to any mean gradient and field, prescribed or free, and the
  derivatives of its effective energy (`magnetoelastic_response`), and Young's modulus of
  the rod in a field (`field_stiffening(..., test="tension")`).
* Flow and sound in porous media: the permeability of Darcy's law by a Stokes flow
  through the pores (`hydraulic_permeability`, a lattice Boltzmann method on the
  voxels, or the elements of Taylor and Hood on the triangles of the meshes of the plane and
  on the tetrahedra of the conforming meshes),
  the parameters of the equivalent fluid of a rigid frame (`acoustic`:
  tortuosity, viscous and thermal characteristic lengths, thermal permeability) and the
  sound absorption of a layer (`homogenization.absorption`, the model of Johnson,
  Champoux, Allard and Lafarge) and of a perforated panel over a cavity
  (`homogenization.acoustics.perforated_panel`).

Every transport phenomenon of a scalar potential has its coefficient and its properties;
couplings and harmonic regimes are properties too:

```python
import dataclasses

phases = {
    0: Material(conductivity=0.2, electrical_conductivity=1e-12, permittivity=3.0),
    1: Material(conductivity=30.0, electrical_conductivity=1e4, permittivity=10.0),
}
results = homogenize(
    image, phases, properties=["conductivity", "electrical_conductivity", "permittivity_tensor"]
)

# a piezoelectric composite: the fields solved together, the constants of the law
ceramic = dataclasses.replace(
    Material.hexagonal(166e9, 77e9, 78e9, 162e9, 43e9),
    permittivity=(11.2e-9, 11.2e-9, 12.6e-9),
    coupling={"piezoelectric": {"e31": -4.4, "e33": 18.6, "e15": 11.6}},
)
polymer = Material(young=4e9, poisson=0.35, permittivity=3.7e-11)
law = homogenize(image, {0: polymer, 1: ceramic}, properties=["piezoelectric"])
print(law["piezoelectric.periodic"]["d33"], law["piezoelectric.periodic"]["k_t"])

# storage and loss moduli of a viscoelastic matrix at three angular frequencies
resin = Material(
    young=3e9,
    poisson=0.35,
    viscoelasticity={"shear": [[0.5, 1e-2], [0.3, 1.0]], "bulk": [[0.2, 0.1]]},
)
dma = homogenize(
    image,
    {0: resin, 1: Material(young=70e9, poisson=0.22)},
    properties=["dynamic_stiffness"],
    frequencies=[0.1, 10.0, 1000.0],
)
print(dma["dynamic_stiffness.periodic"]["shear_tan_delta_2"])

# a porous rock: Biot's tensor and modulus, Skempton's coefficient with water in the pores
rock = homogenize(
    image,
    {0: Material(young=20e9, poisson=0.2), 1: VOID},
    properties=["poroelastic"],
    fluid_bulk_modulus=2.2e9,
)
print(rock["poroelastic.periodic"]["biot_coefficient"])
```

Transport also runs in time (`morphogen.coupling`): transient diffusion in
microstructures (moisture, oxygen, solvents), thermal oxidation of polymers (closed-loop
scheme, diffusion-limited profiles of a plate, and in the volume of a microstructure
around its fibres or fillers), properties that evolve with an ageing tracer mapped to
graded phases, hydrolysis of cellulose, hygromorph multilayers bending as moisture
diffuses (orthotropic layers, their properties homogenized from microstructures);
diffusion from configurations (`diffusion` section); with FEniCSx, the diffusion and free
swelling of meshed samples (hygromorph strips bending in time) and the stresses of
oxidized ones.

## Lattices and fibre networks as frames of beams

Random periodic frameworks (Delaunay fibre networks, Voronoi open foams, random
lattices) have the effective stiffness of frames of Euler-Bernoulli beams of circular
sections with rigid joints, or of exact Timoshenko beams (`shear_coefficient`: a
coefficient per beam, or Cowper's), by a sparse periodic problem: the Voigt stiffness,
its split into stretching, bending, torsion and shear, the affine estimate and the
non-affinity of the deformation (slender Delaunay networks at 0.82 of the affine
estimate, open foams at E = 1.27 E_s phi^2).

The softening of networks of non-identical beams of Ban et al. (2016) is exact to second
order in the coefficient of variation and against replicas; with the axial stiffness
lowered, Timoshenko beams whose shear stiffness follows the area of their general
sections reproduce their Voronoi case (s = 0.46) and come within a factor 1.4 of their
Delaunay case. Against the FFT solver on the voxels of the same realizations, the frames
are 2 to 30 % softer than the continuum, the struts merging in its joints; Timoshenko
beams rigid over a third of their radius at the joints (`rigid_joints`) follow it within
4 % for open foams from 6 to 15 % (7 % at 2 %) and a Delaunay network at 12 %.

The frames are computed by `homogenization.networks`, in the summaries of the network
models with `frame_stiffness: true`, and for any realization of them, with every option,
by `morphogen frame-stiffness` and the tool Stiffness of the frame of beams of the
interface. Both run Ban's replicas of the stiffness of the beams (normal, lognormal or
bimodal, several coefficients of variation) against the exact `1 - s CV^2` and
`v CV^2`, with their table and figure; the axial force and the energy of each beam
under a uniaxial stress (`beam_forces`) draw the force chains and the beams that bend
(`viz.figures.frame_figure`, in the tool).

## Strength domains by limit analysis

A cell whose phases are rigid and perfectly plastic has a domain of strength: the mean
stresses that its phases can carry together, periodic and in equilibrium.
`homogenization.limit_analysis` brackets it by two cone programs on the same mesh of
simplices (theory notes §338 to §340), without following a loading path. The **static**
bound is a stress field linear in each element and in equilibrium, admissible everywhere.
The **kinematic** bound is a velocity field quadratic in each element, with the power it
dissipates. The exact limit lies between them, and they close on it as the mesh is
refined. The solver is Clarabel, the optional dependency `conic` (`python -m pip install
"morphogen[conic]"`, in `all`).

```python
import numpy as np
from morphogen.homogenization import limit_analysis as la

# a square pore half the period wide, in a von Mises matrix of yield stress 1, plane strain
image = np.zeros((16, 16), dtype=int)
image[4:12, 4:12] = 1
cell = la.LimitCell.from_image(image)  # each pixel cut into four triangles
analysis = la.LimitAnalysis(cell, {0: la.VonMises(1.0), 1: None}, kind="strain")
tension = analysis.strength({"11": 1.0})  # the other components held at zero
tension.lower, tension.upper  # 0.5774 (the ligaments) and 0.5830
analysis.domain(("11", "22"), points=12)  # rays in the plane of two components
analysis.support([1.0, 0.0, 0.0])  # the dissipation of a strain rate
```

Images of 2D cells are cut into triangles (plane strain or plane stress), those of 3D
cells into the six tetrahedra of each voxel (`refine` cuts each pixel or voxel further,
the same geometry on a finer mesh). Meshes of triangles or tetrahedra with matching
opposite faces are read by `LimitCell.from_mesh`. The phases follow von Mises's criterion
or Drucker and Prager's (`la.DruckerPrager(k, alpha)`, plane strain and 3D), or are
pores (`None`). Parts of the solid held by nothing but pores are left out, with a
warning, since they carry no mean stress.

**Plates.** The cell of the whole thickness of a plate, periodic along `x` and `y` and
free on its faces, gives the domain of the resultants `N11` ... `M12` per unit length (the
kind `"plate"`, the default for a cell periodic along `x` and `y` only). The collapse
of §133 reaches the same limits by loading the elastic and perfectly plastic cell until
its resultants settle; the bounds bracket them without a path.

```python
image = np.zeros((1, 1, 8), dtype=int)
image[:, :, 1:7] = 1  # a sandwich: skins of 2, a core of 0.1
cell = la.LimitCell.from_image(image, size=(0.3, 0.3, 0.4), periodic=(True, True, False))
plate = la.LimitAnalysis(cell, {0: 2.0, 1: 0.1})
plate.strength({"M11": 1.0}).lower  # 0.03725: its skins and core fully plastic
```

**Frames.** `FrameLimitAnalysis` takes the periodic frames of `homogenization.frames`. Their
struts are rigid and perfectly plastic, with axial forces, moments and torques only. The
static program over the forces of the struts is exact for the frame, and the bounds come
from the domain of the section. Walls of rectangular section (`Frame.lattice_of`) have
the exact parabola of their axial force and moment, `lower = upper`. Circular struts
(space frames, `Frame.from_framework`) have their domain bracketed by two polygons, with
the torque joined to them. A honeycomb of thin walls carries Gibson and Ashby's
`(2/3) (t/l)^2` of the yield stress, and an octet truss a third of its relative density
along a cube axis.

```python
from morphogen.homogenization.frames import SpaceFrame

octet = SpaceFrame.lattice_of("octet", radius=0.02, elements=1)
la.FrameLimitAnalysis(octet, 1.0).strength({"11": 1.0}).lower  # 0.00711 = rho / 3
```

## Yield or buckling first

A lattice pressed to its collapse yields or buckles first, by its density, its temperature and the
speed of the test (theory notes §482). `relative_strengths` computes the three numbers of its
geometry: its modulus and its buckling stress over the modulus of the solid, and its limit load over
the flow stress. `collapse_map` crosses them with a solid, here a printed polylactide on both
sides of its glass transition.

```python
import numpy as np
from morphogen.homogenization import collapse_map, relative_strengths
from morphogen.homogenization.frames import SpaceFrame

octets = [SpaceFrame.lattice_of("octet", radius=r, elements=2) for r in (0.02, 0.04, 0.08)]
numbers = relative_strengths(octets)  # compressed along z: densities of 2, 9 and 34 %
numbers.exponents()  # stiffness and limit load as the density, buckling as its square
temperatures = 273.15 + np.array([25.0, 45.0, 55.0, 70.0])
found = collapse_map(numbers, "polylactide", temperatures, rate=1e-3)
found.transition()  # 0.16, 0.15, 0.25, inf: below this density they buckle
found.stress  # the stress (MPa) at the first of the two, by temperature and density
found.strain  # and the strain there
```

Up to 50 °C or so the glass loses its strength and its modulus together, and the border hardly moves.
Close to the transition the modulus relaxes within the time of the test, and denser lattices
buckle. In the rubber every one does: it strains by a hundred percent before it flows. The solid
may also be given by its modulus and its flow stress, as numbers or functions of the temperature:
`collapse_map(numbers, (2900.0, 56.0), [300.0])`. Where the two stresses are close, both act at once;
`found.rankine` estimates the strength then, which is lower than either.

**Walls.** Cells of solid walls are given as meshes. `mesh.sheet_mesh` makes those of a triply periodic
surface, or of any periodic function: one or two curved elements through the thickness, a few
thousand in a cell, where a grid of voxels needs millions. `cell_buckling` gives the buckling
loads of any periodic solid cell, by wave vector.

```python
from morphogen.homogenization import Material, cell_buckling
from morphogen.mesh import sheet_mesh

walls = sheet_mesh("gyroid", 0.06, cells=6)  # walls of 6 % of the cell, a coarse mesh
half = np.pi / walls.size  # the faces of the zone: modes repeated over two cells
waves = [[0.0, 0.0, 0.0], [half[0], 0.0, 0.0]]
first = cell_buckling(walls, {1: Material(young=3000.0, poisson=0.36)}, {"33": -1.0}, waves)
first.factor, first.strain[2]  # 31 MPa, at 16 % of strain (25 MPa at 13 % on a finer mesh)
```

At such strains a glass has long yielded. Gyroids of printed polylactide at room temperature yield
first at every density that can be printed, and buckle first above their transition: `relative_strengths`
of a few meshes gives the numbers, in a few minutes each. The case study of
[printed gyroids](case_printed_gyroids.md) keeps those of the gyroid (`printed_gyroids.GYROID`) and sets
the yield against the tests of two laboratories.

## Waves in periodic media

Band structures of the elastic waves of periodic cells (meshes or voxel images) along the
edges of the Brillouin zone, their band gaps and figures
(`homogenization.band_structure`), and of periodic plates, their faces free (the guided
waves of phononic plates: `plate_band_structure`; of laminates, exactly:
`laminate_waves`; of the homogenized plate: `plates.plate_waves`; all three prestressed by
membrane forces or a change of temperature, `resultants=`, `temperature=`, `held=`: their
flexural waves soften to vanish where the plate buckles); the scalar waves of sonic and
photonic crystals
(`waves="acoustic"`, `"shear"`, `"tm"`, `"te"`: the pressure of fluids, antiplane
shear, the two polarizations of light in planar crystals), rigid scatterers, and the
speeds of the homogenized medium at long wavelengths (Wood's law); light in
three-dimensional photonic crystals (`waves="electromagnetic"`: the vector waves of
Maxwell's equations by plane waves on the voxels, dielectric, anisotropic or magnetic
phases, interfaces averaged within the cells; the band gap of the diamond lattice).

Under a load, the band gaps of a cell of elastic or hyperelastic phases at states of a loading
path in finite strains, its deformed geometry, its material and its stresses all in its tangent
stiffness, and the first wave that loses its stability, whose period is that of the buckled pattern
(`homogenization.loaded_band_structure`; `morphogen bands --load`).

A finite number of cells, the same or graded, as a slab or a beam: the shares of the power of a wave
reflected, transmitted and dissipated cell by cell (`homogenization.row_scattering`), and the
transmissibility of a row shaken at its base (`homogenization.row_transmissibility`; `morphogen row`),
its cells in their natural state or under a load in finite strains (`homogenization.loaded_cell`;
`morphogen row --shaken --load`).

The dynamic density of a cell with soft resonators in a stiff matrix, a tensor that depends on the
frequency: the resonances of the inclusions and the mass that each moves, the band gaps where the
density is negative, the waves of the homogenized medium, with or without losses
(`homogenization.dynamic_density`; `morphogen dynamic-density`).

The power harvested by piezoelectric patches on circuits (a load, an inductance, a capacitance, in
parallel or in series) in a row of cells that a wave meets or that is shaken, their voltages and
capacitances (`homogenization.shunts`; `morphogen row --live --ground --shunt`; the tool
*Piezoelectric patches on a circuit* of the interface).

## Post-processing and bounds

* Post-processing: the compliance S = C⁻¹ beside every stiffness C, in tables, JSON
  and the text of the commands (morphoGen's Voigt order 11, 22, 33, 23, 31, 12 with
  engineering shears, stated with each, TFEL and Abaqus ordering their shears 12, 13,
  23), engineering constants, anisotropy indices (universal index, Zener
  ratio, distance to isotropy), macroscopic values of porous media
  (Σ = φ⟨σ⟩_solid), relative, normalized and specific properties.
* Voigt, Reuss and Hashin–Shtrikman bounds, also for polycrystals of cubic crystals.
* Guaranteed bounds of the effective conductivity tensor (and of every transport property)
  of a voxel image, or of the finer image or model behind it through its inner and outer
  media (`morphogen.homogenization.guaranteed`): the energies of trilinear temperatures
  above and of fluxes of Raviart and Thomas free of divergence below, integrated exactly,
  so that they hold on any grid and after any number of iterations.

## Properties in every direction

A tensor gives a property along each unit direction `n`: its surface has the property as its
radius along `n`, a sphere for the Young's modulus of an isotropic solid
(`morphogen.homogenization.directional`, theory note §194). From a stiffness or a compliance
(6 x 6 in morphoGen's Voigt notation, or Mandel's, or 3 x 3 x 3 x 3; 3 x 3 in a plane): the
Young's modulus, the linear compressibility, and the shear modulus and Poisson's ratio of two
normal directions `n` and `m`, with their least, mean and largest values over `m` (exact);
with a density, the three phase velocities of the Christoffel equation, their slownesses and
group velocities. A second-order tensor (conductivity, permeability, permittivity, thermal
expansion) gives `n · K · n`, a third-order one (piezoelectric `d`) its longitudinal and
transverse coefficients. The extremes and their directions come from an optimization on the
sphere started at its best sampled directions.

```python
from morphogen.homogenization.directional import directional_tensor
from morphogen.viz.figures import directional_figure

copper = directional_tensor("copper_crystal", units="GPa")  # the crystal of the library
print(copper.young([1, 1, 1]))  # 191.1 GPa along <111>, 66.7 along <100>
print(copper.poisson([1, 1, 0], [1, -1, 0]))  # -0.136: auxetic along [110]
extremes = copper.extremes("poisson")  # least and largest, their directions n and m
print(extremes.minimum, extremes.min_direction, extremes.min_second)
print(copper.anisotropy()["universal_anisotropy"])  # 1.82; 0 for an isotropic solid
fig = directional_figure(copper, ["young", "poisson"], planes=("xy", [1, 1, 0]), units="GPa")
fig.savefig("copper.png")
copper.surface("poisson_min").save("copper_poisson.vtp")  # for ParaView (.vtp, .vtu, .ply)

# the stiffness of a homogenization, as homogenize returns it; with a density, the waves
tensor = directional_tensor(results["stiffness.periodic"], density=1.6)
print(tensor.summary())  # extremes of E, beta, G, nu and the speeds, anisotropy indices
```

```{image} _static/directional/copper_moduli.png
:alt: the Young's modulus and the least Poisson's ratio of a copper crystal in every direction, with their sections in the plane x-y and in the plane normal to [110]
```

The surfaces are coloured by their values; a quantity that changes sign is drawn with a map
that diverges from zero, and its negative values are dashed in the polar sections (the
auxetic directions of copper, near [110] in the plane x-y). A family (`shear`, `poisson`,
`velocity`) draws the surface of its least values inside the grey surface of its largest,
and all its values in the sections.

```{image} _static/directional/copper_waves.png
:alt: the fastest and the slowest phase velocities of a copper crystal, with their sections in the plane x-y and in the plane normal to [111]
```

From the command line, for a material of the library or a file of a tensor (a matrix in
.json, .npy, .txt or .csv, or the mapping of a result with its `tensor`):

```bash
morphogen directional copper_crystal --units GPa --quantity young poisson velocity \
    -o copper.png --surface copper_young.vtp
morphogen directional stiffness.json --plane xy 1,1,0 --json
```

## In a configuration

A `mesh` section describes the conforming meshes, and a `homogenization` section the
materials, boundary conditions and properties:

```yaml
mesh:
  size: 0.5                 # largest element edge; the interfaces are refined
  order: 2                  # 10-node tetrahedra (the default of an analysis); 1: 4-node
homogenization:
  materials:
    0: void                 # pores (not meshed)
    1: {young: 210000.0, poisson: 0.3, conductivity: 100.0}
  boundary_conditions: [kubc, mixed]
  properties: [bulk_modulus, shear_modulus, conductivity]
```

`method: auto`, the default, takes these finite elements on conforming meshes, meshed
from the exact geometry wherever the model knows it (when the configuration has no `mesh`
section, a light one: 10 elements along the shortest edge of the domain, the interfaces
within an eighth of an element, its level set sampled at the voxels of a `voxels` section
if any); the voxels are the last resort, for what only the FFT solver does (the GPU, the
coupled, harmonic and flow properties, the phase-field fracture, the reduced models of the
NTFA, the window method of RVE studies, planar sections of voxels) or without the mesher
MMG. `method: fft` (with a `voxels` section and `boundary_conditions: [periodic]`) asks
for the FFT solver, on an NVIDIA GPU with `device: gpu`. Crystals are given as
`{cubic: [C11, C12, C44]}`, `{hexagonal: [C11, C12, C13, C33, C44]}` or
`{stiffness: <6 x 6>}`; tessellations with `crystal_orientations: true` are meshed grain
by grain (`mesh: {size: 0.08, min_feature: 0.02}`) and their crystals turned by the
orientations of the grains. Aligned fibres in a matrix — the tows of woven textiles, the
plies of laminates — are given by their constituents, `{unidirectional: {fibre: {...},
matrix: {...}, fibre_fraction: 0.6}}`: the transversely isotropic material of the
composite cylinder assemblage (Hashin & Rosen 1964), its axis 3 along the fibres, with its
conductivities and expansions (`morphogen.homogenization.unidirectional`, theory notes
§110). The plies of misaligned fibres meshed in their plane are solved as straight fibres:
`misaligned: true` adds the stiffness, the transport tensors and the thermal expansion of
the ply, those of its section turned along the segments of its fibres (the bounds of Voigt
and Reuss and the layers normal to the fibres; template `misaligned_ply_plane`, theory
§119).

Templates to start from: `homogenization_spheres` (the four conditions on a composite),
`homogenization_gyroid` (stiffness tensor of a lattice, local fields),
`homogenization_voronoi` (FFT), `homogenization_polycrystal` (copper, finite elements on
grains), `homogenization_polycrystal_inclusions` (crystals, grain boundaries and
inclusions, FFT), `homogenization_mixed_loading` (thermo-elastic loadings mixing strains
and stresses). The other physics: `homogenization_transport` (thermal and electrical
conductivities, permittivity and diffusivity on the same voxels),
`homogenization_piezoelectric` (a strong coupling), `homogenization_viscoelastic`
(storage and loss moduli at `frequencies`, relaxation in time),
`homogenization_poroelastic` (Biot's law, `fluid_bulk_modulus`), `homogenization_xfem`
(`method: xfem`: the level set of the model cuts the grid of the `voxels` section) and
`homogenization_acoustic_foam` (Darcy's permeability and the acoustic parameters of an
open-cell foam), `magnetorheological_elastomer` (its magnetization curve, magnetostriction
and stiffening in a field), `homogenization_magnet` (the magnetic domains of a
nanocrystalline magnet along its hysteresis loop), `homogenization_crack_energy` (the
effective crack energy of a ply across its fibres), `homogenization_crack_front` (the toughness
of a solid with tough balls and the size of its specimens), `homogenization_bridged_front` (that of
a solid with balls so tough that they bridge the crack) and `homogenization_crack_onset` (the first
crack of a porous glass and its size effect). The templates of the loading paths are in
[Behaviours along loading paths](behaviours.md), those of the RVE studies in
[Size of the representative volume](rve.md), and the [gallery](gallery.md) shows every
template with its image.

From the command line, for one sample (a geometry `.json`, a mesh `.vtu`/`.mesh`, or an
image for the FFT solver):

```bash
morphogen homogenize spheres.json --size 0.5 --material 0=void 1=young:210e3,poisson:0.3 \
    --bc kubc mixed --property bulk_modulus shear_modulus --fields fields/
```

## Database of results and Ashby charts

Every run can be recorded in a database (one SQLite file): its configuration and the
results of each realization, filtered by conditions on any key (`model.type == gyroid`,
`solid_fraction < 0.3`). Normalized Ashby charts (relative property against relative
density, scaling laws of cellular solids) come from Python, `morphogen ashby` and the
graphical interface.

```bash
morphogen run gyroid.yaml --db study.db          # or outputs.database in the file
morphogen db list --db study.db
morphogen db export --db study.db --where "model.type == tpms" -o gyroids.csv
morphogen ashby --db study.db -o ashby.svg       # relative modulus vs relative density
```
