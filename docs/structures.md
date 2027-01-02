# Parts from CAD files

A part designed in a CAD program is the envelope of a structure: morphoGen reads its file,
meshes its solids and computes the part with the homogenized behaviour of an architecture
(a gyroid sheet, a lattice of struts, a spinodoid...), or fills it with that architecture
for printing. The main path is the homogenized one: the effective stiffness of one
periodic cell, turned in the part, carries the static analysis of the whole part, and the
cell, solved again under the strain found at the most loaded points, gives the local
stresses of its solid there; its effective conductivity, heat capacity and expansion carry
the conduction of heat in the part and its thermal stresses. The modules are `morphogen.io.cad` (reading and meshing) and
`morphogen.structures` (the analysis); they need gmsh (`python -m pip install
"morphogen[cad]"`), whose OpenCascade kernel reads STEP, IGES and BREP files.

## Reading a part

```python
from morphogen.io.cad import read_cad

body = read_cad("bracket.step")  # its unit kept: that of the STEP file
print(body.unit, body.volume, body.area, body.bounds)
for solid in body.solids:
    print(solid.name, solid.volume, solid.faces)
for face in body.faces.values():
    print(face.id, face.kind, face.area, face.centroid, face.normal)
```

| Files | Read by | Unit |
|---|---|---|
| STEP (`.step`, `.stp`), IGES (`.iges`, `.igs`) | the OpenCascade kernel of gmsh | declared by the file, converted to `unit` |
| BREP (`.brep`, `.brp`) | the same | none: `file_unit` (millimetres by default) |
| STL, OBJ, PLY, OFF, 3MF, 3DM | morphoGen's readers | `file_unit` (3DM: that of the document) |
| CATIA V5 (`.CATPart`, `.CATProduct`), SolidWorks (`.sldprt`, `.sldasm`) | exported as STEP by the program, then read | the STEP file's |
| Inventor, NX, Creo, Parasolid, Solid Edge | refused: export STEP from the program | |

The volume and the area of a CAD file are those of the kernel, exact for the solids of a
STEP file; the envelope (`body.surface`) is the closed triangulation of the boundary, its
triangles outwards and labelled by their face (`body.face_ids`). The solids keep the names
of the file (the products of a STEP file: a file that holds solids sharing faces as one
non-manifold product, as gmsh 5 writes them by default, names none of them, and morphoGen
writes its own STEP files with a product for each solid); solids that touch are cut along
their contact, so that their mesh is conforming and the faces between them are not on the
envelope. The trimmed surfaces of an IGES file are sewn into the solids of their closed
shells. The faces of a triangle mesh are its pieces between sharp edges (dihedral angles
above `angle`, 40 degrees by default), each closed shell a solid, the shells inside another
its cavities. Bodies that touch or overlap are as many solids, but those that share corners
are one.

The proprietary formats have no open reader. On Windows, with the program installed and
the package pywin32, morphoGen drives CATIA V5 or SolidWorks through their automation
interface to export the part as STEP (`convert_to_step`, or `read_cad` directly);
elsewhere the error says to export STEP (AP214 or AP242) from the CAD program.

```bash
morphogen cad info bracket.step                   # its solids, faces, volume, area, box
morphogen cad info bracket.step --unit meter --json
morphogen cad convert bracket.CATPart -o bracket.step
morphogen cad mesh bracket.step --size 3 --order 2 -o bracket.vtu
morphogen cad fill bracket.step --architecture gyroid --cell-size 5 --volume-fraction 0.2 --shell 0.8 -o bracket.stl
```

## Meshing

```python
from morphogen.io.cad import mesh_cad

mesh = mesh_cad(body, size=3.0, order=2)  # 10-node tetrahedra of 3 mm at most
print(mesh.summary())
```

gmsh meshes the solids with 4-node or 10-node tetrahedra, of size `size` at most, refined
where the faces curve (`curvature` elements along a turn), improved by its optimizers
(slivers removed); the middle nodes of the 10-node elements lie on the curved faces of the
CAD geometry, so that a plate with a hole keeps its volume to 1e-5 with elements of the
size of the hole. Elements too large for a curved face may fold: they are made straight, with
a warning where the volume of the mesh is then one per cent off that of the part. Every face
of an element on the boundary is labelled by its CAD face (`mesh.faces`, `mesh.face_ids`),
and the phase of an element is the index of its solid.
A triangle mesh is remeshed at `size`, or its triangles kept as the boundary without one.
gmsh 4.13 and later mesh the parts, gmsh 5 with fewer nodes at the same `size` (10 to 30 %
fewer in the benchmarks below, none inside a plate as thin as the size): the optimizer of
Netgen that gmsh 4 runs also splits the longest edges, and that of gmsh 5 no longer does.
A smaller `size` gives gmsh 5 as many nodes as gmsh 4.

## The homogenized behaviour

```python
from morphogen.structures import effective_material

gyroid = effective_material(
    {"type": "tpms", "surface": "gyroid", "variant": "sheet", "cell_size": 5.0},
    "stainless_316l",  # the solid: a material of the library, or a Material
    units="MPa mm t/mm^3",  # its values in MPa, mm and t/mm^3: forces in N
    volume_fraction=0.3,  # the relative density
    voxels=40,  # FFT on the voxels of one cell (method="fe": finite elements)
    rotation={"axis": [0, 0, 1], "angle": 30},  # the axes of the cell in the part
)
print(gyroid.engineering(), gyroid.relative_density, gyroid.density)
```

The model is generated on one periodic cell at its relative density, homogenized under
periodic conditions (FFT on its voxels, or finite elements on its conforming mesh), and
its six unit solutions give its stiffness in the axes of the cell; their stresses in the
solid are kept for the local stresses. The rotation of the cell in the part (Bunge angles
`euler`, an `axis` and an `angle`, or the `axes` of the cell) turns the stiffness; a
stiffness may be given directly (`EffectiveMaterial(stiffness)`,
`EffectiveMaterial.isotropic(young, poisson)`), and a part of several solids takes a
material per solid (a list, or a mapping of their names). The effective density is the
relative density times that of the solid, for gravity. With `thermal=True` the cell gives
its thermal properties too ([below](#heat-and-thermal-stresses)).

## Boundary conditions and loads

Conditions act on CAD faces by their numbers (`faces`), on faces named in the file
(`names`), or on faces selected by their geometry: on a `plane` (`{x: 0}`, or `{x: max}`
for the face of the box of the part), in a `box` or a `sphere`, on a `cylinder` (`{center:
[8, 8, 0], axis: z, radius: 2.25}`: the bore of a bolt), of outward `normal` within an `angle`; or on the node nearest to a `point`. A `line` holds the nodes of the faces
selected (of the whole boundary when no other key is given) that lie on its `plane` and in
its `box`: the line where a face meets a plane, an edge of the part, a knife edge along a
box flat in two directions. The mesh has nodes there when the line is an edge of the CAD
geometry: the edge between two faces, or the line where a solid split along a plane meets
its boundary (two solids that share a face, meshed together). A line holds displacements
(`fixed`, `displacement`), not loads.

```python
# the outer face held across, and along z on its middle line only (NAFEMS LE10)
fixed({"faces": [4, 10]}, "xy")
fixed({"faces": [4, 10], "line": {"plane": {"z": 0.0}}}, "z")
# a beam on a knife edge along the bottom edge of its end x = 0
fixed({"line": {"box": [[0, 0, 0], [0, 20, 0]]}}, "z")
```

| Condition | Value |
|---|---|
| `fixed` | the displacement held at zero (all `components`, or some: a plane of symmetry) |
| `displacement` | a vector, or some components `{x: 0.1}` |
| `pressure` | a pressure along the inward normal of the faces |
| `traction` | a force per unit area |
| `force` | a total force spread over the faces by their area, or at a point; with `at`, applied at a point away from the faces that bear it |
| `mass` | a mass that the part carries at the point `at`, joined to the faces that bear it |
| `gravity` | the acceleration acting on the mass of the part |
| `centrifugal` | the rotation of the part: `{speed (rad/s) or rpm, axis, center}` |

```python
from morphogen.structures import analyze, fixed, force, gravity

result = analyze(
    mesh,
    gyroid,
    [
        fixed({"faces": [4]}),
        force({"plane": {"x": "max"}}, [0, 0, -200.0]),
        gravity([0, 0, -9810.0]),
    ],
)
print(result.max_displacement, result.max_von_mises, result.compliance)
print(result.reactions, result.loads)
for point in result.local:  # the most loaded points of the architecture
    print(point["position"], point["local_peak"], point["safety_factor"])
result.write_vtu("bracket.vtu")
```

The units are those of the part and of its material: with lengths in millimetres and
stresses in MPa, forces are in newtons, densities in tonnes per cubic millimetre and the
acceleration of gravity 9810 mm/s² (the units `MPa mm t/mm^3` of the
[library](library.md)).

## Results

The static analysis gives the displacements of the nodes and, in each element, the
macroscopic strain and stress (Voigt order 11, 22, 33, 23, 31, 12), the von Mises stress
and the strain energy density; the compliance (the work of the loads), the strain energy,
the reaction of each condition that holds displacements and the resultant of each load.
At the elements of the largest macroscopic von Mises stress, the cell of the architecture
under their macroscopic strain gives the local stresses of its solid: their largest value,
their 99th percentile and their mean, their ratio to the macroscopic stress and, against
the strength of the solid (its yield strength in the library, or the value given), a
safety factor.

The fields go to ParaView (`.vtu`, `.xdmf`), and the whole analysis to other codes:
Abaqus and CalculiX (`structures.exports.write_abaqus`, `write_calculix`: the elements,
the anisotropic material of each solid by its 21 constants in the axes of the part, the
sets and surfaces of the conditions, the step with its boundary conditions and the nodal
loads that morphoGen computed; under a temperature, the expansion of each material from
its reference temperature and the temperature of each node) and Code_Aster
(`write_code_aster`: the mesh and its groups, `ELAS_ORTH` turned by the Bunge angles of the
cell, the loads of Code_Aster's own; its 3D elasticity being orthotropic at most, a cell
that couples normal and shear components in its axes is refused there, and so is a part
under a temperature).

## Natural frequencies and carried masses

```python
from morphogen.structures import StructuralProblem, fixed, mass, natural_modes

bore = {"cylinder": {"center": [8, 8, 0], "axis": "z", "radius": 2.25}}
problem = StructuralProblem(
    mesh,
    gyroid,  # its density counts
    [
        fixed(bore),
        # 2 kg (in tonnes) whose centre of gravity stands 60 mm away from the faces
        mass({"plane": {"x": "max"}}, 2e-3, at=[160, 10, 40]),
    ],
)
modes = natural_modes(problem, 6)
print(modes.frequencies)  # Hz, with MPa, mm and t/mm^3
print(modes.effective_masses, modes.mass, modes.carried_mass)
modes.write_vtu("modes.vtu")  # the shapes: warp by mode_1 in ParaView
```

The frequencies are those of the part on its supports with the masses that it carries (its own
density is needed even where it hardly counts); the effective masses say along which axis a
shaken base excites each mode. A part that its
supports leave free keeps its rigid motions, counted apart (`modes.rigid`). A carried mass, or
a force `at` a point, is joined to the faces that bear it by a load-distributing connection:
their mean motion follows the point, and they deform freely (the RBE3 of other codes; no
stiffness is added). Under `gravity` or `centrifugal`, the masses weigh on the part too. Theory
in the [notes](theory.md) §445.

In a configuration, `modes: 6` in the section `structure` adds them to the run
(`structure_modes.vtu`, and `modes` in `structure.json`); without any load, only the modes are
computed. With `outputs.run: [calculix]`, CalculiX computes them too, and the largest
difference is reported.

## Buckling

A slender part may give way sideways under loads that its solid bears easily:

```python
from morphogen.structures import buckling_factors, gravity

loaded = StructuralProblem(mesh, gyroid, [*problem.conditions, gravity([0, 0, -30 * 9806.65])])
bent = buckling_factors(loaded, 4)
print(bent.factors)  # the nearest to zero first; negative: for the loads reversed
print(bent.critical, bent.reversed, bent.places[0])
bent.write_vtu("buckling.vtu")  # the shapes: warp by buckling_1 in ParaView
```

All the loads grow together, by the same factor. Under a `critical` factor of 1 the part buckles
before its loads are reached. The analysis is that of a perfect, elastic part: a real one is bent
from the start, and gives way somewhat before. Ask for a factor of a few: with 2, the bending of a
member that starts slightly curved has doubled. Take a mesh of order 2, since 4-node tetrahedra are
far too stiff in bending. The weight of a mass above the faces that bear it pushes the part over, and
that of a mass that hangs holds it back: this is counted. Theory in the [notes](theory.md) §456.

In a configuration, `buckling: 4` in the section `structure` adds the factors to the run
(`structure_buckling.vtu`, and `buckling` in `structure.json`), and says when the part buckles. With
`outputs.run: [calculix]`, CalculiX computes them too.

## Heat and thermal stresses

```python
from morphogen.structures import analyze, conduct, convection, effective_material
from morphogen.structures import fixed, heat_flux, temperature

gyroid = effective_material(
    {"type": "tpms", "surface": "gyroid", "variant": "sheet", "cell_size": 5.0},
    "stainless_316l",
    units={"stress": "MPa", "length": "mm", "density": "t/mm^3", "specific_heat": "mJ/(Mg K)"},
    volume_fraction=0.3,
    voxels=40,
    thermal=True,  # its conductivity, heat capacity and expansion too
)
print(gyroid.conductivity, gyroid.capacity, gyroid.expansion)

conditions = [
    temperature({"faces": [4]}, 20.0),  # held at 20 °C
    heat_flux({"plane": {"x": "max"}}, 5000.0, total=True),  # 5 W (in mW) entering
    convection({"plane": {"z": "max"}}, 0.01, ambient=20.0),  # to air, h = 10 W/(m² K)
]
steady = conduct(mesh, gyroid, conditions)
heat = conduct(mesh, gyroid, conditions, duration=600.0, steps=120, initial=20.0, save=10)
print(heat.final.max(), heat.flows, heat.balance())  # the heat of each condition
heat.write_series("heat")  # a file per time kept and their collection (.pvd)

result = analyze(mesh, gyroid, [fixed({"faces": [4]})], temperature=heat, reference=20.0)
print(result.max_von_mises, result.info["temperature"])
```

With `thermal=True`, the cell gives three more properties, in its axes and turned with
its stiffness: its effective conductivity, from the conduction of the cell under periodic
conditions (the [transport of a scalar potential](physics.md#transport-of-a-scalar-potential));
its expansion, the mean strain of the cell heated by one degree under no mean stress; and
its heat capacity per unit volume, the sum over its phases of their fractions times their
density and specific heat (those of the library, or `capacity`). A cell of one solid and void
expands as its solid, freely; a cell of two solids that expand differently is strained
inside, and its local stresses add the stresses that the change of temperature causes.
Given directly, the properties go with the stiffness:
`EffectiveMaterial.isotropic(young, poisson, expansion=..., conductivity=...,
capacity=...)`, or a number, three principal values or a symmetric tensor in the axes of
the cell; `EffectiveMaterial.from_material` takes those of a material of morphoGen.

The conditions of the heat act on the faces that the conditions of the analysis select:

| Condition | Value |
|---|---|
| `temperature` | the temperature held (on faces, a line or a point) |
| `heat_flux` | the heat entering per unit area; with `total=True`, the power spread over the faces by their area |
| `convection` | the exchange with a fluid at the `ambient` temperature, of coefficient `h`: the heat `h (T∞ − T)` per unit area |
| `heat_source` | the heat produced per unit volume, in all the solids or in some (`names`) |

Their values are numbers, functions of the time or tables `[[t, value], ...]` interpolated
(held beyond their ends). `conduct` solves the steady state, or the transient from an
`initial` temperature over `duration` in `steps` (the θ-method: `theta=1` implicit,
`0.5` Crank–Nicolson), keeping every `save`-th step. The result gives the temperature of
the nodes at each time kept (`at(points)` anywhere in the part, `temperature_at(time)`
between them), the gradient and the heat flux of each element, the heat entering through
each condition and the heat stored, whose balance closes to the round-off at each step;
`write_vtu` and `write_series` write them for ParaView.

The temperature of a conduction (or a number, a value per node, a function of the
positions) strains the part from the `reference` temperature at which it is free of
stress: the analysis subtracts the thermal strain `α ΔT` from the strain of its elements,
and its stresses, reactions and strain energy are those of the strain that remains. The
temperature goes with the fields for ParaView, and to Abaqus and CalculiX. The units are
those of the part: in millimetres, tonnes and seconds, the conductivity in W/(m K) reads
as mW/(mm K) (the same number), the heat capacity per unit volume in mJ/(mm³ K), the heat
fluxes in mW/mm² and the coefficients of exchange in mW/(mm² K), so that the library
gives the specific heat of its materials in `mJ/(Mg K)` (`units` above).

## Parts made of grains

The part may be a polycrystal instead of an architecture. A crack starts in one grain, not in
the average of many: morphoGen gives the stress of each grain, in two ways.

**From the analysis of the part, without meshing the grains.** The material is a
`Polycrystal`, whose effective behaviour is the self-consistent one. The grains are drawn in
the part, and the stress of each follows from the macroscopic strain around it, its orientation
and its neighbours ([theory notes](theory.md) §391). Ten thousand grains take a few seconds:

```python
from morphogen.homogenization import Material, Polycrystal
from morphogen.io.cad import mesh_cad, shape_step
from morphogen.structures import analyze, centrifugal, fixed, grain_stresses, graded_size
from morphogen.structures import largest_grain, neighbour_scatter, part_grains

shape_step("plate.step", {"box": [20, 10, 4], "holes": [{"center": [10, 5], "radius": 2}]})
mesh = mesh_cad("plate.step", size=1.0, order=2)
crystal = Material.cubic(259.6e3, 179.0e3, 109.6e3)  # MPa
alloy = Polycrystal(crystal, density=8.2e-9)  # t/mm^3; a uniform texture
turning = [
    fixed({"plane": {"x": "min"}}),
    centrifugal(2722.7, axis="z", center=(-100, 5, 2)),  # rad/s: 26,000 rpm
]
result = analyze(mesh, alloy.effective(), turning)

size = graded_size(mesh, surface=0.7, core=1.0, depth=1.5)  # or a number: the mean diameter
grains = part_grains(mesh, size, polycrystal=alloy, seed=1)
stresses = grain_stresses(result, grains)
print(stresses.highest(5))  # the most loaded grains: place, orientation, stress
print(stresses.highest(5, "octahedral"))  # by their largest resolved shear stress
stresses.write("grains.csv")

law = largest_grain(result, grains, scatter=neighbour_scatter(alloy))
print(law.quantile([0.05, 0.5, 0.95]))  # the largest stress over the parts one can draw
```

Against full-field computations of a nickel alloy in elastic tension, the von Mises stress of
the grains has an error of 4 % (root mean square), where the macroscopic stress is wrong by
17 %. It is the mean stress of a grain, in elasticity.

**With its grains meshed.** Where a grain is not small before the part (a wall of a few grains,
a notch of their size), the mesh follows the grains and each has its crystal (§392):

```python
from morphogen.mesh.grains import grain_mesh
from morphogen.structures import analyze_grains, resolved_stresses

coarse = part_grains(mesh, 2.0, polycrystal=alloy, seed=1)
fine = grain_mesh(mesh, coarse, per_diameter=4, order=2)  # 4 elements across a grain
resolved = analyze_grains(fine, alloy, turning)
print(resolved_stresses(resolved).highest(5))
```

The CAD kernel cuts the part along the grains, which suits a few hundred of them (21 s for
600); parts known by triangles only (STL) have no faces to cut. The analysis is linear elastic.

## Large parts and clusters

`solver="auto"` factorizes the stiffness of a small part and solves a large one by conjugate
gradients and multigrid, in the memory of one machine. `solver="feti"` cuts the mesh into
subdomains, each factorized on its own, and solves for the forces between them (§394); a grain
stays whole in one subdomain. The subdomains may be shared between the processes of a cluster
(MPI):

```python
# part.py: mpirun -n 32 python part.py
from morphogen.structures import Domains, analyze, run_on_ranks


def main(comm):  # on the first rank; the others wait for their subdomains
    ...
    return analyze(mesh, material, conditions, solver=Domains(comm=comm, directions="adaptive"))


result = run_on_ranks(main)  # None on the other ranks
```

```bash
mpirun -n 32 morphogen structure part.yaml --mpi    # `solver: {method: feti}` in the file
morphogen submit part.yaml --scheduler slurm --tasks 32 --time 01:00:00 --submit
```

The first rank meshes the part and gathers the displacements; the factorizations, which take
most of the memory, are shared. Use it when the part does not fit in one machine: a part of
221,000 unknowns takes 21 s on 4 ranks (1.2 GB each) and 62 s on one (3.6 GB), but 4.5 s by
multigrid on the 4 cores of the same machine. `directions` chooses how many search directions an
iteration has: `"all"`, one per subdomain, where stiff and soft regions cross the subdomains.

## Solved by CalculiX, drawn by ParaView

The open-source chain of a structural analysis runs from morphoGen: Gmsh meshes the part,
CalculiX solves it and ParaView draws it. `solve_with_calculix` writes the analysis as the
input deck of CalculiX (`<name>.inp`), runs `ccx` on it (found on the `PATH`, or named by
`MORPHOGEN_CCX`), reads its results file (`<name>.frd`) and the sums of the reactions of
each held set (`<name>.dat`), and turns the results into the files of ParaView
(`<name>.vtu`, a file per output, and their collection `<name>.pvd` with the time of
each) with a script of ParaView (`<name>_paraview.py`) that draws the deformed part
coloured by its von Mises stress in bands with their isolines (`<name>.png`) and the
frames of the animation of its deformation (`<name>_animation.<k>.png`):

```python
from morphogen.io.calculix import run_paraview
from morphogen.structures import solve_with_calculix

view = {"view": "-z"}  # the part seen from above
check = solve_with_calculix(result, "out/bracket/calculix", name="bracket", paraview=view)
print(check.summary())  # CalculiX's extremes and reactions beside morphoGen's
run_paraview(check.files["paraview"])  # pvbatch or pvpython, or MORPHOGEN_PARAVIEW
```

The nodes of the deck are those of the mesh, so that CalculiX and morphoGen check each
other on the same mesh: the displacements agree to the six digits of the results file,
and the stresses at the nodes to those of `result.nodal_stresses()`, which extrapolates
the stresses of the integration points of each element to its nodes and averages them
over the elements of each node as CalculiX does (`result.nodal_von_mises()`, and the
fields `nodal_stress` and `nodal_von_mises` of the `.vtu` and `.xdmf` files).
`result.nodal_stresses(solids=[...])` averages them over the elements of some solids
alone (their indices in the part, or their names), as CalculiX and Abaqus average within
a section: where two materials meet and the stress jumps across their interface, each
side keeps its own stress rather than a mean of the two that neither has, and the nodes
of none of their elements are NaN. The `summary()` gives CalculiX's largest displacement
and von Mises stress, the reaction of each condition that holds displacements, and
morphoGen's beside them with the largest relative differences of the two fields. An
isotropic material is written as its modulus and Poisson's ratio, another by its 21
constants; every number of the deck holds the 20 characters that CalculiX (and Abaqus)
read, 13 significant digits.

Any deck of CalculiX, or its results, goes the same way from the command line:

```bash
morphogen calculix plate.inp --render              # run, convert, draw
morphogen calculix plate.frd --view=-z --json      # results of a run done elsewhere
```

The command runs `ccx` on an input deck (or reads a results file and the `.dat` file
beside it), writes the files of ParaView and its script beside the deck (`-o` elsewhere),
prints the largest displacement and von Mises stress of each output and the sums of the
`*NODE PRINT, TOTALS=ONLY` sets, and with `--render` draws the picture with ParaView;
`--field` chooses the field drawn, `--view` the direction (`--view=-z`: from above),
`--scale` the magnification of the displacements, `--levels` the bands of colours. Every
element of the results file (the linear and quadratic solids, triangles, quadrilaterals
and beams) becomes its cell of VTK, with every field of every increment and mode.

`examples/gmsh_calculix_paraview.py` runs the whole chain on two classical cases: a
square steel plate 100 mm wide with a central hole of 10 mm pulled by 10 MPa (the stress
concentration factor at the edge of the hole, 3.10; 3.04 in a strip three times as long,
against Howland's 3.03 for an infinite strip) and a cantilever beam loaded at its free
end (its deflection between Euler-Bernoulli's and Timoshenko's, its bending stress within
0.2 % of $Mc/I$); without CalculiX, morphoGen alone solves them and writes its own fields
with the same script. CalculiX is packaged by conda-forge for Linux, macOS and Windows
(`conda install -c conda-forge calculix`), as ParaView is (`paraview`); on a server
without a display, `run_paraview` draws through `xvfb-run` when it is installed.

## Filling the part

```python
from morphogen.structures.run import fill_part

out = fill_part(
    body,
    {
        "type": "tpms",
        "surface": "gyroid",
        "variant": "sheet",
        "cell_size": 5.0,
        "volume_fraction": 0.3,
    },
    shell=0.8,
    resolution=160,
    formats=["stl", "3mf"],
    directory="filled",
)
print(out["fraction"], out["files"])
```

The envelope is filled with the model inside a wall of thickness `shell`, on `resolution`
nodes along the longest edge of its box (the model `part` of a closed surface), and
written as STL, 3MF, STEP or 3DM in the unit of the part; its fraction is the volume of the
filled part over that of the body.

## Configuration files

```bash
morphogen template structure_gyroid_beam -o beam.yaml
morphogen structure beam.yaml            # the analysis and its files
morphogen structure beam.yaml --json     # its summary as JSON
```

```yaml
structure:
  part: bracket.step               # or a simple part: {box: {size: [120, 30, 20]}, holes: [...]}
  unit: millimeter
  mesh: {size: 3.0, order: 2}
  material:
    architecture:
      model: {type: tpms, surface: gyroid, variant: sheet, cell_size: 5.0}
      volume_fraction: 0.3
      solid: stainless_316l
      units: MPa mm t/mm^3
      voxels: 40
    rotation: {axis: [0, 0, 1], angle: 30}
  conditions:
    - {type: fixed, name: clamp, faces: [4]}
    - {type: force, name: load, plane: {x: max}, value: [0, 0, -200]}
    - {type: gravity, value: [0, 0, -9810]}
  local: {points: 3}
  fill: {shell: 0.8, resolution: 160, formats: [stl, 3mf]}
outputs:
  directory: out/bracket
  fields: [vtu, xdmf]
  solvers: [abaqus, calculix, code_aster]
  run: [calculix]                  # solved by CalculiX too (ccx), its results for ParaView
```

The run writes `structure.json` (the part, the mesh, the materials, the conditions with
their reactions and resultants, the extremes, the compliance, the local stresses, the
files), the fields, the inputs of the solvers and the filled part; with `run: [calculix]`,
the analysis solved by CalculiX in `calculix/` (its deck, results, files of ParaView and
script), its extremes and reactions under `calculix` in `structure.json` beside
morphoGen's (the run is refused at once when `ccx` is not found). The template
`structure_gyroid_beam` builds its part from a box with a hole (`part.step` in its
output directory), so that it runs as it is.

A section `thermal` conducts heat in the part before its analysis: its `conditions`
(`temperature`, `flux`, `heat`, a total power, `convection` with its `ambient`
temperature, `source`), steady, or `transient`, and the `reference` temperature at which
the part is free of stress (in a transient, its `initial` temperature by default). The
materials give their conductivity and heat capacity (`conductivity`, `capacity`; an
architecture with `thermal: true`). Without `conditions`, the part only conducts heat;
with `stresses: false`, its temperature does not strain it.

```yaml
structure:
  part: {box: {size: [100, 20, 10]}}
  unit: millimeter
  mesh: {size: 4.0, order: 2}
  material:
    architecture:
      model: {type: tpms, surface: gyroid, variant: sheet, cell_size: 5.0}
      volume_fraction: 0.3
      solid: stainless_316l
      units: {stress: MPa, length: mm, density: t/mm^3, specific_heat: mJ/(Mg K)}
      thermal: true
  thermal:
    conditions:
      - {type: temperature, plane: {x: min}, value: [[0, 20], [60, 220]]}
      - {type: convection, plane: {x: max}, value: 0.025, ambient: 20}
    transient: {duration: 600, steps: 120, initial: 20, save: 10}
  conditions:
    - {type: fixed, plane: {x: min}}
```

The run then writes `thermal` in `structure.json` (the extreme temperatures, the heat of
each condition and the heat stored), and `structure_thermal.vtu` or, transient,
`structure_thermal/structure_thermal.pvd` with a file per time kept.

A part made of grains has a `polycrystal` material and a section `grains` (the template
`structure_polycrystal`, a plate that turns):

```yaml
structure:
  part: {box: {size: [20, 10, 4]}, holes: [{center: [10, 5], radius: 2, axis: z}]}
  unit: millimeter
  mesh: {size: 1.0, order: 2}
  material:
    polycrystal:
      crystal: {cubic: [259600, 179000, 109600]}
      orientations: texture.txt    # Euler angles in degrees; without it, a uniform texture
    density: 8.2e-9
  grains:
    size: {surface: 0.7, core: 1.0, depth: 1.5}
    seed: 1
    measure: octahedral
    resolved: false                # true: the mesh follows the grains
  conditions:
    - {type: fixed, plane: {x: min}}
    - {type: centrifugal, value: {rpm: 26000, axis: z, center: [-100, 5, 2]}}
  solver: {method: auto}           # feti: subdomains (subdomains, directions, threshold, ...)
```

The run writes the most loaded grains and the law of the largest under `grains` in
`structure.json`, and a line per grain in `structure_grains.csv`.

## Verification

`morphogen.structures.verification` solves benchmarks of published reference values (the
[theory notes](theory.md) §219 and §222): two of the standard benchmarks of NAFEMS, the
elliptic membrane LE1 (σyy at D, 92.7 MPa) and the thick elliptic plate under pressure
LE10 (σyy at D, −5.38 MPa), and Cook's membrane (the vertical displacement of the middle
of its loaded edge, 23.96); two benchmarks of NAFEMS in thermal stresses, LE11, a solid of
revolution (a cylinder, a taper and a sphere) heated by a temperature that varies in it
(the axial stress σzz at A, −105 MPa), and T1, a membrane whose hot spot expands (σyy at
D, just outside the hot spot, 50 MPa); one in natural frequencies, FV32, a cantilevered
tapered membrane (its six lowest, from 44.623 Hz); for the heat, the benchmarks of NAFEMS T3 (a bar
heated at one end by a temperature that varies in time, the temperature at C after 32 s,
36.60 °C) and T4 (a plate held at 100 °C on one edge and cooled by air on two, the
temperature at E, 18.25 °C), and the thick hollow sphere of Timoshenko and Goodier under
a radial flow of heat (the hoop stress of its hot face, −204.08 MPa). Each case builds its
part with gmsh's OpenCascade kernel, meshes it with 10-node tetrahedra and compares its
value with the reference:

```bash
morphogen verify                     # the nine cases against their references
morphogen verify le1 --refine 2      # the meshes twice as fine
morphogen verify le11 t1             # the thermal stresses of NAFEMS
morphogen verify t3 t4 sphere        # the conduction of heat and its stresses
morphogen verify --convergence       # three meshes each, and Richardson's extrapolation
```

```python
from morphogen.structures.verification import convergence, format_table, verify_all

print(format_table(verify_all()))
study = convergence("le1", refinements=(1.0, 1.5, 2.25))
print(study["richardson"])  # observed order, extrapolated value, grid convergence index
```

With gmsh 4.15:

| Case | Quantity | Reference | morphoGen (default mesh) | Extrapolated |
|---|---|---|---|---|
| LE1 | σyy at D (2, 0) | 92.7 MPa | 92.60 MPa (−0.11 %), 18 000 nodes | 92.656 MPa (order 3.0) |
| LE10 | σyy at D (2, 0, 0.3) | −5.38 MPa | −5.378 MPa (−0.04 %), 31 000 nodes | −5.35 to −5.36 MPa on finer meshes |
| Cook | uy at (48, 52) | 23.96 | 23.960, 6 500 nodes | 23.973 (order 1.2) |
| LE11 | σzz at A (1, 0, 0) | −105 MPa | −104.38 MPa (+0.59 %), 39 000 nodes | none (order near 1); −105.67 MPa axisymmetric |
| T1 | σyy at D (1, 0), outside | 50 MPa | 50.33 MPa (+0.66 %), 13 000 nodes | 50.475 MPa (order 1.8) |
| T3 | T at C (0.08 m), 32 s | 36.60 °C | 36.640 °C (+0.11 %), 1 500 nodes, 128 steps | 36.6026 °C |
| T4 | T at E (0.6, 0.2) | 18.25 °C | 18.258 °C (+0.04 %), 4 600 nodes | 18.2543 °C |
| Sphere | σ hoop at r = 1 | −204.08 MPa | −203.96 MPa (−0.06 %), 9 500 nodes | −204.055 MPa at 81 000 nodes |

With gmsh 5.0, whose meshes of the same sizes have 10 to 30 % fewer nodes:

| Case | morphoGen (default mesh) | Extrapolated |
|---|---|---|
| LE1 | 92.62 MPa (−0.09 %), 16 300 nodes | 92.652 MPa (order 4.6) |
| LE10 | −5.368 MPa (−0.22 %), 25 900 nodes | −5.36 to −5.375 MPa on finer meshes |
| Cook | 23.959, 5 600 nodes | 23.968 (order 1.7) |
| LE11 | −104.86 MPa (+0.13 %), 33 700 nodes | −105.51 MPa (order 2.0) |
| T1 | 50.53 MPa (+1.07 %), 11 200 nodes | 50.449 MPa (order 2.3) |
| T3 | 36.589 °C (−0.03 %), 1 000 nodes, 128 steps | 36.6029 °C |
| T4 | 18.260 °C (+0.06 %), 4 000 nodes | 18.2547 °C |
| Sphere | −203.88 MPa (−0.10 %), 8 200 nodes | −204.072 MPa (order 3.4) |
| FV32 | 44.621 Hz (−0.006 %), 3 000 nodes | 44.617 Hz (order 2.2), reference 44.623 Hz |

The two versions converge to the same values, within 0.06 % of each other, from different
sides at times: T1 from above on the meshes of gmsh 5 (50.534, 50.489 and 50.467 MPa), T3
from below (36.589, 36.602 and 36.603 °C). LE11 and the sphere, whose orders the meshes of
gmsh 4 left unclear, converge at the orders 2.0 and 3.4, LE11 to 0.16 % short of the
axisymmetric value and the sphere to 0.005 % of its closed form. The text below gives the
values of gmsh 4.15.

LE1 is computed in plane strain, whose stresses are those of the plane stress of the
benchmark: its tractions are given on the whole boundary of the ring, with no resultant
on either contour, so that its stresses depend on no elastic constant (Michell's
theorem). Cook's membrane is computed as a thin plate free across its thickness
(generalized plane stress), its loaded edge split at its middle so that the mesh has a
node there; the singular corners of its clamped edge slow its convergence to the order
1.2. The stress of LE10 at D, a corner of the part where the pressure meets a free face,
is recovered at a node shared by few elements, and moves by a few tenths of a percent
from one mesh to the next: 0.4 % below the magnitude of the reference on the finer meshes.
Its outer face is held in z along its middle line only, as the benchmark asks: held on
the whole face, the plate gives −5.22 MPa (−2.9 %).
LE11 is computed on the quarter of its solid of revolution, held along z on its base and
its top and across its planes of symmetry; σzz at A is the mean over the nodes of the
circle r = 1 of its base, on which it is the same by symmetry. It converges slowly as the
mesh is refined (−104.38, −104.74 and −105.13 MPa at 39 000, 112 000 and 347 000 nodes),
at an order near 1 and with a noise of a few tenths of MPa, so that three meshes give no
order of convergence; an axisymmetric computation, its 6-node triangles graded towards A,
converges to −105.67 MPa, 0.64 % beyond the value of NAFEMS, itself a computed one. Its
tolerance is 2 %: published results of 20-node bricks reach −103.3 MPa on a fine mesh.
T1 is plane stress, which a solid computes in plane strain: held along z on both its
faces, the plate is given the constants of `plane_strain_constants`, ν* = ν/(1 + ν),
E* = E (1 − ν*²) and α* = α/(1 + ν*), whose plane strain has the displacements and the
stresses in the plane of the plane stress of E, ν and α (plane strain is plane stress with
E/(1 − ν²), ν/(1 − ν) and (1 + ν) α). The hot spot and the rest of the plate are two
solids that share their face, the hot spot alone expanding, so that the thermal strain
jumps across its edge. σyy jumps there too, from −50 to 50 MPa: averaged over all the
elements of the nodes of D, the stresses at the nodes mix the two sides (about 1 MPa);
averaged over the elements of the plate alone (`result.nodal_stresses(solids=[...])`),
they give the stress outside. The reference is the hoop stress EαT/2 of an infinite
plate, (EαT/2)(1 + a²/R²) in a disk of radius R, and the plate of the benchmark converges
from below to 50.475 MPa, 0.95 % above it: its tolerance is 1.5 %.
The bar of T3 is computed in three dimensions, 1 cm square, its sides insulated, by
Crank–Nicolson, its steps refined with its elements: its values converge fast (36.640,
36.608, 36.603 °C) to 36.6026 °C, within 0.002 % of a fine computation along the bar
alone (36.6032 °C). T4 is computed on a slab 5 cm thick, its faces insulated; its two
finer meshes agree within 2·10⁻⁵ °C (18.2543 °C), 0.02 % above the rounded value of the
benchmark. The hoop stress of the sphere, the mean over the nodes of its inner face of the
stresses recovered there, approaches its closed form from above (−203.96, −204.01,
−204.06 MPa) at an observed order (0.6) below that of the elements, so that its
extrapolation is not to be trusted; the heat that flows through the sphere is within
0.003 % of its closed form, and the hoop stress of its outer face within 0.13 %.
FV32 is computed in three dimensions, its middle plane alone held across: its six
frequencies are within 0.03 % of the reference.
`grid_convergence` estimates the error of the finest of three meshes: the observed order
of convergence, the extrapolated value and the grid convergence index of Roache (the
procedure of Celik et al. for ratios of refinement that differ).

## Checks

The tests (`tests/test_cad.py`, `tests/test_cad_structures.py`; the [theory
notes](theory.md) §200 and §201) make their STEP files with gmsh's OpenCascade kernel: the
volumes and areas of a box, a cylinder and a plate with a hole read to 1e-12, in the
units they declare or others (metres, inches, an IGES file sewn, a BREP file); a bar in
tension exact to round-off with 4-node and 10-node elements; a cantilever converging with
10-node elements to a deflection between Euler-Bernoulli and Timoshenko (its clamped end
stiffer than the beam theory's), the 4-node elements converging from below; an
orthotropic bar turned by 30 degrees at the modulus of its turned axes to 1e-9; the
resultants of pressures on curved faces and of gravity; the local stresses of a gyroid
cell superposed from its unit solutions against the cell solved under the same strain;
the inputs of Abaqus read back by meshio and the mesh of Code_Aster by morphoGen; a cube
filled with a gyroid at its target fraction within 0.015. The chain through CalculiX
(`tests/test_calculix.py`, `tests/test_calculix_structures.py`; §208) reads results files
written by CalculiX 2.24 for its three quadratic solids, every increment and mode, into
cells of VTK of positive Jacobians; extrapolates a pure bending of 10-node tetrahedra to
the nodes exactly; checks that every number of the deck holds 20 characters; finds the
stress concentration factor of a plate with a hole; and, where `ccx` and ParaView are
found, solves a cantilever by both programs (displacements and stresses at the nodes
within 1e-4 of each other, the reaction of the clamp the load) and draws it. The
benchmarks (`tests/test_structures_verification.py`; §219) solve LE1, LE10 and Cook's
membrane within their tolerances, LE1 and Cook's membrane converging monotonically to
within 0.1 % of their references by Richardson's extrapolation, and select the middle
line of LE10 on the ellipse of its CAD geometry; LE11, T1, T3, T4 and the sphere within
their tolerances too, the heat of T3 and T4 balanced to the round-off, the jump of the
stress across the edge of the hot spot of T1 that of the closed form; the stresses at the
nodes averaged within each of two solids their own to 1e-9 across the face they share;
plane stress computed in plane strain, exact for a block stretched and heated and within
0.5 % of the closed form of a disk with a hot spot (§222). The heat
(`tests/test_structures_thermal.py`; §222): the expansion of a gyroid of one solid that of
its solid, free of stress, its conductivity isotropic between bounds and its heat
capacity exact; the expansion and conductivity of a cell turned in the part; a bar held
at two temperatures linear to 1e-9 with its flows exact, in series with an exchange with
a fluid exact too; transient conduction whose balance closes at every step for θ = 1/2
and 1, reaching the steady state; a free block under a temperature linear in the
positions free of stress and reaction, a bar held at both ends under a uniform heating at
−EαΔT to 1e-7 with its reactions and strain energy; the temperatures and expansions of the
inputs of Abaqus and CalculiX; a configuration that conducts heat and strains the part.

**Limits.** Linear elasticity: no contact between solids, no plasticity of the part (the
local stresses tell where the architecture would yield), and of its buckling the factors
alone, not what the part does beyond them. The homogenized behaviour assumes cells much
smaller than the part and than the variations of its strain; near the boundary the actual
cells are cut, which the effective stiffness ignores. The conduction is linear: properties
that do not depend on the temperature, no radiation, no resistance between solids in
contact; the temperature strains the part
without the part warming it back (no thermoelastic coupling), each time of a transient
read as a static state. CalculiX reads the temperatures of the deck; its run under a
temperature was not checked against a run of `ccx` in the tests.
