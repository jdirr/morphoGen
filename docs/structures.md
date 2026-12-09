# Parts from CAD files

A part designed in a CAD program is the envelope of a structure: morphoGen reads its file,
meshes its solids and computes the part with the homogenized behaviour of an architecture
(a gyroid sheet, a lattice of struts, a spinodoid...), or fills it with that architecture
for printing. The main path is the homogenized one: the effective stiffness of one
periodic cell, turned in the part, carries the static analysis of the whole part, and the
cell, solved again under the strain found at the most loaded points, gives the local
stresses of its solid there. The modules are `morphogen.io.cad` (reading and meshing) and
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
of the file (the products of a STEP file); solids that touch are cut along their contact,
so that their mesh is conforming and the faces between them are not on the envelope. The
trimmed surfaces of an IGES file are sewn into the solids of their closed shells. The
faces of a triangle mesh are its pieces between sharp edges (dihedral angles above
`angle`, 40 degrees by default), each closed shell a solid, the shells inside another its
cavities.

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
size of the hole. Every face of an element on the boundary is labelled by its CAD face
(`mesh.faces`, `mesh.face_ids`), and the phase of an element is the index of its solid.
A triangle mesh is remeshed at `size`, or its triangles kept as the boundary without one.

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
relative density times that of the solid, for gravity.

## Boundary conditions and loads

Conditions act on CAD faces by their numbers (`faces`), on faces named in the file
(`names`), or on faces selected by their geometry: on a `plane` (`{x: 0}`, or `{x: max}`
for the face of the box of the part), in a `box` or a `sphere`, of outward `normal` within
an `angle`; or on the node nearest to a `point`. A `line` holds the nodes of the faces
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
| `force` | a total force spread over the faces by their area, or at a point |
| `gravity` | the acceleration acting on the mass of the part |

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
loads that morphoGen computed) and Code_Aster (`write_code_aster`: the mesh and its
groups, `ELAS_ORTH` turned by the Bunge angles of the cell, the loads of Code_Aster's own;
its 3D elasticity being orthotropic at most, a cell that couples normal and shear
components in its axes is refused there).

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
fields `nodal_stress` and `nodal_von_mises` of the `.vtu` and `.xdmf` files). The
`summary()` gives CalculiX's largest displacement and von Mises stress, the reaction of
each condition that holds displacements, and morphoGen's beside them with the largest
relative differences of the two fields. An isotropic material is written as its modulus
and Poisson's ratio, another by its 21 constants; every number of the deck holds the 20
characters that CalculiX (and Abaqus) read, 13 significant digits.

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

## Verification

`morphogen.structures.verification` solves benchmarks of published reference values (the
[theory notes](theory.md) §219): two of the standard benchmarks of NAFEMS, the elliptic
membrane LE1 (σyy at D, 92.7 MPa) and the thick elliptic plate under pressure LE10 (σyy at
D, −5.38 MPa), and Cook's membrane (the vertical displacement of the middle of its loaded
edge, 23.96). Each case builds its part with gmsh's OpenCascade kernel, meshes it with
10-node tetrahedra and compares its value with the reference:

```bash
morphogen verify                     # the three cases against their references
morphogen verify le1 --refine 2      # the meshes twice as fine
morphogen verify --convergence       # three meshes each, and Richardson's extrapolation
```

```python
from morphogen.structures.verification import convergence, format_table, verify_all

print(format_table(verify_all()))
study = convergence("le1", refinements=(1.0, 1.5, 2.25))
print(study["richardson"])  # observed order, extrapolated value, grid convergence index
```

| Case | Quantity | Reference | morphoGen (default mesh) | Extrapolated |
|---|---|---|---|---|
| LE1 | σyy at D (2, 0) | 92.7 MPa | 92.60 MPa (−0.11 %), 18 000 nodes | 92.656 MPa (order 3.0) |
| LE10 | σyy at D (2, 0, 0.3) | −5.38 MPa | −5.378 MPa (−0.04 %), 31 000 nodes | −5.35 to −5.36 MPa on finer meshes |
| Cook | uy at (48, 52) | 23.96 | 23.960, 6 500 nodes | 23.973 (order 1.2) |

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
line of LE10 on the ellipse of its CAD geometry.

**Limits.** Linear elasticity and statics: no contact between solids, no buckling, no
plasticity of the part (the local stresses tell where the architecture would yield). The
homogenized behaviour assumes cells much smaller than the part and than the variations of
its strain; near the boundary the actual cells are cut, which the effective stiffness
ignores.
