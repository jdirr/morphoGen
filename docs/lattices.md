# Lattice structures of struts

`morphogen.lattices` builds finite structures of struts cell by cell — a part of a lattice
as it is printed, its cells graded, hybrid or cut, not one periodic cell — and computes
them as frames of beams whose joints are stiffened. It follows the workflow of Cadart et
al. (2026): the struts of each cell belong to *families*, each with its own radius in each
cell; the joints, too soft in plain beam models, are stiffened by penalized ends (Cadart
et al. 2025); large structures are solved cell by cell, each cell condensed on its faces
and its Schur complement given by a reduced model; the radii are optimized with exact
gradients. The struts can be made rough, or drawn as powder bed fusion builds them, angle
by angle, with the diameter they bear with, and every cell can be checked against its
solid. The layouts of trusses, the lightest that carry given loads or macroscopic
stresses, come from linear programming on ground structures (section 11). The cells may change
from zone to zone (section 12), their joints be fitted on their solid (section 13), and true
tensegrities, of struts and cables under prestress, have their own tools (section 15).

The formulas are in the [theory notes](theory.md) (§209 to §212, §218, §226, §343, §500 to §504), the
classes and functions in the [API reference](api.md). The periodic frames of one cell,
without joints, are those of the
[properties](properties.md#lattices-and-fibre-networks-as-frames-of-beams), and the voxel
models of strut lattices those of the model `strut_lattice` ([models](models.md)).

## 1. A structure, cell by cell

```python
from morphogen.lattices import cylindrical, lattice_structure

bccz = {"cell": "bcc", "reinforcement": "edges", "axis": "z"}  # BCC with its edges along z
s = lattice_structure(
    (12, 2, 4),  # cells along x, y, z
    5.0,  # their size (mm): one, or three
    ("bcc", bccz),  # the families of every cell (a hybrid cell)
    (0.4, 0.3),  # a radius per family (or per cell and family)
    gradients=[{"property": "radius", "along": "x", "values": [1.0, 1.5]}],
)
s = s.remove_cells({"i": [0, 0], "k": [3, 3]})  # the cells within the ranges
s = s.random_radii(cv=0.05, seed=1)  # scattered radii
print(s.summary())
s.save("beam.json")  # LatticeStructure.load("beam.json")
s.write_3mf("beam.3mf")  # the struts as a 3MF beam lattice
ring = lattice_structure((24, 2, 2), 2.0, "bcc", 0.15).mapped(cylindrical(10.0, around="x"))
ball = lattice_structure((6, 6, 6), 5.0, "octet", 0.4).trimmed("sphere", radius=14.0)
```

| Step | How |
|---|---|
| Families | the cells of morphoGen (`cubic`, `bcc`, `fcc`, `octet`, `kelvin`, `diamond`, `pyrochlore`, `octahedral`, `rhombic_dodecahedron`, `fluorite`, `truncated_cube`, `isotruss`, `weaire_phelan`; the struts of the last two that cross a face of the cell are in two aligned halves, one per cell), their reinforcements (`edges`, `faces` along an axis), curved struts (`curvature`) or struts of one's own (`custom`); several per cell |
| Shared struts | a strut on a face or an edge of several cells is one strut, its radius the mean of theirs; the nodes of neighbouring cells merged |
| Gradients | of the radii, of the sizes of the cells along an axis and of their materials: linear, power, exponential, steps, sigmoid, parabolic, sine, or expressions of the positions |
| Defects | removed cells (a mask, indices, a box, index ranges), random radii (uniform for each cell and family, or a scatter of each strut of a coefficient of variation), nodes moved at random |
| Shapes | cylindrical mappings (the seam of a closed cylinder merged), surfaces `z + f(x, y)`, expressions of the coordinates; trims by a box, cylinder, tube, sphere, closed surface (STL) or signed distance, the struts cut at the surface |
| Outputs | JSON (`save`, `load`), 3MF beam lattices, a realization of morphoGen (`realization()`: cylinders with round caps) to voxelize, mesh and homogenize like the other models, Matplotlib (`plot`) |

Two families of different radii make a cell isotropic where one cannot. The `isotruss`
(Messner 2016) of struts of one radius has a Zener ratio of 0.77; with its struts along the
axes at 0.877 times the radius of the diagonals, it is isotropic ([theory notes](theory.md)
§411):

```python
import numpy as np
from morphogen.lattices import effective_stiffness, lattice_structure

corner, centre = np.zeros(3), np.full(3, 0.5)
axes = [(corner, e) for e in np.eye(3)]  # the edges, and halves from the centre to the faces
axes += [(centre, centre + s * e / 2) for e in np.eye(3) for s in (-1, 1)]
along = {"cell": "custom", "struts": [[*p, *q] for p, q in axes]}
isotropic = lattice_structure((1, 1, 1), 1.0, ("bcc", along), (0.03, 0.877 * 0.03))
c = effective_stiffness(isotropic, {"young": 1.0, "poisson": 0.3}, joints="none").stiffness
print(2 * c[3, 3] / (c[0, 0] - c[0, 1]))  # the Zener ratio: 1.00
```

## 2. The frame of beams and its joints

A strut is a Timoshenko beam (Cowper's shear coefficient; `shear="none"`: Euler-Bernoulli)
from node to node. Where struts meet, the material of the joint is stiffer than the
beams that overlap there, and a plain beam model is too soft, more so as the struts
thicken. The joints are stiffened along a length of each end of a strut:

| `joints` | Ends of the struts |
|---|---|
| `penalized` (default) | of radius `1.5 r`, over `L_p = max_k r_k / tan(γ_k / 2)`, the largest over the struts `k` that meet it at the angle `γ_k` (Cadart et al. 2025); `rule=c`: `L_p = c r` |
| `rigid` | rigid over the same lengths |
| `none` | the struts from node to node |

Each strut is the chain of its two ends and its middle, its stiffness exact from the
flexibility of the chain; the ends are at most 90 % of the strut.

```python
from morphogen.lattices import analyze, force, pinned

conditions = [
    pinned({"box": [[0, 0, 0], [0, 10, 0]]}),  # the line under one end
    pinned({"box": [[60, 0, 0], [60, 10, 0]]}),  # and under the other
    force({"box": [[30, 0, 20], [30, 10, 20]]}, [0, 0, -100.0]),
]
result = analyze(s, conditions, "Ti-6Al-4V", units="MPa mm", joints="penalized")
print(result.compliance, result.displacements.min(axis=0), result.stress().max())
print(result.supports())  # the reactions of each support
result.write_vtu("beam.vtu")  # the struts and their fields (ParaView)
```

Conditions act on selections of nodes: `plane` (`{x: min}`), `box`, `sphere`, `point`,
`nodes`, `cells`, several keys meeting. They are `fixed` (the components held), `pinned`,
`displacement`, `force` and `moment` (shared by the nodes, or `per_node`) and `gravity`
(the density of the material). With lengths in millimetres, give the units `MPa mm`: the
moduli in MPa, the forces in newtons. The results are the displacements and rotations of
the nodes, the axial and shear forces, torques, bending moments and von Mises stresses of
the struts, the reactions, the compliance; `BeamModel.gradient` gives the exact
sensitivities of the compliance (and of any objective, by its adjoint) to the radii,
through the lengths of the joints. `effective_stiffness(cell)` homogenizes a periodic
cell of the same beams (its 6 × 6 stiffness and engineering constants).

## 3. Cell by cell: the decomposition and its reduced cells

`decompose` splits a structure into its cells: the struts inside a cell are condensed on
the nodes of its faces (its Schur complement), the struts on the faces between cells are
assembled directly, and the interface is solved by conjugate gradients with a block
Jacobi preconditioner (or directly); the inner nodes are then recovered cell by cell. It
is exact: the cell by cell solution is that of the whole frame to round-off.

The Schur complement of a cell depends only on its families and its radii: a *surrogate*
(`train_surrogate`) computes it on a unit cell at training radii, keeps a reduced basis of
these snapshots chosen greedily, and interpolates their coefficients in the radii
(thin-plate splines, piecewise linear or nearest); a cell of size `a`, Young's modulus `E`
and radii `r` is then `E a D S̃(r / a) D`. The coefficients of the normalized snapshots and
the logarithm of their norms are interpolated in the logarithms of the radii, which keeps
the relative error even over the decades that the stiffness spans.

```python
from morphogen.lattices import decompose, train_surrogate

hybrid = lattice_structure((12, 2, 4), 5.0, ("bcc", bccz), (0.4, 0.3))
hybrid = hybrid.random_radii(0.25, 0.5, seed=1)  # a radius per cell and family
surrogate = train_surrogate(
    ("bcc", bccz), 0.02, 0.12, samples=9, material="Ti-6Al-4V", units="MPa mm"
)
cells = decompose(hybrid, "Ti-6Al-4V", units="MPa mm", conditions=conditions)
res = cells.solve(conditions, surrogate=surrogate)
print(res.compliance, res.info["surrogate_cells"], res.info["exact_cells"])
surrogate.save("bcc_bccz.npz")  # SchurSurrogate.load(...)
```

The cells outside the box of the surrogate (its relative radii `r / a`), whose faces
differ (cut, removed neighbours) or whose struts are scattered one by one
(`random_radii(cv=...)`, the struts as printed) are condensed exactly. On a unit cell of BCC and cubic families, radii in
`[0.02, 0.12]`, the surrogate's Schur complements against the exact ones at 100 random
radii (relative Frobenius error):

| Snapshots | Thin-plate splines, mean / max | Linear, mean / max | Nearest, mean / max |
|---|---|---|---|
| 5 × 5 | 2.6e-3 / 1.4e-2 | 5.9e-3 / 2.1e-2 | 0.23 / 0.68 |
| 9 × 9 | 4.7e-4 / 3.9e-3 | 1.6e-3 / 8.0e-3 | 0.13 / 0.30 |
| 13 × 13 | 1.4e-4 / 1.1e-3 | 6.0e-4 / 2.5e-3 | 0.08 / 0.18 |

On a beam of 10 × 5 × 5 hybrid cells in three-point bending, each cell's radii drawn in
`[0.02, 0.09]`, the cell by cell solution with a surrogate of 9 × 9 snapshots is within
1.1e-3 of the compliance of the whole frame (1.8e-3 on 24 × 12 × 12 cells). Each strut
being one element here, the whole frame is small and its direct solution fast (46 000
degrees of freedom: 10 s); the decomposition pays where the cells are expensive to
condense (struts of many elements, curved struts) and in optimizations, where only the
surrogate is evaluated.

## 4. The radii optimized

```python
from morphogen.lattices import optimize_radii

best = optimize_radii(
    s,
    conditions,
    "Ti-6Al-4V",
    units="MPa mm",
    parameterization="cell",
    objective="compliance",
    density=0.15,
    bounds=(0.1, 1.0),
    method="mma",
    maxiter=40,
)
print(best.summary())  # objective, improvement, density...
best.structure.save("optimized.json")
```

| Parameterization | Variables |
|---|---|
| `global` | one factor of all the radii |
| `family` | a radius per family |
| `cell` | a radius per cell and family |
| `graded` | Bernstein polynomials of degree `degree` along `axes`, per family |

Each is linear in its variables and keeps the radii within their bounds. The objectives
are the `compliance`, the `displacement` of some nodes along a component (`where`,
`component`, `sense`) and a `mechanism` (the product of the mean displacements of an
input and an output, minimized: an inverter, whose output moves against its input), the
last two by their adjoint states; the relative density (first order, the
volume of the struts over that of the cells) is bounded, by default to its initial value.
The methods are MMA (Svanberg 1987) and SLSQP; `solver="decomposition"` with a surrogate
optimizes the compliance cell by cell. `RadiusOptimization.check_gradient` compares the
gradients with finite differences.

## 5. Rough struts

Printed struts are rough. A `Roughness` gives each strut a self-affine surface: a sum of
Fourier modes along and around its axis, of random phases and amplitudes of the power
spectrum `|q|^-2(1+H)`, scaled so that its root mean square is `Sq` (after Iteney et al.
2024). It keeps the volume of the smooth strut (its core of radius `√(r² - Sq²)`: the
effect of the roughness alone) or its radius (the material added); spheres fill the
joints.

```python
from morphogen.lattices import Roughness, lattice_structure, rough_image, rough_stiffness

cell = lattice_structure((1, 1, 1), 1.0, "bcc", 0.1)
rough = Roughness(sq=0.02, hurst=0.8, modes=(12, 8))
image = rough_image(cell, rough, shape=96, periodic=True, seed=0)  # a voxel image
rows = rough_stiffness(cell, {"young": 1.0, "poisson": 0.3}, rough, shape=96, seeds=(0, 1, 2))
print([(r["density"], r["E1"]) for r in rows])
```

`rough_image` voxelizes a structure (its periodic cell, or its struts in their box) as
phases or as a level set, for the FFT solver, meshes and STL; `rough_stiffness`
homogenizes the periodic cell seed by seed. This roughness lies about the core of the
strut, with a zero mean, and the strut bears nearly as its core does: the surfaces that
powder bed fusion leaves, which depend on the angle of each strut, are those of
[section 10](#10-struts-as-built-by-powder-bed-fusion).

## 6. The beams against the solid

`beam_versus_solid` compares the stiffness of the periodic cell of a family as beams
(each kind of joints) with that of its solid: the union of its struts with round caps,
voxelized and homogenized by the FFT solver with periodic conditions, `‖C_beam -
C_solid‖ / ‖C_solid‖` (Frobenius norms). Against 128 voxels along the edge of the cell
(Poisson's ratio 0.3), with Cadart et al. (2026, Table 3: solid P2 finite elements) for
comparison:

| Cell | r | ρ (voxels) | none | penalized | rigid | Cadart et al.: ρ, beams, penalized |
|---|---|---|---|---|---|---|
| BCC | 0.05 | 0.050 | 0.088 | 0.036 | 0.104 | 0.050, 0.099, 0.034 |
| BCC | 0.075 | 0.105 | 0.141 | 0.054 | 0.163 | 0.106, 0.151, 0.052 |
| BCC | 0.1 | 0.178 | 0.195 | 0.073 | 0.236 | 0.178, 0.205, 0.072 |
| BCC | 0.15 | 0.356 | 0.310 | 0.117 | 0.465 | 0.357, 0.326, 0.120 |
| BCC | 0.2 | 0.558 | 0.455 | 0.194 | 0.832 | 0.557, 0.468, 0.203 |
| BCCZ | 0.05 | 0.056 | 0.088 | 0.040 | 0.141 | 0.056, 0.101, 0.030 |
| BCCZ | 0.075 | 0.119 | 0.144 | 0.054 | 0.225 | 0.119, 0.154, 0.047 |
| BCCZ | 0.1 | 0.200 | 0.205 | 0.069 | 0.335 | 0.200, 0.210, 0.065 |
| BCCZ | 0.15 | 0.393 | 0.319 | 0.117 | 0.760 | 0.394, 0.334, 0.110 |
| BCCZ | 0.2 | 0.603 | 0.455 | 0.182 | 1.775 | 0.603, 0.468, 0.182 |
| cubic | 0.05 | 0.021 | 0.035 | 0.075 | 0.124 | 0.022, 0.047, 0.044 |
| cubic | 0.075 | 0.047 | 0.060 | 0.083 | 0.155 | 0.048, 0.072, 0.068 |
| cubic | 0.1 | 0.084 | 0.108 | 0.085 | 0.170 | 0.083, 0.099, 0.092 |
| cubic | 0.15 | 0.174 | 0.153 | 0.146 | 0.315 | 0.174, 0.157, 0.143 |
| cubic | 0.2 | 0.286 | 0.215 | 0.204 | 0.474 | 0.286, 0.225, 0.198 |

The two solids, voxels here and curved tetrahedra there, hold the same volumes, and the
errors of the beams agree within 0.016 (without joints) and 0.010 (penalized). The
penalized joints divide the error of the bending-dominated cells (BCC, BCCZ) by two to
three at every density, and keep it below 0.075 up to relative densities of 20 %; rigid
joints are too stiff. On the stretching-dominated cubic cell the joints change little
where the voxels resolve the struts (r ≥ 0.1); below, the voxels miss the volume of its
thin struts by up to 5 % (0.021 for 0.022), as much as the models differ, and these rows
decide nothing. At high densities the struts are no longer slender, and the solid is
needed. The solid converges from above as its voxels shrink: keep `2 r n` above ten
voxels across a strut (the table: `examples/lattice_structures.py --table`).

```python
from morphogen.lattices import beam_versus_solid

rows = beam_versus_solid("bcc", [0.05, 0.1, 0.15], {"young": 1.0, "poisson": 0.3}, shape=96)
```

## 7. Configuration files and the command line

A configuration with a section `lattice` (not `model`) runs with `morphogen lattice`:

```yaml
lattice:
  cells: [12, 2, 4]
  cell_size: 5.0
  families: [bcc, cubic]
  radius: [0.4, 0.3]
material: Ti-6Al-4V
units: MPa mm
analysis:
  conditions:
    - {type: pinned, where: {box: [[0, 0, 0], [0, 10, 0]]}}
    - {type: pinned, where: {box: [[60, 0, 0], [60, 10, 0]]}}
    - {type: force, where: {box: [[30, 0, 20], [30, 10, 20]]}, value: [0, 0, -100]}
  joints: penalized
  solver: direct            # cg, decomposition (with a surrogate: {lower, upper, samples})
optimization:
  parameterization: cell
  objective: compliance
  bounds: [0.1, 1.0]
  method: mma
  maxiter: 40
homogenization: true
outputs:
  directory: out/lattice_beam
```

```bash
morphogen template lattice_beam -o beam.yaml   # the template
morphogen lattice beam.yaml               # the analysis, the optimization, the cell
morphogen lattice beam.yaml --no-optimization --json
```

The keys are those of `morphogen.lattices.run` (gradients, removed cells, random radii
and nodes, mappings and trims in `lattice`; the joints, rule, shear, solver and surrogate
in `analysis`; the parameterization, objective, density, bounds and method in
`optimization`). A run writes `lattice.json` (the settings, the structure, the analysis,
the optimization, the homogenization), `structure.json` and `optimized.json`,
`results.vtu` and `optimized.vtu` (the struts and their fields, for ParaView),
`history.csv` (the iterations) and its figures. The
[gallery](gallery.md#lattice-structures-of-struts) shows the beam of the template as its
optimization leaves it: an arch of thick struts from the supports to the load.

## 8. In the interface

The tab **Lattices** (section Simulate) holds *Lattice structure* (a structure of hybrid
cells under three-point bending, compression, a cantilever or conditions of one's own,
solved whole or cell by cell, its radii optimized, the stiffness of its periodic cell),
*Rough struts* (the stiffness of a rough cell, seed by seed, against the smooth one),
*Struts as built* (the diameters of section 10, angle by angle, and the sections of the
struts) and *Beams against solid* (the table above for any family). See [the interface](interface.md).

## 9. Buckling, level by level

`linear_buckling` computes the critical loads of a finite structure under its conditions,
and their modes: its struts are cut into Timoshenko beams (four by default), their ends
stiffened at the joints, and the consistent geometric stiffness of the beams under the
axial forces of the loads gives the critical factors of these loads. Each mode is then given to
the level of the structure that buckles: the structure as a whole (global buckling), a
level of its hierarchy, or its struts (local buckling), and placed: near its ends, at the
rims of its end faces, at its lateral faces, in its core, inside it or throughout.

```python
from morphogen.lattices import (
    column_conditions,
    lattice_structure,
    linear_buckling,
    strut_frame,
    with_plates,
)

cells = lattice_structure((4, 4, 4), 5.0, ("octet",), 0.2)
column = with_plates(strut_frame(cells, "Ti-6Al-4V", units="MPa mm", axis="z"))
result = linear_buckling(column, column_conditions(column, ends="clamped"), modes=6)
print(result.table())  # the factors, the shares of the levels, the places
print(result.report(0).describe())
result.write_vtu("modes.vtu", 0, scale=1.0)
```

`with_plates` welds a rigid plate to each end face (the nodes of the face move with a
master at its centre); `column_conditions` holds and loads the plates (`clamped`,
`pinned` or `free`, a load of 1: the factors are the critical loads, in newtons here).
Any conditions of section 1 do too.

**The level.** Each member of a level has two ends; in a mode, the straight member that
follows its ends leaves a deviation at each of its nodes, and its score is the slope of
its bow, the largest deviation over its length. The structure as a whole is measured at
the nodes of its lattice, a strut along its beams: a pure local mode leaves the nodes in
place, a pure global one bends the struts with the column. The level whose members bow
the most governs the mode; the shares of the levels (`report.shares`) say how much of
the other levels it holds, and a second level holding a quarter of it is *coupled* with
the first, as near the transition from local to global buckling. Modes within 0.5 % of
each other are a cluster (the modes of identical struts): any of their combinations is a
mode, and they are placed together.

**The place.** A boundary layer one cell thick lines the ends and the lateral faces. A
local mode is localized in a region when the members that bow there hold at least 60 %
of its weight (their scores squared), and at least halfway from their share of the
members to all of it; a global mode is placed along the axis by its elastic energy.

**Hierarchical structures.** The levels come with the structure. `nested_lattice`
replaces each strut of a lattice by a lattice beam (`LatticeBeam`: a family, its cells
along and across, the radius of its struts as a fraction of a cell), welded to the nodes
it joins, and again for a deeper hierarchy; `fractal_column` builds a frame of generation
G of the hierarchical lattices (the model `hierarchical_lattice`), whose levels are the
frames of each generation:

```python
from morphogen.lattices import LatticeBeam, nested_lattice

cells = lattice_structure((1, 1, 4), 5.0, ("octet",), 0.2)
coarse = with_plates(strut_frame(cells, "Ti-6Al-4V", units="MPa mm", axis="z"))
column = nested_lattice(coarse, LatticeBeam("cubic", cells=5, radius=0.08))
conditions = column_conditions(column, ends="pinned")
result = linear_buckling(column, conditions, joints="none", elements=2)
print(result.report(0).describe())  # local buckling of the level-0 struts, ...
```

`examples/lattice_column_buckling.py` draws the transition from local to global buckling
of octet columns, the modes localized near their boundaries and those of hierarchical
columns (a few minutes). The analysis is linear, on the perfect structure:
imperfections, which lower the critical loads, plasticity and the path after buckling
are not modelled.

## 10. Struts as built by powder bed fusion

A strut printed by powder bed fusion carries what the process leaves on it, and that
depends on its angle from the build plate: the stair steps of the layers, the dross where
the melt pool sinks into the loose powder under its downward surface, dense or fused into
beads, the powder particles stuck to it (the more on its downward side) and a residual
roughness. A scan reads such a strut thicker than it bears: the particles add to its
volume and its width, little to its stiffness. Its *mechanical* diameter is that of the
smooth cylinder of the same axial stiffness (Suard et al. 2015), here computed by the FFT
solver on the voxels of the strut as built.

```python
from morphogen.lattices import (
    AsBuilt,
    Roughness,
    as_built,
    effective_diameters,
    lattice_structure,
    offset_for_density,
    section_circles,
    strut_image,
)

surface = AsBuilt(  # the defaults (in mm, as the structures) but the roughness
    layer=0.03,  # the stair steps (0: none)
    powder=(0.015, 0.03, 0.055),  # d10, d50, d90 of the powder
    coverage=(0.15, 0.3, 0.6),  # stuck particles on upward, vertical, downward surfaces
    dross=0.3,  # its depth under a horizontal strut,
    dross_exponent=5.0,  # falling as this power of how much the surface faces down,
    beads=0.75,  # its part in beads of fused powder (0: dense, a thickening of the core)
    offset=-0.02,  # the change of the radius of the melted core
    roughness=Roughness(0.004, 0.8, (12, 8)),  # the melted surface (None by default)
    build="+z",
)
rows = effective_diameters(0.4, [0, 35.26, 45, 90], surface, voxel_size=0.01)  # two seeds
for row in rows:
    print(row["angle"], row["volume"], row["caliper"], row["mechanical"])

cells = lattice_structure((4, 4, 4), 2.0, "octet", 0.2)
printed = as_built(cells, surface, table=rows)  # each strut as it bears

cell = lattice_structure((1, 1, 1), 1.08, "octet", 0.1275)
offset = offset_for_density(cell, surface, 0.52, voxel_size=0.01)  # its measured density

circles = section_circles(strut_image(0.2, 45, surface, length=0.86))  # as on scans
print(circles["thickness"].std(), circles["deviation"].mean())  # along the strut
wavy = surface.replace(roughness=Roughness(0.016, modes=(3, 0)))  # long waves along it
```

Two sets of settings come with the package: the defaults, for Ti-6Al-4V, and `SINTERED_PA12`, for
polyamide 12 sintered by laser in layers of 0.1 mm, fitted on published tomographies. For a
sintered polymer the surface is the small part of the loss; the [case study of its
lattices](case_pa12_lattices.md) shows the large one.

`effective_diameters` draws a strut at each angle, periodic along its axis, and gives the
diameters a scan gives (the *volume* diameter `2√(V/πL)`, the *caliper* diameter or mean
width, the *envelope* or largest width, the *inscribed* cylinder along the axis), the
offset of its sections toward the downward side and their aspect, the *mechanical*
diameter and the *bending* diameters, those of the smooth cylinders of the same bending
stiffness in the vertical plane of the strut (that of its axis and the build direction)
and in its horizontal plane. Each is the mean over the seeds, with its spread: the beads,
few and large under a lying strut, make its volume diameter vary by 8 % from one seed to
the next (struts of 0.4 mm, three diameters long, the default `length`; 16 seeds, voxels
of 0.01 mm), its mechanical diameter by 1.7 %; by 4.5 % and 0.6 % on struts of 3 mm.
`as_built` changes the diameter of each strut of a structure by the difference between
the mechanical and nominal diameters at its angle and its diameter, so that its frames of
beams (sections 1 to 4, 9) stretch as the printed struts do. `as_built_image` draws a
whole structure as built, and `as_built_stiffness` homogenizes its periodic cell, seed by
seed. `offset_for_density` finds the offset of the cores that gives a periodic cell its
measured relative density, the mean over the seeds of its images. `section_circles` fits
a circle to each section of a strut, as scans are read (Melancon et al. 2017): the
thickness of the strut along it and the deviation of its centres from the axis. Each
circle is fitted to the piece of the section that holds the axis: a bead or a particle
that holds to the strut in other sections may lie apart from it in this one, and is left
out (with it the circle would be drawn toward it, or flatten toward a line).

Two more terms are off by default: `sink`, the depth to which the pool melts below its
layer, which lowers every downward surface, and `in_plane`, which keeps the offset in the
plane of the layers. They come from channels scanned by NIST ([theory notes](theory.md)
§371); [Parts and channels as built](printing.md#parts-and-channels-as-built) applies the
same surfaces to parts of any shape.

The mechanical diameter is that of a strut in tension or compression: it fits the
stretch-dominated cells (octet, the cubic cell along its struts). In bending the struts
as built differ from one plane to the other, the dross deepening them in their vertical
plane, and the dross and the particles gather at the joints. A bcc cell of 1 mm whose
struts of 0.2 mm bend is, as built with a lighter surface than the defaults (a powder of
20 to 45 µm whose particles cover 5, 15 and 40 % of upward, vertical and downward
surfaces, a dense dross of 0.05 mm falling as the square, no offset, the layers and
roughness above; voxels of 1/150 mm, two seeds), 10 % stiffer across the build direction
than the cell of its mechanical diameters (0.211 mm) and 33 % stiffer along it; the cell
of their vertical bending diameters (0.218 mm) still falls 14 % short along it, the rest
being in the joints. Such a cell is computed as built, with `as_built_stiffness` ([theory
notes](theory.md) §226).

The defaults are those of Ti-6Al-4V printed in layers of 30 µm from a powder of 15 to 55
µm (its `d10`, `d50` and `d90` about those of the struts of Suard et al. 2021 and
Lozanovski et al. 2019). Their dross, 0.3 mm under a horizontal strut and falling as the
fifth power of how much the surface faces down, is three quarters beads: powder fused
into lumps under the downward surface, which add volume and roughness there and little
stiffness, the rest a dense thickening of the core. It makes struts of 0.3 mm thicker
along the build direction than the upright one by 160, 144, 89, 31, 5 and 2 µm at 0, 15,
30, 45, 60 and 75° (struts of 3 mm, 64 seeds, voxels of 0.01 mm; the beads make them vary
by 40 µm from one seed to the next at 0° and by 30 µm at 15°), where Bagheri et al.
(2017) measured 173, 158, 82, 31, 12 and 0 µm on Ti-6Al-4V struts of 0.2 to 0.4 mm;
Dallago et al. (2019) found 0.17 mm under horizontal struts. A dense dross of 0.18 mm
gives about the same widths (struts 0.9 mm long, three seeds, the same voxels), but bears
nearly as much as it weighs. Another process may leave twice as much: the struts of Jing
et al. (2021) take a dense dross of 0.3 mm (as the fourth power, within 66 µm; struts of
1 mm, two seeds, the same voxels), theirs keeping its depth to 15° and falling between
30° and 45°, more sharply than the law. The particles cover 30 % of vertical surfaces,
half that on upward ones and twice that on downward ones: an upright strut then has a
profile roughness `Ra` of 12 µm (three seeds, voxels of 0.01 mm), about the 13 µm
measured on upright Ti-6Al-4V struts by Murchio et al. (2024); no measurement counts the
particles by the orientation of the surface. Upright struts come out from 18 % thinner
(Liu et al. 2017) to 6 % thicker (Dallago et al. 2019) than drawn; the offset of −0.02 mm
is about the mean of those that give the octet lattices of the group of the defaults
their measured densities (−0.007 to −0.032 mm, three seeds, voxels of 0.01 mm). The
offset, the dross and the particles belong to a process: set them from scans of its
struts, and the offset from the density of its lattices.

Two steels have theirs, from the tomographies of seventeen lattices printed in 316L and 4340
(cells of 5 mm; `validation.printed_lattices`):

```python
from morphogen.homogenization import Material
from morphogen.lattices import as_built_stiffness
from morphogen.validation.printed_lattices import measured_lattices, steel_surface

cell = lattice_structure((1, 1, 1), 5.0, "octet", 0.3)  # struts of 0.6 mm
solid = Material(young=200e3, poisson=0.3)
for steel in ("316L", "4340"):
    row = as_built_stiffness(cell, solid, steel_surface(steel), voxel_size=0.1)[0]
    print(steel, row["density"], row["E1"], row["E3"])  # 7.6 and 5.4 GPa across the build

row = measured_lattices()["4340", "Gyroid", 30]
print(row["core"], row["law"])  # its density as built and as drawn, its law (µm)
```

The 316L surfaces stand some 20 µm outside the design, the 4340 ones 35 µm inside it, so that
this cell, 6.0 GPa as drawn, comes out 27 % stiffer in one steel and 9 % softer in the other. The
law of a steel fitted on two kinds of cells gives the stiffness computed on the scans of the
third within 4 % (4340) and 8 % (316L) root mean square; no lattice was tested, and the dataset
gives neither the powder nor the laser ([theory notes](theory.md) §387).

Struts as measured bear less than the model gives them. The IN718 struts of Suard et al.
(2021), drawn at 1 mm, upright and at 35.3° in layers of 40 µm, measure 0.98 and 1.05 mm
by volume and bear as 0.92 and 0.93 mm (the FFT solver on their scans). With their powder
and layers, and particles and a roughness that give their `Ra` of 18 µm, the model puts
the mechanical diameter of the upright strut 0.02 mm below its volume diameter, not 0.06
mm (two seeds, voxels of 0.01 mm): the measured surface is notched deeper (`Rt` 195 µm,
against 94 to 130 µm in the model; the section common to the whole strut 0.29 mm below
the volume diameter, against 0.06 to 0.08 mm), and the notches bear nothing. At 35.3°
their overmelt adds 0.07 mm to the volume diameter and 0.01 mm to the mechanical one, a
seventh. A dense dross set to add the same 0.07 mm by volume (0.54 mm, as the fifth
power) adds 0.066 mm to the mechanical diameter; three quarters in beads (0.8 mm), about
0.028 mm, three eighths. On such struts the model's mechanical diameter is high, by about
4 % upright and 5 % at 35° (10 % with a dense dross): where scans of the struts of a
process give their mechanical diameter, take the offset and the dross that give it,
rather than their volume.

Struts and lattices of other processes check the model further ([theory notes](theory.md)
§226). Struts of 0.3 to 2 mm built in layers of 20 µm (Sombatmai et al. 2021) come out,
with the defaults (two seeds, voxels of 0.01 mm), 0.010 to 0.012 mm thicker at 45° than
upright, where 0.014 to 0.022 mm were measured, and their mechanical diameters within 2 %
of those computed on their scans. Struts of 0.6 mm built in layers of 60 µm (Murchio et
al. 2021) need a dross falling as the first power of how much the surface faces down
(`dross=0.15, dross_exponent=1, beads=0`), IN625 struts of 0.3 mm (Lozanovski et al.
2020) a dense dross of 0.6 mm and an offset of −0.04 mm, and the rhombic dodecahedra that
Campoli et al. (2013) weighed an offset of +0.025 to +0.055 mm (seed 0, voxels of 0.01
mm): the surface belongs to the process. Measured downward surfaces are two to four times
rougher than upward ones (Murchio et al. 2021): a dense dross leaves them as smooth as
the upward ones, beads make them two to three times as rough (three quarters beads) or
about as rough as measured (all beads; two seeds, voxels of 0.01 mm). The strut of
Murchio et al. at 45° bore, by image correlation, nearly as a dense dross gives, the
IN718 struts of Suard et al. less than beads: the defaults lie between the two. Seven
octet lattices printed by the group of the defaults (Melancon et al. 2017) come out, with
the defaults (seed 0, voxels of 0.01 mm), from 16 % lighter to 11 % denser than measured
(three within 3 %) and 1.04 to 1.95 times stiffer (a dense dross of 0.18 mm and no
offset: 13 to 38 % denser, 1.7 to 3.5 times stiffer). With the offset that gives each its
measured density (−0.007 to −0.030 mm), they are 1.09 to 1.7 times as stiff as tested
(2.4 times for the sparsest, measured at 3 ± 2 GPa), the three with the thickest struts 9
to 20 % above; the beads change these moduli little (a dense dross of 0.18 mm at the same
density: 1.07 to 1.5 times, 2.3 for the sparsest), and a light dense dross, its material
in the cores, gives 1.2 to 2.7 times. Bcc and bccz lattices of IN625 (Leary et al. 2018),
as built with their dense dross, are 30 to 50 % stiffer than their moduli of unloading.
The struts of the model vary along them about four times less than the scans of the
octets show (the circles fitted to their sections, `section_circles`; 16 seeds, voxels of
5 µm); long waves in their thickness, `Roughness(0.016, modes=(3, 0))`, give them the
measured spread and take 11 to 17 % off the modulus of a cell at the same density (two
draws on three cells), part of the gap: at their measured densities the octets with these
waves come out 1.01 to 1.6 times as stiff as tested (2.1 times for the sparsest), and
from one seed to the next their moduli stay within 4 % of the mean of three. The sparsest
comes down to the imperfect finite elements of the paper only with its diagonal struts
about as thin as the circles fitted to their scans, lighter than measured. Set the offset
from the density of the lattices of a process (`offset_for_density`, over several seeds),
give their struts the spread of their scans as long waves, and expect the moduli of its
cells high.

## 11. Layouts of trusses

`truss_layout` finds the pin-jointed truss of least volume that carries the loads of a
part, its bars chosen among those of a *ground structure*: every pair of nodes of a grid,
or of any set of nodes, joined by a candidate bar (plastic design on a ground structure,
Dorn, Gomory & Greenberg 1964). Each bar carries an axial force within its strengths in
tension and compression, `−σ_C a ≤ q ≤ σ_T a`, every node is in equilibrium in every load
case, and the least volume `Σ L a` is a linear program, solved by HiGHS through
`scipy.optimize.linprog`. Its duals are the virtual displacements of the nodes, and with
them the members are added as they are needed (Gilbert & Tyas 2003; He, Gilbert & Song
2019): the program starts from the bars between near neighbours, and the bars of the
ground structure that the virtual displacements would stretch beyond their limits are
added until none is. The layout is then that of the whole ground structure, though its
program held a fraction of the bars. The program is written in units of its own, so the layout
is the same in any consistent units: mm, N and MPa, or m, N and Pa.

```python
from morphogen.lattices import force, ground_structure, pinned, truss_layout

ground = ground_structure((20.0, 10.0), (20, 10))  # 231 nodes, 16 290 bars
layout = truss_layout(
    ground,
    [pinned({"plane": {"x": "min"}})],  # the side x = 0 pinned
    [force({"point": [20, 5, 0]}, [0, -1.0, 0])],  # P = 1 at the middle of x = 20
    tension=1.0,  # σ_T; compression=σ_C, by default the same
)
print(layout.volume / 10)  # 7.0747 P L / σ0, L = 10 (He et al. 2019)
print(layout.summary())  # the members, the bars programmed, the programs
part = layout.structure()  # struts of radius √(a/π): a LatticeStructure
part.write_3mf("cantilever.3mf")
layout.plot().figure.savefig("cantilever.png")  # red in tension, blue in compression

cases = [  # several load cases: the conditions of each
    [force({"point": [20, 0, 0]}, [0, -1.0, 0])],
    [force({"point": [20, 10, 0]}, [0, 1.0, 0])],
]
both = truss_layout(ground, [pinned({"plane": {"x": "min"}})], cases)
```

The cantilever above is that of He et al. (2019): its volume, 7.0747 PL/σ0, is theirs,
0.71 % above the exact least volume of a truss in the rectangle, 7.0247 (Graczykowski &
Lewiński 2010: a half strip of the same depth loaded on its axis, whose closed form the
[theory notes](theory.md) give, §343); finer grids close in from above, 7.0454 at 40 × 20
divisions (225 848 bars, about 5 seconds) and 7.0376 at 60 × 30 (1 086 938 bars, about
30). With `tension` κ times `compression`, κ from 2 to 9, the same grids come within 0.68
to 0.80 %, 0.31 to 0.33 % and 0.19 to 0.20 % of the exact volumes that Graczykowski &
Lewiński tabulate for the half strip, from above. In space, a box
of three divisions gives the ground structure, and the supports and loads of section 1
act in their three components. The bars of a full ground structure grow as the square of
its nodes; a `level` keeps those of the nodes a few steps apart.

| Step | How |
|---|---|
| Ground structures | grids of boxes in the plane or in space (`ground_structure`; `level`: the steps a bar spans at most along each axis), any set of nodes (`ground_structure_of`, within a `radius`), periodic cells (`periodic=True`, `periods`); no bar through a node |
| Supports and loads | the conditions `fixed` and `pinned` (their translations held) and `force` of section 1, or masks of the nodes or of their dofs and nodal forces; a list of the conditions of each load case |
| Strengths | `tension` and `compression` |
| Member adding | from the bars between near neighbours (or those no longer than `start`), the violated bars added (`tolerance`, `fraction`) until none is; `adding=False`: the program of all the bars at once |
| Cells | `cell_layout`: the least relative density under one or several macroscopic stresses (Voigt `11, 22, 12` in the plane, `11, 22, 33, 23, 31, 12` in space), every node in equilibrium; `least_density`, the bound of a uniform stress |
| Outputs | the areas and the forces in each load case of the bars, the volume or density, the virtual displacements (and macroscopic strains) of the duals, `virtual_strains`, `violation` and `bound` (a lower bound); `structure()` for a part (frames of beams, voxels, 3MF), `framework()` for a cell (periodic frames and their stiffness), `plot()` |

A periodic cell carries macroscopic stresses with the least relative density. Its bound
is that of a uniform stress: no truss carries `Σ` with a density below `Σ_k max(σ_k/σ_T,
−σ_k/σ_C)`, `(|σ1| + |σ2| + |σ3|)/σ0` for equal strengths, and bars along the principal
directions reach it, so that a ground structure that holds these directions finds it, and
one that misses them stays above:

```python
from morphogen.homogenization.frames import Frame
from morphogen.homogenization.networks import frame_stiffness
from morphogen.lattices import cell_layout, least_density

cell = ground_structure(1.0, (4, 4), periodic=True)  # the bars within a period
best = cell_layout(cell, [3.0, -1.0, 0.0])  # σ11 = 3, σ22 = -1
print(best.density, least_density([3.0, -1.0, 0.0]))  # 4.0 and 4.0
frame = Frame.from_framework(best.framework(), best.radii())  # its periodic frame
print(frame_stiffness(frame).stiffness)  # C11 = E ρ1 = 3 E, C22 = E
```

The layout is plastic: the bars are at their strengths, the truss in equilibrium, its
nodes pinned. For one load case the optimum is fully stressed, each member at its strength
in tension or in compression; the struts of the two-bar cantilever (`structure()`) stay so
in a frame of slender beams, their axial forces within `(r/L)²` of those of the program.
The buckling of the struts in compression, the self-weight and the costs of the joints are
not in the program. The [theory notes](theory.md) (§343) give the program, its duals, the
member adding and the bound of cells.

## 12. Another cell in each zone

`zoned_lattice` builds a structure whose cells are of several kinds: other families, other radii
or another material, placed by layers, by blocks one within another, or by a map. Here a layer of
softer cells in a cubic lattice, and a denser block under a punch:

```python
from morphogen.lattices import joined, zoned_lattice

cubic = {"families": ["cubic", "bcc"], "radius": [0.5, 0.3]}  # mm
bcc = {"families": "bcc", "radius": 0.5}
layered = zoned_lattice((6, 6, 6), 5.0, [cubic, bcc], {"order": [0, 0, 1, 0, 0, 0]})
print(joined(layered))  # {'nodes': {(0, 1): 98}, 'parts': 1}

denser = {"families": ["cubic", "bcc"], "radius": [0.8, 0.5]}
zones = {"pattern": "core", "inner": [2, 2, 2], "at": {"z": "max"}}  # 2 x 2 x 2 cells on top
punched = zoned_lattice((6, 6, 6), 5.0, [denser, cubic], zones)
```

| Zones | What they are |
|---|---|
| `layers` | the kinds in the `order` given, layer after layer along `axis` |
| `column` | blocks of `inner` cells across `axis`, through the structure, the smallest of the kind 0 |
| `core` | boxes of `inner` cells, one within another, `at` the centre, a face or a corner |
| `map` | the kind of each cell, `[x][y][z]`, repeated over the structure |

A strut on the face between two cells has the mean of their radii where both hold its family,
else that of the cell that has it. Two kinds of cells are joined by the nodes that they have in
common: `joined` counts them, and says when the structure falls into several parts.

**Cells drawn from tensegrities.** A kind may be a `module` of `morphogen.lattices.tensegrity`, its
struts and its cables as two families: a printed lattice, in which the cables are thin struts
that bear compression as well. The expanded octahedron stands in three orientations, that meet
the next cells by two nodes, by three or by a triangle:

```python
stiff = {"module": "expanded_octahedron", "radius": [0.75, 0.425]}  # struts, cables (mm)
soft = {**stiff, "orientation": "rotated_2"}
lattice = zoned_lattice((4, 4, 4), 10.0, stiff)
```

The cells of `rotated_1` and `rotated_2` are not cubes (`expanded_octahedron("rotated_2").cell`) and
their neighbours are their mirror images. The [case study](case_tensegrity_lattices.md) builds four
printed lattices of them. In a configuration file, `lattice` takes `kinds` and `zones`:

```yaml
lattice:
  cells: [6, 6, 6]
  cell_size: 5.0
  kinds:
    - {families: [cubic, bcc], radius: [0.8, 0.5]}
    - {families: [cubic, bcc], radius: [0.5, 0.3]}
  zones: {pattern: core, inner: [2, 2, 2], at: {z: max}}
analysis:
  factor: [1.6, 1.4]        # a factor of the joints per kind, or fitted (section 13)
```

## 13. Joints fitted on the solid cell

The factor 1.5 of the penalized joints suits cells whose nodes gather many struts. `fit_joints`
finds the factor of a given cell, at which its frame is as stiff as its solid, and `fit_kinds`
those of every kind of a zoned lattice:

```python
from morphogen.lattices import fit_joints

resin = {"young": 2000.0, "poisson": 0.35}
cell = zoned_lattice((1, 1, 1), 10.0, stiff)
fit = fit_joints(cell, resin, shape=72)  # voxels along the cell
print(f"{fit.factor:.3f}", {name: round(gap, 3) for name, gap in fit.errors().items()})
```

```text
1.239 {'plain': 0.061, 'usual': 0.21, 'rigid': 0.63, 'beams': 0.095}
```

The struts of this cell meet few others at its nodes: with the usual joints the frame is 21 % away
from the solid (the norms of section 6), with the fitted ones 10 %: one factor cannot serve at
once its stretches and its shears, and plain beams are nearer still. On cells whose thick members bend,
the factor rises (1.3 to 1.5 on `rotated_2` as its members thicken by 5/3).

The fit matches one number: by default the mean of the logarithms of the moduli along the six
modes of section 14; with `on="E3"`, the Young's modulus along `z`, for a lattice pressed that way.
`fit.options` are the arguments of `analyze`. For a zoned lattice, `strut_factors(lattice, [f.factor
for f in fit_kinds(lattice, resin)])` gives the factor of each strut, and in a configuration file
`factor: fitted` does it, with the options `fit: {shape: 64, on: E3}`. The solid is computed on voxels:
keep eight across the thinnest strut.

## 14. Soft and stiff modes, and a quick estimate

A lattice resists some strains by stretching its struts and others by bending them, hundreds of
times softer. `modes()` finds these strains, whatever the axes: the six strains that the cell
answers with a stress parallel to them.

```python
from morphogen.lattices import (
    affine_stiffness,
    effective_stiffness,
    expanded_octahedron,
    lattice_structure,
)

modes = {}
for orientation in ("regular", "rotated_2"):
    module = expanded_octahedron(orientation)
    n = [2 if axis in module.mirrored else 1 for axis in range(3)]
    cell = lattice_structure(n, module.cell, module.families(), (0.075, 0.0425))
    h = effective_stiffness(cell, {"young": 1.0, "poisson": 0.35}, joints="none")
    modes[orientation] = h.modes()
    print(orientation, modes[orientation].moduli.round(4), modes[orientation].character(0))
    estimate = affine_stiffness(cell, {"young": 1.0})
    print("   affine / frame:", modes[orientation].ratios(estimate).round(1))
```

```text
regular [0.0096 0.0096 0.0096 0.0361 0.0361 0.0631] shear
   affine / frame: [1.4 1.4 1.4 1.2 1.2 1. ]
rotated_2 [0.0012 0.005  0.0067 0.0086 0.0115 0.0153] volume
   affine / frame: [54.9  3.8  2.6  2.8  3.1  2.5]
```

Stood on a triangle, the cell hardly resists a change of volume: it shrinks across when it is
pressed.

`elastic_modes` takes any stiffness: a homogenized composite, a crystal, a plane one. The number of
modes below 5 % of the stiffest names the *extremal* materials, from unimode to pentamode
(`extremal()`), and `shares(stress)` says which mode makes the material compliant under a load.

`affine_stiffness` is the estimate that most closed forms of lattices use: every node follows the
mean strain. It needs no solution, which makes it a quick screen of many cells; it is an **upper**
estimate, close where the struts stretch and far too stiff where they bend. The runs of section 7
write both (`homogenization.modes`, `homogenization.affine`).

## 15. True tensegrities: prestress and form-finding

Printed in one piece, a tensegrity-inspired cell is a frame. Made of struts and cables, it stands
only by its prestress. `Tensegrity` holds such modules, alone or repeated in space:

```python
import numpy as np
from morphogen.lattices import expanded_octahedron, longest_struts, prism

simplex = prism(3, height=1.1, radius=0.6)
print(simplex.rigidity())  # one self-stress, one mechanism, stiffened: super-stable
forces = simplex.prestress()  # the largest compression of a strut: 1
EA = np.where(simplex.cables, 0.2, 1.0)
rest = simplex.rest_lengths(EA, 0.01 * forces)
pressed = simplex.press(EA, rest, shortening=0.3, steps=15)  # between two plates
print(pressed.force[-1], pressed.states[-1].slack.sum(), "cables slack")

found = longest_struts(expanded_octahedron())  # cables of 1: how long can the struts be?
print(found.tensegrity.lengths[0])  # 1.633, √(8/3)
```

```text
{'nodes': 6, 'struts': 3, 'cables': 9, 'self_stresses': 1, 'mechanisms': 1,
   'prestress_stable': True, 'least_stiffening': 2.4310762363672307, 'super_stable': True}
0.0757085229268564 3 cables slack
1.6329931618554523
```

| What | How |
|---|---|
| Self-stress, mechanisms | `self_stresses()`, `mechanisms()`, `prestress()`, `rigidity()`: whether the prestress holds the shape, and whether it does so at any level and stiffness (super-stable) |
| Stiffness of a lattice | `effective_stiffness(EA, forces)` of a module repeated in space, its nodes free or following the strain (`affine`); from a structure of morphoGen, `Tensegrity.from_structure` |
| Large displacements | `equilibrium(EA, rest, held=, values=, loads=)`, cables slack below their rest lengths; `press` |
| Form from the densities of force | `force_density_form(tensegrity, densities, groups=)` |
| Form from the lengths | `longest_struts(tensegrity, cables=, struts=)`, or `equilibrium` from cut cables |

A printed frame can be prestressed too: `NonlinearFrame.prestrain(strains)` gives its struts other
lengths at rest (cables that shrink after the print), and its paths start from the shape that they
take. These tools have no panel in the interface.

## 16. What is checked

`tests/test_lattice_structures.py`, `test_lattice_beams.py`,
`test_lattice_decomposition.py`, `test_lattice_optimization.py`,
`test_lattice_roughness.py`, `test_lattice_asbuilt.py`, `test_lattice_validation.py`,
`test_lattice_buckling.py`, `test_lattice_layout.py`, `test_gui_tools_lattices.py`,
`test_zoned_lattices.py`, `test_joint_fit.py`, `test_elastic_modes.py`, `test_tensegrity.py` and
`test_form_finding.py`: the
merged nodes and shared struts of the cells; the beams against Euler-Bernoulli and
Timoshenko's cantilevers and morphoGen's periodic frames; the sensitivities against finite
differences (where the lengths of the joints tie, their shared derivative along a change
of the tied radii together); the cell by cell solution against the whole frame to 1e-9,
its gradients against those of the frame; the surrogates exact at their snapshots,
annihilating the rigid motions of the cells, their derivatives against finite differences;
the optimizations decreasing their objectives within their density, MMA and SLSQP
agreeing; rough images whose smooth limit is the voxelization of the struts, the density
they keep, their stiffness below that of the smooth cell; struts as built whose smooth
limit has its diameter by every measure, their steps the roughness of the layers, their
mechanical diameter between its bounds and below the diameters a scan reads, their bending
diameters exact on prisms, their default dross the excess thickness measured by angle, its
beads under the downward surfaces rough and bearing little; the offset that gives a cell
its density; the circles fitted to the sections of a strut, as on scans; the cubic cell,
whose modulus along an edge is `E π r²` without joints; Euler's columns (pinned,
cantilever, clamped) and Engesser's load of a column soft in shear; the level that buckles
first, global or local, and the places of the modes (an end, the inside, the rims of the
end faces, the core) where thinner struts or the plates put them; the fractal frames tube
by tube against the hierarchical lattices; the layouts of trusses against exact ones (the
two-bar cantilever of equal and unequal strengths, in the plane and in space, the
three-bar truss under two load cases), the cantilever of He et al. (2019) at their
volumes, from above toward the exact one, the half strips of unequal strengths from above
toward the volumes of Graczykowski & Lewiński (2010), the member adding against the program
of the whole ground structure, and the cells against the bound of a uniform stress; zoned
lattices against the structures they replace, as one frame and cell by cell; the joints found again
from a frame of known joints; the modes of isotropic and cubic solids in closed form; the
tensegrities against the closed forms of their modules, of their stiffness and of their longest
struts, and a prestrained frame against the tensegrity of the same lengths.

## References

* Al Sabouni-Zawadzka, A., Gilewski, W., Martyniuk-Sienkiewicz, M., Kołodziejczak, K., Zawadzki, M.
  (2027). A computational–experimental framework for the design of additively manufactured
  tensegrity-inspired metamaterials with graded mechanical properties. *Eur. J. Mech. A/Solids* 123,
  106532.
* Bagheri, Z. S., Melancon, D., Liu, L., Johnston, R. B., Pasini, D. (2017). Compensation
  strategy to reduce geometry and mechanics mismatches in porous biomaterials built with
  selective laser melting. *J. Mech. Behav. Biomed. Mater.* 70, 17–27.
* Cadart, T., Hirschler, T., Bahi, S., Roth, S., Demoly, F., Lebaal, N. (2025). An optimal
  penalty method for the joint stiffening in beam models of additively manufactured
  lattice structures. *Int. J. Solids Struct.* 306, 113107.
* Cadart, T., Hirschler, T., Roth, S., Demoly, F., Lebaal, N. (2026). pyLatticeDSO: a
  design, simulation, and optimization framework for truss lattice structures. *Comput.
  Phys. Commun.*, 110559.
* Campoli, G., Borleffs, M. S., Amin Yavari, S., Wauthle, R., Weinans, H., Zadpoor, A. A.
  (2013). Mechanical properties of open-cell metallic biomaterials manufactured using
  additive manufacturing. *Mater. Des.* 49, 957–965.
* Dallago, M., Raghavendra, S., Luchin, V., Zappini, G., Pasini, D., Benedetti, M.
  (2019). Geometric assessment of lattice materials built via selective laser melting.
  *Mater. Today Proc.* 7, 353–361.
* Dorn, W. S., Gomory, R. E., Greenberg, H. J. (1964). Automatic design of optimal
  structures. *J. Méc.* 3, 25–52.
* Gilbert, M., Tyas, A. (2003). Layout optimization of large-scale pin-jointed frames.
  *Eng. Comput.* 20, 1044–1064.
* Gosselet, P., Rey, C. (2006). Non-overlapping domain decomposition methods in structural
  mechanics. *Arch. Comput. Methods Eng.* 13, 515–572.
* Graczykowski, C., Lewiński, T. (2010). Michell cantilevers constructed within a half
  strip. Tabulation of selected benchmark results. *Struct. Multidiscip. Optim.* 42,
  869–877.
* He, L., Gilbert, M., Song, X. (2019). A Python script for adaptive layout optimization of
  trusses. *Struct. Multidiscip. Optim.* 60, 835–847.
* Iteney, H., Gonzalez Joa, J. A., Le Bourlot, C., Cornelius, T. W., Thomas, O., Amodeo,
  J. (2024). Pyrough: a tool to build 3D samples with rough surfaces for atomistic and
  finite-element simulations. *Comput. Phys. Commun.* 295, 108958.
* Jing, C., Zhu, Y., Wang, J., Wang, F., Lu, J., Liu, C. (2021). Investigation on
  morphology and mechanical properties of rod units in lattice structures fabricated by
  selective laser melting. *Materials* 14, 3994.
* Leary, M., et al. (2018). Inconel 625 lattice structures manufactured by selective
  laser melting (SLM): mechanical properties, deformation and failure modes. *Mater.
  Des.* 157, 179–199.
* Liu, L., Kamm, P., García-Moreno, F., Banhart, J., Pasini, D. (2017). Elastic and
  failure response of imperfect three-dimensional metallic lattices: the role of
  geometric defects induced by selective laser melting. *J. Mech. Phys. Solids* 107,
  160–184.
* Lozanovski, B., Leary, M., Tran, P., Shidid, D., Qian, M., Choong, P., Brandt, M.
  (2019). Computational modelling of strut defects in SLM manufactured lattice
  structures. *Mater. Des.* 171, 107671.
* Lozanovski, B., Downing, D., Tran, P., Shidid, D., Qian, M., Choong, P., Brandt, M.,
  Leary, M. (2020). A Monte Carlo simulation-based approach to realistic modelling of
  additively manufactured lattice structures. *Addit. Manuf.* 32, 101092.
* Melancon, D., Bagheri, Z. S., Johnston, R. B., Liu, L., Tanzer, M., Pasini, D. (2017).
  Mechanical characterization of structurally porous biomaterials built via additive
  manufacturing: experiments, predictive models, and design maps for load-bearing bone
  replacement implants. *Acta Biomater.* 63, 350–368.
* Murchio, S., Dallago, M., Zanini, F., Carmignato, S., Zappini, G., Berto, F., Maniglio,
  D., Benedetti, M. (2021). Additively manufactured Ti–6Al–4V thin struts via laser powder
  bed fusion: effect of building orientation on geometrical accuracy and mechanical
  properties. *J. Mech. Behav. Biomed. Mater.* 119, 104495.
* Murchio, S., Du Plessis, A., Luchin, V., Maniglio, D., Benedetti, M. (2024). Influence
  of mean stress and building orientation on the fatigue properties of sub-unital
  thin-strut miniaturized Ti6Al4V specimens additively manufactured via laser-powder bed
  fusion. *Int. J. Fatigue* 180, 108102.
* Sombatmai, A., Uthaisangsuk, V., Wongwises, S., Promoppatum, P. (2021). Multiscale
  investigation of the influence of geometrical imperfections, porosity, and size-dependent
  features on mechanical behavior of additively manufactured Ti-6Al-4V lattice struts.
  *Mater. Des.* 209, 109985.
* Strano, G., Hao, L., Everson, R. M., Evans, K. E. (2013). Surface roughness analysis,
  modelling and prediction in selective laser melting. *J. Mater. Process. Technol.* 213,
  589–597.
* Suard, M., Martin, G., Lhuissier, P., Dendievel, R., Vignat, F., Blandin, J.-J.,
  Villeneuve, F. (2015). Mechanical equivalent diameter of single struts for the
  stiffness prediction of lattice structures produced by electron beam melting. *Addit.
  Manuf.* 8, 124–131.
* Suard, M., Barrière, L., Lhuissier, P., Perusin, S., Filloux, B., Dendievel, R. (2021).
  Influence of manufacturing orientations on the morphology of alloy 718 single struts
  manufactured by selective laser melting. *Mater. Des. Process. Commun.* 3, e140.
* Svanberg, K. (1987). The method of moving asymptotes — a new method for structural
  optimization. *Int. J. Numer. Methods Eng.* 24, 359–373.
