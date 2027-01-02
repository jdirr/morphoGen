# Design and optimization

Architected materials are designed as much as they are drawn at random: assemblies of compatible
building blocks, strut lattices with defects and their rigidity, periodic cells optimized for their
homogenized properties, whole parts designed for the conduction of heat or for their stiffness,
their strength and their frequencies, holes shaped on their exact geometry, and the patterns a
periodic material may take after buckling. The designs are microstructures like the others: they are
meshed, homogenized and exported.

## Combinatorial design

`morphogen.design` builds assemblies and frameworks and searches design spaces:

* Tile sets with labelled faces; compatible assemblies by wave function collapse
  with backtracking; exact counts and exact uniform sampling by transfer matrices;
  polarized blocks after Coulais et al. (2016), with their exact counts.
* Periodic pin-jointed frameworks: random dilution and perturbation, rigidity
  (mechanisms, states of self-stress, floppy macroscopic strains).
* Cells of pixels, listed completely: every quadrant of up to 5 × 5 pixels whose mirror images
  make a cell in one piece ([pixelated cells](models.md#pixelated-cells)).
* Simulated annealing, genetic algorithm, and the inverse design of automaton rules
  that reproduce the morphology of an image (`morphogen fit-rule`, below).

```python
import numpy as np
import morphogen as mg
from morphogen import design
from morphogen.models import RandomLattice, TileAssembly

rng = np.random.default_rng(3)
design.count_polarized_blocks((4, 4, 4))  # 145 456 074 compatible assemblies
blocks = design.polarized_blocks()
assembly = design.wave_function_collapse(blocks, (8, 8, 8), rng)
metamaterial = TileAssembly(tiles="polarized").generate(mg.Domain.cube(8.0), seed=3)

# an octet lattice diluted to a mean coordination of 5: below Maxwell's 6, it is floppy
lattice = RandomLattice(cell="octet", coordination=5.0).generate(mg.Domain.cube(4.0), seed=4)
print(lattice.summary()["floppy_strains"])
```

## Topology optimization

`morphogen.optimization` designs periodic cells of maximal bulk or shear modulus or
conductivity, of negative Poisson's ratio, or of a target stiffness or conductivity
tensor, by inverse homogenization with the FFT solver and exact sensitivities: SIMP,
density filter, Heaviside projection, cubic or orthotropic symmetry; optimality criteria,
method of moving asymptotes, BESO, the hybrid cellular automaton and TOBS (solid or void
voxels at every iteration, each step an integer linear program). Designs are
microstructures like any other (meshing, finite element validation, exports).

```python
from morphogen.optimization import CellOptimization

# planar cell (one voxel through the thickness) with a negative Poisson's ratio
opt = CellOptimization(
    (64, 64, 1),
    0.35,
    objective="poisson_ratio",
    method="mma",
    filter_radius=3.0,
    projection=8.0,
    iterations=300,
)
cell = opt.run()
print(cell.properties())  # moduli of the black-and-white design
print(cell.refined_properties(2), cell.hinges)  # checks: finer grid, hinges
micro = cell.to_microstructure()  # smooth level set: mesh it, homogenize it
```

The same from a configuration file: `morphogen template optimize_auxetic -o
auxetic.yaml`, then `morphogen optimize auxetic.yaml`; in three dimensions, the template
`optimize_auxetic_3d` (a cell auxetic along its three axes, on 24³ voxels).

**Walls thicker or thinner than drawn.** A process moves the outline of a cell, and a design
that turns about thin hinges may lose its effect with half a voxel. `outline_tolerance`
designs for the worst of the cell thinner, as drawn and thicker by a distance, and
`moved_outlines` checks any design with its outline moved, on a finer grid (that of the
design itself is in `outlines`, and in the results of `morphogen optimize`)
([theory notes](theory.md) §453). Start from a cell that has the mechanism sought: the chiral
cell below keeps a ratio of −0.78 at worst with its outline moved by 2 % of the cell either
way, where the one designed as drawn comes apart once thinned by as much. From a void, the
designs for three outlines end near a grid of straight walls. Designs for the bulk or the shear
modulus already bear such errors, and gain nothing.

```python
import morphogen as mg
from morphogen.optimization import CellOptimization, initial_density
from morphogen.optimization.outlines import moved_outlines

chiral = mg.get_model("auxetic_lattice")(cell="anti_tetrachiral", thickness=0.12)
start = initial_density(chiral.generate(chiral.cell_domain()), (50, 50, 1))
cell = CellOptimization(
    (50, 50, 1),
    float(start.mean()),
    objective="poisson_ratio",
    min_stiffness=0.02,
    symmetry="none",
    initial=start,
    projection=32.0,
    move=0.1,
    iterations=130,
    solver_tol=1e-3,
    outline_tolerance=1.0,  # voxels: 2 % of the cell
).run()
for moved in moved_outlines(cell, (-1.0, 0.0, 1.0)):
    c = moved["tensor"]
    print(moved["offset"], moved["volume_fraction"], c[0, 1] / c[0, 0], c[0, 0])
```

`method="tobs"` keeps every voxel solid or void at every iteration (TOBS, Sivapuram & Picelli
2018; [theory notes](theory.md) §342): each step solves an integer linear program of the
objective and the constraints linearized (HiGHS), the volume coming down from the start by
2 % of itself an iteration (`relaxation`), at most 2 % of the voxels flipping
(`flip_limit`), and the estimates of the flips filtered (`filter_radius`). It takes any
objective and the constraints of `max_conductivity`, and the volume it ends on is the volume
fraction exactly, when the orbits of the symmetry allow it:

```python
binary = CellOptimization((32, 32, 1), 0.5, objective="bulk_modulus", method="tobs").run()
print(binary.binary_fraction, binary.properties())  # 0.5; 96 % of Hashin-Shtrikman
print(binary.history["added"][:5], binary.history["removed"][:5])  # the voxels flipped
```

On cells of the plane it comes within 2 to 3 % of BESO and of MMA, below the bounds of
Hashin and Shtrikman; in space it trails MMA (86 % of the bound with a filter of 2 voxels,
against 97 % on 24³), and it finds no auxetic cell. Posed as Sivapuram, Picelli & Xie (2018)
pose theirs (100² voxels, from the solid with a small hole at its centre, their filters and
flip limits), it comes within 0.9 % of their bulk modulus, $D_{33}$ and conductivities; their
designs of least volume under bounds of moduli, conductivity and isotropy need an objective
that `CellOptimization` lacks.

A target conductivity tensor makes anisotropic conductors: the conductivities asked along
the axes (in units of the solid's), reached from any start, here the clusters of a Cox
nanocomposite gathered into paths along x ([theory notes](theory.md) §322). A target out of
reach of any cell of the two phases at the volume fraction is told
(`conductivity_bounds`):

```python
import morphogen as mg
from morphogen.optimization import CellOptimization, initial_density

cox = mg.model_from_config(
    {
        "type": "cox_spheres",  # particles clustered in the grains of a Boolean model
        "aggregates": {"type": "boolean_spheres", "radius": 0.1, "volume_fraction": 0.5},
        "radius": 0.025,
        "local_fraction": 0.55,
    }
)
start = initial_density(cox.generate(mg.Domain(size=1.0, periodic=True), 11), (48, 48, 1))
opt = CellOptimization(
    (48, 48, 1),
    float(start.mean()),  # 26.5 % solid
    objective="target_conductivity",
    target=[0.16, 0.06],  # along x and along y
    initial=start,
    symmetry="none",  # orthotropic or none: a cubic symmetry makes them equal
    filter_radius=2.0,
    projection=32.0,
    iterations=300,
)
cell = opt.run()
print(cell.properties())  # conductivity_x 0.159, conductivity_y 0.059, anisotropy 2.7
```

The design of voxels turns the clusters into free shapes. A design of units keeps the
units of the start as they are: its particles, fibres, struts or grains, each kept or
removed whole, and the design is a morphology of the same kind ([theory notes](theory.md)
§323). It needs a grid in space of about 3 voxels or more per radius:

```python
from morphogen.optimization import UnitOptimization

cox = mg.model_from_config(
    {
        "type": "cox_spheres",
        "aggregates": {"type": "boolean_spheres", "radius": 0.2, "volume_fraction": 0.5},
        "radius": 0.07,  # 3.4 voxels on 48³
        "local_fraction": 0.6,
    }
)
micro = cox.generate(mg.Domain(size=1.0, periodic=True), 11)  # 397 particles
opt = UnitOptimization(
    micro,
    (48, 48, 48),
    objective="target_conductivity",
    target=[0.06, 0.005, 0.005],  # a conductor along x, insulated across
)
design = opt.run()  # 111 iterations, a few minutes
print(design.kept.sum(), design.properties())  # 268 kept; 0.0605, 0.0050, 0.0050: 12.2
print(design.refined_properties(2))  # 0.0575, 0.0042, 0.0044 on 96³: 13.6
spheres = design.to_microstructure()  # the particles kept, a morphology of spheres
```

The fibres of a network are units the same way, a curved fibre (a chain of segments) at
once, and so are the grains of a tessellation, each kept in phase 1 or turned to phase 0:

```python
box = mg.Domain(size=1.0, periodic=True)
fibres = mg.model_from_config(
    {
        "type": "curved_fibers",
        "radius": 0.045,
        "length": 0.6,
        "persistence": 1.0,
        "segments": 4,
        "volume_fraction": 0.3,
    }
).generate(box, 1)  # 85 fibres of 4 segments
design = UnitOptimization(
    fibres, (48, 48, 48), objective="target_conductivity", target=[0.054, 0.006, 0.006]
).run()
print(design.kept.sum(), design.properties())  # 56 kept; 0.0493, 0.0068, 0.0085: 7.2

grains = mg.model_from_config({"type": "voronoi", "n_cells": 100}).generate(box, 3)
design = UnitOptimization(
    grains,
    (40, 40, 40),
    0.35,  # 35 % of the cell at most
    objective="target_conductivity",
    target=[0.2, 0.01, 0.01],
).run()
print(design.kept.sum(), design.properties())  # 37 kept; 0.199, 0.0041, 0.0026: 77
polycrystal = design.to_microstructure()  # the tessellation, the grains kept in phase 1
```

The particles and fibres may move too (`motion=True`): each is translated whole, within a
quarter of the box, as well as kept or removed, and the design is the units kept where they
moved; grains move by their germs, their faces following (the design: the tessellation of
the germs moved), the volume of each within a factor of its start with `size_limit`;
`hard_core` keeps particles from entering each other (1: they may touch, 0.9: a tenth of
the sum of their radii), and a warning tells when some come closer. Fibres may turn as well
(`turn=True`), each rigidly about its centre, curved ones included. The particles of the Cox
model above, at 27 %, gather into rods along x:

```python
moving = UnitOptimization(
    micro,
    (48, 48, 48),
    0.27,
    objective="target_conductivity",
    target=[1.0, None, None],  # the largest k_x
    motion=True,
    iterations=300,  # hard_core=0.9: particles held apart
)
design = moving.run()  # about 4 min on four cores
rods = design.to_microstructure()  # the particles kept, where they moved
```

`examples/unit_designs.py` sets units in place, moving and moving apart against designs of
voxels of the same volume and feature size ([theory notes](theory.md) §323): the largest
$k_x$ reaches 0.24 of the bound of Wiener with the particles in place, 0.94 when they move
(0.65 with hard cores of 0.9, the nearest pair at 0.8), 0.99 with voxels; 0.31 with the
fibres in place, 0.64 moving, 0.83 moving and turning, 0.97 with voxels; 0.65 with the
grains in place, 0.97 when their germs move (a slab along x), freely or within a factor of
1.25 to 8 of their volumes, 0.98 when their Laguerre weights vary too (`weights=True`),
0.99 with voxels. A conductor insulated across, a target along x and maxima across, takes
0.071 to 0.206 of the cell with voxels, 0.134 to 0.238 with units that move, and the units
in place fall short along x to stay insulated.

The units in place may also stay kept or removed at every iteration, their presences 0 or 1
without projection (`method="tobs"`, TOBS: each step an integer linear program; [theory
notes](theory.md) §342; motions are continuous, and MMA's alone). At the same volumes, for
the largest $k_x$, it reaches 0.24 of the bound of Wiener with the particles (MMA in place:
0.24), 0.30 with the fibres (0.31) and 0.73 with the grains (0.65): `--kinds binary`. The
conductors insulated across part them more: TOBS meets the maxima across, but its first
removals cut the paths along x of the particles and fibres (0.41 and 0.64 of the target,
against 0.96 and 0.79), while its grains reach their target with less material (0.258 of
the cell, against 0.288).

![The ground sets and their designs of the largest conductivity along x, at equal volume:
the means of the phase of the units along z (top of each pair) and along x (bottom), the
units in place, moving, moving apart or turning, the grains within bounds of their sizes and
weighing too, and the voxels](_static/unit_designs.png)

In a configuration file, `design: units` with `start: micro.json` (a realization saved by
`morphogen generate`), and `motion: true`; in the interface, the choice *Design* of the tab
Topology optimization, offered for the morphologies of units, and *the units move too*.

### Designs of the intensity of random models

A design of units chooses among the units of one realization. `IntensityOptimization`
designs a random model instead ([theory notes](theory.md) §324): the units of several
realizations of a model are kept with the probability of a retention field at their
centres, and its values at the nodes of a periodic grid are optimized for the mean of the
objective over the realizations. The design is the model `thinned` (for a Boolean model, an
inhomogeneous Boolean model of intensity λ p(x)), which draws as many realizations as one
wants:

```python
from morphogen.optimization import IntensityOptimization

boolean = {"type": "boolean_spheres", "radius": 0.07, "volume_fraction": 0.6}
design = IntensityOptimization(
    boolean,
    (32, 32, 32),
    0.27,
    realizations=8,
    controls=7,
    objective="target_conductivity",
    target=[1.0, None, None],  # the largest k_x
).run()  # about 5 min on four cores
fresh = design.validate(16)  # 16 realizations that it never saw
print(fresh["mean_tensor"][0, 0], fresh["std_tensor"][0, 0])  # 0.092, 0.012
micro = design.model.generate(mg.Domain.cube(1.0), seed=1)  # one more realization
```

Its realizations conduct 4.4 times more along x than the Boolean model thinned uniformly to
the same volume (0.021, below percolation), three quarters of what a laminate of the model
at its full intensity would; the gap between the realizations that trained the design and
the others closes as their number grows (`examples/intensity_designs.py`).

![The retention field designed for the largest conductivity along x, a realization of the
model designed that the design never saw and one of the uniform thinning of the same volume
(their means along x), and the conductivities along x of the realizations that trained the
design and of 16 others, by the number of realizations that trained it, against the
uniform thinning and the laminate of the model at its full
intensity](_static/intensity_designs.png) A design of units on one of them conducts more
(0.142, the spheres that touch chosen one by one), but it is that realization alone.
On the same realizations throughout, a design fits their weak places a little;
`refresh=1` draws a new batch of them every iteration (two to five times the cost), which
carries the design to its model: on realizations that it never saw, the model designed for
the largest $k_x$ then conducts 0.096 (0.089 on the same 8 throughout), and the conductor
insulated across comes within 16 % of its target along x on average (24 %).
`risk="cvar"` makes the design for the worst of its realizations (the mean of the worst
`alpha` of them) rather than for their mean: on the same realizations it fits their weak
places all the more, drawn afresh it did no better than the mean along x, but insulated more
of the realizations (61 of 64, against 55). In a configuration file,
`design: intensity` with `model: {...}` and `realizations`; in the interface, *the
intensity of its model*, offered for the realizations of a model of units.

## Cells designed for their fracture

`morphogen.optimization.fracture` designs periodic cells of the plane for the way they
break (stochastic fracture topology optimization; Berkovich & Buehler 2026, [theory.md](theory.md)
§152–153). The cell breaks by the phase-field cohesive zone model
(`morphogen.fracture.pfczm`: the strength and the toughness of the solid independent, the
peak stress and the work insensitive to the regularization length), its solid disordered
(`morphogen.fracture.disorder`: lognormal strength and toughness, correlated in space and
with each other), under a uniaxial strain along a direction, fixed or drawn at random. Each
iteration draws fresh realizations and minimizes the conditional value at risk of their
work (or peak stress): the design is made for its weak tail, not its mean. The derivatives
are exact, by the adjoint of the whole loading path (checked against finite differences).

```python
from morphogen.optimization import optimize_fracture
from morphogen.fracture import fracture_rose

design = optimize_fracture(
    (48, 48),
    solid={"length": 0.05},  # E 210, G_c 8e-4, f_t 0.32 by default (l_ch = 1.64 cells)
    direction="random",  # a direction per realization: alike in every direction
    batch=4,
    alpha=0.5,  # the mean of the two weakest of four realizations
    initial="squashed_honeycomb",
    beta_start=8,  # a warm start from a network of walls
    iterations=300,
    move=0.012,
    jobs=4,
    seed=1,
)
rose = fracture_rose(design.binary(), solid={"length": 0.05}, realizations=8, jobs=4)
print(rose.summary()["work"])  # mean, worst direction, CVaR 0.5, D and swing
```

A long run writes its state with `checkpoint="state.npz"` (every `checkpoint_every`
iterations) and, started again with `resume=True`, goes on from it exactly as if it had
never stopped: the same realizations, the same design.

`fracture_rose` certifies any cell in twelve directions on shared realizations: the
modulus, the peak stress and the work of each, and `D`, the spread of their log means over
the directions corrected for the noise of the realizations (0.1: about 10 %).
`morphogen.analysis.motifs` draws the canonical cells (hexagons, squashed honeycomb,
squares, triangles, kagome, running bond, Voronoi foam) at a solid fraction and gives the
descriptors of a cellular design (its pores, their neighbours and topological disorder,
the thickness of its walls and its anisotropy) and the motif it is nearest to.

From a configuration file: `morphogen template optimize_fracture -o fracture.yaml`, then
`morphogen optimize fracture.yaml` (a section `fracture_design`,
[configuration.md](configuration.md)); in the interface, the tools *Fracture design of a
cell* (Design) and *Fracture of a cell in every direction* (Fracture).

The work of a cell is a rugged function of its design: a crack takes another path, and the
objective jumps. Berkovich and Buehler ran 1000 iterations on 100 × 100 pixels. On 32 × 32
pixels and a hundred iterations, the designs keep their cellular network but need not
improve on their start. From a uniform grey, the pixels of low density hold the strain of
the window without breaking (their strength floor over their stiffness), so that short runs
stay grey; a warm start from a canonical motif avoids that stage. On 48 × 48 pixels and 600
iterations from the uniform start (35 minutes on four processes), a closed-cell polydisperse
foam grows whose work depends on the direction as little as a Voronoi foam's (D 0.10), yet
10 % below the foam's and 22 % below a squashed honeycomb's. At the size of the paper
(100 × 100 pixels, `solid={"length": 0.025}`, 1000 iterations from the uniform start in
random directions: 4.5 hours on four processes), the foam that grows, without symmetry,
beats the honeycombs and the Voronoi foam: its work by 10 to 22 %, the work of its worst
direction by 22 to 63 %, and its work depends the least on the direction (D 0.086). Its
stiffness and its strength, which the objective ignores, are 12 to 29 % lower
([theory.md](theory.md) §153).

## Parts designed for the conduction of heat

`morphogen.optimization.HeatOptimization` places a given volume of a conductor in a part, a box or a
CAD file, so that its heat leaves with the least rise of temperature. The part may be solid or
filled with graded cells, and the result comes with a certified bound: the compliance below which no
structure of the same volume can go ([theory notes](theory.md) §415–417).

```python
from morphogen.optimization import CellFamily, CellOptimization, GridPart, HeatOptimization

# any periodic cell, thickened and thinned about its skeleton
cell = CellOptimization((48, 48, 1), 0.5, objective="target_conductivity",
                        target=[0.4342, 0.1791], symmetry="orthotropic",
                        filter_radius=2, projection=32).run()  # fmt: skip
family = CellFamily.from_design(cell)
law = family.law(9, physics=("thermal", "elastic"))  # law.conductivity_at(0.3), law.save(...)

part = GridPart(
    (200, 100, 1),
    (100, 50, 1),
    [
        {"type": "source", "value": 5e-4},
        {"type": "temperature", "value": 0, "plane": {"x": "min"}, "box": [[0, 0, 0], [0, 10, 1]]},
    ],
)
design = HeatOptimization(part, 0.275, cell="graded", family=family).run()
design.certify()
print(design.compliance, design.excess)  # 331, 20 % above the bound
print(design.resolve(cell_size=4.0, voxels=16))  # the cells drawn, and the part solved
```

Which cells to choose:

* `walls` need no family and were the best that can be drawn on the benchmark: 18 % above the
  bound with walls of 5 % of the cell at least (`widths=(0.05, 1)`, the default). Set the least
  thickness to what can be made: without one the design is 9 % above the bound, but half of its
  walls are too thin to exist, and it loses that lead without them. `resolve(..., binary=True)`, on
  two voxels at least across the thinnest wall, shows it;
* `graded` keeps a cell chosen for other reasons (its stiffness, its printing);
* `solid` for a part without cells; its result improves with the mesh, as its branches get finer;
* `aligned` turns each cell along the flux. It tells what turning can bring, but the cells do not
  join and cannot be drawn.

**Cells that must meet.** Members of one family always join. Two cells designed apart may not touch
at all: `cell_joint(first, second, axis)` gives the resistance of their joint and its efficiency.
The remedy is to design each around the same frame:

```python
from morphogen.optimization import cell_frame, cell_joint

frame = cell_frame((48, 48, 1), 1)
a, b = (CellOptimization((48, 48, 1), 0.4, objective="target_conductivity", target=target,
                         symmetry="orthotropic", filter_radius=2, projection=32,
                         held_solid=frame).run().binary
        for target in ([0.33, 0.12], [0.23, 0.23]))  # fmt: skip
print(cell_joint(a, b, "x").efficiency)  # 0.97; 0.02 without the frame
```

`held_solid` and `held_void` work with every method of `CellOptimization`, and count in the volume
fraction. From a configuration file: `morphogen template optimize_heat_sink -o sink.yaml`, then
`morphogen optimize sink.yaml` ([configuration.md](configuration.md)).

## Topology optimization of solid parts

`morphogen.optimization.SolidPartOptimization` places the material of a part so that it is as stiff
as its mass allows, as light as its first frequency and its deflections allow, or so that its first
frequency is as high as can be, with the masses that it carries. The design is solid or void on the
voxels of a box. It comes with a proved bound, the value that no other design on these voxels can
pass, and with a smooth body that is meshed and solved again ([theory notes](theory.md) §447).

```python
from morphogen.optimization import SolidPartOptimization, SolidPart

bolt = {"center": [6, 12, 0], "axis": "z"}
part = SolidPart(
    (60, 24, 24),  # mm, and its voxels
    (30, 12, 12),
    [
        {"type": "fixed", "names": ["bolt"]},
        {"type": "mass", "plane": {"x": "max"}, "box": [[60, 6, 0], [60, 18, 12]],
         "value": 5e-4, "at": [75, 12, 6]},
    ],
    young=68900, poisson=0.33, density=2.7e-9,  # MPa, t/mm3
    zones=[
        {"type": "solid", "name": "boss", "cylinder": {**bolt, "radius": 6}},
        {"type": "void", "name": "bolt", "cylinder": {**bolt, "radius": 3}},
    ],
)  # fmt: skip
study = SolidPartOptimization(part, "frequency", limits={"volume_fraction": 0.3}, symmetry="y")
design = study.run()  # 50 s
print(design.frequencies[0], design.mass)  # 370 Hz, 27.7 g
design.certify(iterations=40)
print(design.bound.value, design.distance)  # no design passes 430 Hz: this one is 14 % away
print(design.body.check(size=3.0))  # its smooth body: 382 Hz
design.body.write("bracket.stl")
```

* **The part** is a box. Zones say where the material must be and where it may not go: boxes, spheres,
  cylinders, what lies beyond a plane, the solids of a CAD file (`file`) or what is outside of them
  (`outside`). A voxel belongs to the last zone that holds its centre. The design does not know of a
  zone that holds none, such as a plate or a bore thinner than a voxel, although the smooth body has its
  shape: a warning names it, but for a void one beside the box.
* **The conditions** are those of the [parts from CAD files](structures.md), on the faces of the box or
  of the zones by their `names`: supports, forces, pressures, tractions, gravity, carried masses. A box
  or a sphere takes the faces of the voxels wholly inside it, and on the smooth body the triangles that
  draw them. A side of the box by its `plane` is its flat faces: those of a zone that cuts into it, even
  by less than half a voxel, go by its name. Loads that do not act together go in `cases`. The supports
  must hold the part along the three axes and against rotations: a design is refused otherwise. A
  support in a zone that the design does not reach holds nothing: its body is solved without it, with a
  warning. A traction, a force per area, acts on the true area of a bore or of an oblique face that a
  zone draws, within a few per cent, or up to 12 % for a radius or a thickness of less than three
  voxels. A `mask` of voxels draws none: there it acts on the stairs of its faces, up to 1.7 times as
  large.
* **The objective** is `compliance`, `frequency` or `mass`; the `limits` are `mass` or
  `volume_fraction`, `frequency`, `compliance` and `stress`. The compliance of a force $F$ is $F$ times the
  deflection of its point: a deflection under 0.1 mm for 50 N is `limits={"compliance": 5}`. A
  frequency needs the `density` of the part, also under a far heavier mass.
* **`filter_radius`** sets the thickness of the members, 2 voxels by default; 3 often gives a better
  design as well as thicker webs.
* **The pieces**: nothing asks for a single one. Two loads above one floor may well give two columns, and
  `design.body`, its check and its files have both.
* **The units** are those of the numbers given, as long as they agree: here mm, N, MPa and t. The STEP files
  are in millimetres: a part whose lengths are in metres says so with `unit="meter"`, in
  `design.body.write`, `write_design` and `shape_design`, or `body: {formats: [step], unit: meter}` in the
  outputs of a configuration, and the CAD files of its zones with their own key `unit`.

Four habits spare surprises:

* give at least three or four voxels to the height and the diameter of the bores that hold the part;
* keep a margin on a frequency, 1 or 2 % on fine voxels: the smooth body is not the voxels;
* read the stresses of `design.body.check()`: the design limits them only when it is asked to, on
  its voxels, and its body shows more in the corners;
* heed the warning of a design that loses more than 10 % when it becomes solid and void: its
  members are too thin for the grid.

### Parts held and loaded by bolts

`bolted_part` makes the part to design from its bolts: those that hold it, and those on which it
carries something. It draws the boss of each bolt, its bore and the way of its head, in a box that
goes 10 mm (`margin`) past the axes and the ends of the bosses, and keeps the part on its own side of
the planes on which it is mounted. When these planes are not at one height, or when `lower` or `upper`
goes past one, the box passes them: behind the plane of each bolt, only the place around its axis is
then kept free (within 1.5 times `margin`, or 0.6 of the way to the axes of the bosses that stand
there), and `zones` or `obstacles` give the true shape of what the part is mounted on. The sizes are
the metric ones from M2 on and the numbered inch ones:

```python
from morphogen.optimization.solid_parts import Component, Fastener, bolted_part

# a bolt: its place, the direction from its head to its thread, whether it is threaded in the part
fixed = [Fastener(name, [x, 0, 6], [0, 0, -1], False, "M4") for name, x in (("A", 0), ("B", 60))]
own = [Fastener(name, [x, 30, 6], [0, 0, 1], True, "M4") for name, x in (("C", 10), ("D", 50))]
camera = Component("camera", 0.2, [30, 30, -15], own)  # 0.2 kg, its centre of gravity, its bolts
part = bolted_part(
    fixed,
    [camera],
    {"young": 70e3, "poisson": 0.33, "density": 2700},  # MPa, kg/m3
    {"launch": [0, 0, -30 * 9806.65]},  # the accelerations of the load cases, mm/s2
    1.5,  # the edge of a voxel, mm
    upper=(None, None, 20),  # from the plane of its bolts, z = 6, up to 20 mm
)
```

`only=("A", "C")` designs the piece between these two bolts alone, under the force and the moment that
the component puts on the bore of `C`. `bolt_forces` gives the forces without the moments: for a
component on two bolts, they leave out all of the moment of its weight about the line of these bolts.
`find_bore` finds the bore of a bolt in a finished CAD body. The brackets of NASA's challenge are read
into such parts ([interop.md](interop.md)).

### Limits on the stresses

`limits={"stress": 184}` keeps the stress of von Mises of every voxel, in every case, under 184 MPa
([theory notes](theory.md) §448). The stresses along the edge of a held face grow without end with
the resolution: those closer than `apart` to it are left out. Voxels do not see the corners of the
smooth body, whose stresses are higher. `refine` designs again with the limits lowered by what the
body shows:

```python
shaken = SolidPart(
    part.size, part.shape, part.conditions, zones=part.zones,
    young=68900, poisson=0.33, density=2.7e-9,
    cases={"launch": [{"type": "gravity", "value": [0, 0, 69 * 9810.0]}]},  # 69 g, in mm/s2
)  # fmt: skip
study = SolidPartOptimization(shaken, "mass", limits={"stress": 184, "frequency": 180}, apart=0.9)
design = study.run()
found = design.body.check(size=2.5)["stresses"]  # over 184 in a corner
better = study.refine(design, found)  # None when the body bears its loads
```

A configuration does this by itself, `body: {passes: 2}`. The bracket of `optimize_bracket`, designed
for its yield under 69 g, goes from 11.1 to 13.5 g between the two designs, and its body from 282 to
182 MPa.

### The final shape

`refine` makes the whole design heavier for a peak in one corner. `shape_design` corrects the CAD
body instead, where its own stresses pass their limits ([theory notes](theory.md) §450): fillets
widen, the part thickens around a peak, and goes back where it bears little. The body that it gives
keeps its limits on two meshes, the second one finer:

```python
from morphogen.optimization.solid_parts.shape import shape_design

shaped = shape_design(design, "part.step", trim=0.15, least=0.5)
shaped.passed, shaped.mass, shaped.stresses  # the largest stresses of both meshes, by case
```

`least` takes off the flakes thinner than it, `trim` is how far the surface goes back where the
stresses stay under half of their limits, in voxels (in the first round, less in each of the next),
and `rounds` how many corrections are made at most. In a configuration: `body: {shaping: {trim:
0.15, least: 0.5}}`. Start from a design whose voxels keep the limits: what is corrected here are
local peaks, not members too thin by half. It needs gmsh.

### Slender members and buckling

The optimization does not follow buckling, and a part of least mass has slender members. Check the
body, as it is or as `shape_design` leaves it:

```python
checked = design.body.check(buckling=True)
checked["buckling"]["launch"]  # critical: by how much the loads can grow; reversed: once reversed
shape_design(design, "part.step", buckling=True).buckling
```

In a configuration: `body: {buckling: true}`. Ask for a factor of 2 at least, and give a member that
buckles a larger section, or a shorter length ([parts](structures.md#buckling),
[theory notes](theory.md) §456).

### Walls and struts turned along the loads

`ArchitectedOptimization` gives each voxel three families of walls (or of struts), whose density, shares
and directions follow what the voxel bears ([theory notes](theory.md) §449). Such a part is lighter than
any solid one on the same voxels. `draw` then makes the walls themselves, on finer voxels, with a least
thickness, and optimizes them from there:

```python
from morphogen.optimization import ArchitectedOptimization

study = ArchitectedOptimization(
    part, "frequency", limits={"volume_fraction": 0.3}, architecture="walls", symmetry="y"
)
first = study.run()  # densities, shares and frames
print(first.frequencies[0])  # 419 Hz, where the solid design has 370 Hz and the bound is 430 Hz
design = first.draw(cell=8.0, thickness=1.0, refine=2, polish=60)  # solid and void, 4 minutes
print(design.frequencies[0])  # 431 Hz, on voxels of 1 mm
```

A solid design made directly on the voxels of 1 mm (`part.refined(2)`, `filter_radius=1.5`) reaches
433 Hz in eight minutes. `draw` leaves out the walls that the design wants thinner than half
of `thickness` (the struts, on one of their two sides), and warns when they hold more than a tenth of the
material: the part drawn is then poor, and a smaller thickness or a wider cell is needed.

What it is good for depends on the voxels that can be afforded. On coarse ones the walls are much
lighter than solid members (12.0 g against 13.0 g for the bracket of `optimize_bracket` on voxels of
1.6 mm), and tell in a minute what a finer design will weigh. On fine ones a solid design makes the thin
walls by itself (12.1 g on 0.8 mm), and the walls drawn end 2 to 4 % heavier, sooner: in half to three
quarters of the time. The drawing is therefore for fine grids, where a direct optimization takes too
long. Struts leave the cells open, for a powder or a resin to come out, and are less stiff than walls.

### Parts filled with graded cells

A part that must be porous (for a fluid, a tissue or a resin to go through) can be filled with the cells
of one family, denser where it bears more. `GradedPartOptimization` chooses where there are cells and how
dense each is, with the same loads, objectives and limits as above ([theory notes](theory.md) §513):

```python
import morphogen as mg
from morphogen.optimization import CellFamily, GradedPartOptimization, SolidPart

gyroid = mg.model_from_config(
    {"type": "tpms", "surface": "gyroid", "variant": "sheet", "volume_fraction": 0.3}
).generate(mg.Domain((1, 1, 1), periodic=True), seed=0)
family = CellFamily.from_microstructure(gyroid, 32)  # thickened and thinned, from 22 % to solid
part = SolidPart(
    (48, 24, 12),
    (24, 12, 6),
    [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "force", "plane": {"x": "max"}, "box": [[48, 8, 0], [48, 16, 12]],
         "value": [0, -100, 0]},
    ],
    young=1700, poisson=0.35,
)  # fmt: skip
study = GradedPartOptimization(part, limits={"volume_fraction": 0.4}, cells=family)  # its law: 20 s
design = study.run()
print(design.value, design.certify().value)  # 43.5; no design does better than 31.1
print(design.resolve(cell_size=8.0, voxels=16)["objective"])  # 44.4, the cells drawn and solved
image = design.drawing(cell_size=8.0, voxels=16)  # for morphogen.mesh.surface.surface_mesh
```

A solid and void part is stiffer (36.3 here): choose graded cells because the part must be porous, not to
save mass. With `layout=False` no voxel may be void (51.1). The densities change over `filter_radius`: take
about the size of the cells. The stresses inside the cells are not known to a homogenized part, and a limit
on them is refused: check the drawing. In a configuration: `cells` and `resolve`
([configuration.md](configuration.md)).

### Finer voxels, and the CAD body

The members of a light part fill a few per cent of its box. `finer` goes on with a design on smaller
voxels, only within `reach` coarse voxels of it, and `write_design` writes its smooth body for a CAD
program, with the true cylinders of its bores and the true planes of its seats:

```python
from morphogen.optimization.solid_parts.cad import write_design

study = SolidPartOptimization(part, "frequency", limits={"volume_fraction": 0.12}, symmetry="y")
coarse = study.run()
finer, start = study.finer(coarse, times=2, reach=2, iterations=60)
design = finer.run(start=start)
write_design(design, "part.step", size=2.0)  # the largest triangle of the smooth surface
```

In a configuration: `finer: {times: 2, reach: 2, iterations: 60}`, and `body: [step]` among the
outputs. A layout that the coarse voxels did not see is not found on the fine ones either.

From a configuration file: `morphogen template optimize_bracket -o bracket.yaml`, then
`morphogen optimize bracket.yaml` ([configuration.md](configuration.md)). The brackets of NASA's
challenge give their part directly ([interoperability](interop.md)).

## The solid and the cell chosen together

`CellCatalogue` holds the stiffness of a list of cells, each solved once; `choose` makes every cell of
every solid and keeps the best pairs ([theory notes](theory.md) §511):

```python
from morphogen.design import format_quadrant, pixel_quadrants
from morphogen.library import default_library
from morphogen.optimization import CellCatalogue, choose, front

quadrants = pixel_quadrants(4)  # 1,663 cells
cells = CellCatalogue.from_pixels(quadrants, quadrants=True, plane="strain")  # 2 s
metals = default_library().search(category="metal", has=("density", "young"))
stiff = {"E1": (10, None), "E2": (10, None)}
best = choose(cells, metals, limits=stiff, units="GPa")[0]  # the least density by default
print(best.solid, best.density, format_quadrant(quadrants[best.index]))  # magnesium, 760 kg/m3
near = choose(cells, metals, target=[[10, 3, 0], [3, 20, 0], [0, 0, None]], units="GPa")[0]
print(near.solid, near.distance, near.stiffness)  # None: free
chart = front(cells, metals, "density", "E1", units="GPa")  # what no other pair beats
```

Cells in space come from `any_solid` ([properties](properties.md)), and any stiffnesses homogenized for
one solid of the plane from the constructor. The moduli of the library are those of isotropic solids: for a
wood or a ply, the one along the fibres.

## Inverse design of active structures

`morphogen.optimization.MorphingOptimization` places two materials that expand
differently with a stimulus — heat, or a species that they absorb — in a box of voxels
held by supports, or one of them and voids, so that the structure takes target shapes
when it is stimulated: at equilibrium (the stimulus raised everywhere), or at chosen times
while the stimulus diffuses into it from faces held at a value, which is how 4D-printed
active composites fold one way and then another (Mao et al. 2015; Maute et al. 2015;
Hamel et al. 2019). The targets are displacements of points at output times; the
layout is a SIMP interpolation of the two materials (their elasticity, eigenstrain,
capacity and conductivity), filtered, projected and updated by the method of moving
asymptotes, with sensitivities by exact adjoints, through the steps of the diffusion when
it is followed in time. The states are those of the coupled solver of
`morphogen.coupling.thermochemoelastic` (the same voxels), which `verify` runs on the
black-and-white layout.

```python
from morphogen.coupling import ThermoChemoMaterial
from morphogen.optimization import MorphingOptimization, MorphingTarget

# a strip clamped at x = 0; one material takes up a species fast and swells little,
# the other slowly and more: its tip should go down at first, then up
fast = ThermoChemoMaterial(young=1.0, poisson=0.3, diffusivity=1.0, swelling=0.5e-3)
slow = ThermoChemoMaterial(young=1.0, poisson=0.3, diffusivity=0.02, swelling=1.5e-3)
tip = [[24.0, 0.0, 4.0]]
targets = [
    MorphingTarget(tip, 2, -0.011, time=0),  # displacement along z of the tip at t = 2
    MorphingTarget(tip, 2, 0.030, time=1),  # and at t = 100
]
problem = MorphingOptimization(
    (24, 1, 8), 1.0, (slow, fast), targets, stimulus="activity",
    times=[2.0, 100.0], faces={"z-": 1.0, "z+": 1.0},  # the species enters both faces
    extrude=1, volume_fraction=0.5, filter_radius=3.0, move=0.1,
)  # fmt: skip
design = problem.run()  # about 15 s
print(design.reached, design.phases()[:, 0, :].T[::-1])  # the fast material on top
result, reached = problem.verify(design)  # the black-and-white layout, by the solver
```

With `void=True` (and a `solid_fraction`) the voids are a third phase, at equilibrium;
`bending_target(curvature)` gives the deflections of a strip bent to a curvature;
`extrude` keeps the design uniform along an axis (strips, plates), and the stimulus is
the `temperature` (thermal expansion, heat capacity, conductivity) or the `activity` of
a species (swelling, solubility, permeability). The tests check the sensitivities against
finite differences, the states against the coupled solver and the designs of the strip
of [the theory notes](theory.md) (§109).

## Isogeometric analysis and shape optimization

`morphogen.iga` analyses NURBS patches and their assemblies (exact circles and
ellipses), refined without changing the geometry: linear elasticity (plane strain, plane
stress, solids) and conduction with the functions of the geometry; the effective tensors
of periodic cells, boxes or cells of any lattice (hexagonal arrays, patterns cut along no
straight line). Its shape optimization takes control points as variables, linked by the
symmetries of the pattern, with analytical sensitivities (the energy-momentum tensor)
and SLSQP or the moving asymptotes: the hole of largest bulk modulus of a cell reaches
the bound of Hashin and Shtrikman, and a sheet with alternating holes is brought to a
Poisson's ratio of -0.8 at a given stiffness. The [tutorial](tutorial_iga.md) goes from a
patch to that auxetic sheet.

## Patterns after buckling

`homogenization.post_bifurcation` and `morphogen.symmetry` give the patterns that a
periodic architectured material (a frame of beams, a tetrahedral mesh or a voxel image)
may adopt after buckling, from the symmetry of its cell (group theory and the
equivariant branching lemma, after Azulay & Combescure), with the first bifurcation of a
loading by linear buckling, and the cell they need from a Bloch-wave stability analysis
(cells of several primitive cells split by their translations and the little groups of
their wave vectors, the patterns that double the period). The frames are periodic frames
of Euler-Bernoulli beams in the plane (honeycomb, triangular, square, kagome) and in
space (`SpaceFrame`: cubic, body-centred cubic, octet, Kelvin, diamond and pyrochlore
lattices of struts, their apparent stiffness and relative density); the patterns are
drawn and animated in 3D. Along nonlinear loading paths in finite strains with nonlinear
behaviours (Hencky elasticity, von Mises elasto-(visco)plasticity, crystals, MFront
laws), `homogenization.path_bifurcation` follows the tangent of each step block by
block, the first bifurcation, its patterns and the bifurcated branch.

## Inverse design of automaton rules

`morphogen fit-rule image.vti -o rule.yaml` finds the automaton rule, and the density
of its initial noise, whose structures match the volume fraction, interface density and
correlation function of a two-phase image, and writes the configuration that generates
them; `--tiling hexagonal` (or any other lattice: `triangular`, `penrose`,
`ammann_beenker`, `bcc`, `fcc`, `icosahedral`) searches the rules of the automaton on
the cells of that tiling.

## Inverse design by a neural adjoint

`design.adjoint` inverts a surrogate rather than the simulations (Lin et al. 2026): a
network learns the descriptors of the designs of a dataset (bits, categories, continuous
values), then thousands of starts descend its gradients at once, the categories relaxed by
a Gumbel-softmax whose temperature falls from 10 to 1, the continuous values kept where the
network was trained. The distinct designs it finds are ranked by the surrogate: candidates
to simulate, as the surrogate errs ([theory notes](theory.md) §298).

```python
import numpy as np
from morphogen import design

# twelve patch sites of a square tile (three per edge, clockwise) and a protrusion ratio
space = design.DesignSpace.binary(12, [(0.1, 1.0)])
rng = np.random.default_rng(0)
x = np.column_stack([rng.integers(2, size=(2000, 12)), rng.uniform(0.1, 1.0, 2000)])
y = np.column_stack([x[:, :12].sum(axis=1) * x[:, 12], x[:, 12] ** 2])  # stands for a simulation
tile = design.CyclicBlocks(4, 3)  # its quarter turns: the same tile
surrogate = design.train_surrogate(space, x, y, hidden=(64, 64), augment=tile.augment)
found = design.invert(surrogate, y[0], starts=500, grid=0.1, equivalent=tile.canonical)
print(found.designs[:3], found.losses[:3])
```

On the rules of automata of the plane (`examples/neural_adjoint_rules.py`), a surrogate of
20,000 runs reaches costs comparable to those of the genetic algorithm of `fit_rule` (354
runs a target): it pays when many targets share one dataset, or when the dataset is the
whole design space, as in the paper.

From random logits, the search can end above the surrogate loss of the best designs it was
trained on, among designs where it extrapolates. A warm start begins part of the starts at
those designs instead: `design.invert(surrogate, target, initial=x, warm=500)` starts 500
of the 1000 starts at the 500 designs of `x` of least surrogate loss. On the smaller
version of those rules in the tests (3000 runs), with half the starts warm, 17 surrogates
of 20 instead of 5 put a structure near the target among their 10 best candidates
([theory notes](theory.md) §298).

### How far to trust a surrogate

`train_surrogate` keeps the runs of one design on one side of its split, and with `groups` the designs that
go together (a topology in several solids). `cross_check` holds every design out once and sets the error
of each descriptor against what learns nothing of the design ([theory notes](theory.md) §512):

```python
topology = x[:, :12] @ 2 ** np.arange(12)  # the same patches at other ratios: one group
check = design.cross_check(
    space, x, y, groups=topology, folds=3, hidden=(64, 64), augment=tile.augment
)
for row in check.table():
    print(row["r2"], row["rmse"], row["rmse_mean"], row["rmse_affine"], row["rmse_nearest"])
print(check.skill)  # the share of the best baseline's square error removed: 0.73 and 0.86
```

A skill near zero means that the mean, a straight line or the nearest design do as well, whatever the R².

### Against the record of Lin et al.

The paper's record holds every design of its tiles (1043 x 10 runs), so a candidate's true
loss is that of its run, and the record's best run for a target bounds any inverse design.
`validation.patchy_assembly` fetches the authors' descriptors (20 MB; the snapshots, 2.8 GB,
on request) and checks them ([theory notes](theory.md) §300):

```python
import numpy as np
from morphogen import design
from morphogen.validation import patchy_assembly as pa

files = pa.fetch(["x_train", "y_train", "x_test", "y_test", "targets"], "lin2026")  # 20 MB
train = pa.processed(files["x_train"], files["y_train"])
record = train + pa.processed(files["x_test"], files["y_test"])
bo_vc = slice(18, 193)  # the authors' 193 values: RDF, then BO and VC
surrogate = design.train_surrogate(
    pa.design_space(), train.x, train.y[:, bo_vc], augment=pa.rotations().augment
)
kagome = pa.targets(files["targets"])["kagome_lattice"][bo_vc]
found = design.invert(surrogate, kagome, starts=5000, grid=0.1, equivalent=pa.rotations().canonical)
truth = pa.true_losses(record, found.designs, kagome, surrogate.scale)  # their runs
rows, best = pa.oracle(record, kagome, surrogate.scale)  # the best run of the record
print(record.names[rows[0]], best[0], np.nanmin(truth))
```

With the paper's settings and its 14 targets, the candidates as the paper selects them hold
the record's best run for 4 targets; with `invert`'s default, which also keeps the best
discrete design each start passed through, for 10.

All the tiles of the authors' test split are in their training split, at other ratios. With whole tiles held
out the error is a quarter to a third larger: what to expect for a tile that was never simulated.
