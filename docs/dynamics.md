# Explicit dynamics with OpenRadioss

`morphogen.dynamics` simulates the crushing, tension, shear and impact of a morphology
at the rates of crashes, shocks and drops with
[OpenRadioss](https://github.com/OpenRadioss/OpenRadioss), the open-source explicit
finite element solver (AGPL-3.0; run as a separate program, installed from its
releases by `morphogen radioss install`, see [Installation](installation.md#optional-components)): its voxels as stabilized 8-node bricks or a
conforming mesh of its level set as tetrahedra, or its thin walls as shells, its phases elastic, von Mises
elastoplastic (the linear, Voce and Norton hardenings of morphoGen tabulated in LAW36),
viscoelastic (the neo-Hookean LAW42 and a Prony series)
or Johnson–Cook (LAW2, softened by the temperature that its plastic work raises: the
`flow_stress` of morphoGen's behaviours), with failure by element deletion, the self contact of its
folding struts and closing cells (TYPE24), its faces held and driven after a smooth
start, or the whole thrown against a rigid wall, or a rigid striker dropped on it; its nominal stress–strain curves at
both faces (their gap telling a quasi-static test from a dynamic one), energies, peak
and plateau stresses, densification strain (when the run reaches it: §434 of the
[theory notes](theory.md)), absorbed energy per volume and mass, and
its fields over time (`morphogen radioss export|run|read`, the tab Explicit
dynamics). The inputs are the Radioss Block Format of the reference guide, written
with their manifest so that a run made elsewhere (a cluster) is read back.

```python
import morphogen as mg
from morphogen import dynamics

lattice = mg.model_from_config(
    {"type": "tpms", "surface": "gyroid", "volume_fraction": 0.2, "cell_size": 5.0}
)  # an aluminium gyroid, its lengths in mm
micro = lattice.generate(mg.Domain.cube(10.0), seed=1)
materials = {
    0: "void",
    1: {
        "young": 70e3,  # MPa
        "poisson": 0.33,
        "density": 2.7e-9,  # Mg/mm³
        "plasticity": {"yield": 150.0, "hardening": 600.0},
        "failure_strain": 0.4,
    },
}
test = dynamics.explicit_test(
    micro,
    materials,
    {"kind": "compression", "strain": 0.6, "strain_rate": 500.0},
    "gyroid_crush",
    resolution=32,
)  # units: Mg, mm, s by default
values = dynamics.summary(test.result)  # peak and plateau stresses (MPa), densification...
```

The loadings are `compression`, `tension` and `shear` (the lower face held, the upper
one driven at the nominal strain rate after a smooth start, laterally `fixed` or
`free`), `impact` (the morphology thrown at a `velocity` against a rigid wall) and `drop`
(a rigid striker of a `mass` that meets it at a `velocity`, [below](#drop-tests)) and `blast`
(the pressure of a charge or a pulse on the upper face, [below](#blasts-on-panels)), with
the self contact of the outer surface by default. The values are in the consistent unit
system of `units` (`dynamics.UnitSystem`: Mg, mm, s by default, i.e. MPa, Mg/mm³, mm/s, N,
mJ; `length_scale` converts the lengths of the morphology). The time step of an explicit
run is that of the smallest element (`dynamics.critical_time_step`; the manifest of the
inputs gives the number of cycles before the run): a coarser mesh, a higher rate or a
minimum time step (`time_step`, mass scaling) shortens it. The command line does the
same from a geometry or an image, and reads back a run made elsewhere:

```bash
morphogen radioss install                       # the latest release, from GitHub
morphogen radioss export gyroid.json --materials aluminium.yaml --voxels 32 \
    --loading compression --strain 0.6 --rate 500 -o crush
morphogen radioss run crush --threads 8         # Starter, Engine, conversions, summary
morphogen radioss read crush --frames-vtu       # curves.csv, energies.csv, frames/*.vtu
```

The inputs follow the fields of the Radioss Reference Guide for the input version 2022
(`/BEGIN`, `/NODE`, `/BRICK`, `/TETRA4`, `/TETRA10`, `/SHELL`, `/PART`, `/PROP/SOLID`, `/PROP/SHELL`, `/MAT/LAW1`,
`/MAT/LAW2`, `/MAT/LAW36`, `/MAT/LAW42`, `/VISC/PRONY`, `/FUNCT`, `/GRNOD`, `/BCS`, `/IMPVEL`, `/INIVEL`, `/RWALL`, `/CLOAD`,
`/PLOAD`, `/LOAD/PBLAST`, `/SURF/SEG`, `/SURF/PART/EXT`, `/INTER/TYPE2`, `/INTER/TYPE24`, `/TH/NODE`, `/TH/PART`, `/TH/RWALL`; `/RUN`, `/TFILE`,
`/ANIM`, `/DT/NODA/CST`); the forces of the faces come from the reactions of their nodes
in the time history (`th_to_csv`) or in the animations (`anim_to_vtk`), the forces on a
rigid wall from the change of the momentum.

## Drop tests

A rigid striker of a given mass falls on a specimen. What force does the specimen pass on, for how
long, and how much of the energy does it keep? morphoGen answers at three levels of cost
([theory notes](theory.md) §418 and §419).

**At once**, from the stiffness of the specimen and the relaxation of its solid:

```python
from morphogen.dynamics import Striker, drop_estimate, drop_screen

striker = Striker(mass=2.0, speed=1.5, gravity=9.81)  # kg, m/s, m/s2
relaxation = [(0.6, 2e-3), (0.2, 5e-2)]  # shares of the instantaneous modulus, times (s)
drop = drop_estimate(40e3, striker, relaxation)  # a specimen of 40 kN/m
print(drop.summary())  # peak force, impulse, largest stroke, time in contact, rebound...
many = drop_screen([10e3, 20e3, 40e3], striker, relaxation)  # a design space at once
print(many["peak_force"])
```

This is exact for a linear specimen of one viscoelastic solid, in small strains. It knows
nothing of large strains, contact or buckling: on a lattice of slender ribs it was twice too high
([case study](case_drop_tower.md)).

**On a model of the specimen**, `drop_test` moves the striker with the path of a solver: finite
elements in small or finite strains, a body whose walls touch, or a frame of struts that turn and
buckle while their solid relaxes.

```python
import numpy as np

from morphogen.dynamics import drop_test
from morphogen.lattices.buckling import StrutFrame
from morphogen.lattices.nonlinear import NonlinearFrame

# two inclined struts (mm, MPa) under a striker of 20 g at 1 m/s (Mg, mm/s)
nodes = np.array([[-20.0, 0.0, 0.0], [0.0, 0.0, 10.0], [20.0, 0.0, 0.0]])
struts = StrutFrame(nodes, np.array([[0, 1], [1, 2]]), 1.0, 1000.0, 0.3, 1.0)
frame = NonlinearFrame(struts, 4)
feet, top = [0, 2], 1
held = {frame.dof(n, c): 0.0 for n in feet for c in range(6)}
held.update({frame.dof(top, c): 0.0 for c in (0, 1, 3, 4, 5)})
impact = drop_test(
    frame,
    Striker(mass=2e-5, speed=1000.0),
    fixed=held,
    driven={frame.dof(top, 2): -1.0},
    relaxation=[(0.5, 1e-3)],
)
print(impact.peak_force, impact.restitution)  # N, the speed after over the speed before
```

**With OpenRadioss**, the loading `drop` puts a moving rigid wall with the mass and the speed of the
striker on the morphology, whose own mass then counts:

```bash
morphogen radioss export lattice.json --materials polymer.yaml --voxels 48 \
    --loading drop --mass 2.5e-4 --velocity 2000 --gravity 9810 -o drop    # Mg, mm/s, mm/s2
```

A phase whose material has a `viscoelasticity` (the shares and times of its shear modulus) is
written as a neo-Hookean solid with a Prony series. These inputs follow the reference guide of the
solver and are read back in the tests, but no run of OpenRadioss has confirmed them yet: check
the first one that you make against `drop_estimate`.

The command line gives the estimate alone, in SI units or any consistent ones:

```bash
morphogen drop --stiffness 40000 --mass 2 --fall 0.115 --relaxation 0.6:0.002 0.2:0.05
```

In the interface, the tools *Drop test at once* and *Dynamic test (OpenRadioss)* do the same.

## Thin walls as shells

Walls a few per cent of a cell thick ask for very many voxels. `mesh="shells"` meshes their mid-surfaces
instead (`dynamics.shell_mesh`; [theory notes](theory.md) §508): the lattices of straight walls of
`auxetic_lattice`, and the `folded_lattice` and `crossed_lattice` made from them, alone or as the core of a
`sandwich` of two plates (the template `folded_panel`), whose edges are then tied to the faces.

```python
import morphogen as mg
from morphogen import dynamics

lattice = mg.models.AuxeticLattice(axis=0, rib_length=5.0, thickness=0.3)  # mm, its axis along x
micro = lattice.generate(lattice.cell_domain((2, 2)), seed=1)
shells = dynamics.shell_mesh(micro, 1.25)  # elements of 1.25 mm at most
shells.n_elements, shells.slenderness, shells.volumes().sum()
inputs = dynamics.explicit_test(
    micro,
    {
        0: "void",
        1: {"young": 70e3, "poisson": 0.33, "density": 2.7e-9, "plasticity": {"yield": 95.0}},
    },
    {"kind": "compression", "axis": "y", "strain": 0.5, "strain_rate": 1000.0},
    "crush",
    mesh="shells",
    element_size=1.25,
    run=False,  # the inputs alone
).inputs
```

The size is by default a quarter of the median wall. The walls should be at least five times as long as thick:
the solid of their junctions is counted in each of them. Cells with rigid nodes (the chiral
ones), struts in space and viscoelastic phases need solid elements.

## Blasts on panels

**At once** ([theory notes](theory.md) §505 and §506). `BlastWave` gives the pressure pulse of a charge from
its mass of TNT and its distance. `panel_response` gives what it does to a clamped panel, solid or sandwich: the
deflection of both faces, the compression of the core, and the energy that each part takes. Everything is in
SI units.

```python
from morphogen.dynamics import BlastWave, ClampedPanel, Core, blow_of, panel_response

wave = BlastWave(mass=0.1, distance=0.12)  # 100 g of TNT at 120 mm
wave.summary()  # incident and reflected pressures and impulses, arrival, duration
core = Core.estimate("square_honeycomb", 0.1, strength=95e6, density=2700.0)
panel = ClampedPanel("rectangle", (0.1425, 0.1425), (2e-3, 2e-3), 140e6, 2700.0, core, 0.03)
impulse, middle = blow_of(wave, panel)
found = panel_response(panel, impulse, centre=middle)
found.back, found.front, found.core.strain, found.bounds, found.notes
```

The core is one of common kinds (`Core.estimate`), a cell by the limit analysis of its image
(`Core.from_cell`), a crushing curve (`Core.from_curve`), or its strengths given. The deflections are within 0 to 20 %
of the finite elements of the papers for most panels, and up to 36 % for cores of folded plates. They are not
reliable for deflections of the order of the elastic ones, nor where the core is crushed in about the time
that the panel takes to stop (a note says so): three published tests of this kind deflect far more than the
model says. Use it to rank panels, then check those you keep with OpenRadioss.

```bash
morphogen blast --charge 0.1 --distance 0.12 --size 0.1425 0.1425 --faces 2e-3 2e-3 \
    --strength 140e6 --density 2700 --core square_honeycomb --relative-density 0.1 --core-thickness 0.03
```

**With OpenRadioss**, the loading `blast` puts on the upper face the pressure of a `charge` above its
middle (`/LOAD/PBLAST`) or a uniform `pulse`. The lateral faces are clamped (`support="edges"`, a panel), or the
lower face is held (`"base"`, a block). The `duration` has to be given: one or two ms for panels of some
hundred mm. A core of shells alone meets that face by the edges of its walls and is refused: put face sheets on it
(the model `sandwich`).

```python
from morphogen.dynamics import ExplicitLoading

loading = ExplicitLoading.of_blast(wave, axis="y", duration=1e-3)  # SI turned into Mg, mm, s
```

```bash
morphogen run folded_panel.yaml                 # the template: a folded re-entrant core
morphogen radioss export out/folded_panel/folded_panel_0000.json --mesh shells \
    --loading blast --axis y --charge 1e-4 --distance 120 --duration 1e-3 \
    --materials aluminium.yaml -o blast         # Mg, mm, s
morphogen radioss run blast
```

The results are the deflections and the speeds of the middles of the two faces (`deflection_front`,
`deflection_back`, `speed_front`, `speed_back`), the `shortening` between them, the energies of the parts and,
for a block, the force on its support. In the interface: the loading *blast* of *Dynamic test*, and *Blast
on a panel* for the estimate.

**Strengths that depend on the rate.** Beside Johnson and Cook's law, every `flow_stress` of morphoGen can
be given (Cowper–Symonds, Ludwik, Swift, Hockett–Sherby, Zerilli–Armstrong without its heating). It is
written as yield curves at 31 strain rates, from 1e-4 to 1e6 per unit time.

The inputs of blasts and shells are checked card by card against the reference guide and with a stand-in of
the solver; OpenRadioss itself has not been run on them yet. Look at the listing of your first run and compare it
with `panel_response`.

## Layered armour: closed forms of impacts

Before an explicit run, `morphogen.dynamics.armour` compares the layers of an armour — the
sandwiches of plates, ceramic tiles, cores and fabrics of the model `sandwich`
([models](models.md#multi-material-sandwiches)) — by closed forms ([theory
notes](theory.md) §205): the areal density of a stack of layers or of the voxels of a
realization (`areal_density`), the speed of a plane wave across a layer and its impedance
(`wave_speed`, `impedance`), the shares of a stress wave transmitted and reflected at an
interface and the first front across a stack (`transmission`, `transmitted_stresses`), the
stress at the contact of a projectile and its target (`impact_stress`), a yarn struck
across (Smith et al. 1958: `transverse_wave_speed`, `smith_velocity`, `smith_strain`,
`critical_velocity`), Cunniff's figure of merit of fibres (`cunniff_velocity`) and the
residual velocity of a projectile that perforates a plate (Lambert & Jonas 1976; Recht &
Ipson 1963: `residual_velocity`). They take any consistent units: SI, or those of the
explicit runs.

```python
from morphogen.dynamics import armour

z = [armour.impedance(370e9, 3900.0, 0.22), armour.impedance(70e9, 2700.0, 0.33)]
armour.transmitted_stresses(z, stress=-1.0)  # [-1, -0.58]: a compression, ceramic to metal
armour.areal_density([(2.5e-3, 3900.0), (1e-3, 2700.0)])  # 12.45 kg/m2
```
