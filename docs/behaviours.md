# Behaviours along loading paths

A loading path prescribes each macroscopic component as a strain or a stress in time,
with a change of temperature, and the phases follow nonlinear behaviours along it, in
small or finite strains. The same paths run on conforming meshes (finite elements), on
voxel images (the FFT solver) and at a material point, so that a behaviour is tried
alone before it goes into a microstructure; the curves of a morphology then give it a
macroscopic law, identified and written for other codes. The
[tutorial](tutorial.md) follows a plastic loading path of a composite, and the
[tutorial on a rubber](tutorial_rubber.md) the finite strains of a hyperelastic one.
Behaviours assembled from elementary bricks (elasticities, criteria, flows, isotropic
and kinematic hardenings, Kelvin units, dashpots) and identified on tests take the same
paths: [behaviours of bricks](bricks.md), and the tutorials of [a
steel](tutorial_steel.md) and of [a resin](tutorial_resin.md).

## Behaviours

* Nonlinear behaviours along loading paths: von Mises elasto-viscoplasticity (Norton
  flow, linear and Voce isotropic hardening, Prager and Armstrong–Frederick
  kinematic hardening) or rate-independent plasticity, integrated implicitly with
  the consistent tangent, or with Hill's anisotropic criterion (Z-set's coefficients
  `h11` … `h31` by component; the closest point projection by Newton's method); paths that prescribe each component as a strain or a
  stress in time, with a change of temperature; Newton iterations whose unknowns
  include the macroscopic strain components (periodic and kinematic conditions on
  meshes, periodic on voxels), with line search and step division; macroscopic curves,
  phase averages and fields of plastic strain; a material point simulator.
* Crystal plasticity of Méric and Cailletaud for polycrystals: octahedral, cube and
  body-centred cubic slip families, Norton flow, isotropic hardening coupled by an
  interaction matrix (Franciosi's six interactions), kinematic hardening per system,
  slip systems turned by the orientation of each grain; robust implicit integration
  with its consistent tangent.
* Finite strains for every nonlinear behaviour: total Lagrangian finite elements,
  Hencky elasticity and von Mises plasticity in the logarithmic strain space,
  multiplicative crystal plasticity with lattice rotations; nominal and true (Cauchy)
  stresses, logarithmic strains.
* Behaviours in closed form for every solver: viscoelasticity (Prony series, WLF),
  hyperelasticity (neo-Hookean, the polynomial of Rivlin with Mooney–Rivlin and Yeoh,
  Arruda–Boyce and the eight chains, Gent, van der Waals, Fung, Ogden, the fibres of
  Holzapfel–Gasser–Ogden, the foams of Blatz–Ko and Ogden–Hill; the softening of
  Mullins, finite viscoelasticity; `fit_hyperelasticity` fits them to the uniaxial,
  equibiaxial, planar and shear tests of a rubber) and isotropic damage
  (crack band, viscous regularization, the unilateral effect of cracks that close),
  Mazars' damage of concrete, and the damage coupled to plasticity (Lemaitre's ductile
  damage, the creep damage of Kachanov and Rabotnov: `damage: {law: lemaitre, S: ...}`
  beside `plasticity`), beside plasticity, crystal plasticity and porous plasticity.
* Flow stresses of metals at high rates and temperatures (`flow_stress`): the laws of
  Johnson–Cook, Zerilli–Armstrong (bcc and fcc), Cowper–Symonds, Ludwik, Swift and
  Hockett–Sherby as the yield stress of a von Mises plasticity, functions of the plastic
  strain, its rate and the temperature; the adiabatic heating of the plastic work
  (Taylor–Quinney); the failure of Johnson and Cook; written for OpenRadioss (LAW2).
* The viscoelastic, viscoplastic law of thermoplastic polymers (`thermoplastic`): Maxwell
  branches, yield stresses of their own in tension and compression, a flow that depends on the
  pressure and on the rate; the temperature, Mullins' softening and self-heating; published
  polyamide 12, polypropylene and polyurethane.
* Behaviours written in MFront (TFEL), integrated by MGIS (optional, from conda-forge):
  standard behaviours in small or finite strains in place of morphoGen's own, by
  finite elements, on voxels (CPU or GPU) and at a material point, crystals turned by
  the orientation of each grain; `.mfront` sources compiled on first use and cached;
  validated against MFront twins of morphoGen's behaviours.

## Loading paths

```python
from morphogen.homogenization import LoadingPath, Material, homogenize, simulate_point

# mesh: a conforming mesh of two phases (Apparent properties, Elasticity and conduction)
matrix = Material(
    young=70e3,
    poisson=0.33,
    plasticity={  # aluminium alloy (MPa, s)
        "yield": 100,
        "isotropic": [{"Q": 80, "b": 20}],
        "kinematic": [{"C": 1e4, "D": 100}],
        "norton": {"K": 50, "n": 5},
    },
)
particles = Material(young=400e3, poisson=0.2)  # SiC
# tension at 1e-3 /s to 2 %, relaxation for 100 s, unloading; lateral stresses free
path = LoadingPath.parse("t=0,20,120,130 n=10,10,5 E11=0,0.02,0.02,0.017")
out = homogenize(mesh, {0: matrix, 1: particles}, properties=[], paths={"tension": path})
curve = out["tension.periodic"]  # times, strain, stress, plastic, phases, fields
print(curve.stress[:, 0], curve.phases[0]["plastic"])
print(simulate_point(matrix, path).stress[-1])  # the matrix alone
```

### Loading in stages

A component may be a strain in one segment of the path and a stress in the next. `-` (`None` in
a mapping, `null` in YAML) says that its values do not prescribe it at the end of a segment: its
stress then goes to zero, or follows the values of its stress; `hold` keeps the value reached.
Neither the strain nor the stress jumps where the control changes.

```python
let_go = LoadingPath.parse("t=0,20,120,130 n=10,10,5 E11=0,0.02,0.02,-")  # held, then released
creep = LoadingPath.parse("t=0,20,1000 n=10,20 E11=0,0.02,- S11=-,-,hold")  # its stress held
bar = simulate_point(matrix, let_go)
print(bar.strain[-1, 0], bar.stress[-1, 0])  # the strain left, and no stress
```

Volume elements by finite elements and FFT, cells with contact and material points follow such
paths, in small and finite strains; the input files of other solvers, the arc length, the
transformation fields and the phase field ask for one control per component
([theory notes](theory.md), §431).

### A deformed cell, filled and loaded again

Skeletons folded, crushed or shaped before their pores are filled: `DeformedCell` keeps the last
state of a path in finite strains, and `filled` meshes the deformed solid with the new
material in its pores. The filler starts free of stress; the solid goes on from its own history,
its residual stresses and its hardening.

```python
from morphogen import Domain
from morphogen.homogenization import DeformedCell, NonlinearFEProblem
from morphogen.mesh.conforming import conforming_mesh
from morphogen.models import TPMS

sheet = TPMS(surface="schwarz_p", variant="sheet", cell_size=5.0, volume_fraction=0.25)
octant = sheet.generate(Domain((2.5, 2.5, 2.5), periodic=False))  # its faces: planes of symmetry
skeleton = conforming_mesh(octant, size=0.7, hausdorff=0.05, phases="solid", order=2)
polymer = Material(young=1100.0, poisson=0.4, plasticity={"yield": 55.0, "hardening": 37.0})  # MPa
silicone = Material(hyperelasticity={"model": "neo_hookean", "mu": 0.44, "bulk": 1180.0})
options = {"kinematics": "finite", "integration": "bbar", "solver": "direct"}
straight = {"23": 0.0, "31": 0.0, "12": 0.0}

folded = DeformedCell()
press = {"times": [0, 1, 1.1], "increments": [8, 2], "strain": {"33": [0, -0.35, None], **straight}}
NonlinearFEProblem(skeleton, {1: polymer}, "mixed", **options).run(press, monitor=folded)
both = folded.filled(size=0.7, hausdorff=0.05, min_size=0.2)  # phase 1: the solid, 0: the filler
composite = NonlinearFEProblem(
    both.mesh, {1: polymer, 0: silicone}, "mixed", start=both.start, **options
)
again = {
    "times": [0, 0.1, 1.1],
    "increments": [1, 8],
    "strain": {"33": [0, None, -0.2], **straight},
}
result = composite.run(again)  # first let go, then pressed: its strains are those from here
print(folded.strain[2], both.fraction, result.stress[-1, 2])
print(result.phases[0]["volume_ratio"][-1])  # the filler: its volume, over the initial one
```

The new mesh has the interface of an image of the deformed solid (`resolution`, 64 voxels
along the longest side by default): walls closer than two voxels are joined, and a warning tells
of the holes that elements too large would leave through a wall. `filled(..., history=False)`
gives the same shape with a solid at rest. See the [theory notes](theory.md), §432, and
§433 for the bulk modulus of the filler, which decides of its pressure in closed pores.

### The energy absorbed

A path that crushes a cell has its `absorption()`: the plateau stress, the energy per unit volume,
the efficiency and the densification strain, which is not given when the path stops before it
([theory notes](theory.md), §434). `curve.value("plateau")`, `"densification"` and
`"efficiency"` are the same numbers for the comparisons and the studies of volume elements.

### A hybrid against its parts

A filled tube absorbs more than the tube and the filler apart. Is it the filling, or the scatter of
the tests? And would a thicker tube of the same mass not have done as well?

```python
from morphogen.homogenization import Absorber, compare_hybrid

tube = Absorber([3360, 3210, 3250], mass=109, name="tube")  # the energy of each test (J), grams
filler = Absorber([1760, 1650, 1720], mass=92, name="filler")
filled = Absorber([6440, 5870, 5910], mass=201, name="filled tube")
found = compare_hybrid(filled, [tube, filler])
print(found.report())
# over the sum of its parts tested alone: +21.9 % (+8.0 to +35.7 at 95 %)
# over tube alone at the same mass: +0.6 % (-10.5 to +11.7 at 95 %)
# over filler alone at the same mass: +62.6 % (+45.2 to +80.0 at 95 %)
```

Without more, the energy is taken in proportion to the mass. Walls that fold do better when they are
thicker: `mass_exponent(masses, energies)` fits the power on tubes of several thicknesses, and
`compare_hybrid(..., exponents={"tube": exponent})` uses it. `Absorber.of_curves` reads force-displacement
curves, `crush_measures` gives the peak, the mean force and the energy of one
([theory notes](theory.md), §458).

### Graded stacks

Layers one above the other crush one after the other, the weakest first. `stack_curve` gives the curve
of the stack from those of its layers tested alone, and `graded_design` the heights that absorb given
energies under given stresses for the least mass:

```python
from morphogen.homogenization import CrushLayer, graded_design, stack_curve

# strain_1, stress_1...: the curves of uniform lattices of three densities, in MPa
light = CrushLayer(10.0, strain_1, stress_1, density=0.10, name="light")
medium = CrushLayer(10.0, strain_2, stress_2, density=0.20, name="medium")
dense = CrushLayer(10.0, strain_3, stress_3, density=0.30, name="dense")
curve = stack_curve([light, medium, dense])
print(curve.order(), curve.absorption().plateau_stress)

# 2 N/mm under 0.6 MPa (a light shock) and 30 N/mm under 6 MPa (a heavy one)
design = graded_design([light, medium, dense], [(2.0, 0.6), (30.0, 6.0)])
print(design.rows(), design.saving)  # the heights; the mass saved over the best uniform layer
```

Under one limit of stress the best stack is always one uniform layer; a grading pays from two limits
on. The layers are taken to crush slowly and as their uniform specimens do
([theory notes](theory.md), §459).

### Blocks of several kinds of cells

Layers carry the same force; columns side by side take the same compression. Any other block lies
between, and `block_curves` reads its map of cells both ways, from the curves of the uniform blocks
of each kind:

```python
from morphogen.homogenization import CrushLayer, block_curves, energy_absorption, equal_compression

# the curves of two uniform blocks, heights not read (1.0)
light = CrushLayer(1.0, strain_1, stress_1, density=0.15, name="light")
dense = CrushLayer(1.0, strain_2, stress_2, density=0.30, name="dense")

core = [[[0] * 4 for _ in range(4)] for _ in range(4)]  # the model of each cell along x, y, z
for i in (1, 2):
    for j in (1, 2):
        core[i][j][1:3] = [1, 1]  # a dense core of 2 x 2 x 2 cells in 4 x 4 x 4
block = block_curves(core, [light, dense])
print(block.energies(0.3))  # each column on its own; each layer kept flat
print(block.interaction(strain_measured, stress_measured, 0.3))  # the block over each, less 1

tests = {
    "light": energy_absorption(strain_1, stress_1, density=0.15),
    "block": energy_absorption(strain_measured, stress_measured, density=0.17),
}
print(equal_compression(tests))  # the energies up to one compression, the largest they share
```

`cells` may also be a realization of the model `cell_arrangement`. The `columns` leave each column of
cells free of its neighbours, the `layers` keep each layer of cells flat; both are the curve itself for
layers and for columns that run through the block. Past the end of its curve a model is taken as
rigid: give curves that go into the densification, or `beyond="stop"`.

A uniform block spreads as it is crushed, and a weak layer between two strong ones, which hardly
deform, cannot. Crush it on the computer with its lateral strains at zero too (`"strain": {"11": 0,
"22": 0, "33": …}`): a Schwarz P sheet of steel then carries 1.9 times as much ([case
study](case_steel_blocks.md)), and layers computed in full lie between the two readings, nearer to
this one. Columns yield together instead, and hold each other only as far as one spreads less than
the other. A block that absorbs much less than the lower reading may have junctions that do not
carry their load, which [`junctions`](measures.md) measures. Check the masses first: a printed block
rarely weighs what its parts say ([theory notes](theory.md), §480).

## Flow stresses at high rates and temperatures

Impacts, ballistics, crashes and fast forming soften a metal by the heat of its own plastic
work while its rate hardens it. A `flow_stress` gives the yield stress of a von Mises
plasticity as a function of the cumulated plastic strain `p`, its rate and the
temperature ([theory, §204](theory.md#204-flow-stresses-of-metals-at-high-rates-and-temperatures-homogenizationflow_stress)),
in place of `plasticity`:

| `law` | Flow stress | Parameters |
| --- | --- | --- |
| `johnson_cook` | `(A + B pⁿ)(1 + C ln ṗ*)(1 − T*ᵐ)` | `A`, `B`, `n`, `C`, `reference_rate`, `m`, `melting`, `room` |
| `zerilli_armstrong` | bcc: `C0 + C1 exp(−C3 T + C4 T ln ṗ*) + C5 pⁿ`; fcc: `C0 + C2 √p exp(−C3 T + C4 T ln ṗ*)` | `structure`, `C0` … `C5`, `n`, `reference_rate` |
| `cowper_symonds` | `(A + B pⁿ)(1 + (ṗ / D)^(1/q))` | `A`, `B`, `n`, `D`, `q` |
| `ludwik` | `A + B pⁿ` | `A`, `B`, `n` |
| `swift` | `K (e0 + p)ⁿ` | `K`, `e0`, `n` |
| `hockett_sherby` | `S − (S − A) exp(−b pᵐ)` | `A`, `S`, `b`, `m` |

`ṗ* = ṗ / ṗ0` is the rate over the reference rate (the factor of Johnson and Cook is 1
below it), `T* = (T − T_room) / (T_melt − T_room)` the homologous temperature. Every law
takes the initial `temperature` (K), the `heat_capacity` per unit volume `ρc` (stress per
kelvin) with which a share `taylor_quinney` (0.9) of the plastic work heats the point where
it is made, and, for Johnson and Cook, the `failure` `{D1, …, D5}` of 1985: a point
breaks when the sum of `dp / ε_f` reaches 1, and then carries almost no stress.

```python
from morphogen.homogenization import Material, simulate_point

steel = Material(
    young=200e3,
    poisson=0.29,
    flow_stress={  # the 4340 steel of Johnson and Cook (1983, 1985): MPa, 1/s, K
        "law": "johnson_cook",
        "A": 792,
        "B": 510,
        "n": 0.26,
        "C": 0.014,
        "m": 1.03,
        "melting": 1793,
        "room": 294,
        "heat_capacity": 3.73,  # rho c (MPa/K): adiabatic heating
        "failure": {"D1": 0.05, "D2": 3.44, "D3": -2.12, "D4": 0.002, "D5": 0.61},
    },
)
path = {"times": [0, 3e-4], "increments": 150, "strain": {"11": [0, 0.3]}}  # 1000 /s
out = simulate_point(steel, path)  # 1211 MPa at a plastic strain of 0.29, some 80 K hotter
print(steel.flow_stress.yield_stress(0.1, rate=1e3, temperature=600.0))  # 947 MPa
```

The same material goes on a mesh, on a voxel image (the FFT solver) and in finite strains,
as the other behaviours; in explicit dynamics, the law of Johnson and Cook is written as
OpenRadioss's LAW2 with its temperatures ([Explicit dynamics](dynamics.md)).

## Thermoplastic polymers

A polymer creeps, yields later in compression than in tension and hardens with the rate.
`thermoplastic` gives a material the viscoelastic, viscoplastic law of Nguyen et al. (2016) and,
with temperature, cycles and self-heating, of Jinaga et al. (2025) ([theory,
§376](theory.md#376-thermoplastic-polymers-a-viscoelastic-viscoplastic-law-homogenizationthermoplastics)
and [§377](theory.md#377-thermoplastic-polymers-temperature-softening-under-cycles-and-self-heating-homogenizationthermoplastics)).
Four published materials go by their names:

| `polymer` | Material | Identified by |
| --- | --- | --- |
| `pa12_vertical`, `pa12_horizontal` | laser-sintered polyamide 12, pulled along the building direction or across it, 23 °C | Wu et al. (2023) |
| `polypropylene` | moulded polypropylene, −10 °C to 70 °C | Jinaga et al. (2025) |
| `polyurethane` | laser-sintered thermoplastic polyurethane, 23 °C, to 185 % of strain | Jinaga et al. (2025) |

```python
import numpy as np

from morphogen.homogenization import Material, simulate_point
from morphogen.homogenization.thermoplastics import Thermoplastic

pa12 = Material(thermoplastic="pa12_vertical")  # its elastic constants: the instantaneous ones
path = {"times": [0, 10, 100], "increments": 40, "strain": {"11": [0, 0.04, 0.04]}}
out = simulate_point(pa12, path, kinematics="finite")  # tension, then relaxation

# a published polymer with values of one's own: warmer, and heated by its own work
hot = Thermoplastic.from_config({"polymer": "polypropylene", "temperature": 343.15})
strain, time = np.linspace(0, 0.1, 101), np.linspace(0, 10, 101)
test = hot.uniaxial(strain, time)  # a bar of free sides: stress, transverse strain, heating
print(test.stress[-1], test.heating[-1])

mine = Material(
    thermoplastic={  # MPa, s
        "young": 1200, "poisson": 0.4,  # the equilibrium spring
        "branches": [[300, 1.0], [200, 100.0]],  # Young's modulus and relaxation time
        "compression": [40, 5, 20, 100],  # s0 + h0 g + h1 (1 - exp(-h2 g))
        "tension": [28, 0, 15, 150],
        "exponent": 3.0, "plastic_poisson": 0.35,
        "viscosity": 5000, "rate_exponent": 0.2,
    }
)  # fmt: skip
```

The moduli are in the unit of the stresses and the relaxation times in that of the path. The
law works at a material point, by finite elements and on voxel images, in small and finite
strains; its tangent is not symmetric, so its solves cost more than a metal's. `identify_references`
finds its parameters by their names (`viscosity`, `rate_exponent`, `tension0` … `tension3`,
`compression0` …, `E1`, `tau1` …), and a Bayesian calibration gives them with their
uncertainty ([guide](bricks.md#bayesian-calibration)).

Two things to know. The strain rate matters at all strains, so a path needs the times of the
test. And the instantaneous modulus of the polyamide (6.9 GPa) is that of a branch that relaxes in a
microsecond: over a second it is 1.6 GPa, which `law.relaxation(times)` gives.

## Crystal plasticity

Crystal plasticity (Méric–Cailletaud) in the grains of a polycrystal mesh, in finite
strains:

```python
from morphogen.homogenization import CrystalPlasticity, Material, NonlinearFEProblem

nickel = Material.from_config(
    {
        "cubic": [250e3, 160e3, 120e3],  # MPa
        "crystal_plasticity": {
            "families": ["octahedral"],  # also cube, bcc110, bcc112
            "tau0": 80,  # r = tau0 + Q sum h (1 - e^-bv)
            "Q": 20,
            "b": 10,
            "C": 2e4,  # x = C alpha
            "D": 300,
            "K": 25,  # <(|tau - x| - r) / K>^n
            "n": 10,
            "interaction": [1, 1, 0.6, 12.3, 1.6, 1.3],  # Franciosi
        },
    }
)
# poly_mesh: a polycrystal meshed grain by grain (Apparent properties, Polycrystals)
problem = NonlinearFEProblem(poly_mesh, {1: nickel}, "periodic", kinematics="finite")
curve = problem.run({"times": [0, 100], "increments": 40, "strain": {"11": 0.1}}, fields=True)
print(curve.stress[:, 0], curve.cauchy[:, 0], curve.log_strain[:, 0])  # S, TS, LE
print(curve.fields[100.0]["orientation"][:5])  # current lattice orientations (Bunge)
```

**The size of the grains** ([theory notes](theory.md) §353). `hall_petch` adds `k / √λ` to the
`tau0` of each slip system, `λ` the mean chord of the grain along its slip direction: grains
longer one way than another resist more on some systems than on others. `lengths` are the mean
linear intercepts along the axes of the sample; with `cells: [0, 0, 1]` they are those of
solidification cells that follow, in each crystal, the edge of the cube closest to that
direction.

```python
printed = Material.from_config(
    {
        "cubic": [243.3e3, 156.7e3, 117.8e3],  # MPa
        "crystal_plasticity": {
            "tau0": 224,
            "K": 10,
            "n": 15,
            "hall_petch": {"k": 244, "lengths": [25, 23, 54]},  # MPa µm^½, µm
        },
    }
)
```

The bounds of Sachs and Taylor on the yield stress in tension of the same polycrystal, without
a computation of its fields:

```python
from morphogen.homogenization.crystal import HallPetch
from morphogen.homogenization.polycrystal_yield import (
    sachs_yield,
    slip_resistances,
    taylor_yield,
)
import numpy as np
from morphogen.orientations import random_orientations

angles = random_orientations(
    np.random.default_rng(0), 300
)  # or the grains of an EBSD map, with their areas
tau = slip_resistances(angles, 224, HallPetch(244, (25, 23, 54)))
sachs_yield(angles, tau, (0, 0, 1)), taylor_yield(angles, tau, (0, 0, 1))
```

`taylor_factors(angles, (1, 0, 0))` gives the Taylor factor of each grain along a direction. In a
specimen a few grains across, each grain can take the law of the metal scaled by its factor
([theory notes](theory.md) §396).

### Slip by dislocations

The rate and the hardening may come from the dislocations: the density of each slip system
hardens the others, and their velocity, thermally activated then dragged by phonons, depends on
the stress and on the temperature ([theory notes](theory.md) §393, after Bovet et al. 2026).
One set of constants then holds over a range of temperatures. The law is in SI units and the
time in seconds:

```python
nickel = Material.from_config(
    {
        "cubic": [259.6e3, 179.0e3, 109.6e3],  # MPa, at the temperature of the computation
        "crystal_plasticity": {
            "families": ["octahedral"],
            "dislocations": {
                "temperature": 298.0,  # K
                "density": 1e12,  # of each slip system at the start (1/m^2)
                "burgers": 2.57e-10,  # m
                "storage": 40,  # the mean free path over the spacing of the forest
                "annihilation": 2.57e-9,  # m
                "shear_modulus": 77e9,  # Pa, with its slope shear_slope (Pa/K)
                "energy": 2.9e-19,  # J, of activation
            },
        },
    }
)
```

The other constants have default values (`frequency`, `obstacle_spacing`, `forest`, `segment`,
`activation_area`, `drag`, `sound_speed`, the slopes with the temperature): identify them for
your alloy. The `temperature` of a loading path is added to that of the crystal; the
elastic constants do not follow it. The field `dislocation_density` is the sum over the systems,
in 1/m². The law runs in the finite element and FFT solvers on processors, in small and finite
strains. `hall_petch` may be given with it: the size of the grains then adds to the friction
`tau0`. It is not available with twins or cleavage, on GPUs or in the export to MFront.

## Twins and cleavage

Crystals also twin and cleave ([theory notes](theory.md) §86–87). Hexagonal
crystals have their slip families (`basal`, `prismatic`, `pyramidal_a`, `pyramidal_ca`,
`pyramidal2_ca`, with the ratio `c_over_a`); twins shear in one sense until the crystal
has twinned; cleavage planes open at a normal stress and soften, with the fracture
energy of a crack band:

```python
magnesium = Material.from_config(
    {
        "hexagonal": [59400, 25600, 21400, 61600, 16400],  # c11, c12, c13, c33, c44
        "crystal_plasticity": {
            "c_over_a": 1.624,
            "K": 5,
            "n": 10,
            "families": {
                "basal": {"tau0": 10},
                "prismatic": {"tau0": 60},
                "pyramidal2_ca": {"tau0": 100},
            },
            "twins": {"twin1012": {"tau0": 25}},  # {10-12}: lengthens c
        },
    }
)
iron = Material.from_config(
    {
        "cubic": [230e3, 135e3, 117e3],
        "crystal_plasticity": {
            "K": 10,
            "n": 10,
            "families": {"bcc110": {"tau0": 300}},
            "cleavage": {
                "planes": "cube",
                "strength": 500,  # {100}: opens at 500 MPa
                "energy": 0.05,  # G_c
                "length": 0.008,  # in elements of 8 µm
                "K": 50,
                "n": 1,
            },
        },
    }
)
curve = simulate_point(magnesium, {"times": [0, 1], "increments": 20, "strain": {"33": 0.03}})
curve.series["twin_fraction"]  # of a crystal pulled along c; cleavage_damage for iron
```

A textured magnesium flows at half the stress in the sense that twins it (the template
`homogenization_twinning`); a polycrystal of iron breaks through its grains from
cleavage plane to cleavage plane (`homogenization_cleavage`), or between them when its
boundaries are cohesive and weaker (`interfaces: {faces: grains}`, the template
`homogenization_grain_fracture`). The fields map the `twin_fraction`, the
`cleavage_opening` and the `cleavage_damage`. Under a stress that is reversed the twins
shear back and the cleavage planes close ([theory notes](theory.md) §89): a
closed crack carries the pressure as the sound crystal, its lips rubbing with
`friction` (the template `homogenization_crack_closure`); and with `twin_reorientation`
the lattice of a point becomes that of its predominant twin at a threshold of its
twinned fraction, slips and twins as the twin does, and twins back (the field
`twin_misorientation`; the template `homogenization_detwinning`), point by point, or
grain by grain (`{threshold, growth}`: the turned volume of a grain, `twin_reoriented`,
then follows its twinned volume). `twin_detwinning` and `closure` also take the share of
their resistance at which the twins shear back and the planes close. And the slip can
nucleate the cleavage ([theory notes](theory.md) §90): with `cleavage: {coupling:
Θ}` the strength of the planes falls as `exp(−Θ γ)` of the cumulated slip of the
crystal, and their damage eases its slip.

How likely is cleavage to start? The local approach of Beremin
([theory notes](theory.md) §88) reads it from the fields of a path: the Weibull
stress of the points that have yielded, and the probability that the weakest link has
failed.

```python
from morphogen.homogenization import Beremin, path_beremin

law = Beremin(
    modulus=22,  # m
    scale=2600.0,  # sigma_u (MPa)
    volume=1.25e-4,  # V0 (mm³)
    planes="cube",  # the {100} planes of the grains
    plastic=1e-4,
)
found = path_beremin(curve, law, orientations=euler_of_each_voxel)  # fields="steps"
found.weibull, found.probability  # at each step; found.driving: the stress of each point
```

In a configuration, `homogenization: {beremin: {modulus: 22, scale: 1550, volume:
1.25e-10, planes: cube, plastic: 1e-4}}` adds the curves `beremin_weibull` and
`beremin_probability` to those of the path (the template `homogenization_beremin`); in
the graphical interface, the box *Cleavage* of the tool *Loading path of a morphology*.

## Finite strains

In finite strains the macroscopic gradient is upper triangular: `E11 ... E12` are its
components (nominal strains, and simple shears for `E23, E31, E12`), `S11 ... S12` the
same components of the nominal (first Piola–Kirchhoff) stress; free components leave
the faces free of tractions, so that a tension is a uniaxial Cauchy stress.

## On voxel images

The same paths are followed on voxel images by the FFT solver, with the grains and
orientations of a tessellation:

```python
from morphogen.homogenization import NonlinearFFTProblem

image = poly.voxelize(shape=32)  # a Voronoi realization, 32³ voxels
problem = NonlinearFFTProblem(
    image,
    {1: nickel},
    grains=poly.labels(grid=image.grid()),
    orientations=poly.orientations,
    kinematics="finite",
)
curve = problem.run({"times": [0, 50], "increments": 25, "strain": {"11": 0.05}})
```

Each voxel is a trilinear element with 8 Gauss points; the volumetric part of the strain
is averaged over the voxel (`integration="bbar"`: B-bar, and F-bar in finite strains),
without which the voxels lock under plastic flow (the flow stress of elastic cubes in a
plastic matrix is twice too high on 10³ voxels with `integration="full"`). The memory
is that of the integration points: about 8 kB per voxel for a crystal with 12 slip
systems in small strains (2 GB for 64³ voxels).

## MFront behaviours

Behaviours written in MFront take the place of morphoGen's, with MGIS and MFront
installed (the source is compiled on first use and cached):

```python
from morphogen.homogenization.mfront import MFrontBehaviour

alloy = Material(
    young=70e3,  # with poisson: the linear problems, the FFT reference
    poisson=0.33,
    mfront=MFrontBehaviour(source="tests/mfront/VonMisesTwin.mfront"),
)
print(simulate_point(alloy, path).stress[-1])  # its own elasticity and viscoplasticity
out = homogenize(mesh, {0: alloy, 1: particles}, properties=[], paths={"tension": path})
```

In configurations and materials files, `mfront` is the path of the source (relative to
the file) or a mapping: `source`, or `library` and `behaviour`; `material_properties`,
`parameters` and `external_state_variables` (constants); `temperature` (the reference, in
K, to which the paths add their change of temperature); `plastic_strain` (the internal
variable of the cumulated plastic strain of the outputs).

## Identification of a macroscopic law

The parameters of a behaviour are identified on reference responses: the curves of
`homogenize` (`PathResult`: `curve.path`, `curve.times`,
`curve.stress`) of a morphology under several paths give it a macroscopic law, material
points or the points of a test calibrate a law; each reference counts by its weight
whatever its number of points. Gurson's q1 and q2 under two triaxialities, written back
for Z-set:

```python
from morphogen.homogenization import Material, simulate_point
from morphogen.homogenization.identification import Reference, identify_references
from morphogen.homogenization.zmat import write_zmat

tension = {"times": [0, 1], "increments": 12, "strain": {"11": [0, 0.05]}}  # triaxiality 1/3
confined = {**tension, "strain": {"11": [0, 0.05], "22": [0, 0], "33": [0, 0]}}  # held laterally
voids = {"criterion": "gurson", "yield": 100, "hardening": 1000, "porosity": 0.07}
law = Material.from_config(
    {"young": 70e3, "poisson": 0.33, "porous_plasticity": {**voids, "q1": 1.5, "q2": 1.0}}
)
refs = [
    Reference(r.path, r.times, r.stress, components)
    for r, components in (
        (simulate_point(law, tension), [0]),
        (simulate_point(law, confined), [0, 1, 2]),
    )
]
start = {"young": 70e3, "poisson": 0.33, "porous_plasticity": {**voids, "q1": 1.0, "q2": 1.3}}
fit = identify_references(start, refs, ["q1", "q2"])
print(fit.values, fit.gaps)  # q1 1.5, q2 1.0; the gap to each response
write_zmat(fit.material, "gurson.mat", digits=6)  # porous_plastic, for Z-set
```

In the interface, "Identification of a behaviour" (tab Mechanics) takes the runs of the
workspace, each under its own path, and "Z-set file of a behaviour" (Solvers & formats)
writes the behaviour found.

Curves at several strain rates and temperatures give a metal its flow stress: the
positive parameters of its law are identified by their names (`A`, `B`, `n`, `C`, `m` of
Johnson and Cook; `C0` … `C5` of Zerilli and Armstrong; `D`, `q` of Cowper and Symonds),
as `identify_references(start, refs, ["A", "B", "n", "C"])` finds the four constants of a
steel from a slow and a fast tension.

An anisotropic morphology calls for an anisotropic law: Hill's criterion
(`hill: {11: …, 22: …, 33: …, 12: …, 23: …, 31: …}`, Z-set's form, 1 where not given),
whose coefficients `hill11` … `hill31` the identification fits from von Mises's. Two
plastic phases in layers normal to z (`examples/hill_of_a_laminate.py`, a few seconds)
yield alike in tension along x and z, but their shear across the layers (31, the layers in
series) saturates at 0.63 where the shear in their plane (12, in parallel) reaches 0.89:
von Mises misses the first by 38 %, Hill's law found (`h31 ≈ 2`, `h12 ≈ h33 ≈ 1`) follows
all four responses within 4 %, and `write_zmat` writes it as a `gen_evp` with
`*criterion hill` for Z-set. `macroscopic_law(respond)` does it in one go: it runs the
tensions and shears chosen through `respond(path)` (the response of the morphology),
estimates a starting law on them (elasticity of the first increment, yield stress,
hardening; with `cycle=True` the loadings reverse and the law takes a kinematic
hardening, the Bauschinger effect of the morphology) and identifies the von Mises or Hill
law on them together; in the interface,
"Macroscopic law of a morphology" (tab Mechanics) does the same on its voxels and writes
the law for Z-set. `law="gurson"` gives a porous morphology Gurson's law: the matrix
of its phase, its voids as the porosity, q1 and q2 identified on loadings of several
triaxialities (`loadings=["11", "confined11"]`: a tension, then one whose lateral
strains are held), as on unit cells.

## Identification from measured fields

A notched, holed or patterned sheet, filmed while it is pulled, strains its points along many
paths at once. `identify_fields` finds the law whose stresses, under the strains measured,
balance the force measured: the virtual fields method, with the sensitivity-based virtual fields
of Marek et al. (2017), in finite strains and without a finite element model of the test
([theory notes](theory.md) §404). The displacements come from image correlation; here they are made
from a known law, on a uniform bar in tension:

```python
import numpy as np
from morphogen.behaviours import FieldTest, HyperelasticSheet, identify_fields

truth = HyperelasticSheet({"c10": 0.6, "c01": 0.2})  # Mooney and Rivlin, MPa
x, y = np.meshgrid(np.arange(0.25, 20, 0.5), np.arange(0.25, 5, 0.5), indexing="ij")
points = np.column_stack([x.ravel(), y.ravel()])  # mm
stretch = np.linspace(1.0, 1.4, 9)[1:]
u = np.stack([points * [s - 1.0, s**-0.5 - 1.0] for s in stretch])  # (images, points, 2)
force = truth.tension(stretch) * 5.0 * 1.5  # N
test = FieldTest.from_displacements(points, u, force, areas=0.25, thickness=1.5, window=1.5)
fit = identify_fields(HyperelasticSheet({"c10": 1.0, "c01": 0.1}), test)
print(fit.table())  # c10 0.6, c01 0.2, their errors, the condition number, the force
```

* `FieldTest` holds the points, their deformation gradients at each image and the force;
  `from_displacements` finds the gradients by polynomials over windows (`window`, `order`),
  which `regions` keeps inside each phase of a sheet of several.
* The laws: `HyperelasticSheet` (incompressible polynomials of the invariants: Mooney and
  Rivlin's, Yeoh's) and, for metals, `morphogen.laser.PlasticSheet`: Ludwik's, Voce's or Swift's
  hardening with von Mises's, Hill's or Barlat's Yld2000-2d criterion ([laser
  treatment](laser.md) uses it for the two metals of a treated sheet).
* `taper=True` finds, with the law, a sheet thicker at one side than at the other (cast, printed,
  ground by hand). Taken as even, such a sheet gives parameters that its material does not have.
* `balance_error` tells what the law leaves of the equilibrium over the whole sheet: a few per
  cent for the right law, several tens for a law of the wrong kind, even one that follows the
  force. `test.check(law)` gives it for a law found elsewhere, published for instance, without any
  fit.
* `test.strains()` gives the strain that each phase reached: a law is known up to there.
* `condition` tells whether the test holds the parameters apart, and a parameter that it does not
  see comes out as unknown. `check_steps` tells whether the images are frequent enough. A force
  followed closely proves little: on simulated tests of a rolled sheet, the uniform virtual field
  follows three forces within 0.2 % with an equibiaxial yield stress 42 % too low. Keep a
  test aside and predict it.

On public simulated tests measured through images of virtual cameras, the flow curve of a von
Mises steel is found within 0.2 %, and the ten parameters of an anisotropic one from three tests
with its yield stresses within 0.6 % (`morphogen.validation.notched_sheets`). On real strips of
steel, the law of the plate is the same within 1.5 % beside a laser weld and without one ([laser
treatment](laser.md)). On a real T-shaped specimen of an adhesive, Yeoh's law has the shape of the
curves of dumb-bells it was not fitted to within 3 %, at a level 1.3 times lower that the record
does not explain; Mooney and Rivlin's law leaves half of the balance ([case
study](case_polyurethane.md)).

## Z-mat material files

The material files of Z-mat (Z-set) run as they are: a `gen_evp` behaviour of von Mises
or Hill elasto-(visco)plasticity on morphoGen's own kernels, the others (hyperbolic or
double Norton flows, power-law hardening, several potentials...) as [behaviours of
bricks](bricks.md), on their compiled kernels, or as MFront behaviours (MFront's brick
StandardElastoViscoPlasticity) with `native: false`:

```yaml
homogenization:
  materials:
    0: {zmat: alloy.mat}            # ***behavior gen_evp ... ***return
    1: {young: 400000, poisson: 0.2}
```

`morphogen zmat alloy.mat` shows the translation, `morphogen zmat --coverage` what of
Z-mat's library morphoGen covers ([Z-mat material files](zmat.md)). The other way, `write_zmat` writes an
elastic, von Mises, Hill or porous material of morphoGen (a behaviour identified on the response
of a morphology: its Gurson model) as a material file of Z-mat, read back as the same:

```python
from morphogen.homogenization.zmat import write_zmat

write_zmat(
    {
        "young": 200000,
        "poisson": 0.3,
        "plasticity": {
            "yield": 130,
            "kinematic": [{"C": 15000, "D": 300}],
            "norton": {"K": 400, "n": 7},
        },
    },
    "alloy.mat",
)
```

Porous plasticity (`porous_plastic` files of Z-mat, or a material of its own): the ductile
damage of Gurson-Tvergaard-Needleman (coalescence, Chu and Needleman's nucleation) and of
Rousselier, and the compaction of powders and foams by the elliptic criterion of Abouaf,
with the Armstrong-Frederick backstresses of the matrix for GTN and the elliptic criterion
(`kinematic: [{C: 30000, D: 200}]`: the potential of σ - X) or a matrix of Hill's
criterion (`hill: {11: 1.3, 22: 0.8, 12: 0.7}`: the potential of Hill's equivalent stress,
Benzerga & Besson's with `q2 = 2 / h`, `anisotropy_factor`; written for MFront as the
generalised GTN of TFEL 5.2), in small and finite strains, on morphoGen's kernels (CPU);
the curves give the porosity `f`:

```yaml
homogenization:
  materials:
    0:
      young: 200000
      poisson: 0.3
      porous_plasticity: {criterion: gurson, yield: 300, porosity: 0.01, q1: 1.5, q2: 1.0,
                          fc: 0.05, fF: 0.2, hardening: 1000}
    1: {zmat: {file: powder.mat, porosity: 0.4}}   # ***behavior porous_plastic ...
```

## Reduced and learned models

Reduced models of nonlinear voxel microstructures (nonuniform transformation
field analysis, Michel & Suquet): modes from full-field snapshots, then loading paths
in milliseconds, within a few percent of the full fields; also from configurations
(`homogenization: ntfa`).

Behaviours are also learned from data (`morphogen.learning`, `morphogen learn`; NumPy and
Numba only): random strain paths at a material point or on a microstructure, a
perceptron, a learned convex potential (hyperelastic: a symmetric positive tangent),
a recurrent network over the increments (plasticity) or a learned generalized
standard material (a convex free energy and dissipation potential of learned
internal variables, the state of a step the minimizer of the incremental potential:
a nonnegative dissipation and a symmetric positive tangent by construction, trained
through the minimizations by implicit differentiation), every model in finite
strains of the logarithmic strain (by default, as the Hencky points: its stress
conjugate to `½ ln C`, objective) or of the Green-Lagrange strain, trained with their
gradients written out, then integrated in place of a behaviour (`learned` in a
material) at a material point, by finite elements and on voxels; a law learned in
the axes of a crystal (its paths turned by the rotations of the cube) turned grain
by grain in polycrystals, the stress-free thermal strain of its material taken out;
a tool of the interface that learns a behaviour in the background and keeps its law;
every learned law exported as an MFront behaviour (its trained parameters and a C++
port of its model, in small or finite strains, its state as state variables), for
Abaqus, Cast3M, Code_Aster and AMITEX_FFTP, checked against morphoGen's own
integration to round-off.

### Trusting a learned law

The errors of the validation paths flatter a learned law: these paths chose the epoch
whose parameters are kept. `morphogen learn` holds two more sets of paths out of the
training, fractions of the paths of its section `data` (none by default;
`Dataset.partition` gives all the sets by name):

* `test` paths, which neither the training nor its early stopping see: their errors
  (`summary["test"]`) estimate those of new paths drawn in the same way;
* `calibration` paths, which give the conformal band of the stresses (`conformal_band`):
  the band `± q s_c` about each stress component `c` of the model, where `s_c` is the
  root mean square of that component over the training paths and `q` a quantile, over
  the calibration paths, of the largest gap of each path relative to these scales. A
  new path drawn like them lies within the band, at all its points and in all its
  components, with a probability of at least the `level` of the section `trust` (0.9 by
  default).

```python
from morphogen.learning import Domain, learn

steel = {"young": 200e3, "poisson": 0.3, "plasticity": {"yield": 200, "hardening": 10e3}}
config = {
    "material": steel,  # random strain walks of a material point
    "data": {"paths": 160, "validation": 0.15, "test": 0.15, "calibration": 0.2},
    "training": {"epochs": 200, "rotate": True},
    "trust": {"level": 0.9},
    "output": "steel.npz",
}
model, summary = learn(config)
print(summary["test"]["relative"])  # 24 paths that the training never saw
print(summary["band"]["halfwidths"])  # MPa, by component: every stress of 9 paths in 10
print(summary["band"]["coverage"])  # the share of the test paths within the band
print(summary["cost"]["break_even"])  # the new paths beyond which the model costs less
domain = Domain.from_dict(model.metadata["domain"])
print(domain.excess([[0.005, 0, 0, 0, 0, 0], [0.05, 0, 0, 0, 0, 0]]))  # zero inside
```

Here 80 paths train a recurrent network. The relative error of the test paths is 5.9 %,
that of the validation paths 5.3 %. The band at the level 0.9, from 32 calibration
paths, is ±213 to ±219 MPa on the normal stresses and ±63 to ±69 MPa on the shears, and
23 of the 24 test paths lie within it. The band bounds the largest gap of a path, three
to five times the root mean square of its gaps here. Its guarantee is marginal: it holds
on average over the draws of the calibration paths and of the new path, not for a given
path nor for a given set of calibration paths. It holds only for paths drawn like the
calibration paths, by the same random generator: a path of another kind (larger
strains, other components, a long cyclic history) has no guarantee at all. With fewer
than `level/(1 - level)` calibration paths (9 at 0.9, 19 at 0.95) the band is infinite,
and a warning says so. The [case study on published paths](case_learned_paths.md) shows what
this means: a law at 1 % on random walks errs by 8 % on cycles within the same strains, and its
band at 0.9 holds one cycle in twenty.

The model keeps the domain of its training strains (`model.metadata["domain"]`, read by
`Domain.from_dict`): the box of each strain component, and the ellipsoid of their mean
and covariance that reaches the farthest training strain (in the Mahalanobis distance).
With `rotate`, it is the domain of the strains turned by the rotations of the training:
all the rotations with `rotate: true`, the 24 of the cube with `rotate: cubic`.
`Domain.excess` says how far a strain lies outside: zero inside, 4.6 for the uniaxial
strain of 5 % above, whose volumetric strain is eight times the largest of the data.
The learned law of the model counts the points that it evaluates outside the domain (by
more than a thousandth of the width of the box or of the radius of the ellipsoid), on
the strain that its model sees: the mechanical strain, in the axes of its material. The
stresses of these points are extrapolated. By default the law warns once per
computation (a `DomainWarning`); `guard: raise` makes it an error, and `guard: off`
keeps it silent:

```yaml
materials:
  0: {young: 200000, poisson: 0.3, learned: {model: steel.npz, guard: raise}}
```

The guard counts every evaluation, the iterations of Newton's method included. It costs
a few per cent of the time of the model at a single point, and less than one per cent
over the points of a mesh or of a voxel image.

The summary also gives the cost of the model (`summary["cost"]`): `solve`, the seconds of
the solution of a path of the data (the time of the data divided by their number of
paths); `train`, the seconds of the training; `infer`, the seconds of the prediction of a
path by the model (all the paths at once, divided by their number). The model, its data
and its training included, costs less than solving `N` new paths when `N` passes the
break-even count `N* = (samples · solve + train)/(solve - infer)` (`break_even`), where
`samples` is the number of paths of the data. On one machine, a path of the material
point above took 3.7 ms to solve, the training 2.5 s and the prediction of a path 57 µs:
the model pays off beyond about 840 new paths. When solving the data takes far longer
than the training, and a path far longer to solve than to predict (a microstructure),
`N*` comes close to the number of paths of the data. `infer` times the model alone,
along given strain paths; a learned law in a solver calls its model at each iteration
of Newton's method, several times a step.

## Micromorphic continua

`morphogen.micromorphic` solves micromorphic media on tetrahedral meshes (quadratic
displacements, linear generalized degrees of freedom), in small or finite strains: the
microfoam model of nickel foams (Dillard, Forest & Ienny 2006: anisotropic compressible
plasticity in a micromorphic continuum, whose length removes the strain concentration of
holes as small as the cells; in finite strains the plasticity of the logarithmic strains
and the objective measures `χ⁻¹ F` and `χ⁻¹ Grad χ` of Forest & Sievert), a micromorphic
damage model (the implicit gradient model of Peerlings et al.) and micromorphic ductile
damage (von Mises elasto-(visco)plasticity whose damage follows the micromorphic
cumulated plastic strain), whose cracks are bands of damage independent of the mesh:

```python
from morphogen.micromorphic import (
    CHI,
    DamageProblem,
    DuctileProblem,
    Microfoam,
    MicrofoamProblem,
    MicromorphicDamage,
    MicromorphicDuctile,
)

# mesh: a tetrahedral mesh; bottom, held, top, supports: its nodes held and driven
foam = Microfoam.nickel_foam(length=0.1)  # Tables 2 and 3 of Dillard et al. (MPa, mm)
problem = MicrofoamProblem(mesh, foam)  # u (P2) and the microdeformation (P1)
result = problem.run([(bottom, 1, 0.0), (held, CHI["chi12"], 0.0), (top, 1, 0.1)], steps=10)
fields = problem.fields(result.values, result.state)  # strain, stress, p, chi
crushed = MicrofoamProblem(mesh, foam, kinematics="finite")  # fields: log strain, Cauchy, J

damage = MicromorphicDamage(young=1000.0, poisson=0.2, threshold=1e-3, length=0.08)
cracked = DamageProblem(mesh, damage, kinematics="finite").run(supports, steps=40)

steel = MicromorphicDuctile(
    young=200e3,
    poisson=0.3,
    yield_stress=400.0,
    hardening=1e3,
    voce=((200.0, 20.0),),
    length=0.1,
    onset=0.02,
    critical=0.1,
    triaxiality="rice_tracey",  # or johnson_cook, lemaitre, none
)
ductile = DuctileProblem(mesh, steel, kinematics="finite")
result = ductile.run(supports, steps=40)  # a predictor by the last tangent
ductile.damage(result.state), ductile.plastic_strain(result.state)
```

## From the command line

`morphogen homogenize` follows the paths of a sample (a geometry `.json`, a mesh
`.vtu`/`.mesh`, or an image for the FFT solver), with the behaviours of a materials file:

```bash
# a loading path with the plasticity of the materials (YAML), curves in curves/
morphogen homogenize composite.vtu --materials alloy.yaml --property stiffness \
    --path "tension: t=0,20,120 n=10,10 E11=0,0.02,0.02" --curves curves/
# the same in finite strains: the curves add the true strains LE and stresses TS
morphogen homogenize polycrystal.vtu --materials nickel.yaml --periodic --finite \
    --path "tension: t=0,100 n=40 E11=0.1" --curves curves/ --fields fields/
# on a voxel image: the FFT solver (fields as .vti)
morphogen homogenize composite.vti --materials alloy.yaml \
    --path "tension: t=0,20 n=10 E11=0,0.02" --curves curves/ --fields fields/
# the same on an NVIDIA GPU (CuPy, the extra [gpu])
morphogen homogenize composite.vti --materials alloy.yaml --device gpu \
    --path "tension: t=0,20 n=10 E11=0,0.02" --curves curves/
```

## Templates

`homogenization_viscoplastic` (tension, relaxation and unloading of a
particle-reinforced viscoplastic alloy), `homogenization_crystal_plasticity` (tension of
a polycrystal to 10 % in finite strains, Méric–Cailletaud crystal plasticity),
`homogenization_crystal_plasticity_fft` (the same on 24³ voxels of 20 grains, to 5 %,
FFT), `homogenization_dislocations` (slip by dislocations, at 298 K and 698 K, FFT), `homogenization_twinning` (the twins of a textured magnesium, pulled and
compressed), `homogenization_detwinning` (the same pulled and brought back: twins that
shear back, lattices that turn), `homogenization_cleavage` (a polycrystal of iron that
cleaves through its grains), `homogenization_crack_closure` (the same pushed back: its
crack closes), `homogenization_slip_cleavage` (a polycrystal that yields first: the slip
of its grains nucleates their cleavage), `homogenization_cleavage_band` (planes
regularized by their microdamage: a crack across a band of a given width, whatever the
grid), `homogenization_grain_fracture` (cohesive grain boundaries and cleavage planes:
cracks between the grains or through them), `homogenization_beremin` (the probability of
cleavage of a ferritic steel, by the Weibull stress of Beremin).
