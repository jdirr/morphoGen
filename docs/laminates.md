# Composite laminates and pressure vessels

`morphogen.laminates` stacks plies through the thickness of a plate. The plies may be
unidirectional composites, fabrics, mats, 3D weaves, metal and ceramic plates or foams. The
package computes:
- the stiffness and the transverse shear of the laminate (the classical lamination theory);
- its stresses, and the failure of its plies one by one;
- its panels: buckling, vibrations, deflection;
- the stress around a hole and the strength that it leaves;
- the plies and the stacking sequence that a genetic algorithm chooses under loads, strengths
  and rules of design, or that integer programming proves the best;
- the stiffness that the cracks of its plies and their delaminations take, and the growth of
  these cracks under load and cycles.

It also designs filament-wound pressure vessels: the netting of their cylinder, their
geodesic isotensoid domes and the burst of their wall. The model `composite_laminate` makes
a laminate a microstructure of morphoGen. The formulas are in the
[theory notes](theory.md) (§229 to §231, §326, §341, §486), the classes and functions in the
[API reference](api.md).

Units are those of the [library of materials](library.md): Pa, m, kg/m³, 1/K; resultants in
N/m, moments in N.

## 1. Plies

```python
from morphogen.laminates import Laminate, Ply, catalog

glass = catalog("e_glass_my750")  # E-glass/MY750 of the World-Wide Failure Exercise
carbon = catalog("t700s_epoxy")  # T700S/epoxy of its data sheet, 60 % of fibres
glass.E1, glass.Xt  # 45.6e9 Pa, 1280e6 Pa
ply = Ply.from_constituents(
    "carbon_as4",
    "epoxy_3501_6",
    0.6,
    0.125e-3,  # stiffness
    strengths={"Xt": 1.9e9, "Xc": 1.4e9, "Yt": 50e6, "Yc": 200e6, "S": 80e6},
)  # strengths: those of your own tests
fabric = Ply.fabric(carbon, crimp=0.9, thickness=0.25e-3)
mat = Ply.nonwoven(ply)
plate = Ply.from_library("titanium_ti6al4v", 1e-3)
foam = Ply.foam("epoxy", 0.1, 10e-3)
```

A ply (`Ply`) is orthotropic in its axes: 1 along its fibres or its warp, 2 across them, 3
through its thickness. It holds:
- its constants `E1`, `E2`, `G12`, `nu12`, `G13`, `G23`;
- its density and its expansions;
- its strengths `Xt`, `Xc`, `Yt`, `Yc` and `S`;
- the failure criterion of its kind.

The kinds:

| Kind | From | Stiffness and strengths |
|---|---|---|
| `ud` | its constants, the catalog, or a fibre and a matrix of the library (`from_constituents`) | the composite cylinders of Hashin & Rosen; strengths given |
| `fabric` | a unidirectional ply (`fabric`) | the 0/90 mosaic of warp and weft, times the crimp; the strengths of the symmetric cross-ply when its fibres break |
| `nonwoven` | a unidirectional ply at the fibre fraction of the mat (`nonwoven`) | isotropic in its plane (Tsai & Pagano's invariants); the strengths of the quasi-isotropic laminate |
| `woven_3d` | tows and a matrix (`woven_3d`) | tows along the warp, the weft and the thickness averaged at uniform strain |
| `metal`, `ceramic`, `polymer` | the library (`from_library`) or constants (`isotropic`) | yield stress (von Mises); tensile and compressive strengths (Mohr–Coulomb) |
| `foam` | a solid of the library and a relative density (`foam`) | the scaling laws of Gibson & Ashby, open or closed cells; crushing (Deshpande & Fleck) |

The catalog (`catalog()`) gathers these plies:
- the four laminae of the World-Wide Failure Exercise (AS4/3501-6, T300/BSL914C,
  E-glass/LY556, E-glass/MY750), from the table of its paper (§6);
- T700S/epoxy, from Toray's data sheet;
- IM7/8552, from the characterization of NASA (Maurya et al. 2023), with its shear law
  (§7);
- their fabrics, a glass mat and a carbon 3D weave;
- Al 7075-T6, Ti-6Al-4V and S355 steel plates;
- alumina and silicon carbide tiles;
- two epoxy foams.

Each ply gives its source (`ply.source`), and the values that are estimates say so.

## 2. Laminates

```python
quasi = Laminate([(carbon, a) for a in (0, 45, -45, 90)], symmetric=True)
quasi.A, quasi.B, quasi.D  # the stiffness [[A, B], [B, D]]
quasi.membrane()  # Ex, Ey, Gxy, nuxy of the homogeneous plate
quasi.shear_stiffness  # F, the transverse shear (5/6 G h for one material)
r = quasi.response(N=(1e5, 0, 0), temperature=-120.0)  # strains, curvatures, stresses
first = quasi.first_ply_failure(N=(1e5, 0, 0))  # load factor, layer, mode
last = quasi.last_ply_failure(N=(1e5, 0, 0))  # the plies discounted one by one
quasi.buckling((0.5, 0.3), "SSSS", (-1e5, 0, 0)).values  # the panels of homogenized plates
```

A laminate stacks its plies from the bottom, each at an angle. A ply is given as a `Ply`,
its mapping, or the name of a ply of the catalog, and `symmetric` mirrors the plies given.
Its stiffness `stiffness()` has the form of the homogenized plates of
`morphogen.homogenization.plates`, so the rectangular panels of
`morphogen.homogenization.panels` take it with any edges, its coupling and its transverse
shear included. A change of temperature leaves residual stresses, which are not scaled by
the load factor.

`first_ply_failure` gives the smallest strength ratio of the plies at their bottoms, middles
and tops. The criteria are `max_stress`, `tsai_hill`, `tsai_wu`, `hashin`, `von_mises`,
`principal`, `mohr_coulomb` and `deshpande_fleck`, by default that of each ply's kind.
`last_ply_failure` discounts each failed ply (its matrix, or all its moduli) and loads the
laminate again until the plies left no longer carry the loads. With `held=True` its
curvatures are held at zero: the wall of a closed cylinder.

## 3. Choosing plies and stacking them

```python
from morphogen.laminates.optimize import (
    LaminateDesign,
    LoadCase,
    Option,
    Rules,
    enumerate_designs,
    optimize_laminate,
)

options = [
    Option(carbon, angles=(0.0, 90.0, (45.0, -45.0))),
    Option(glass, angles=(0.0, 90.0)),
    Option(catalog("epoxy_foam"), angles=(0.0,), position="inner"),
]
design = LaminateDesign(
    options,
    12,
    [LoadCase(N=(-2e5, -5e4, 0), factor=1.5)],
    objective="mass",
    panel=(0.5, 0.3),
    buckling_factor=1.0,
    rules=Rules(symmetric=True, max_contiguous=4),
)
result = optimize_laminate(design, population=60, generations=200, seed=0)
result.best.laminate.code(), result.best.objective, result.best.details
```

A design gives:
- the **options**: the plies, their angles (a pair `(45, -45)` puts both plies) and where
  they may lie (`outer`, `inner` or `any`);
- the **slots** of the stack: half of it for a symmetric laminate, from its outer face;
- the **load cases**, each with its safety factor and the first or last failure of the plies;
- the **objective**: mass, thickness, cost, buckling or strength, or a function of the
  laminate;
- the **constraints**: the strength of every load case, the buckling of a simply supported
  panel (Whitney's closed form, or `buckling="ritz"` for the panels above), minimum
  stiffnesses;
- the **rules**: symmetric and balanced stacks, at most so many plies of one angle in a row,
  a share of each angle, the angles of the outer plies, the numbers of plies.

The genetic algorithm (Le Riche & Haftka 1993) works on strings of genes, empty genes letting
the thickness vary. It picks parents by the rules of Deb (2000), so it needs no penalty
weights, and it crosses, mutates and swaps them, keeping the best. `enumerate_designs`
evaluates every stack of a small design. On the stacks of six slots of 0°, 90° and ±45°
plies that best resist buckling, the algorithm finds the optimum of the enumeration in a
third of its evaluations (`tests/test_laminates.py`).

```python
from morphogen.laminates.optimize import milp_laminate

buckling_design = LaminateDesign(
    [Option(carbon, angles=(0.0, 90.0, (45.0, -45.0)))],
    6,
    [LoadCase(N=(-175e3, -21.875e3, 0))],
    objective="buckling",
    panel=(0.508, 0.127),
    rules=Rules(symmetric=True, balanced=True, min_plies=24, max_plies=24),
)
proven = milp_laminate(buckling_design)
proven.best.laminate.code(), -proven.best.objective  # all ±45°, 3.14 times the load
proven.solver.status, proven.solver.bound, proven.solver.gap  # 'optimal', -3.1419, 0.0
```

`milp_laminate` proves the best stack by integer programming (Haftka & Walsh 1992;
Nagendra, Haftka & Gürdal 1992; theory notes, §341). A symmetric stack is a path of binary
variables from its mid-plane outwards, each laying an allele from a height, so that the
stiffness, the mass and Whitney's buckling are linear in them, and so are the rules. HiGHS
(`scipy.optimize.milp`) solves the program to a relative gap of 10⁻⁹, in units of its own:
the design may be in any consistent units (m and Pa, mm and MPa, in and psi). `proven.solver`
tells its status, its bound (no stack that meets the constraints does better) and the gap
between them, and the programs, cuts, nodes and modes it took. The stack above is proven in
one program, against the 1092 stacks of the enumeration.
- **Long panels.** Whitney's buckling (`whitney_buckling`, in the evaluation of every
  design) is the least over every number of half-waves. The program holds a row for each
  mode up to eight half-waves each way to start with; where an optimum buckles in a mode
  it lacks, under the buckling objective or a smallest load factor, that mode's row is
  added and the program solved again (`proven.solver.modes` counts them). On a panel of
  42.5 × 5 in of 0° and 90° plies under `Nx`, the first optimum, all 90°, buckles in 15
  half-waves at 61 % of what the first rows give it; three modes added, the program proves
  the optimum of the enumeration. The panels of Ritz (`Laminate.buckling`,
  `buckling="ritz"`) take as many polynomials along the length of a long panel as its
  half-waves, and those of each load case, need (theory notes, §132).
- **What is not linear** in the plies, the strength of the load cases, the moduli of the
  membrane or `buckling="ritz"`, is checked on each optimum: one that fails is cut off and
  the program solved again, at most `cuts` times. Where the failure does not depend on the
  order of the plies, as the first ply failure of a symmetric stack under resultants, every
  stack of the same plies is cut off with it. In the first design of this section
  (`design`), three stacks share the least mass, 3.35 kg/m²: 0/0, 0/90 and 90/0 of carbon on
  each face of the foam. One of them comes out; ±45° and 90/90, as light but too weak, are cut
  off where they come first.
- **An objective that is not linear** (a function, the strength, Ritz's buckling) takes
  every stack that meets the rules in turn: for small designs.
- **Single plies at +θ and −θ** have the same bending stiffness, so many stacks share the
  optimum of a buckling load and the tree of branch and bound grows quickly: 32 single
  plies of four angles take 2305 nodes, 64 plies in stacks of two (0₂, ±45°, 90₂) 17.
  `gap` and `time_limit` stop it sooner, the result then not proven.
- **Against the papers.** The optima that Haftka & Walsh (1991, the report of their paper
  of 1992) and Nagendra, Haftka & Gürdal (1992) print for their graphite-epoxy plates come
  out of `milp_laminate`, in their units (psi, in, lb/in): the 16-ply stacks of largest
  buckling load from `Ny/Nx` = 0.125 to 2.45, with the contiguity or a smallest `A11`, the
  fewest plies under a buckling load, and the 48-ply stacks of two plies. Two of their
  devices are not those of `milp_laminate`. Among the thinnest stacks, Haftka & Walsh keep
  the one of largest buckling load: a second program gives it, `objective="buckling"` at
  that number of plies. Nagendra et al. limit the strains of the plies (a maximum strain
  criterion) and maximize the load of failure by buckling or by strain, which
  `milp_laminate` does not: in the tests, each composition's strain limit is computed once
  (the strains of a symmetric stack under resultants depend on its numbers of plies alone)
  and the largest buckling load of its stacks proven by the program. The optima pass the
  stacks that Nagendra et al. print where the strain limits and the contiguity meet, those
  of their genetic algorithm too, by 0.03 % (theory notes, §341).

## 4. A hydrogen tank: the isotensoid vessel

`examples/isotensoid_tank.py` designs a tank of 700 bar for hydrogen. It is a cylinder of
radius 0.2 m and length 0.9 m between two domes with polar openings of 0.04 m, wound with
T700S/epoxy. Its burst pressure is 2.25 times its working pressure, 157.5 MPa.

```python
from morphogen.laminates.vessels import IsotensoidVessel

tank = IsotensoidVessel(0.2, 0.9, 0.04, 157.5e6, catalog("t700s_epoxy"))
tank.helical_angle  # 11.54°: geodesic on the cylinder, sin(alpha) = r0 / R
tank.netting  # helical 6.70 mm, hoop 12.59 mm (the fibres alone)
tank.helical_plies, tank.hoop_plies  # 46 and 84 plies of 0.15 mm
tank.dome.height, tank.volume()  # 116 mm; 134.7 L
tank.composite_mass()  # 35.0 kg on the cylinder, 7.0 kg on the domes
tank.burst()  # matrix cracks at 66.8 MPa, bursts at 157.6 MPa
```

![The meridian of the tank, the angle of its fibres and the thickness of its helical layers
along its dome](_static/isotensoid_tank.png)

1. **The domes.** A fibre wound without slipping follows a geodesic of the dome, whose
   angle obeys Clairaut's relation `r sin(alpha) = r0`. The fibres turn round at the polar
   opening and lie at 11.5° on the cylinder. The fibres crossing a parallel are conserved,
   so the helical layer thickens towards the opening. An isotensoid dome keeps its fibres at
   the same stress everywhere: its meridian solves `sin(psi) = rho sqrt(rho^2 - rho0^2) /
   sqrt(1 - rho0^2)`. It is flat at the opening, vertical at the cylinder, and convex.
2. **Netting.** The fibres alone carry the pressure. The helical layers take the axial
   resultant `pR/2`, and the hoop layers the rest of `pR`.
3. **The failure of the plies.** The matrix of the wall cracks at 66.8 MPa, just below the
   working pressure. This is why tanks of this type rely on a liner for tightness. The wall
   bursts at 157.6 MPa, where netting says (1.001 of the design, the plies rounded up), once
   every ply's matrix has failed.
4. **The plies chosen by the algorithm.** Given carbon and glass, helical and hoop, in
   layers of four plies, the algorithm finds the netting design, all carbon: 6 helical pairs
   and 21 hoop layers, 31.4 kg/m² against 31.0 kg/m² for plies of 0.15 mm.
5. **Glass.** Wound with E-glass/MY750, the tank needs 101 kg of composite against 42 kg.

At 70 MPa and 15 °C, hydrogen weighs 40.172 kg/m³ (NIST Chemistry WebBook), so the tank
holds 5.41 kg of hydrogen: 11.4 % of the mass of hydrogen and composite. Its liner, bosses
and the reinforcement of its domes are left out.

## 5. The model `composite_laminate`

```yaml
model:
  type: composite_laminate
  plies:
    - {ply: t700s_epoxy, angle: 0, count: 4}
    - {ply: t700s_epoxy, angle: 45}
    - {ply: t700s_epoxy, angle: -45}
    - {ply: {catalog: epoxy_foam, thickness: 0.005}}
  symmetric: true
  length_unit: 0.001        # the metres of a unit of the box, here millimetres
```

The model stacks the plies as slabs of their phases, one phase per kind of ply, each ply's
angle in the metadata of the realization. The thicknesses of the plies are in metres; without
`length_unit`, the box is in the unit of the domain (`domain.unit`), or in millimetres when
it has none. The theory of the model is that of the laminate: thickness, mass per unit area,
moduli, `A`, `B` and `D`, and the share of each phase. `morphogen template
composite_laminate` writes this configuration.

## 6. The World-Wide Failure Exercise

The World-Wide Failure Exercise set the theories of failure of laminates against one
another (Soden, Hinton & Kaddour 1998), then against tests of tubes under biaxial loads
(Hinton, Kaddour & Soden 2002). Its four laminae are in the catalog (`as4_3501_6`,
`t300_914c`, `e_glass_ly556`, `e_glass_my750`), and `morphogen.laminates.wwfe` holds its
six laminates, its fourteen cases, the strengths by which it ranked its theories, and every
test of its envelopes (Soden, Hinton & Kaddour 2002):

```python
from morphogen.laminates import wwfe

qi = wwfe.laminate("quasi_isotropic")  # (90/±45/0)s of AS4/3501-6, case 6
first = wwfe.envelope(qi, "sy-sx", 72, criterion="tsai_wu")  # rows (σy, σx), Pa
last = wwfe.envelope(qi, "sy-sx", 72, criterion="tsai_wu", stage="last")
# cured at 177 °C, tested at 20 °C: the residual stresses of the cure
cooled = wwfe.envelope(qi, "sy-sx", 72, criterion="tsai_wu", temperature=wwfe.cooling(6))
first[0, 1] / 1e6, last[0, 1] / 1e6  # σx alone: the first ply cracks at 227 MPa, the last at 658
scores = wwfe.scores("tsai_wu")  # the ranking cases of the exercise
every = wwfe.scores("tsai_wu", tests=wwfe.EXPERIMENTS)  # the 294 tests of its envelopes
```

`envelope` gives the stresses of the laminate at its first or its last ply failure, along
directions spread over a plane of stresses (`"sy-sx"`, `"sx-txy"` or `"sy-txy"`), by any
criterion of the library, with or without the residual stresses of the cure. `scores`
divides the strength that a criterion predicts by the measured one, in each of the 55
cases of strength by which the exercise ranked its theories:
- **The laminae** are predicted within a few per cent: their strengths are the data.
- **The laminates** under in-plane loads scatter on both sides of the tests.
- **The ±55° tubes** fail far above a linear theory. Their matrix softens without
  letting go, and their fibres turn towards the load; the theory discounts both plies at
  the first crack, so it keeps strength only along the netting ratio σy : σx = 2 : 1.

Tsai-Wu predicts 21 of the 46 final failures within 10 % and 38 within 50 %. The
theories of the exercise place 14 to 24 and 29 to 42; the best of them follow the matrix of
the ±55° tubes as it softens. Nine of those 46 are strengths of the laminae, which every
criterion meets.

`EXPERIMENTS` holds the tests themselves: 265 final failures, the leakage of 22 unlined
tubes and 7 changes of slope, each with its table and row in the paper. Tsai-Wu places
28 % of the final failures within 10 % and 85 % within 50 %. The tests repeated at the same
ratio of stresses scatter about as much as the narrower band: 78 % of them lie within 10 %
of the mean of their repeats (theory notes, §237).

![The envelopes of the first and the last ply failure by Tsai-Wu against the tests of the
exercise, final failures filled, initial failures and leakages hollow: a lamina of
E-glass/MY750, (90/±30)s, the quasi-isotropic laminate and the ±55°
tubes](_static/wwfe_envelopes.png)

## 7. Compressive strength by kinking

The compressive strength of a unidirectional ply is set by its fibres kinking, from the
misalignment of their bands under the shear of the matrix. `morphogen.laminates.kinking`
gives it from the law of that misalignment:
- measured: a fibre orientation of an image, its angles;
- a model's: a law of `orientations`;
- a normal law;
- one angle.

```python
from morphogen.laminates import catalog
from morphogen.laminates.kinking import ShearLaw, im7_8552_shear_curves, kinking_strength, peak

ply = catalog("im7_8552")
law = ply.extra["shear_law"]  # Ramberg & Osgood's law of its shear tests
r = kinking_strength(ply, None, {"type": "normal", "mean": 0.0, "sd": 1.0})
r.strength / 1e6, r.strain  # 1716 MPa at 1.57 % strain, its fibres softening
peak(law, 1.0)[0] / 1e6  # all the fibres at 1 degree: 1951 MPa
designed = r.ply(ply)  # the ply with this strength as its Xc

gamma, tau = im7_8552_shear_curves()["IM7S12-1"]  # one test of the report
one = ShearLaw.fit(gamma, tau)  # its own law
kinking_strength(ply, one, 1.0).strength / 1e6
# a law as the papers write it, gamma = tau / G + K (tau / tau_ref)^n (MPa)
t700 = ShearLaw.from_coefficient(4000.0, 0.0008, 34.0, 7.0)  # Ueda et al. 2021, Fig. 7
peak(t700, 1.0)[0]  # 1337 MPa, their Table 1: 1340
```

A `FibreOrientation` measured in a scan ([measures](measures.md#the-orientation-of-fibres))
is a law too: `kinking_strength(ply, None, orientation)` takes the angles of its voxels.

**Each angle.** The fibres of one angle `φ` kink at the peak of `τ / (φ + γ(τ))`, the shear
`τ` of the band against its rotation `γ`. This is Budiansky & Fleck's closed form for
Ramberg & Osgood's law (`peak`). Along the path, the ply turned by `φ + γ` gives the strain,
its shear at its secant modulus (Ichihara et al. 2026; `modulus="tangent"` for Ueda et
al. 2023's), its fibres softening in compression by the ply's `softening` (Keryvin &
Marchandise 2024; Murphey et al. 2015 for IM7). Where the strain turns back, the ply jumps
to the branch where it rises again. `peak` also takes a band inclined to the fibres
(Budiansky & Fleck's `β`).

**The law.** The curves of the angles, in bins of 0.01°, are summed at equal strains,
weighted by their probabilities (Ueda et al. 2023; Ichihara et al. 2026). The strength is
the peak of that sum. A spread law is weaker than its RMS angle predicts when the spread is
narrow, and stronger when it is wide. For IM7/8552 and a normal law of standard deviation
0.5°, 1°, 2° and 3°, the strengths are 2124, 1716, 1408 and 1237 MPa. All the fibres at
those angles would give 2600, 1951, 1348 and 1050 MPa. `gauge` gives the strains that a
strain gauge longer than the kink band records.

The functions reproduce the published values: Ueda et al. (2021, Table 1) within 0.7 %,
Ichihara et al. (2026, Table 2) to the digit, Ueda et al. (2023) within 0.2 % with their
tangent modulus. The theory notes (§326) list the two slips of Ueda et al. (2021) that this
reproduction found.

The catalog's IM7/8552 holds the moduli and strengths of NASA's report, but no `Xc`: its
axial compression specimens crushed at their ends. Its shear law is fitted to the report's
three V-notched beam curves, which morphoGen ships (`im7_8552_shear_curves`): `G` 4.49 GPa
(the report's), `τ_y` 82.2 MPa, `n` 6.28 (theory notes, §326). Its fibres soften by 11.5,
from Murphey et al.'s measurement on IM7/8552.

## 8. Delamination

`morphogen.laminates.delamination` models the plies as solid-like shells (their nodes on
their faces, a stretch through their thickness) and opens cohesive interfaces between the
sublaminates where the laminate may delaminate ([theory notes](theory.md) §331, §332).
Units are any consistent ones; the tests of the paper are in N, mm and MPa:

```python
from morphogen.fracture import Bilinear, DissipationControl
from morphogen.laminates import delamination as dl
from morphogen.laminates.plies import Ply

peek = Ply.orthotropic(
    "AS4/PEEK",
    E1=122.7e3,
    E2=10.1e3,
    G12=5.5e3,
    nu12=0.25,
    thickness=1.56,
    density=1.6e-9,
    G23=3.7e3,
)
law = Bilinear(1e6, 80.0, 100.0, 0.969, 1.719, eta=2.284)  # K, T, S, G_Ic, G_IIc
test = dl.end_notched_flexure(
    peek, half_span=51.0, width=25.4, thickness=3.12, precrack=39.3, law=law, size=0.5
)
result = test.run(
    5.0,
    25,
    control=DissipationControl(
        switch=1.0, step=2.0, max_step=10.0, iterations=12, measure="nonlinear"
    ),
)
result.peak, result.force, result.displacement, result.crack
```

The dissipation is measured as Verhoosel, Remmers & Gutiérrez (2009), `measure="nonlinear"`:
by the forces of the damaging points of the interfaces alone, so that the large rotations
of the arms dissipate nothing ([theory notes](theory.md) §333); the secant measure
(`"secant"`, by default) sees an area there, and refuses steps of the mixed-mode bending.

`double_cantilever_beam` and `mixed_mode_bending` (with its `lever`; `mmb_lever` gives the
lever of a ratio of the modes) build the other tests; `dcb_force`, `enf_force`,
`mmb_rates` and `bk_toughness` are their closed forms. A `LaminatePlate` takes any stack,
`(ply, angle)` from the bottom up, the interfaces that may delaminate (`delaminations`, by
the number of plies under them) and where they are bonded; `fracture.control.follow_path`
loads it by prescribed displacements and forces. `morphogen.validation.delamination`
predicts the tests of AS4/PEEK and T300/977-2 of Camanho & Dávila (2002).

## 9. Cracked plies

Plies across the load crack long before a laminate breaks, and delaminate from their cracks.
`morphogen.laminates.cracking` takes their stiffness out by the density of the cracks and the
share of the interfaces that is open, where the ply discount takes the whole ply out at once
([theory notes](theory.md) §368). The laminate is symmetric, under membrane loads; its *blocks*
are the runs of plies at the same angle, numbered from the face (`-1`: the middle one):

```python
from morphogen.laminates import Laminate
from morphogen.laminates.cracking import CrackedLaminate, CrackGrowth, fit_growth

hts = Ply.orthotropic(
    "F6376C-HTS",
    E1=142.0e3,
    E2=9.1e3,
    G12=5.2e3,
    G23=3.5e3,
    nu12=0.27,
    thickness=0.125,
    density=1.6e-9,
)
cross_ply = Laminate([(hts, 0.0)] * 2 + [(hts, 90.0)] * 4, symmetric=True)
cracked = CrackedLaminate(cross_ply, {-1: 0.4}, {-1: 0.2})  # 0.4 cracks per mm, 20 % open
stiffness_left = cracked.membrane()["Ex"] / cross_ply.membrane()["Ex"]
cracked.release_rate(-1, [760.0, 0.0, 0.0])  # of new cracks between them, in kJ/m²
```

This laminate keeps 93.8 % of its modulus. The growth of the cracks follows a toughness under a
load that rises, and a law of Paris on the energy they release under cycles, `dρ/dn = A ΔG^α`
(§369). Its constants are fitted to counts of cracks, at two levels of load at least:

```python
growth = CrackGrowth(cross_ply)
growth.under_load([900.0, 0.0, 0.0], toughness=0.5)  # cracks per mm
law = {"ratio": 0.1, "coefficient": 7.5e-4, "exponent": 5.7}
rho = growth.under_cycles([1e4, 1e5], [760.0, 0.0, 0.0], **law)
growth.modulus(rho)  # over that of the sound laminate, along its fatigue life

counts = {"growth": growth, "ratio": 0.1, "cycles": [5e3, 2e4, 5e4]}
fit = fit_growth(
    [
        {**counts, "N": [760.0, 0.0, 0.0], "density": [0.10, 0.24, 0.30]},
        {**counts, "N": [680.0, 0.0, 0.0], "density": [0.03, 0.10, 0.20]},
    ]
)
fit.coefficient, fit.exponent, fit.rms
```

`morphogen.validation.ply_cracking` sets both against 26 coupons of TU Delft and one of NASA.
Without delamination the modulus is found, nothing fitted, within 0.5 to 1.5 points while the
cracks multiply; with it, most coupons lie between the laminate with its cracks alone and the
one delaminated throughout as on its edges. The law of growth carries from one load to another,
better where the 90° block is thick than where it is thin, but **not from one thickness of the
block to another**: fit it on the laminate that it is to describe.

## 10. Holes

`morphogen.laminates.holes` gives the stresses around a round or elliptic hole in closed form, for any
laminate and any load in its plane, and the strength that the hole leaves:

```python
from morphogen.laminates import Laminate, catalog
from morphogen.laminates.holes import HoledPlate, characteristic_distance

ply = catalog("as4_3501_6")
quasi = Laminate([(ply, a) for a in (0, 45, -45, 90)], symmetric=True)
hole = HoledPlate(quasi, 6e-3)
print(hole.concentration())  # the largest stress along the edge over the load, and its angle

# a test: with this hole in a strip 36 mm wide, 55 % of the strength of the plain laminate is left
d0 = characteristic_distance(quasi, 6e-3, 0.55, width=36e-3)
for diameter in (2e-3, 6e-3, 20e-3):
    print(diameter, HoledPlate(quasi, diameter).strength(1.0, d0))
print(hole.ply_failure((1e5, 0, 0), d0))
```

The concentration is 3 at 90° from the load, as in a metal. The test gives a distance `d0` of 0.99 mm, and the
strength left in a wide plate is then 82, 57 and 41 % for holes of 2, 6 and 20 mm: a small hole weakens a
laminate less than a large one, although their concentrations are equal. `strength` follows Whitney and Nuismer, with the stress at
a distance (`point`) or its mean over one (`average`); `ply_failure` looks around the hole for the first
ply that fails, under any load; `resultants` gives the field anywhere.

The peak moves with the plies: 7 times the load for unidirectional plies along it, 3.1 for plies at ±45°, 36° away
from the ligament. The factor of a finite width (`width`) is good to 3 % where the concentration is 3 or more,
but 9 to 13 % too mild for plies at ±45° with holes larger than a quarter of the width: use the shells of
[`morphogen.lattices.cores`](lattices.md#13-cores-of-thin-walls) there.

## 11. What is checked

`tests/test_laminates.py` checks (and the files named at the last items):
- **Plies:** the stiffness of a ply and its turns, and the invariants of Tsai & Pagano as the
  means of `Qbar` over the angles.
- **Laminates:**
  - a homogeneous plate: `A`, `D` and `5/6 G h` exactly;
  - the quasi-isotropic laminate `h [[U1, U4, 0], [U4, U1, 0], [0, 0, U5]]`;
  - the coupling of `[0/90]`;
  - the shear stiffness of a sandwich against sandwich theory (0.2 %);
  - thermal strains and self-balanced residual stresses.
- **Failure:**
  - every criterion at the uniaxial strengths;
  - the strength ratios against the criteria, residual stresses added;
  - the cross-ply `[0/90]s`, its 90° plies cracking at the exact strain and breaking at
    `Xt/2`.
- **Kinds of plies:** fabrics, mats, 3D weaves and foams against their laws.
- **Panels:** Whitney's buckling against `4 pi^2 D / b^2`, against every mode up to 100
  half-waves each way on long and wide panels (`a/b` up to 10, `b/a` 5 and 10, under
  compressions and transverse tensions; within 1e-12), and against the Ritz panel (1 %).
- **The genetic algorithm:** against the enumeration of every stack; on a long panel, its
  evaluation of the 256 stacks of a design against Whitney's load factor over 100
  half-waves each way, and its optimum.
- **The integer program:** the stack of six slots proven; on seven designs small enough to
  enumerate (buckling, the least mass under buckling, with and without the rules of
  contiguity and shares, unsymmetric, of two thicknesses, with positions and outer angles),
  the optimum of the enumeration, and its stack where it is unique; the strength checked on
  each optimum, at the first and the last ply failure, against the enumeration; objectives
  that are not linear; two designs too large to enumerate, proven above the genetic
  algorithm, their rules counted on the laminate, and no better stack one swap away; the
  optima that Haftka & Walsh (1991) print (their Figs. 2 to 5) and Nagendra et al. (1992)
  print (their Table 1), against the enumeration of the 3¹² stacks of the latter; on long
  panels of 0° and 90° plies (`a/b` = 8 and 8.5), the largest buckling load and the fewest
  plies under a buckling load against the enumeration of every stack, the modes added.
- **Vessels:**
  - netting;
  - the dome: its height without an opening, `B(3/4, 1/2)/4`; Clairaut's relation;
    Laplace's equilibrium and its curvatures along the meridian (0.2 %); its volume and
    area against the integrals of its meridian;
  - the tank: its burst at the netting pressure, its matrix cracking first, glass heavier.
- **The model:** its theory and voxels, and its round trip.
- **Kinking** (`tests/test_kinking.py`): Budiansky & Fleck's peak against the largest
  stress found by brute force, its limits (Budiansky's elastic-plastic matrix and Argon's
  rigid one), the strength of one angle equal to its peak, the laws of angles, the shear
  law and its fit, IM7/8552's curves against the report's peaks and its law refitted.
- **Delamination** (`tests/test_delamination.py`): the 3D stiffness of a ply; the
  solid-like shell (its forces the derivatives of its energy, its tangent exact, no energy
  under a finite rigid motion); a thin strip free of locking; the levers and the exponent
  of Benzeggagh & Kenane against Camanho & Dávila's; the double cantilever beam against the
  corrected beam theory, under the secant and the nonlinear measures of the dissipation
  (the forces of the latter nothing on an elastic laminate); and, slow, the five tests of
  AS4/PEEK against those measured.
- **Cracked plies** (`tests/test_cracking.py`): homogeneous plates sheared along their cracks
  against their exact modulus (elliptic integrals); the opening of an isolated crack against its
  stress intensity; a laminate whose plies couple opening and sliding against scikit-fem's
  elements; the turn of the laminate; many cracks and open interfaces against the ply that bears
  its fibres alone; the energy against the difference of the compliances; the growth against the
  equation marched in time. `tests/test_ply_cracking.py`: the coupons of TU Delft (fetched;
  skipped without the network) and of NASA.
- **Holes** (`tests/test_laminate_holes.py`): Kirsch's field, ellipses, shear; the concentration of
  orthotropic laminates; no force on the edge of the hole and the balance of the sections beside it, in any laminate;
  the closed forms of Whitney and Nuismer; Howland's strips; and in `tests/test_lattice_cores.py`, shell
  elements.
- **The World-Wide Failure Exercise:** its laminae against the table of the paper, its
  laminates (thicknesses, balance, symmetry, the quasi-isotropic one isotropic), its cases,
  the envelopes of a lamina at its strengths, the residual stresses of the cure, the
  scores of its ranking cases, and its 294 tests: their number, their planes, the rows
  that the paper mislabels, the ranking strengths against them.

## References

* Argon, A. S. (1972). Fracture of composites. In *Treatise on Materials Science and
  Technology*, vol. 1, Academic Press, New York, 79–114.
* Azzi, V. D., Tsai, S. W. (1965). Anisotropic strength of composites. *Exp. Mech.* 5,
  283–288.
* Budiansky, B. (1983). Micromechanics. *Comput. Struct.* 16, 3–12.
* Budiansky, B., Fleck, N. A. (1993). Compressive failure of fibre composites. *J. Mech.
  Phys. Solids* 41, 183–211.
* Chiachío, J., Chiachío, M., Saxena, A., Sankararaman, S., Rus, G., Goebel, K. (2014).
  Bayesian model selection and parameter estimation for fatigue damage progression models in
  composites. *Int. J. Fatigue* 70, 361–373.
* Cox, B. N., Flanagan, G. (1997). Handbook of analytical methods for textile composites.
  NASA CR-4750.
* Dávila, C. G., Camanho, P. P. (2003). Failure criteria for FRP laminates in plane stress.
  NASA/TM-2003-212663.
* Deb, K. (2000). An efficient constraint handling method for genetic algorithms. *Comput.
  Methods Appl. Mech. Eng.* 186, 311–338.
* Deshpande, V. S., Fleck, N. A. (2000). Isotropic constitutive models for metallic foams.
  *J. Mech. Phys. Solids* 48, 1253–1283.
* Gibson, L. J., Ashby, M. F. (1997). *Cellular Solids*, 2nd ed. Cambridge University Press.
* Haftka, R. T., Walsh, J. L. (1992). Stacking-sequence optimization for buckling of
  laminated plates by integer programming. *AIAA J.* 30, 814–819.
* Haftka, R. T., Walsh, J. L. (1991). Stacking-sequence optimization for buckling of
  laminated plates by integer programming. NASA TM-104033, NASA Langley Research Center,
  Hampton (AIAA Paper 91-0970).
* Halpin, J. C., Kardos, J. L. (1978). Strength of discontinuous reinforced composites: I.
  Fiber reinforced composites. *Polym. Eng. Sci.* 18, 496–504.
* Hashin, Z. (1980). Failure criteria for unidirectional fiber composites. *J. Appl. Mech.*
  47, 329–334.
* Huangfu, Q., Hall, J. A. J. (2018). Parallelizing the dual revised simplex method. *Math.
  Program. Comput.* 10, 119–142.
* Ichihara, N., Ueda, M., Ogihara, S., Pinho, S. T., Pimenta, S. (2026). Estimation of
  axial compressive strength of unidirectional carbon fiber-reinforced plastics using
  deviation angles. *Compos. Part A* 210, 110136.
* Ishikawa, T., Chou, T.-W. (1982). Stiffness and strength behaviour of woven fabric
  composites. *J. Mater. Sci.* 17, 3211–3220.
* Keryvin, V., Marchandise, A., Mechin, P.-Y., Grandidier, J.-C. (2020). Determination of
  the longitudinal non linear elastic behaviour and compressive strength of a CFRP ply by
  bending tests on laminates. *Compos. Part B* 187, 107863.
* Keryvin, V., Marchandise, A. (2024). The non-linear elasticity of unidirectional
  continuous carbon fibre-reinforced composites and of carbon fibres. *Materials* 17, 34.
* Le Riche, R., Haftka, R. T. (1993). Optimization of laminate stacking sequence for
  buckling load maximization by genetic algorithm. *AIAA J.* 31, 951–956.
* Li, X., Benedictus, R., Zarouchas, D. (2022). Early fatigue damage accumulation of CFRP
  cross-ply laminates considering size and stress level effects. *Int. J. Fatigue* 159,
  106811.
* Maurya, A., Tanneru, S. P., Rajan, S., Pereira, J. M. (2023). Experimental tests to
  characterize the behavior and properties of IM7-8552 composite. NASA/TM-20230001560.
* Murphey, T. W., Peterson, M. E., Grigoriev, M. M. (2015). Large strain four-point bending
  of thin unidirectional composites. *J. Spacecr. Rockets* 52, 882–895.
* Nagendra, S., Haftka, R. T., Gürdal, Z. (1992). Stacking sequence optimization of simply
  supported laminates with stability and strain constraints. *AIAA J.* 30, 2132–2137.
* Pinho, S. T., Dávila, C. G., Camanho, P. P., Iannucci, L., Robinson, P. (2005). Failure
  models and criteria for FRP under in-plane or three-dimensional stress states including
  shear non-linearity. NASA/TM-2005-213530.
* Hinton, M. J., Kaddour, A. S., Soden, P. D. (2002). A comparison of the predictive
  capabilities of current failure theories for composite laminates, judged against
  experimental evidence. *Compos. Sci. Technol.* 62, 1725–1797.
* Soden, P. D., Hinton, M. J., Kaddour, A. S. (1998). Lamina properties, lay-up
  configurations and loading conditions for a range of fibre-reinforced composite
  laminates. *Compos. Sci. Technol.* 58, 1011–1022.
* Soden, P. D., Hinton, M. J., Kaddour, A. S. (2002). Biaxial test results for strength
  and deformation of a range of E-glass and carbon fibre reinforced composite laminates:
  failure exercise benchmark data. *Compos. Sci. Technol.* 62, 1489–1514.
* Ramberg, W., Osgood, W. R. (1943). Description of stress-strain curves by three
  parameters. NACA Technical Note 902.
* Ueda, M., Tasaki, Y., Kawamura, C., Nishida, K., Honda, M., Hattori, K., Miyanaga,
  T., Sugiyama, T. (2021). Estimation of axial compressive strength of unidirectional
  carbon fiber reinforced plastic considering local fiber kinking. *Compos. Part C* 6,
  100180.
* Ueda, M., Suzuki, Y., Pinho, S. T. (2023). Estimation of axial compressive strength of
  unidirectional carbon fiber-reinforced plastic considering the variability of fiber
  misalignment. *Compos. Part A* 175, 107821.
* Tsai, S. W., Pagano, N. J. (1968). Invariant properties of composite materials. In
  *Composite Materials Workshop*, Technomic, 233–253.
* Tsai, S. W., Wu, E. M. (1971). A general theory of strength for anisotropic materials.
  *J. Compos. Mater.* 5, 58–80.
* Vasiliev, V. V. (2009). *Composite Pressure Vessels: Analysis, Design, and
  Manufacturing*. Bull Ridge Publishing.
* Whitney, J. M. (1973). Shear correction factors for orthotropic laminates under static
  load. *J. Appl. Mech.* 40, 302–304.
* Whitney, J. M. (1987). *Structural Analysis of Laminated Anisotropic Plates*. Technomic.
