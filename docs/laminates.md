# Composite laminates and pressure vessels

`morphogen.laminates` stacks plies through the thickness of a plate. The plies may be
unidirectional composites, fabrics, mats, 3D weaves, metal and ceramic plates or foams. The
package computes:
- the stiffness and the transverse shear of the laminate (the classical lamination theory);
- its stresses, and the failure of its plies one by one;
- its panels: buckling, vibrations, deflection;
- the plies and the stacking sequence that a genetic algorithm chooses under loads, strengths
  and rules of design.

It also designs filament-wound pressure vessels: the netting of their cylinder, their
geodesic isotensoid domes and the burst of their wall. The model `composite_laminate` makes
a laminate a microstructure of morphoGen. The formulas are in the
[theory notes](theory.md) (§229 to §231), the classes and functions in the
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
  length_unit: 0.001        # the box in millimetres
```

The model stacks the plies as slabs of their phases, one phase per kind of ply, each ply's
angle in the metadata of the realization. Its theory is that of the laminate: thickness, mass
per unit area, moduli, `A`, `B` and `D`, and the share of each phase. `morphogen template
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

## 7. Delamination

`morphogen.laminates.delamination` models the plies as solid-like shells (their nodes on
their faces, a stretch through their thickness) and opens cohesive interfaces between the
sublaminates where the laminate may delaminate ([theory notes](theory.md) §331, §332).
Units are any consistent ones; the tests of the paper are in N, mm and MPa:

```python
from morphogen.fracture import Bilinear, DissipationControl
from morphogen.laminates import delamination as dl
from morphogen.laminates.plies import Ply

peek = Ply.orthotropic("AS4/PEEK", E1=122.7e3, E2=10.1e3, G12=5.5e3, nu12=0.25,
                       thickness=1.56, density=1.6e-9, G23=3.7e3)
law = Bilinear(1e6, 80.0, 100.0, 0.969, 1.719, eta=2.284)  # K, T, S, G_Ic, G_IIc
test = dl.end_notched_flexure(peek, half_span=51.0, width=25.4, thickness=3.12,
                              precrack=39.3, law=law, size=0.5)
result = test.run(5.0, 25, control=DissipationControl(switch=1.0, step=2.0, max_step=10.0,
                                                      iterations=12, measure="nonlinear"))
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

## 8. What is checked

`tests/test_laminates.py` checks (and `tests/test_delamination.py`, the last item):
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
- **Panels:** Whitney's buckling against `4 pi^2 D / b^2` and against the Ritz panel (1 %).
- **The genetic algorithm:** against the enumeration of every stack.
- **Vessels:**
  - netting;
  - the dome: its height without an opening, `B(3/4, 1/2)/4`; Clairaut's relation;
    Laplace's equilibrium and its curvatures along the meridian (0.2 %); its volume and
    area against the integrals of its meridian;
  - the tank: its burst at the netting pressure, its matrix cracking first, glass heavier.
- **The model:** its theory and voxels, and its round trip.
- **Delamination** (`tests/test_delamination.py`): the 3D stiffness of a ply; the
  solid-like shell (its forces the derivatives of its energy, its tangent exact, no energy
  under a finite rigid motion); a thin strip free of locking; the levers and the exponent
  of Benzeggagh & Kenane against Camanho & Dávila's; the double cantilever beam against the
  corrected beam theory, under the secant and the nonlinear measures of the dissipation
  (the forces of the latter nothing on an elastic laminate); and, slow, the five tests of
  AS4/PEEK against those measured.
- **The World-Wide Failure Exercise:** its laminae against the table of the paper, its
  laminates (thicknesses, balance, symmetry, the quasi-isotropic one isotropic), its cases,
  the envelopes of a lamina at its strengths, the residual stresses of the cure, the
  scores of its ranking cases, and its 294 tests: their number, their planes, the rows
  that the paper mislabels, the ranking strengths against them.

## References

* Azzi, V. D., Tsai, S. W. (1965). Anisotropic strength of composites. *Exp. Mech.* 5,
  283–288.
* Cox, B. N., Flanagan, G. (1997). Handbook of analytical methods for textile composites.
  NASA CR-4750.
* Dávila, C. G., Camanho, P. P. (2003). Failure criteria for FRP laminates in plane stress.
  NASA/TM-2003-212663.
* Deb, K. (2000). An efficient constraint handling method for genetic algorithms. *Comput.
  Methods Appl. Mech. Eng.* 186, 311–338.
* Deshpande, V. S., Fleck, N. A. (2000). Isotropic constitutive models for metallic foams.
  *J. Mech. Phys. Solids* 48, 1253–1283.
* Gibson, L. J., Ashby, M. F. (1997). *Cellular Solids*, 2nd ed. Cambridge University Press.
* Halpin, J. C., Kardos, J. L. (1978). Strength of discontinuous reinforced composites: I.
  Fiber reinforced composites. *Polym. Eng. Sci.* 18, 496–504.
* Hashin, Z. (1980). Failure criteria for unidirectional fiber composites. *J. Appl. Mech.*
  47, 329–334.
* Ishikawa, T., Chou, T.-W. (1982). Stiffness and strength behaviour of woven fabric
  composites. *J. Mater. Sci.* 17, 3211–3220.
* Le Riche, R., Haftka, R. T. (1993). Optimization of laminate stacking sequence for
  buckling load maximization by genetic algorithm. *AIAA J.* 31, 951–956.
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
* Tsai, S. W., Pagano, N. J. (1968). Invariant properties of composite materials. In
  *Composite Materials Workshop*, Technomic, 233–253.
* Tsai, S. W., Wu, E. M. (1971). A general theory of strength for anisotropic materials.
  *J. Compos. Mater.* 5, 58–80.
* Vasiliev, V. V. (2009). *Composite Pressure Vessels: Analysis, Design, and
  Manufacturing*. Bull Ridge Publishing.
* Whitney, J. M. (1973). Shear correction factors for orthotropic laminates under static
  load. *J. Appl. Mech.* 40, 302–304.
* Whitney, J. M. (1987). *Structural Analysis of Laminated Anisotropic Plates*. Technomic.
