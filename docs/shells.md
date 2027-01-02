# Panels and shells

A plate whose cell changes from point to point — a sandwich whose core is denser where
it carries more, a lattice graded across a panel — or a laminate whose fibres are steered
along curved paths and whose tows thicken where they are sheared, has a stiffness that
varies over the panel. Under a load, the forces it carries then vary too, even when the
load is uniform: the stiffer regions take more, and its buckling depends on that
distribution. `morphogen.shells` computes such panels by the method of Ritz — sums of
Legendre polynomials over the whole panel, far fewer unknowns than finite elements — and
goes on to layered shells in three dimensions, curved and of variable thickness, through
finite rotations, after Oliveri and Weaver (2027). The theory is in the theory notes,
§233 to §236.

* A **panel** (`Panel`) is a rectangle of a plate whose stiffness `[[A, B], [B, D]]` and
  transverse shear are a field over it: the homogenized plates of a graded architecture
  interpolated in its parameter (`GradedPlate`), plies of variable angle and thickness
  by the classical theory of laminates (`LaminatePlate`), any function (`FunctionPlate`).
  Its state before buckling, its buckling, its vibrations and its path of large
  deflection (von Kármán) follow.
* A **shell** (`Shell`) is a stack of layers on a reference surface (a plane, a cylinder,
  a ring, a Bézier or NURBS patch), each layer of its material, angle and thickness
  varying over the surface; its displacement has its own orders through the thickness
  for each component (the kinematics of the first order, the third, or of three
  dimensions), its strains are those of Green and Lagrange, its supports are springs.

## Plates that vary over a panel

A graded sandwich: its core of a foam whose relative density varies across the panel,
the stiffness of the foam that of Gibson and Ashby (`E ρ²`). The plates of three
densities come from the cell of the sandwich (`plate_stiffness`, with the transverse
shear); the field interpolates them where the density takes its value (monotone cubic):

```python
import numpy as np

from morphogen.homogenization import Material, plate_cell, plate_stiffness
from morphogen.mesh.triangles import rectangle_mesh
from morphogen.shells.fields import GradedPlate
from morphogen.shells.panel import Panel

plane = rectangle_mesh(shape=(2, 2), order=2)
cell = plate_cell(plane, [0.0, 0.5, 10.5, 11.0], phases=[1, 0, 1])  # skins 0.5 mm, core 10 mm
skin = Material(young=70e3, poisson=0.33)  # aluminium (MPa)
densities = [0.05, 0.1, 0.2]
plates = [plate_stiffness(cell, {0: Material(young=70e3 * d**2, poisson=1 / 3), 1: skin},
                          shear=True) for d in densities]  # fmt: skip
graded = GradedPlate(densities, plates, lambda x, y: 0.05 + 0.15 * np.abs(y / 125.0 - 1.0))
uniform = GradedPlate(densities, plates, 0.125)  # the same mass of foam, uniform
```

A panel of it, 400 × 250 mm, simply supported, its short edges brought together
(`shortening`; the long edges free in the plane). Its state before buckling carries a
compression that follows the stiffness across the panel: graded, the denser edges take
more of it and the middle less; yet it buckles a little earlier than the uniform panel
of the same foam, its middle, where it bends most, the softest in shear:

```python
for plate in (graded, uniform):
    panel = Panel(plate, (400.0, 250.0), "SSSS", "DFDF", order=10)
    buckling = panel.buckling(shortening=(1.0, 0.0))  # mm of shortening per unit factor
    n = buckling.prebuckling.resultants([200.0, 200.0], [10.0, 125.0])["N"][:, 0]
    print(round(buckling.factors[0], 3), np.round(n, 1))
# 5.988 [-236.8 -179.4]: graded, the edges carry more (N/mm)
# 6.179 [-202.2 -202.2]: uniform
```

Its edges out of the plane (`edges`) are simply supported (`S`), clamped (`C`) or free
(`F`); in the plane (`inplane`), each is

| Letter | The edge in its plane |
|---|---|
| `F` | free |
| `N` | its normal displacement held |
| `T` | its tangential displacement held |
| `H` | held |
| `S` | kept straight, free to move as a whole (an unknown more) |
| `D` | displaced: its normal displacement prescribed by the shortening |
| `L` | displaced, its tangential displacement held |

The loads (`Loads`, or their entries as keywords) are all proportional to the load
factor: the `shortening` along `x` and `y` of the displaced edges, uniform membrane
`resultants` along the free edges, changes of `temperature` and of `content` (the
resultants of the plate held flat, which vary with it), a `pressure` (a number or a
function of the points) and point `forces`. `static` gives the linear state (its fields
and resultants at any point), `buckling` the factors of `(K + λ K_G) φ = 0` with the
geometric stiffness of that state, `frequencies` the natural frequencies, loaded or not.
`order` gives the Legendre polynomials along each edge (one number, or a pair along `x` and
`y`); by default as many as the half-waves of the modes of the plate, of its loads and of the
modes asked need, ten on a square panel and more along a long one, under a compression with
a tension across it or for higher modes (theory notes, §132 and §233).

## Steered and sheared plies

A ply laid by continuous tow shearing steers its fibres by shearing its tows, which
thicken as `t0 / cos θ`; cured on a flat tool, the laminate is flat on one face and
thicker where it is sheared. `linear_angle` is the path of Gürdal and Olmedo, the angle
varying linearly with the distance from a line, `sheared_thickness` the thickness of
the sheared tows, and a laminate described about its bottom face couples membrane and
bending where it thickens. Panel A of Oliveri and Weaver, `[0 ± ⟨45|0⟩]s`, 1 m square,
its nominal thickness a hundredth of it, clamped and shortened:

```python
from morphogen.shells.fields import LaminatePlate
from morphogen.shells.materials import Layer, Orthotropic
from morphogen.shells.paths import linear_angle, sheared_thickness

ply = Orthotropic(150e3, 8.8e3, 8.8e3, 4.8e3, 4.0e3, 4.0e3, 0.35, 0.35, 0.35)  # MPa
middle = (500.0, 500.0)
plus = linear_angle(45.0, 0.0, length=1000.0, origin=middle)  # 45° in the middle, 0° at the edges
minus = linear_angle(45.0, 0.0, length=1000.0, origin=middle, sign=-1)
thick = sheared_thickness(2.5, plus)  # 2.5 mm unsheared, 3.54 mm in the middle
stack = [Layer(ply, thick, plus), Layer(ply, thick, minus), Layer(ply, thick, minus),
         Layer(ply, thick, plus)]  # fmt: skip
panel = Panel(LaminatePlate(stack, reference="bottom"), (1000.0, 1000.0), "CCCC", "LNLN", order=14)
print(round(panel.buckling(shortening=(2.0, 0.0), modes=1).factors[0], 3))  # 0.238 mm each edge
```

The paper gives 0.239 mm (its Ritz element and the differential quadrature of Groh and
Weaver 2014), 0.238 mm with 3D finite elements. `morphogen.shells.cases` builds the four
panels of its Table 3 (`rts_panel`, `rts_shell`) with their reference values (`TABLE3`).

## Large deflections

`path` follows the panel past its buckling: the membrane strains of von Kármán, an
initial deflection that breaks the symmetry of a perfect panel (`imperfection`: an
amplitude of its first buckling mode, a function, or coefficients), and the arc-length
method, which goes on through limit points and snap-backs where load or displacement
control would stop. A square plate simply supported and kept straight on its four edges,
shortened to 1.5 times its buckling:

```python
from morphogen.shells.fields import FunctionPlate


def steel(x, y, h=1.0, e=210e3, nu=0.3):
    a = e * h / (1 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    t = np.zeros((np.size(x), 6, 6))
    t[:, :3, :3], t[:, 3:, 3:] = a, a * h**2 / 12
    return {"tensor": t}


square = Panel(FunctionPlate(steel), (100.0, 100.0), "SSSS", "DSDS", shear=False, order=8)
critical = square.buckling(shortening=(1.0, 0.0)).factors[0]
path = square.path(shortening=(1.0, 0.0), until=1.5 * critical, increment=0.2 * critical,
                   imperfection=0.001)  # fmt: skip
print(round(path.force[-1, 0] / path.force[1, 0] * path.factors[1] / critical, 3))  # 1.247
```

Past the bifurcation the force grows half as fast as before it: `P / P_cr = (1 + Δ /
Δ_cr) / 2`, Marguerre's solution (1.25 at 1.5 times the critical shortening), and the
deflection at the centre his `sqrt(8 (σ - σ_cr) / E) a / π`.

## Shells in three dimensions

A shell is its reference surface (`morphogen.shells.surfaces`: `Plane`, `Cylinder`,
`Annulus`, `Nurbs` and `bezier`, `Mapped`), its layers from the bottom up and the orders
of its displacement, one row per component (along the surface, across it, along its
normal) and one column per parameter (`ξ1`, `ξ2`, through the thickness): the matrix
`R` of the paper. `orders("fsdt", 12)` is the first order (the normal displacement
uniform through the thickness, plane stress and the shear correction of 5/6),
`orders("tsdt", 12)` the third, `orders(3, 12)` three dimensions (all three cubic through
the thickness). The reference surface is the middle of the stack, its bottom or its top
(`offset`); one expansion goes through the whole stack (`through="single"`, the paper's)
or each layer has its own, continuous at the interfaces (`through="layers"`), for thick
laminates and sandwiches. Supports are springs on chosen components of the faces of the
edges, of lines on them (a hinge on the middle surface) or of points, a displacement
prescribed among them; loads are tractions on faces, forces per unit length, at points
or per unit volume.

Scordelis and Lo's roof, the cylinder of the classic test of shells, held by rigid
diaphragms at its curved ends and loaded by its weight:

```python
from morphogen.shells.solid import Shell, orders
from morphogen.shells.surfaces import Cylinder, Plane

concrete = Orthotropic.isotropic(4.32e8, 0.0)
roof = Shell(Cylinder(25.0, 50.0, np.radians(80.0)), [Layer(concrete, 0.25)], orders("fsdt", 12))
roof.support("xi1-", "yz").support("xi1+", "yz").support((0.0, 0.0, 0.0), "x")
roof.load("volume", (0.0, 0.0, -90.0 / 0.25))  # its weight, 90 per unit area
print(round(-roof.static().displacement([[0.0, 1.0, 0.0]])[0, 2], 3))  # 0.301 (0.3024)
```

In finite rotations, a cantilever strip under a dead force at its end follows the
elastica: with `P L² / EI = 3` its tip turns by 56 degrees and drops by 0.6033 of its
length; the kinematics of the first order, whose normals cannot turn rigidly, are stiffer
there:

```python
strip = Shell(Plane((1.0, 0.05)), [Layer(Orthotropic.isotropic(1.0, 0.0), 0.01)],
              orders(2, (12, 2)))  # fmt: skip
strip.support("xi1-", "xyz")
strip.load("xi1+", (0.0, 0.0, 3.0 * 0.05 * 0.01**3 / 12 / (0.05 * 0.01)))
end = strip.path(until=1.0, increment=0.1, probes={"tip": (1.0, 0.0, 0.0, "z")})
print(round(end.probes["tip"][-1], 4))  # 0.6033
```

## The cases of Oliveri and Weaver

`morphogen.shells.cases` builds the benchmarks of the paper, and
`examples/shells_paper.py` runs them:

| Case | Paper | morphoGen |
|---|---|---|
| Panel A, L/t = 100, critical shortening of each edge (mm) | 0.239 (Ritz, DQM), 0.238 (3D FE) | 0.238 (plate), 0.241 (3D, first order) |
| Panel A, L/t = 50 | 0.908–0.910, 0.893, 0.914 | 0.912, 0.921–0.926 |
| Panel B, L/t = 100 | 0.717–0.723, 0.735, 0.726 | 0.746, 0.742 |
| Panel B, L/t = 50 | 2.703–2.801, 2.804, 2.784 | 2.872, 2.839–2.848 |
| Panel B, L/t = 50, 11.13 mm each edge: the centre over the nominal thickness (Table 4) | −2.37 (first order), −2.40 (3D FE) | −1.58 (plate, von Kármán), −1.79 (3D, first order) |
| Slit ring at λ = 60: lift of the pulled side (m) | about 15.8 and 13 (read on its figure 4) | 15.66 (outer), 12.14 (inner) |
| Hinged roof: the end of its path (figure 5) | about 3.4 kN under 43 mm | 3.5 kN under 40.1 mm, after a limit load of 0.470 kN, a snap-back and a least load of −0.246 kN |
| Fan blade, tip deflections over 23 mm (A, B) | −14.45, −10.08 (3D FE) | −23.9, −13.8 (3D, cubic through the thickness) |

A path with snap-backs needs steps short enough to stay on its branch: the roof's
(`max_length=1.5, growth=1.5`) goes through its limit point, back along its snap-back and
up again in 43 steps, where longer steps jump onto the branch of its loading and follow it
backwards.

The panels need two choices that the paper leaves to Groh and Weaver (2014): each loaded
edge is displaced by the shortening given (the critical values are then those of its
Table 3), and the unloaded edges are held across their length, free along it. Past
buckling, panel B deflects about a third less than the paper says: these conditions,
which hardly change the buckling of clamped panels, govern their stretching past it. The fan
blade follows the same trends with the kinematics (the first order stiffest), but its
deflections are about 1.6 times those of the paper whatever the order, with the material
its deflections call for (that of Table 2: the paper names Table 1, which would make the
blade twenty times softer); the angles of its steered plies, linear in the parameter
along the span, stand for the paper's construction of their paths. These are
discussed in the theory notes (§236).

## Walls that fold

Tubes, boxes and skins are made of several flat walls. `morphogen.shells.elements` gives the flat shell
elements of such walls, for any stiffness `A`, `B`, `D` and transverse shear; `morphogen.lattices.walls`
assembles them, with or without struts ([lattices](lattices.md#12-walls-and-struts-in-one-model)), and
`morphogen.lattices.cores` repeats them in the cells of a core, through buckling and beyond
([lattices](lattices.md#13-cores-of-thin-walls)).

## What is left out

Thermal loads and follower pressures of the shells in three dimensions; the
decomposition of a shell into domains (ply drops, cut-outs, delaminations, which the
paper leaves to further work too); dynamics in time; the covariant components of the
paper (the components on the frame of the surface span the same space and need no third
derivatives of it); the switch to the branches of bifurcations, which an imperfection
replaces; and the interface, which does not show these analyses yet.
