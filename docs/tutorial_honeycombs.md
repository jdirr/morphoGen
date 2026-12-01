# Tutorial: honeycombs in their plane

A honeycomb does not vary along its prisms: its plane is the structure itself, and the
finite elements of the plane give its stiffness and conductivity in space, in generalized
plane strain. This tutorial meshes a hexagonal honeycomb of aluminium exactly — its
lumens the cells offset inward by half their walls —, computes its stiffness and
conductivity along and across its prisms, sets them beside the beams of Gibson and Ashby,
follows its modulus with its density, meshes random honeycombs, lets a fluid creep along
their channels, and writes their files for other codes. Each step meets what is known in advance: along the prisms the uniform strain
is the field; across them a hexagonal honeycomb is isotropic, its walls bending.

The snippets follow each other in one session and take about twenty seconds in all.

## 1. The cells and their lumens

The cells of a hexagonal honeycomb are the Voronoi polygons of a hexagonal lattice of
germs; its walls are the points of each cell nearer to its sides than half its wall, so
that its lumens are the cells offset inward by it, exact polygons
([theory](theory.md) §119, the honeycombs). A periodic box of whole cells holds them:

```python
import numpy as np

import morphogen as mg
from morphogen.homogenization import Material, homogenize
from morphogen.models.honeycomb import Honeycomb

d, t = 1.0, 0.05  # mm: the cells between opposite walls, the walls
model = Honeycomb(cell_size=d, wall_thickness=t, arrangement="hexagonal")
box = mg.Domain(size=(3 * d, 3 * np.sqrt(3) * d, 1.0), periodic=True)  # whole cells
cells = model.generate(box, seed=1)
mesh = mg.mesh.plane_mesh(cells, size=0.1, order=2)
print(mesh.metadata["mesher"], mesh.metadata["cells"])  # exact cells (mmg2d) 18
phi = mesh.phase_fractions()[1]
print(round(phi, 12), round(1 - (1 - t / d) ** 2, 12))  # 0.0975 0.0975: the walls, exactly

from morphogen.viz.figures import mesh_figure

fig = mesh_figure(mesh, title="the walls of the honeycomb")
fig.savefig("honeycomb_mesh.png", dpi=150)
```

![the triangles of the walls and the lumens of a hexagonal honeycomb](_static/tutorial/honeycomb_mesh.png)

The edges of the lumens are graded across the walls, three elements at least across the
thinnest; the lumens' pieces that the sides of the box cut match across them.

## 2. Its stiffness in space

The lumens are empty. Along the prisms the walls stretch alike: the uniform strain is the
field, and the axial modulus is that of aluminium times the fraction of the walls, to
round-off. Across them the walls bend, and the honeycomb is isotropic in its plane, as its
hexagonal symmetry has it:

```python
aluminium = Material(young=70.0, poisson=0.33, conductivity=200.0)  # GPa, W/m/K
materials = {0: Material(void=True), 1: aluminium}
out = homogenize(
    mesh, materials, bcs=["periodic", "kubc"], properties=["stiffness", "conductivity_tensor"]
)
c = out["stiffness.periodic"]
print(round(c["E3"], 6), round(phi * 70.0, 6))  # 6.825 6.825
print(round(c["E1"], 4), round(c["E2"], 4), round(c["nu12"], 3))  # 0.1206 0.1206 0.967
print(round(c["G12"] / c["E1"], 3))  # 0.254: E / (2 (1 + nu)), nu near one
```

Its transverse modulus is sixty times below its axial one. The walls of the hexagons, of
side $l = d/\sqrt{3}$, bend as beams (Gibson and Ashby): $E_1 = \frac{4}{\sqrt{3}}
(t/l)^3 E_s$ — but the walls of long prisms bend as plates, in plane strain, their modulus
$E_s/(1 - \nu^2)$:

```python
l = d / np.sqrt(3)
plates = 4 / np.sqrt(3) * (t / l) ** 3 * 70.0 / (1 - 0.33**2)
print(round(plates, 4), round(c["E1"] / plates, 3))  # 0.1178 1.024
```

The elements are 2.4 % stiffer: the nodes where three walls meet are not points. Its
Poisson's ratio near one and its shear modulus a fourth of its Young's modulus are those of
walls that bend without stretching.

## 3. The window and its conditions

The kinematic conditions hold the walls that the sides of the window cut: they cannot bend
there, and the honeycomb is three times stiffer under them than under the periodic ones —
a window of a honeycomb is no volume element under them. The static conditions cannot
hold the empty lumens at all (Dirrenberger et al. 2014), and are refused:

```python
print(round(out["stiffness.kubc"]["E1"] / c["E1"], 1))  # 2.9
```

## 4. The conduction of heat

Along the prisms the heat flows through the walls side by side: the axial conductivity is
that of aluminium times the fraction of the walls. Across them each wall conducts along
itself, and walls of all directions in the plane conduct half of that, a little more
through the nodes:

```python
k = out["conductivity_tensor.periodic"]["tensor"]
print(np.round(np.diag(k), 3), round(phi * 200.0, 3))  # [10.191 10.191 19.5] 19.5
print(round(k[0, 0] / (phi * 200.0 / 2), 3))  # 1.045
```

## 5. The shears along the prisms

The core of a sandwich carries the shear of its skins along its prisms. Under a shear along
them, the displacement along the prisms $w$ is the only unknown, and it solves the equation
of the temperature, $\nabla \cdot (G_s \nabla w) = 0$ in the walls, free on the lumens:
the shear moduli along the prisms are the conductivity of walls of conductivity $G_s$, to
round-off. The walls shear in their own planes, without bending, as Kelvin's two bounds
have it, which coincide for regular hexagons, $G_{13} = G_{23} = \frac{1}{\sqrt{3}}
\frac{t}{l} G_s$ (Gibson and Ashby):

```python
shear = 70.0 / (2 * (1 + 0.33))  # the shear modulus of aluminium
print(round(c["G31"] / shear, 6), round(k[0, 0] / 200.0, 6))  # 0.050955 0.050955
print(round(c["G23"] / c["G31"], 4), round(t / l / np.sqrt(3), 4))  # 1.0 0.05
kubc = out["stiffness.kubc"]
print(round(kubc["G31"] / c["G31"], 3), round(kubc["G23"] / c["G23"], 3))  # 1.004 1.013
```

They are 1.9 % above the bounds, the nodes again, and 44 times stiffer than the shear
across the prisms, $G_{12}$. Walls that shear in their planes do not see the conditions on
the window much: the kinematic ones stiffen them by 0.4 and 1.3 %, where they stiffen the
bending walls three times.

## 6. The density

The transverse modulus of bending walls follows the cube of their thickness, and so of the
density, as long as they are thin; their Poisson's ratio tends to one:

```python
for wall in (0.02, 0.05, 0.1):
    thin = Honeycomb(cell_size=d, wall_thickness=wall, arrangement="hexagonal")
    m = mg.mesh.plane_mesh(thin.generate(box, seed=1), size=0.1, order=2)
    s = homogenize(m, materials, properties=["stiffness"])["stiffness.periodic"]
    rho = m.phase_fractions()[1]
    print(
        wall,
        round(rho, 4),
        f"{s['E1'] / 70.0:.3e}",
        round(s["E1"] / 70.0 / rho**3, 2),
        round(s["nu12"], 3),
    )
# 0.02 0.0396 1.095e-04 1.76 0.995
# 0.05 0.0975 1.723e-03 1.86 0.967
# 0.1 0.19 1.329e-02 1.94 0.876
```

$E_1 / (E_s \rho^3)$ is nearly constant, 1.68 for the plates of Gibson and Ashby
($\rho = \frac{2}{\sqrt{3}} t/l$), a little more as the nodes grow with the walls.

## 7. Random honeycombs

The cells of a Voronoi honeycomb are those of random germs a least distance apart
(`regularity`), their walls of the same thickness. Meshed the same way, exactly, its
transverse modulus is isotropic, and close to that of the hexagons of the same density
(1.87 at 0.1026):

```python
random_box = mg.Domain(size=(6.0, 6.0, 1.0), periodic=True)
foam = Honeycomb(cell_size=d, wall_thickness=t, arrangement="voronoi").generate(random_box, seed=1)
m = mg.mesh.plane_mesh(foam, size=0.1, order=2)
s = homogenize(m, materials, properties=["stiffness"])["stiffness.periodic"]
rho = m.phase_fractions()[1]
print(m.metadata["mesher"], m.metadata["cells"], round(rho, 4))  # exact cells (mmg2d) 42 0.1026
print(round(s["E1"] / 70.0 / rho**3, 2), round(s["E2"] / s["E1"], 3))  # 1.89 0.999
```

A window of 42 cells is small: another realization gives 2.26, its irregular cells
stretching some of their walls, and the mean over realizations is a study of its own
([tutorial of the RVE](tutorial_rve.md)).

## 8. The flow along the channels

The lumens are channels — those of a monolith, of an exchanger: a fluid creeps along them,
the flow of Poiseuille in each duct, and not across them, which the walls close. Along the
prisms the permeability is that of the ducts, $\varphi D_h^2 / (2\,\mathrm{Po})$, $D_h$ their
hydraulic diameter (here the lumens across, $d - t$) and Po the Poiseuille number of a
regular hexagon, 15.054 (Shah and London):

```python
fluid = homogenize(mesh, materials, properties=["hydraulic_permeability"])
kf = fluid["hydraulic_permeability.periodic"]["tensor"]
lumens = mesh.phase_fractions()[0]
ducts = lumens * (d - t) ** 2 / (2 * 15.054)
print(f"{kf[2, 2]:.6f} {ducts:.6f}", np.abs(kf[:2, :2]).max() < 1e-15)  # 0.027051 0.027053 True
```

The elements are within 6·10⁻⁵ of the Poiseuille number, which Shah and London give to
five figures; those of square ducts, within 10⁻⁵ of its exact series.

## 9. Files for other codes

The walls of the honeycomb, its lumens left out, are written as plane elements, CPE6 in
plane strain for Abaqus and CalculiX, with their material, and the periodic equations that
tie the nodes of opposite sides:

```python
walls = mesh.subset([1])
mg.io.save_mesh(walls, "honeycomb.inp", materials={1: aluminium})
mg.io.write_periodic_equations("honeycomb_equations.inp", walls)
print(open("honeycomb.inp").read().count("*SOLID SECTION"))  # 1: the walls
```

The template `honeycomb_plane` runs the honeycomb of this tutorial (its stiffness, shear
modulus and conductivity under periodic and kinematic conditions, and the figures of the
mesh and of the stress of its shear):

```bash
morphogen template honeycomb_plane -o honeycomb.yaml
morphogen run honeycomb.yaml
```
