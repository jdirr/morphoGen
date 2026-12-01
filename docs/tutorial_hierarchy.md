# Tutorial: hierarchical structures, four levels deep

Bone, wood, nacre and the nanolattices of Meza et al. hold structures inside structures:
a member at one scale is a structure at the next. Lakes (1993) and Rayneau-Kirkhope, Mao
and Farr (2012) showed what this buys: a member made of a lattice is stiffer against
buckling than a solid member of the same mass, and the gain multiplies with the levels.
This tutorial builds a lattice of lattices four levels deep with the model `hierarchy`,
looks inside it, homogenizes it level by level ([theory notes](theory.md), §137), finds
the level that buckles first and the hierarchies that buckle last, checks the iterated
homogenization against the full voxel image of grains made of lamellae, and grows a tree:
a fabric whose tows are bundles of fibres and whose resin holds voids.

The snippets follow each other in one session and take about three minutes in all.

## 1. Four levels

An octet truss whose struts are cubic lattices running along them (the frame of the
members: the axis of each strut is the third axis of the cell inside it), whose struts
are cubic lattices in turn, three times: each cell a fifth of the size of the one above,
the first twenty times smaller than the octet truss. Each level is any model in its
periodic cell; here the same lattice, repeated by `generations`.

```python
import numpy as np
import morphogen as mg
from morphogen.homogenization import Material
from morphogen.models import Hierarchy

octet = {"type": "strut_lattice", "cell": "octet", "cell_size": 1.0, "strut_radius": 0.1}
cubic = {"type": "strut_lattice", "cell": "cubic", "cell_size": 1.0, "strut_radius": 0.15}
model = Hierarchy(
    models=[octet, cubic], scales=[0.05], frames=["members"], generations=3, ratio=0.2
)
lattices = model.generate(mg.Domain.cube(1.0, periodic=True), seed=1)
print("cells of the levels:", lattices.sizes())  # 1, 0.05, 0.01, 0.002
print(f"solid: {model.theory()['volume_fraction']:.2e} of the volume")
```

The solid of the octet truss is 35 % of its cell, that of each cubic lattice 18 %: four
levels leave 0.2 % of solid, a twentieth of a cell of the first level across a strut of
the last. The copies of the cubic lattice make a pre-fractal: each keeps 18 % of the
solid in cells five times smaller, the mass dimension `3 − ln 0.18 / ln 0.2 = 1.93` over
their scales; `generations=4` makes five levels.

## 2. Looking inside

No voxel image holds the four levels: its voxels would be four hundred times smaller
than the cell of the first. The structure is resolved at any point instead, and a voxel
image of a part of it shows the levels that its voxels resolve. `zoom` cuts the levels
one inside the other: each section through the middle of a strut of the level above and
along it (in the plane of the first and third axes of the cell inside the strut), one
and a half cells of its own level wide.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sections = lattices.zoom(resolution=240)
fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.3), layout="constrained")
for ax, section in zip(axes, sections):
    half = section["size"] / 2  # (centred on the middle of the strut it cuts)
    ax.imshow(section["phases"].T, origin="lower", cmap="gray_r", interpolation="nearest",
              extent=(-half, half, -half, half))  # fmt: skip
    ax.set_title(f"level {section['level']}: {2 * half:.3g} wide", fontsize=10)
fig.savefig("hierarchy_zoom.png", dpi=110)
```

```{image} _static/tutorial/hierarchy_zoom.png
:alt: sections of the four levels of a lattice of lattices, one inside the other
:class: tutorial-figure
```

## 3. Level by level

The cell of the last level is homogenized first, its struts aluminium: its stiffness is
the material of the struts of the level above, turned along each of them, and so on up to
the octet truss — four problems of 32³ voxels in the place of one that no memory holds.

```python
from morphogen.homogenization.hierarchy import homogenize_levels

aluminium = Material(young=70e9, poisson=0.33)
law = homogenize_levels(lattices, {0: Material(void=True), 1: aluminium}, shape=32)
for level in law.levels:
    e = level.entries()
    print(
        f"level {level.level}: solid {level.fractions[1]:.2e},",
        f"E1 = {e['E1'] / 70e9:.2e} Es, E3 = {e['E3'] / 70e9:.2e} Es",
    )
```

Each cubic lattice keeps about a twelfth of the modulus of its struts along them at 18 %
of solid, and the octet truss a twentieth of that of its struts at a third: the modulus
of the structure is the product of the knock-downs of its levels, 1.5 × 10⁻⁵ of that of
aluminium at 0.2 % of solid. An octet truss of solid struts at the same 0.2 % would be
about fifteen times stiffer (`f / 9`): what a hierarchy buys is stability. A strut whose
modulus along it is `E` and solid fraction `f` buckles under Euler's load `π² E I / L²`;
a solid strut of the same mass and length has a radius `√f` times smaller and an inertia
`f²` times smaller: the lattice strut carries `E / (Es f²)` times more before buckling.

```python
for level in law.levels[1:]:
    e3, solid = level.entries()["E3"], level.fractions[1]  # along the struts above
    gain = e3 / (aluminium.young * solid**2)
    print(f"a strut of level {level.level - 1}: {gain:.1f} times the buckling load of a",
          "solid strut of its mass")  # fmt: skip
```

The gain grows with the levels inside a strut: 2.5 times for the struts of the third level
(one cubic lattice), 4.8 for those of the second, 8.4 for those of the octet truss — for
a column rigid in shear, and as long as the levels inside it do not buckle first: the
next section weighs both.

## 4. Which level buckles first

Each level is a frame of beams whose struts are made of the level below
(`level_buckling`): their modulus along them and their shear modulus are those of the
lattice inside them, and the stress of their most compressed fibre is the load of that
lattice, along its axis. Under a compression along z, every level buckles at its own
stress:

```python
from morphogen.homogenization.hierarchy_buckling import level_buckling, optimal_levels

stability = level_buckling(lattices, 70e9, 0.33)  # aluminium, a compression along z
for level in stability.levels:
    print(f"level {level.level} ({level.kind}): buckles under {level.factor / 1e6:.3g} MPa;",
          f"its struts E = {level.modulus / 1e9:.3g} GPa, G = {level.shear / 1e9:.2g} GPa")  # fmt: skip
solid = optimal_levels(["octet"], stability.relative_density, 70e9, 0.33)
print(f"one octet truss of solid struts at {stability.relative_density:.2%} of solid:",
      f"{solid.factor / 1e6:.3g} MPa")  # fmt: skip
```

The octet truss buckles first, at 0.012 MPa, nine times below an octet truss of solid
struts of the same 0.5 % of solid. Its struts are stiff along them but soft in shear —
a cubic lattice shears by the bending of its struts, its shear modulus a three
hundredth of its modulus along them —, and a column soft in shear buckles in shear
(Engesser's load `P_E / (1 + P_E / κGA)`): thirteen times below Euler's load of the same
column rigid in shear (`timoshenko=False`). A hierarchy pays with lattices stiff in shear
inside its struts: octet trusses of octet trusses. `optimal_levels` takes the solid
fractions of the levels that make the structure buckle under the largest stress — here
both levels together (the octet truss buckles in the modes of one cell: `sampling=1` is
exact for it, and quicker):

```python
densities = np.geomspace(1e-4, 1e-2, 5)
fig, ax = plt.subplots(figsize=(5.0, 3.6), layout="constrained")
critical = {}
for n, tubes, style, label in ((1, False, "s--", "octet truss of solid struts"),
                               (2, False, "o-", "octet truss of octet trusses"),
                               ("tubes", True, "^-.", "octet truss of tubes")):  # fmt: skip
    levels = ["octet"] * (2 if n == 2 else 1)
    critical[n] = [optimal_levels(levels, f, 70e9, 0.33, sampling=1, elements=2,
                                  tubes=tubes).factor / 1e6 for f in densities]  # fmt: skip
    ax.loglog(densities, critical[n], style, ms=4, label=label)
slopes = {n: np.log(c[-1] / c[0]) / np.log(densities[-1] / densities[0])
          for n, c in critical.items()}  # fmt: skip
print("slopes:", {n: round(float(v), 2) for n, v in slopes.items()})
for n, knock in ((1, 3), (2, 9)):  # the yield of aluminium caps them: ρ σ_y / 3 and / 9
    ax.loglog(densities, 276.0 * densities / knock, ":", color=f"C{n - 1}", lw=1.0)
ax.set_xlabel("solid fraction")
ax.set_ylabel("critical stress (MPa)")
ax.grid(True, which="both", lw=0.4, alpha=0.4)
ax.legend(frameon=False)
fig.savefig("hierarchy_buckling.png", dpi=110)
```

```{image} _static/tutorial/hierarchy_buckling.png
:alt: the critical stress of optimal octet trusses of one and two levels, and of tubes, against their solid fraction
:class: tutorial-figure
```

The critical stress of solid struts falls as the square of the solid fraction (Gibson
and Ashby's elastic buckling of stretch-dominated lattices), that of the hierarchy of two
levels as its power 1.5 (Lakes 1993: `(n + 1) / n` for `n` levels): seventeen times more
at 0.01 % of solid, half as much again at 1 %. A third level pays only at far lower
fractions: each level costs a knock-down of its own, which the steeper slope must repay.
The yield of the aluminium caps both (dotted, `yield_stress=` in `level_buckling` and
`optimal_levels`): an octet truss yields under `ρ σ_y / 3` (Deshpande, Fleck & Ashby
2001), and each level knocks the strength down by a third again, `ρ σ_y / 9` for two —
the hierarchy pays below about 0.7 % of solid, where the struts of a single level buckle
before the hierarchy yields.

Tubes do better still. An octet truss of tubes whose walls are free (`tubes=True`: the
ratio of the wall to the radius at which the struts and the walls buckle together, a wall
buckling locally as a cylindrical shell, `E t / (R √(3 (1 − ν²)))`) carries ten times
more than the hierarchy of two levels of solid struts, and its critical stress falls as
the power 1.5 too: a level of tubes is worth a level of lattice (Rayneau-Kirkhope, Mao
and Farr 2012: `(n + 2) / (n + 1)` for `n` levels whose last are tubes). Two limits: real
shells, imperfect, buckle at a fraction of the classical stress (`knockdown=`), and the
aluminium yields before the tubes buckle above about 0.02 % of solid — tubes pay at the
lowest fractions, or in stronger solids.

## 5. Particles of lamellae, against their full image

The iterated homogenization is exact when the scales separate. Particles made of
lamellae — clay tactoids, pearlite nodules — check it at scales that a voxel image still
holds: hard spheres in a polymer, each filled with lamellae of a stiff and a soft phase
(contrasts of 50 and 5 with the polymer) normal to z, their period a tenth, then a
twentieth of the cell. The iterated law against the voxels of the whole structure, four
voxels a period, the spheres on the same voxels in both:

```python
from morphogen.homogenization import homogenize

phases = {0: Material(young=2.0, poisson=0.4), 1: Material(young=100.0, poisson=0.3),
          2: Material(young=10.0, poisson=0.3)}  # fmt: skip
spheres = {"type": "hardcore_spheres", "radius": 0.2, "volume_fraction": 0.25}
for period in (0.1, 0.05):
    lamellae = {"type": "random_laminate", "thickness": period / 2, "spacing": period / 2}
    particles = Hierarchy(models=[spheres, lamellae], cells=[period], pores=[2])
    structure = particles.generate(mg.Domain.cube(1.0, periodic=True), seed=3)
    voxels = int(round(4 / period))
    iterated = homogenize_levels(structure, phases, shape=[voxels, 16]).effective
    image = structure.voxelize(shape=voxels, depth=1)  # every level, 4 voxels a period
    direct = homogenize(image, phases, properties=["stiffness"])["stiffness.periodic"]
    e_iterated, e_direct = iterated.entries()["E3"], direct["E3"]
    print(f"period {period}: E3 {e_direct:.4f} (voxels), {e_iterated:.4f} (iterated),",
          f"{100 * (e_iterated / e_direct - 1):+.2f} %")  # fmt: skip
```

The lamellae of a particle are cut at its surface, where the laminate is no longer
uniform: the iterated law misses that layer, about a period thick, and the gap falls
with the period — the scales separate.

## 6. A tree: a fabric in a porous resin

The levels of a chain each fill one phase of the level above; `branches` fill its other
phases with other models — a tree. A plain weave of carbon tows in an epoxy: its tows are
bundles of fibres along them (the next level of the chain, in the frame of the segments
of its yarns, `grains`), and its resin between the tows holds voids, the spheres of a
Boolean model (a branch filling the phase 0 of the weave, at the scale of the fibres).
The phases of each model become phases of the hierarchy: the matrix of the bundles is the
resin, 2 (`pores`), and the branch renames its matrix 2 and its spheres 0, the voids
(`phases: {0: 2, 1: 0}`). Each level and each branch is homogenized before the phase it
fills: the bundles and the porous resin, then the fabric.

```python
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

weave = {"type": "woven_textile", "weave": "plain", "warp_spacing": 2.0, "yarn_width": 1.6,
         "yarn_thickness": 0.4, "merge_yarns": True}  # fmt: skip
tows = {"type": "long_fibers", "radius": 0.1, "volume_fraction": 0.55, "min_gap": 0.03}
voids = {"type": "boolean_spheres", "radius": 0.08, "volume_fraction": 0.15}
resin = {"model": voids, "fill": 0, "scale": 0.05, "cell": 1.0, "phases": {0: 2, 1: 0}}
carbon, epoxy = Material(young=230.0, poisson=0.2), Material(young=3.5, poisson=0.35)
box = mg.Domain(size=(4.0, 4.0, 1.0), periodic=True)
fabrics, moduli = {}, {}
for name, branches, materials in (
    ("dense resin", [], {0: epoxy, 1: carbon, 2: epoxy}),
    ("porous resin", [resin], {0: Material(void=True), 1: carbon, 2: epoxy}),
):
    fabric_model = Hierarchy(models=[weave, tows], cells=[1.0], scales=[0.05],
                             frames=["grains"], pores=[2], branches=branches)  # fmt: skip
    fabrics[name] = fabric_model.generate(box, seed=1)
    moduli[name] = homogenize_levels(fabrics[name], materials, shape=[64, 48]).entries()
    e = moduli[name]
    print(f"{name}: E1 {e['E1']:.1f} GPa, E3 {e['E3']:.2f} GPa, G31 {e['G31']:.2f} GPa",
          f"(the tows: {e['level_1_E3']:.0f} GPa along them)")  # fmt: skip
print(f"voids: {moduli['porous resin']['fraction_0']:.1%} of the fabric")

fabric = fabrics["porous resin"]


def section(lower, upper, pixels, depth=None):  # the phases in the plane y = 1
    u, w = (np.linspace(lo, hi, n) for lo, hi, n in zip(lower, upper, pixels))
    U, W = np.meshgrid(u, w, indexing="ij")
    points = np.stack([U, np.ones_like(U), W], axis=-1).reshape(-1, 3)
    return fabric.phases_at(points, depth=depth).reshape(pixels)


lower, upper = (1.63, 0.64), (1.87, 0.88)  # a window across the top of a tow
colours = ListedColormap(["white", "#3b3b3b", "#d9b26f"])  # voids, fibres, resin
fig, (left, right) = plt.subplots(1, 2, figsize=(10.0, 3.4), width_ratios=[2.6, 1.0],
                                  layout="constrained")  # fmt: skip
weave_phases = section((0.0, 0.0), (4.0, 1.0), (800, 200), depth=0)  # tows 1, resin 0
left.imshow(np.where(weave_phases == 1, 1, 2).T, origin="lower", cmap=colours, vmin=0,
            vmax=2, extent=(0, 4, 0, 1), interpolation="nearest")  # fmt: skip
left.add_patch(Rectangle(lower, upper[0] - lower[0], upper[1] - lower[1], fill=False,
                         ec="crimson", lw=1.2))  # fmt: skip
left.set_title("the weave: tows of fibres in a porous resin", fontsize=10)
right.imshow(section(lower, upper, (480, 480)).T, origin="lower", cmap=colours, vmin=0,
             vmax=2, extent=(lower[0], upper[0], lower[1], upper[1]),
             interpolation="nearest")  # fmt: skip
right.set_title("inside: fibres, resin and voids", fontsize=10)
for ax in (left, right):
    ax.set_xlabel("x")
left.set_ylabel("z")
fig.savefig("hierarchy_tree.png", dpi=110)
```

```{image} _static/tutorial/hierarchy_tree.png
:alt: a section of a plain weave of tows in a porous resin, and inside it the fibres of a tow and the voids of the resin
:class: tutorial-figure
```

The voids, 7.6 % of the fabric, cost 5 % of its modulus in the plane, which its fibres
carry, but a quarter of its modulus and of its shear modulus across, which its resin
carries. The cells of the bundles, of 48 voxels, resolve a fibre by ten voxels across:
coarser voxels join neighbouring fibres by bridges, which stiffen the tows across them.
The fibres turn with each segment of the yarns, and their pattern breaks where two
segments meet: the frame of an element is the same all over it.

## 7. In a configuration

The template `hierarchy` is the octet truss of cubic lattices of cubic lattices of the
[gallery](gallery.md); a configuration of a model `hierarchy` homogenizes its levels one
after the other (`method: levels`, the voxels of the cell of each level in
`homogenization.levels`), its results the moduli of the whole and those of each level
(`levels.level_1_E1`...).

```bash
morphogen template hierarchy -o hierarchy.yaml
morphogen run hierarchy.yaml
```

## Where next

* Any model is a level: fibres of fibrils (`hardcore_fibers` in the members of
  `boolean_cylinders`), porous walls (`boolean_spheres` filling the phase 1 of a TPMS),
  grains of lamellae, the tows of a woven textile filled with fibres along them (the
  frame `grains` of its yarns, `merge_yarns`); `branches` fill the other phases with
  other models, hierarchies too (section 6); `fills` puts a level in another phase than
  1, `pores` gives the pores of a level a phase of their own, `maps` renames the phases
  of the models of the levels.
* The tool *Hierarchy, level by level* of the interface (tab Mechanics) homogenizes a
  hierarchy of the workspace, shows its levels one inside the other and, for a hierarchy
  of lattices of struts, the stress at which each level buckles.
* [Theory notes](theory.md) §137: the frames, the theory of independent levels, the
  iterated homogenization and its checks against laminates of laminates, the buckling
  level by level.
