# Case study: origami honeycombs, pressed with their sides held

Sheets folded in the Miura pattern, stacked and glued, make a honeycomb of tubes that zigzag. Pressed
along its tubes, it folds: it closes along one side and opens along the other. In a helmet, a seat or a
frame, its sides cannot move, and the folding is blocked. Schiavone and McShane (2027) computed four
such honeycombs in rubber, with their sides free, held along one direction or along both, at small
strains and crushed to half their height. This study repeats their computations with morphoGen's own
geometry, elements and contact, and fills a map of the stiffening over the two angles of the folds.

In short:

* **How much the held sides stiffen follows the article**: 2.4 to 4.6 times along the normal of the sheets,
  for its 2.4 to 5.1. The moduli themselves are 1.6 to 2.2 times its own, and the reason is not known.
* **The gain is largest between its four geometries**, 7.9 times, where its formula gives about half.
* **Crushed, the arrays buckle as in the article.** A free honeycomb that folds follows its curve, 15 %
  below; the peaks of a nearly straight one are within 5 % of its own with the sides held, a third
  too high with free sides.

The snippets follow each other in one session and take about four minutes.

## 1. Four geometries

```python
import numpy as np
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.interpolate import RectBivariateSpline

from morphogen.lattices.crushing import folded_array
from morphogen.validation import origami_honeycombs as oh

for name in oh.GEOMETRIES:
    model = oh.honeycomb(name)
    theory = model.theory()
    print(
        f"{name}: folded at {model.fold_angle}°, facets of {model.facet_angle}°, density "
        f"{theory['volume_fraction']:.3f}, rigid facets: nu_zx {theory['nu31_kinematic']:.3f}, "
        f"nu_zy {theory['nu32_kinematic']:.3f}"
    )
```

The facets are parallelograms of 1.25 by 1, their walls a fortieth of the longer side. Two angles set the
geometry: the dihedral angle $\theta$ at which the sheet is folded (180° when it is flat) and the acute
angle $\varphi$ of the facets. The load is along $z$, the axis of the tubes; $x$ is the direction of the
corrugation, $y$ the normal of the sheets.

| | $\theta$ | $\varphi$ | the shape | $\nu_{zx}$ | $\nu_{zy}$ |
|---|---|---|---|---|---|
| A | 60° | 49.1° | folded far | −0.17 | 0.17 |
| B | 98.1° | 30° | sharp facets | −0.17 | 1.16 |
| C | 152.1° | 49.1° | nearly straight tubes | −1.17 | 15.0 |
| D | 98.1° | 76.1° | nearly rectangular facets | −1.16 | 0.17 |

If the facets were rigid and turned about their creases, the Poisson's ratios would follow from the
geometry alone. They are negative along $x$ and positive along $y$. Equation 6 of the article gives
other values: they do not agree with the lengths of the cell that its equations 1 to 5 define, which
morphoGen's do ([theory notes](theory.md) §515).

## 2. Small strains: the sides free or held

```python
DIVISIONS = (12, 10)  # elements along a wall, and along half a period of the tubes
found = {name: oh.moduli(name, DIVISIONS) for name in oh.GEOMETRIES}
for name, values in found.items():
    published = dict(zip(oh.HELD, oh.PUBLISHED[name], strict=True))
    print(name, *(f"{s} {1e3 * values[s]:.2f} ({published[s]})" for s in oh.HELD))
    gains = [
        f"{s} {values[s] / values['free']:.2f} ({published[s] / published['free']:.2f})"
        for s in oh.HELD[1:]
    ]
    print("  over the free one:", *gains)
```

One periodic cell, tetrahedra of ten nodes that follow the walls, a Poisson's ratio of 0.3. The moduli
with the sides held follow from the same stiffness as the free one (`E3_held_2`;
[theory notes](theory.md) §516).

| modulus, thousandths of $E$ | free | held along $x$ | along $y$ | along both |
|---|---|---|---|---|
| A, morphoGen | 0.24 | 0.75 | 1.09 | 1.11 |
| A, article | 0.12 | 0.34 | 0.61 | 0.62 |
| B, morphoGen | 1.89 | 3.13 | 6.59 | 6.65 |
| B, article | 1.19 | 1.67 | 3.88 | 3.92 |
| C, morphoGen | 14.3 | 27.1 | 34.6 | 35.8 |
| C, article | 7.77 | 13.81 | 18.53 | 19.11 |
| D, morphoGen | 0.40 | 2.33 | 1.88 | 2.48 |
| D, article | 0.24 | 1.07 | 1.07 | 1.26 |

**What agrees.** How much the sides stiffen. Held along $y$, the four honeycombs are 4.6, 3.5, 2.4 and
4.6 times as stiff as free; the article finds 5.1, 3.3, 2.4 and 4.5. Held along both, the gains are
within 17 % of its own, along $x$ within 30 %. The ranking is the same but for D, where the article
finds the two directions equal. Three of the four gain most from $y$, the direction in which they
would open: their walls are pressed there as well.

**What does not.** The moduli themselves. All sixteen are 1.6 to 2.2 times those of the article, and the
cause is not known. It is not the mesh: a finer one lowers them by 1 to 5 %. It is not the kind of
element: its Table 2 comes from solid elements too. Walls a fortieth of the *shorter* side would bring
the free moduli within 20 %, but leave the held ones 1.2 to 1.6 times too high, and the density would be
0.078, not the 0.1 that it states. Its own curves of crushing, computed with shells, are nearer to
morphoGen's: between plates that do not slip, geometry C carries 0.26 thousandths of $E$ at a strain of
1 %, and the array of section 4 carries 0.30.

## 3. A map of the stiffening

The article fits a formula on its four geometries to draw a map of the stiffening. Here each point of the
map is computed, 36 honeycombs of the same walls, as above (`stiffening_map`, half an hour; the result is
kept in the package; the dots of the figure are the honeycombs computed).

```python
stored = oh.computed_map()
INK, BLUE, ORANGE, AQUA = "#191919", "#257de0", "#f47230", "#00b894"
figure = Figure(figsize=(10, 4.2), layout="constrained")
left, right = figure.subplots(1, 2)
places = np.arange(len(oh.GEOMETRIES))
for k, (side, colour) in enumerate(zip(oh.HELD[1:], (AQUA, BLUE, ORANGE), strict=True)):
    column = oh.HELD.index(side)
    ours = [found[n][side] / found[n]["free"] for n in oh.GEOMETRIES]
    theirs = [oh.PUBLISHED[n][column] / oh.PUBLISHED[n][0] for n in oh.GEOMETRIES]
    at = places + 0.24 * (k - 1)
    left.bar(at, ours, width=0.2, color=colour, label=f"held along {' and '.join(side)}")
    left.plot(at, theirs, "D", ms=7, color=INK, mec="white", label=None if k else "article")
left.set_xticks(places, list(oh.GEOMETRIES))
left.set(title="modulus over that with free sides")
left.legend(fontsize=8, frameon=False)
left.spines[["top", "right"]].set_visible(False)
folds, facets, ratio = stored["fold_angle"], stored["facet_angle"], stored["y"] / stored["free"]
fine = np.linspace(folds[0], folds[-1], 101), np.linspace(facets[0], facets[-1], 97)
smooth = RectBivariateSpline(folds, facets, ratio.T)(*fine).T
filled = right.contourf(*fine, smooth, np.arange(1.0, 8.5, 0.5), cmap="Blues")
right.plot(*(a.ravel() for a in np.meshgrid(folds, facets)), ".", ms=3, color=INK)
figure.colorbar(filled, ax=right)
for name, (fold, facet) in oh.GEOMETRIES.items():
    right.plot(fold, facet, "o", ms=8, color=ORANGE, mec="white")
    right.annotate(name, (fold, facet), xytext=(7, 4), textcoords="offset points")
right.set(
    xlabel="dihedral angle of the folds θ (°)",
    ylabel="acute angle of the facets φ (°)",
    title="held along y over free, every geometry",
)
figure.savefig("origami_stiffening.png", dpi=100)
```

```{image} _static/cases/origami_stiffening.png
:alt: left, bars of the modulus with the sides held over that with free sides for the four geometries, next to the values of the article; right, a map of the gain from the sides held along y over the two angles of the folds, with the four geometries marked
```

Held along $y$, a honeycomb gains most near a dihedral angle of 100° and facets of 62°, 7.9
times, between the four geometries of the article. Its formula, which goes through those four, gives about
half as much there: 3.5 for 7 at $\theta = 98°$, $\varphi = 50°$. The gain falls to 1.2 for facets
close to rectangles folded far, which hardly move along $y$, and to some 2.5 for nearly flat sheets,
whose walls are stretched from the start. Held along $x$, the gain peaks at 6.8, for facets of 70°
folded at 110°.

## 4. Crushed between plates

```python
CELLS, MESH, TO = 1, (10, 8), 0.08
array = folded_array(oh.honeycomb("C"), CELLS, held="y", plates="rough", divisions=MESH)
curve = array.crush(TO, step=0.01, viscosity=1e-3, keep=(TO,))
print(f"first peak: {curve.peak()[1]:.2e} E at a strain of {curve.peak()[0]:.3f}")
print(f"{curve.iterations} iterations, {curve.dissipated[-1] / curve.energy[-1]:.0%} dissipated")
```

`folded_array` cuts cells of the honeycomb between two plates and holds its sides as a frame does.
`crush` closes the plates in large strains, through the buckling of the walls and their contact, with
solid shells of the rubber of the article (neo-Hookean, a Poisson's ratio of 0.475;
[theory notes](theory.md) §517 and §518). One cell takes a minute or two. Closed by 8 %,
its walls have moved by up to six times their thickness along their normal, most at the creases.

```python
elements = array.shells.elements
rest, now = (
    0.5 * (x[elements[:, :4]] + x[elements[:, 4:]])
    for x in (array.shells.nodes, curve.positions[TO])
)
normal = np.cross(rest[:, 2] - rest[:, 0], rest[:, 3] - rest[:, 1])
normal /= np.linalg.norm(normal, axis=1)[:, None]
moved = now - rest
moved[..., 2] += TO * rest[..., 2]  # the even closure taken off
bulge = np.einsum("mak,mk->m", moved, normal) / 4 / array.thickness
scale = Normalize(-np.abs(bulge).max(), np.abs(bulge).max())
figure = Figure(figsize=(9, 4), layout="constrained")
low, high = rest.min(axis=(0, 1)), rest.max(axis=(0, 1))
for k, (walls, values, title) in enumerate(
    ((rest, 0 * bulge, "at rest"), (now, bulge, f"closed by {TO:.0%}"))
):
    ax = figure.add_subplot(1, 2, k + 1, projection="3d")
    faces = colormaps["RdBu"](scale(values))
    ax.add_collection3d(
        Poly3DCollection(walls, facecolors=faces, edgecolors="#666666", linewidths=0.3)
    )
    ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]), title=title)
    ax.set_box_aspect(high - low)
    ax.view_init(elev=28, azim=-60)
    ax.axis("off")
figure.colorbar(
    ScalarMappable(scale, "RdBu"),
    ax=figure.axes,
    shrink=0.7,
    label="move normal to the wall, in thicknesses",
)
figure.savefig("origami_buckles.png", dpi=100)
```

```{image} _static/cases/origami_buckles.png
:alt: one cell of the nearly straight honeycomb at rest and closed by 8 %, its walls coloured by their move along their normal, up to six thicknesses, largest along the crease at mid-height
```

The curves below are those of arrays of 2 × 2 × 2 cells, an hour or two each, kept in the package
(`examples/origami_honeycombs.py` computes them again).

The plates matter. Smooth ones let the ends of the walls slide, rough ones do not. The article has
arrays of 5 × 5 × 5 cells on plates with Coulomb's friction of 0.25, and some without slip. Free
honeycombs that fold (A) follow their kinematics down to the plates if these are smooth; rough plates
hold their ends, and in an array two cells high that reaches everywhere: its modulus is four times
that between smooth plates, where sides held along $y$ leave a difference of a fifth. So each curve of morphoGen has its
plates, and each reading of the article its own: empty diamonds with friction, filled ones without slip.

```python
curves = oh.computed_curves()
figure = Figure(figsize=(10, 4.4), layout="constrained")
panels = figure.subplots(1, 2)
COLOURS = {"free": INK, "x": AQUA, "y": BLUE, "xy": ORANGE}
LINES = {"rough": "-", "smooth": "--"}
for ax, name in zip(panels, ("A", "C"), strict=True):
    shown = [key for key in curves if key[0] == name]
    for key in shown:
        _, side, plates = key
        held = "free" if side == "free" else f"held along {' and '.join(side)}"
        x, y = 100 * curves[key]["strain"], 1e3 * curves[key]["stress"]
        ax.plot(x, y, LINES[plates], color=COLOURS[side], lw=2, label=f"{held}, {plates} plates")
    for (side, plates), (strain, stress) in oh.READINGS[name].items():
        if side in {key[1] for key in shown}:
            fill = "none" if plates == "friction" else COLOURS[side]
            ax.plot(100 * strain, stress, "D", ms=8, mew=2, mec=COLOURS[side], mfc=fill)
    ax.set(
        xlabel="nominal strain (%)",
        ylabel="nominal stress (thousandths of E)",
        title=f"geometry {name}",
        ylim=(0, None),
    )
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
figure.savefig("origami_crushing.png", dpi=100)
```

```{image} _static/cases/origami_crushing.png
:alt: left, the stress of geometry A against the strain, free between rough and smooth plates and held along y; right, that of geometry C, free, held along y and along both directions, which peaks near 5 %; diamonds give the values of the article
```

**Geometry A, folded far.** Free between smooth plates, the array folds and nothing buckles: at a strain
of 20 % it carries 0.021 thousandths of $E$, for 0.0245 in the article with friction. Rough plates
triple that, to 0.066; the article's own plates without slip double it, to 0.044, on an array five cells
high. Held along $y$, the folding stops at a strain of some 10 %, where the walls next to the plates buckle:
the stress levels off, then falls. The article, with friction, has 0.072 at 20 %; rough plates give 0.095.

**Geometry C, nearly straight.** The walls buckle before the honeycomb folds. Held along $y$ or along both
directions, the first peak is at 0.87 thousandths of $E$, for 0.83 and 0.86 in the article, and comes
sooner, at 5 % for 7 %. In the article the honeycomb held along $y$ then loses a quarter of its stress
at once, at 9 %; here it still holds at 10 %. Free, the peak is 0.77, for 0.565 without slip in the
article: a third too high, and no size of mesh, viscosity or unevenness tried accounts for it
([theory notes](theory.md) §518).

## 5. What the study says, and what it does not

* Holding the sides of a folded honeycomb along the normal of its sheets multiplies its stiffness by 1.2
  to 7.9, most for facets of some 60° folded near a right angle. The gain needs no
  array: it follows from the stiffness of one periodic cell, for any architecture.
* The peak of a nearly straight honeycomb is the buckling of its walls. It needs fine meshes: with 6 by
  5 elements per wall it is 20 to 30 % too high, or does not show ([theory notes](theory.md) §518).
* No test stands behind these numbers: both sides are computations, of the same drawing. The absolute
  moduli differ by a factor of 1.6 to 2.2 that nobody has explained here.
* The arrays are of 8 cells for the 125 of the article, without friction or without slip. The walls
  are slightly viscous, which adds up to a tenth to the peaks. In geometry A, free, where all the
  strain is in the folds, the solid shells are a fifth too soft (§517).

References:

* Schenk, M., Guest, S. D. (2013). Geometry of Miura-folded metamaterials. *Proc. Natl. Acad. Sci.
  U.S.A.* 110, 3276–3281. [doi:10.1073/pnas.1217998110](https://doi.org/10.1073/pnas.1217998110).
* Schiavone, A., McShane, G. (2027). Mechanics of elastomeric origami honeycombs under laterally
  constrained compression. *Int. J. Mech. Sci.* 334, 112350.
  [doi:10.1016/j.ijmecsci.2026.112350](https://doi.org/10.1016/j.ijmecsci.2026.112350) (CC BY).
