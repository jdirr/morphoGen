# Case study: origami honeycombs, pressed with their sides held

Sheets folded in the Miura pattern, stacked and glued, make a honeycomb of tubes that zigzag. Pressed
along its tubes, it folds: it closes along one side and opens along the other. In a helmet, a seat or a
frame, its sides cannot move, and the folding is blocked. Schiavone and McShane (2027) computed four
such honeycombs in rubber, with their sides free, held along one direction or along both, at small
strains and crushed to half their height. This study repeats their computations with morphoGen's own
geometry, elements and contact, and fills a map of the stiffening over the two angles of the folds.

In short:

@@SHORT@@

The snippets follow each other in one session and take about four minutes.

## 1. Four geometries

```python
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure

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

@@TABLE1@@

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

@@TABLE2@@

**What agrees.** @@AGREE@@

**What does not.** @@GAP@@

## 3. A map of the stiffening

@@MAPTEXT@@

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
ratio = stored["y"] / stored["free"]
filled = right.contourf(stored["fold_angle"], stored["facet_angle"], ratio, 12, cmap="Blues")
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
:alt: @@ALT1@@
```

@@MAPREAD@@

## 4. Crushed between plates

```python
CELLS, MESH, TO = 1, (6, 5), 0.08
array = folded_array(oh.honeycomb("C"), CELLS, held="y", plates="rough", divisions=MESH)
curve = array.crush(TO, step=0.01, viscosity=1e-3, keep=(TO,))
print(f"first peak: {curve.peak()[1]:.2e} E at a strain of {curve.peak()[0]:.3f}")
print(f"{curve.iterations} iterations, {curve.dissipated[-1] / curve.energy[-1]:.0%} dissipated")
```

`folded_array` cuts cells of the honeycomb between two plates and holds its sides as a frame does.
`crush` closes the plates in large strains, through the buckling of the walls and their contact, with
solid shells of the rubber of the article (neo-Hookean, a Poisson's ratio of 0.475;
[theory notes](theory.md) §517 and §518). One cell takes a minute. The curves below are those of arrays
of 2 × 2 × 2 cells, an hour each, kept in the package (`examples/origami_honeycombs.py` computes them
again). The plates are rough: the nodes that touch them do not slide. The article has arrays of
5 × 5 × 5 cells and Coulomb's friction of 0.25.

```python
curves = oh.computed_curves()
figure = Figure(figsize=(10, 4.2), layout="constrained")
panels = figure.subplots(1, 2)
COLOURS = {"free": INK, "x": AQUA, "y": BLUE, "xy": ORANGE}
for ax, name in zip(panels, ("A", "C"), strict=True):
    for (geometry, side), values in curves.items():
        if geometry == name:
            label = "sides free" if side == "free" else f"held along {' and '.join(side)}"
            ax.plot(
                100 * values["strain"],
                1e3 * values["stress"],
                color=COLOURS[side],
                lw=2,
                label=label,
            )
    for side, reading in oh.READINGS[name].items():
        if (name, side) in curves:
            strain, stress = reading if name == "C" else (0.2, reading)
            ax.plot(100 * strain, stress, "D", ms=8, color=COLOURS[side], mec="white")
    ax.set(
        xlabel="nominal strain (%)",
        ylabel="nominal stress (thousandths of E)",
        title=f"geometry {name} (diamonds: the article)",
        ylim=(0, None),
    )
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
figure.savefig("origami_crushing.png", dpi=100)
```

```{image} _static/cases/origami_crushing.png
:alt: @@ALT2@@
```

@@CRUSHTEXT@@

## 5. What the study says, and what it does not

@@SAYS@@

References:

* Schenk, M., Guest, S. D. (2013). Geometry of Miura-folded metamaterials. *Proc. Natl. Acad. Sci.
  U.S.A.* 110, 3276–3281. [doi:10.1073/pnas.1217998110](https://doi.org/10.1073/pnas.1217998110).
* Schiavone, A., McShane, G. (2027). Mechanics of elastomeric origami honeycombs under laterally
  constrained compression. *Int. J. Mech. Sci.* 334, 112350.
  [doi:10.1016/j.ijmecsci.2026.112350](https://doi.org/10.1016/j.ijmecsci.2026.112350) (CC BY).
