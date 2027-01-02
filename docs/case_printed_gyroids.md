# Case study: printed gyroids, what the solid gives and what the printing takes

Two laboratories printed sheet gyroids in polylactide and pressed them. At the same density, one found
them twice as strong as the other. Justino Netto, Sardinha and Leite (2024) pressed nine designs of
small cubes; Saleh, Anwar, Al-Ahmari and Alfaify (2022) pressed eighteen designs of gyroids, diamonds
and primitives. This case study computes the modulus and the strength of the 27 from their measured
density and from the solid of each laboratory. No number is fitted on a lattice: what the computation
leaves over is what the printing took.

In short:

* **The gyroids and the diamonds of the second study are as strong as their solid allows**: 0.91 and
  0.99 times the computed strength on average, from 25 to 45 % of density.
* **The gyroids of the first study are not**: 0.27 to 0.69 times, the weakest with the largest cells.
  Their moduli are right within 22 %, so their walls are there; they break before they yield.
* **The primitives fall a quarter short**, and more so at low density. Over the three surfaces of the
  second study, the shortfall follows the tension that the walls carry across the layers of printing.
* **The same geometry at twice the size is a third weaker** in the first study. A plastic solid has no
  such effect, a brittle one does.
* **Hotter** (a prediction, not a test): these walls yield before they buckle up to 56 °C, and lose two
  fifths of their strength from 25 to 50 °C. From 57 °C on they buckle, soon at next to nothing.

The snippets follow each other in one session and take less than a minute.

## 1. The walls that were printed

```python
import numpy as np
from matplotlib.figure import Figure

from morphogen.homogenization import collapse_map
from morphogen.validation import compare
from morphogen.validation import printed_gyroids as pg

for test in pg.BLOCKS:
    print(
        f"cells of {test.cell:.0f} mm, walls drawn {test.drawn} mm: density {test.density:.3f}, "
        f"walls of {test.wall:.2f} mm"
    )
```

The first study weighed its cubes of 20 mm. Their masses give relative densities of 8 to 37 %, and a
gyroid of such a density has walls of uniform thickness that `thickness_of_fraction` computes. They are
0.61 to 0.69 times as thick as the drawing says: 0.26 mm instead of 0.4, in cells of 4, 5 and 10 mm
alike. A lattice computed with the drawn walls would be 1.6 times too stiff. The photographs of the
article also show holes in the walls, which a mean thickness hides.

The second study measured its densities in a liquid. Its walls are 0.6 to 1.5 mm thick. Both printed
through a nozzle of 0.4 mm.

## 2. One cell, pressed

```python
CELLS = 8  # boxes of the mesh along a cell: two or three curved elements per quarter turn
pressed = pg.press("gyroid", 0.25, pg.CUBES, cells=CELLS)
print(f"modulus {pressed.modulus:.0f} MPa, strength {pressed.strength:.2f} MPa")
```

`press` meshes one periodic cell with walls of uniform thickness ([`sheet_mesh`](properties.md)) and
compresses it by 8 % in finite strains. Its solid is elastic, then perfectly plastic. Each study has its
own:

| | Modulus | Strength | Where from |
|---|---|---|---|
| First study, `CUBES` | 1310 ± 53 MPa | 52.8 ± 6.3 MPa | solid cubes printed with the lattices, in compression |
| Second study, `FILAMENT` | 2865 MPa | 56 MPa | the data sheet of the filament, in tension |

This cell has the density of the gyroid of 5 mm with walls drawn 0.6 mm thick. Its modulus is 119 MPa
and its strength 5.7 MPa; the tests gave 110 ± 8 and 2.96 ± 0.30 MPa. One of the two numbers is right.

## 3. The 27 designs

```python
ratios = {}
for test in pg.BLOCKS + pg.TOWERS:
    modulus, strength = pg.predicted(test)
    ratios[test] = test.modulus / modulus, test.strength / strength
for name, tests in (("blocks", pg.BLOCKS), ("towers", pg.TOWERS)):
    for surface in dict.fromkeys(t.surface for t in tests):
        some = np.array([ratios[t] for t in tests if t.surface == surface])
        print(
            name,
            surface,
            "modulus",
            some[:, 0].mean().round(2),
            "strength",
            some[:, 1].mean().round(2),
        )
```

`predicted` takes the computations of a few densities, kept in `pg.COMPUTED`, and joins them by power
laws. The measured values over the computed ones, on average with their standard deviation between
designs:

| | Modulus | Strength |
|---|---|---|
| First study, nine gyroids | 0.92 ± 0.11 | 0.45 ± 0.14 |
| Second study, six gyroids | 0.69 ± 0.07 | 0.91 ± 0.04 |
| Second study, six diamonds | 0.73 ± 0.08 | 0.99 ± 0.05 |
| Second study, six primitives | 0.65 ± 0.05 | 0.74 ± 0.08 |

The two studies miss on opposite sides. In the first, the moduli follow from the solid cubes and the
strengths do not. In the second, the strengths of two surfaces follow from the filament and the moduli
are a third too low for all three. There the modulus of the solid is that of a data sheet, and the
strain that of the machine, whose own compliance counts in it: a common factor is what one would expect
from either.

```python
for test in pg.BLOCKS:
    modulus, strength = pg.predicted(test)
    checks = [
        compare(value, measured, numerical=0.03 * value, inputs=value * relative, data=scatter / 5**0.5)
        for value, measured, scatter, relative in (
            (modulus, test.modulus, test.modulus_scatter, pg.CUBES.modulus_scatter / pg.CUBES.modulus),
            (strength, test.strength, test.strength_scatter,
             pg.CUBES.strength_scatter / pg.CUBES.strength),
        )
    ]  # fmt: skip
    print(
        f"{test.cell:.0f} mm, {test.drawn} mm:", *(f"{c.error / c.uncertainty:.1f}" for c in checks)
    )
```

The first study gives what a validation uncertainty needs: the scatter of five specimens and that of the
solid. Five of the nine moduli agree within twice this uncertainty, and none of the nine strengths.

## 4. Across the layers

```python
INK, GREY = "#191919", "#666666"
COLOURS = {"gyroid": "#257de0", "schwarz_d": "#f47230", "schwarz_p": "#00b894"}
NAMES = {"gyroid": "gyroids", "schwarz_d": "diamonds", "schwarz_p": "primitives"}
MARKERS = {"gyroid": "o", "schwarz_d": "D", "schwarz_p": "s"}
print(
    "tension across the layers, over the stress:", pg.layer_tension("schwarz_p", 0.27, cells=CELLS)
)

figure = Figure(figsize=(10, 4.4), layout="constrained")
left, right = figure.subplots(1, 2)
left.plot([0.4, 20], [0.4, 20], color=INK, lw=1)
left.plot([0.4, 20], [0.2, 10], color=GREY, lw=1, ls=":")
left.text(11, 17, "as computed", fontsize=8, color=GREY, ha="right")
left.text(17, 6.8, "half", fontsize=8, color=GREY)
groups = [
    (f"{NAMES[s]}, second study", [t for t in pg.TOWERS if t.surface == s],
     {"marker": MARKERS[s], "mfc": COLOURS[s], "mec": "white"}) for s in NAMES
] + [
    ("gyroids, first study, cells of 4 and 5 mm", [t for t in pg.BLOCKS if t.cell < 10],
     {"marker": "o", "mfc": "white", "mec": INK}),
    ("gyroids, first study, cells of 10 mm", [t for t in pg.BLOCKS if t.cell == 10],
     {"marker": "v", "mfc": "white", "mec": INK}),
]  # fmt: skip
for label, tests, style in groups:
    computed = [pg.predicted(t)[1] for t in tests]
    left.plot(computed, [t.strength for t in tests], ls="", ms=8, label=label, **style)
    tension = [pg.tension_at_strength(t) / t.strength for t in tests]
    right.plot(tension, [ratios[t][1] for t in tests], ls="", ms=8, **style)
left.set(
    xscale="log",
    yscale="log",
    xlim=(1.2, 20),
    ylim=(0.35, 20),
    xlabel="computed (MPa)",
    ylabel="measured (MPa)",
    title="Strength",
)
ticks = [0.5, 1, 2, 5, 10, 20]
left.set_xticks(ticks[2:], ticks[2:])
left.set_yticks(ticks, ticks)
left.minorticks_off()
right.set(
    xlim=(0, 3.3),
    ylim=(0, 1.15),
    xlabel="tension across the layers, over the stress",
    ylabel="strength, measured over computed",
    title="What the printing takes",
)
for axes in (left, right):
    axes.spines[["top", "right"]].set_visible(False)
figure.legend(loc="outside lower center", ncols=3, fontsize=8, frameon=False)
figure.savefig("printed_gyroids_strength.png", dpi=100)
```

```{image} _static/cases/printed_gyroids_strength.png
:alt: left, the measured strengths of 27 printed lattices against the computed ones, the gyroids and diamonds of the second study on the diagonal, its primitives a little below, the gyroids of the first study at half of it or less; right, the ratio of the two against the tension that the walls carry across the layers, which falls along one line for the three surfaces of the second study while the first study stays far below it
```

Both studies pressed their specimens along the direction of printing, across the layers. The authors of
the second saw the cracks start between the layers. A lattice in compression has walls in tension:
`layer_tension` computes the stress along the direction of printing that 99 % of the volume of elastic
walls does not pass, over the stress applied. It is 0.2 to 0.4 in the diamonds, 0.35 to 0.75 in the
gyroids, and 1.2 to 3.1 in the primitives, whose necks swell.

The strengths of the second study follow it. Their ratio to the computed ones falls by 0.12 per unit of
this tension, from 1.00 where there is none, with a correlation of −0.93 over the 18 designs. That is a
correlation between three shapes, not a law of fracture: at their strength, the necks of the primitives
carry 9 to 14 MPa across the layers, the gyroids and the diamonds 3 to 5.

The gyroids of the first study lie far below this line, under 1.0 to 3.0 MPa of tension across the
layers. The walls of the second study held more, so this tension does not explain them. Their article
gives the signs of the cause: holes in the walls, walls as thin as one bead, and curves that fall layer
after layer in the cells of 10 mm.

## 5. Two sizes of one geometry

```python
large, small = pg.BLOCKS[0], pg.BLOCKS[5]
print(f"densities {large.density:.3f} and {small.density:.3f}")
print(
    f"strengths {large.strength / small.strength:.2f}, moduli {large.modulus / small.modulus:.2f}"
)
for test in pg.BLOCKS:
    print(f"{test.cell:.0f} mm, {test.drawn} mm: {test.energy / 0.625 / test.strength:.2f}")
```

Cells of 10 mm with walls drawn 0.8 mm thick, and cells of 5 mm with walls of 0.4 mm, are the same
object at two scales. Their densities agree within 3 %. In any computation without a length, elastic or
plastic, so do their moduli and their strengths. In the tests the larger cells are 1.26 times as stiff
and 0.64 times as strong. A brittle solid whose flaws grow with its walls would keep $1/\sqrt 2 = 0.71$
of its strength.

A second pair, at 31 % (5 mm and 0.8 mm, 4 mm and 0.6 mm), is too close in size to tell: the scale
changes by 1.25, and the larger cells are 1.12 times as strong, the other way. In the second study,
cells of 6, 8 and 12 mm show no effect of the size beyond the scatter.

The curves after the first drop agree with a brittle failure. The energy absorbed up to 62.5 % of
compression, over this strain, is the mean stress. It is 0.65 to 0.76 times the yield stress in the
cells of 10 mm, which crush layer by layer, and 0.92 to 1.31 times in the others, where the walls bend
and pile up.

Both studies pressed few cells: two across the cubes with cells of 10 mm, two to four across the towers.
Free sides weaken a lattice, and were not computed here. They lower its stiffness too, and the moduli of
the first study show no such trend with the number of cells: free sides are unlikely to explain a factor
of two or three.

## 6. Hotter

```python
celsius = np.arange(25.0, 71.0, 1.0)
found = collapse_map(pg.GYROID, "polylactide", celsius + 273.15, rate=5.6e-4, densities=[0.25])
both = found.rankine[:, 0]
print(f"at 50 °C, {both[25] / both[0]:.2f} times the strength at 25 °C")
print(f"buckles first from {celsius[found.buckles[:, 0]].min():.0f} °C")

figure = Figure(figsize=(6.4, 4.2), layout="constrained")
axes = figure.subplots()
axes.plot(celsius, found.plastic[:, 0], color=GREY, lw=2)
axes.plot(celsius, found.buckling[:, 0], color=GREY, lw=2, ls="--")
axes.plot(celsius, both, color=COLOURS["gyroid"], lw=2)
axes.text(69, 1.3 * found.plastic[-1, 0], "yield alone", fontsize=9, color=INK, ha="right")
axes.text(35, 1.35 * found.buckling[10, 0], "buckling alone", fontsize=9, color=INK)
axes.text(40, 0.55 * both[15], "both together", fontsize=9, color=INK)
axes.set(
    yscale="log",
    xlim=(25, 70),
    ylim=(0.03, 100),
    xlabel="temperature (°C)",
    ylabel="stress at the collapse (MPa)",
    title="A gyroid of 25 % in printed polylactide",
)
axes.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
axes.minorticks_off()
axes.spines[["top", "right"]].set_visible(False)
figure.savefig("printed_gyroids_temperature.png", dpi=100)
```

```{image} _static/cases/printed_gyroids_temperature.png
:alt: the collapse stress of a gyroid of 25 % in polylactide against the temperature, the yield falling slowly, the buckling stress far above it until 50 °C and crossing it at 56 °C, the two together falling sixtyfold between 55 and 62 °C
```

Both studies worked at room temperature. `collapse_map` crosses the numbers of the gyroid, `pg.GYROID`,
with the [law of printed polylactide](behaviours.md) through its glass transition (theory notes §481 and
§482). Up to 56 °C the walls of this gyroid yield first. At 50 °C it keeps 0.55 of its strength by the
estimate of both mechanisms, and 0.62 by a cell of 18.5 % followed in finite strains with the whole law.
From 57 °C on it buckles first: the modulus relaxes within the time of the test, and the collapse stress
falls sixtyfold between 55 and 62 °C.

These are predictions, and only their ratios are worth quoting. The polylactide of this law flows at 88
MPa in compression at 25 °C, those of the two studies at 53 and 56 MPa. Walls that break before they
yield, as in the first study, need not soften as the map says.

## 7. What the study says, and what it does not

* **Computed without a fitted number**: 27 moduli and strengths, from the densities and two solids.
* **Right**: the moduli of the first study (within 22 %), the strengths of the gyroids and the diamonds
  of the second (within 15 %).
* **Not right**: the strengths of the first study, computed 1.5 to 3.7 times too high; the primitives,
  37 % below the computation at a density of 21 %.
* **Assumed**: a Poisson's ratio of 0.36; walls of uniform thickness; for the second study, the same
  strength in compression as the filament has in tension. Printed polylactide is often stronger in
  compression: the agreement of this study may owe something to two errors that cancel.
* **Read by morphoGen**: the numbers of the second study, on its figures, within 1 to 2 %. Its scatter
  was not read.
* **For a designer**: take the walls from a weighed sample and the solid from a printed cube, and trust
  the modulus. Trust the strength where the walls are well thicker than the nozzle is wide, without
  holes, and carry little tension across the layers. Elsewhere, test.

References:

* Justino Netto, J., Sardinha, M., Leite, M. (2024). Influence of the cell size and wall thickness on
  the compressive behaviour of fused filament fabricated PLA gyroid structures. *Mech. Mater.* 195,
  105051. [doi:10.1016/j.mechmat.2024.105051](https://doi.org/10.1016/j.mechmat.2024.105051).
* Saleh, M., Anwar, S., Al-Ahmari, A. M., Alfaify, A. (2022). Compression performance and failure
  analysis of 3D-printed carbon fiber/PLA composite TPMS lattice structures. *Polymers* 14, 4595.
  [doi:10.3390/polym14214595](https://doi.org/10.3390/polym14214595) (CC BY).
