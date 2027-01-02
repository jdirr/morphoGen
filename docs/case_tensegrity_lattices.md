# Case study: softer or stiffer by zones, two graded lattices against their tests

A lattice need not have the same cell everywhere. A layer of softer cells decides where a block
gives way; thicker cells under a punch spread its load. Al Sabouni-Zawadzka et al. (2027) printed
both ideas in resin, with cells drawn from a tensegrity, the expanded octahedron, and crushed
them beside the same lattices without the grading. Their 19 curves are open data.

This case study builds the four lattices, fits the joints of their cells on solids, and sets the
computed stiffness against the tests. The effect of the thicker cells is found to a quarter. The
stiffness itself is half to a third of that computed: for the lattices pressed all over, the gap is a
displacement that is not in the lattice; for those pressed on a square, it stays open.

The snippets follow each other in one session and take about a minute.

## 1. Four lattices, nineteen tests

Each lattice has 6 × 6 × 6 cells, 10 mm high, of struts of 1.5 mm and "cables" of 0.85 mm, which are
here thin struts like the others. `SPECIMENS` names them:

| Name | Cells | Load |
|---|---|---|
| `regular` | the octahedron on its cube | the whole top |
| `soft_layer` | the same, its third layer of cells turned by 26.57° | the whole top |
| `rotated` | the octahedron standing on a triangle | a square of 20 mm in the middle |
| `concentric` | the same, members 5/3 thicker in the 4 cells under the load, 4/3 in the 28 around | a square of 20 mm |

```python
import numpy as np
from matplotlib.figure import Figure

from morphogen.validation import tensegrity_lattices as tl

tests = {name: tl.measured(name) for name in tl.SPECIMENS}
for name, m in tests.items():
    print(f"{name}: {m['tests']} tests, {m['stiffness'][0]:.0f} ± {m['stiffness'][1]:.0f} N/mm, "
          f"peak {m['peak'][0]:.0f} N at {m['at'][0]:.1f} mm, work {m['work'][0] / 1e3:.2f} J")  # fmt: skip
```

```text
regular: 4 tests, 2529 ± 105 N/mm, peak 4833 N at 2.4 mm, work 6.12 J
soft_layer: 5 tests, 2381 ± 105 N/mm, peak 3431 N at 2.4 mm, work 3.63 J
rotated: 5 tests, 65 ± 6 N/mm, peak 172 N at 3.4 mm, work 0.36 J
concentric: 5 tests, 198 ± 5 N/mm, peak 934 N at 6.0 mm, work 3.27 J
```

The stiffness is the slope of the curves between 20 and 60 % of the peak; the paper reads 2350,
2170, 66 and 180 N/mm. The soft layer takes 29 % off the peak but only 6 % off the stiffness,
about the scatter between specimens. The thicker cells multiply the stiffness by 3, the peak by 5
and the work by 9.

## 2. The cells

`cell` gives the cells and `solid` their stiffness as solids, computed by morphoGen on voxels
(`prepare_solids`; about ten voxels across a strut). First the modes of each cell, the strains that
it answers with a parallel stress ([theory notes](theory.md) §501), and the estimate that most
closed forms use, the paper's included: nodes that follow the mean strain.

```python
from morphogen.homogenization.elastic_modes import elastic_modes
from morphogen.lattices import affine_stiffness

for name in ("regular", "turned", "rotated"):
    solid, density = tl.solid(name)
    modes = elastic_modes(solid)
    estimate = affine_stiffness(tl.cell(name), tl.RESIN)
    young = [1.0 / np.linalg.inv(c)[2, 2] for c in (solid, estimate)]
    print(f"{name}: density {density:.3f}, E3 {young[0]:.1f} MPa, by the estimate {young[1]:.1f}; "
          f"softest mode: {modes.character(0)}, {modes.contrast:.0f} times below the stiffest; "
          f"estimate / solid {modes.ratios(estimate).round(1)}")  # fmt: skip
```

```text
regular: density 0.162, E3 88.3 MPa, by the estimate 95.0;
   softest mode: shear, 5 times below the stiffest; estimate / solid [1.1 1.1 1.1 1.1 1.1 0.9]
turned: density 0.156, E3 51.5 MPa, by the estimate 65.0;
   softest mode: mixed, 7 times below the stiffest; estimate / solid [3.5 1.  0.9 2.1 1.3 1.1]
rotated: density 0.132, E3 6.4 MPa, by the estimate 29.7;
   softest mode: volume, 8 times below the stiffest;
   estimate / solid [28.7  3.   2.1  2.3  2.7  2.1]
```

The regular cell stretches its struts, and the estimate is right to 8 % along the load. The turned
cell bends, and keeps 58 % of the stiffness, where the estimate leaves it 68 %. The cell on its
triangle yields most easily to a change of *volume*: pressed, it also shrinks across
(Poisson's ratios of −0.3 to −0.5), and the estimate, which gives positive ones, is nearly
five times too stiff along the load. To rank cells of this kind, solve the frame.

The frame needs its joints. Their usual factor, 1.5, was fitted on other cells; `fit_joints` finds
that at which the frame is as stiff as the solid along the load:

```python
from morphogen.lattices import fit_joints

fits = {name: fit_joints(tl.cell(name), tl.RESIN, solid=tl.solid(name), on="E3")
        for name in tl.CELLS}  # fmt: skip
for name, fit in fits.items():
    rows = {row["model"]: row["E3"] for row in fit.table()}
    print(f"{name}: factor {fit.factor:.2f}; E3 of plain beams {rows['plain'] / rows['solid']:.0%} "
          f"of the solid's, with the usual joints {rows['usual'] / rows['solid']:.0%}")  # fmt: skip
```

```text
regular: factor 1.08; E3 of plain beams 95% of the solid's, with the usual joints 118%
linked: factor 1.09; E3 of plain beams 95% of the solid's, with the usual joints 118%
turned: factor 1.21; E3 of plain beams 83% of the solid's, with the usual joints 119%
rotated: factor 1.38; E3 of plain beams 47% of the solid's, with the usual joints 116%
rotated_thicker: factor 1.47; E3 of plain beams 38% of the solid's, with the usual joints 104%
rotated_thickest: factor 1.56; E3 of plain beams 31% of the solid's, with the usual joints 91%
```

The struts of the regular cell run along the load through joints that gather few others: plain beams
are nearly right, and the usual joints a fifth too stiff. The thicker the members of a bending cell,
the more its joints matter: plain beams leave less than a third of the stiffness of the thickest.

## 3. The four lattices

`lattice` builds them with `zoned_lattice`, and `pressed` computes them: the nodes of the bottom slide
in their plane, those of the top, or of the square, move down together.

```python
from morphogen.lattices import strut_factors

lattices = {name: tl.lattice(name) for name in tl.SPECIMENS}
factors = {name: strut_factors(s, [fits[c].factor for c in tl.SPECIMENS[name]["cells"]])
           for name, s in lattices.items()}  # fmt: skip


def stiffness(name, structure=None, **options):
    """The stiffness of a specimen (N/mm), its radii possibly changed (``structure``)."""
    options = {"factor": factors[name]} | options
    return tl.pressed(structure or lattices[name], tl.SPECIMENS[name]["central"], **options)[0]


models = {
    "measured": {name: m["stiffness"][0] for name, m in tests.items()},
    "the paper's simulation": {name: s["simulated"] for name, s in tl.SPECIMENS.items()},
    "plain beams": {name: stiffness(name, joints="none") for name in tl.SPECIMENS},
    "fitted joints": {name: stiffness(name) for name in tl.SPECIMENS},
}
for model, k in models.items():
    print(f"{model}: {', '.join(f'{v:.0f}' for v in k.values())} N/mm; "
          f"soft layer {k['soft_layer'] / k['regular'] - 1:+.0%}, "
          f"thicker cells x{k['concentric'] / k['rotated']:.2f}")  # fmt: skip
```

```text
measured: 2529, 2381, 65, 198 N/mm; soft layer -6%, thicker cells x3.06
the paper's simulation: 3610, 2900, 76, 171 N/mm; soft layer -20%, thicker cells x2.25
plain beams: 5051, 3998, 121, 227 N/mm; soft layer -21%, thicker cells x1.87
fitted joints: 5295, 4420, 215, 498 N/mm; soft layer -17%, thicker cells x2.32
```

What the computations agree on:

- **The thicker cells** multiply the stiffness by 2.3 with the fitted joints, as in the paper's
  simulation, against 3.1 ± 0.3 in the tests. Plain beams give 1.9: they miss most of what the thick
  cells gain at their joints.
- **The soft layer** should cost 17 to 21 % of the stiffness. The tests show 6 %, with a scatter of 4 %
  on each side: none of the models gives so little.
- **The level** is 1.9 to 3.3 times too high with the modulus of the data sheet, 2000 MPa. The
  paper's simulations, with a nonlinear law of the resin, are lower than plain beams by 25 to 37 %.

The displacement of the tests is that of the crosshead: the record holds no measure of it on the
specimen. That matters for the last two points.

## 4. Where the displacement goes

If the printed resin were only softer than its data sheet, one modulus would bring the four lattices to
their tests. It takes four; the two lattices whose whole top is pressed ask instead for one *spring in
series* with the modulus of the data sheet:

```python
DATA_SHEET = tl.RESIN["young"]
computed, mean = models["fitted joints"], models["measured"]
print("modulus:", {name: round(DATA_SHEET * mean[name] / k) for name, k in computed.items()}, "MPa")

springs = {}
for name in ("regular", "soft_layer"):
    k, scatter = tests[name]["stiffness"]
    springs[name] = [1 / (1 / v - 1 / computed[name]) for v in (k, k - scatter, k + scatter)]
    print("{}: a spring of {:.0f} N/mm, {:.0f} to {:.0f}".format(name, *springs[name]))
spring = np.mean([v[0] for v in springs.values()])
with_it = {name: 1 / (1 / k + 1 / spring) for name, k in computed.items()}
print(f"soft layer behind it: {with_it['soft_layer'] / with_it['regular'] - 1:+.0%}")
```

```text
modulus: {'regular': 955, 'soft_layer': 1077, 'rotated': 602, 'concentric': 794} MPa
regular: a spring of 4842 N/mm, 4471 to 5243
soft_layer: a spring of 5160 N/mm, 4690 to 5682
soft layer behind it: -9%
```

Two tests, one spring: behind it the soft layer costs 9 %, within the scatter of the 6 % measured. But a
softer resin in the regular lattice would do as well for its stiffness. The rest of the curve tells
them apart. An elastic frame buckles at a *shortening* that does not depend on its modulus. Here it is
in large displacements, a block of 2 × 2 × 3 cells whose nodes stand 0.05 mm off along its first
buckling modes:

```python
from morphogen.lattices import NonlinearFrame, strut_frame, zoned_lattice

LAYERS, COLUMNS = 3, 4  # of the block, for the 6 and the 36 of the specimen
STEPS = 16
octahedron = {"module": "expanded_octahedron", "radius": [0.75, 0.425]}  # mm


def block(thinner=0.0):
    """The frame of the block, its members without a skin (mm), and its conditions."""
    kind = {**octahedron, "radius": [r - thinner for r in octahedron["radius"]]}
    s = zoned_lattice((2, 2, LAYERS), tl.EDGE, kind)
    frame = NonlinearFrame(strut_frame(s, tl.RESIN), 4, joints="penalized",
                           factor=fits["regular"].factor)  # fmt: skip
    return frame, tl.pressed(s, False)[1].conditions


frame, conditions = block()
modes, buckles = frame.buckling_modes(conditions, 3)
frame.imperfect(modes, 0.05)
fixed, driven = frame.components(conditions)
path = frame.path(fixed, driven, 2.4 * LAYERS / 6, steps=STEPS, grow=1.0, tol=1e-6)
shortening, load = path.lam * 6 / LAYERS, np.abs(path.force) * 36 / COLUMNS

critical = buckles[0] * 6 / LAYERS
print(f"the frame buckles at {critical:.2f} mm, {critical * computed['regular']:.0f} N with the data "
      f"sheet, {critical * mean['regular']:.0f} N with the modulus of the slope")  # fmt: skip
after = np.diff(np.interp([1.5, 2.0], shortening, load))[0] / 0.5
print(f"slope from 1.5 to 2 mm, over the first one: frame {after / (load[1] / shortening[1]):.0%}, tests",
      [f"{np.diff(np.interp(c.toe + np.array([1.5, 2.0]), c.displacement, c.load))[0] / 0.5 / c.stiffness:.0%}"
       for c in tl.compressions("regular")])  # fmt: skip
```

```text
the frame buckles at 1.20 mm, 6369 N with the data sheet, 3042 N with the modulus of the slope
slope from 1.5 to 2 mm, over the first one: frame 10%, tests ['73%', '71%', '76%', '73%']
```

The specimens pass 1.2 mm without a bend, keep three quarters of their slope where the frame has lost
nearly all of it, and reach their peak at 2.3 mm. Their struts cannot have been shortened so much: about half of the
displacement of the crosshead is outside the lattice, in the plates, the machine or the contacts of
its nodes. Nor can their resin be so soft: at 955 MPa the struts would buckle more than a third
below the peak that the tests reach.

**Under the square** the same spring takes little, and the gap stays:

```python
from scipy.optimize import brentq


def thinner(name, skin):
    """A specimen whose struts bear nothing on a skin of this depth (mm)."""
    s = lattices[name]
    return s.with_cell_radii(np.where(s.cell_radii > 0, s.cell_radii - skin, 0.0))


for name in ("rotated", "concentric"):
    k = computed[name]
    nodes = 1 / (1 / k + (72 / 12) / spring)  # the spring in the contacts: 12 nodes for 72
    skin = brentq(lambda t: stiffness(name, thinner(name, t)) - mean[name], 0.0, 0.3, xtol=1e-3)
    print(f"{name}: {mean[name]:.0f} N/mm measured, {with_it[name]:.0f} computed with the spring, "
          f"{nodes:.0f} with it in the contacts; or an idle skin of {skin:.2f} mm")  # fmt: skip

peeled, conditions = block(skin)
k = tl.pressed(thinner("regular", skin), False, factor=factors["regular"])[0]
print(f"regular, with the last skin: buckles at "
      f"{peeled.buckling_modes(conditions, 1)[1][0] * 6 / LAYERS * k:.0f} N")  # fmt: skip
```

```text
rotated: 65 N/mm measured, 206 computed with the spring, 171 with it in the contacts;
   or an idle skin of 0.14 mm
concentric: 198 N/mm measured, 453 computed with the spring, 312 with it in the contacts;
   or an idle skin of 0.12 mm
regular, with the last skin: buckles at 2626 N
```

There the thin members bend, cables of 0.85 mm first. The lattices are 2.3 to 3.2 times softer than
computed, and still 1.6 to 2.6 times if the whole spring lies in the contacts of the nodes. A skin that
bears nothing, 0.12 to 0.14 mm deep, would do it: it takes more from a thin strut than from a thick one, and more from its
bending (the fourth power of the diameter) than from its compression (the square). The [struts of
sintered polyamide](case_pa12_lattices.md) showed one of 0.06 to 0.13 mm on single struts pulled
alone. But the same skin on the struts of 1.5 mm would let the regular lattice buckle well below its
peak. Cables thinner than drawn, or a softer resin in them, stay possible; the record does not say.

```python
fig = Figure(figsize=(11.0, 3.9), layout="constrained")
whole, square, whose = fig.subplots(1, 3)
BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "0.15", "0.45"
panels = ((whole, ("regular", "soft_layer"), ((1.05, 3.9), (1.75, 0.9)), "the whole top pressed"),
          (square, ("rotated", "concentric"), ((4.0, 0.08), (1.3, 0.72)), "a square of 20 mm pressed"))  # fmt: skip
for ax, names, places, title in panels:
    for name, place, colour in zip(names, places, (BLUE, ORANGE)):
        for c in tl.compressions(name):
            ax.plot(c.displacement, c.load / 1e3, color=colour, lw=1.2)
        ax.text(*place, name.replace("_", " "), color=INK)
    ax.set_title(title)
for c in tl.compressions("regular"):
    whose.plot(c.displacement - c.toe, c.load / 1e3, color=BLUE, lw=1.2)
soft = mean["regular"] / computed["regular"]
whose.plot(shortening, load / 1e3, color=INK, lw=1.8)
whose.plot(shortening + load / spring, load / 1e3, color=INK, lw=1.8, ls="--")
whose.plot(shortening, soft * load / 1e3, color=GREY, lw=1.8, ls=":")
whose.text(0.08, 5.75, "frame,\ndata sheet", color=INK, va="center")
whose.text(2.75, 5.65, "with the\nspring", color=INK, va="center")
whose.text(1.25, 2.2, "frame, modulus\nof the slope", color=INK, va="center")
whose.text(2.72, 3.6, "tests", color=INK)
whose.set_title("regular: where the frame buckles")
whose.set(xlim=(0, 3.6))
for ax in (whole, square, whose):
    ax.set(xlabel="displacement [mm]", ylim=(0, None))
    ax.grid(color="0.92", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
whole.set(ylabel="load [kN]", xlim=(0, None))
square.set_xlim(0, None)
fig.savefig("tensegrity_lattices_tests.png", dpi=110)
```

```{image} _static/cases/tensegrity_lattices_tests.png
:alt: the curves of the nineteen compressions, a soft layer and thicker cells beside the lattices without them, and the curves of the regular lattice against its frame in large displacements, with the modulus of the data sheet, with a spring in series, and with the modulus that its slope alone would give
```

## 5. Is it the pattern, or the resin in it?

The concentric lattice holds more resin than the other, which its paper does not count. Two other
lattices spend the same volume of struts otherwise: spread evenly, or in a column of 2 × 2 cells from
the square down to the plate.

```python
def volume(structure):
    return structure.volume_first_order()


def made(radii, zones=None):
    """A lattice of rotated cells of these factors of their radii, its joints between those
    fitted, and its stiffness under the square."""
    s = tl.rotated_lattice(radii, zones)
    f = [np.interp(r, tl.THICKER[::-1], [fits[c].factor for c in tl.CELLS[3:]]) for r in radii]
    return s, tl.pressed(s, True, factor=strut_factors(s, f))[0]


target = volume(lattices["concentric"])
evenly = np.sqrt(target / volume(lattices["rotated"]))
COLUMN = {"pattern": "column", "inner": [2, 2]}
inside = brentq(lambda r: volume(tl.rotated_lattice((r, 1.0), COLUMN)) - target, 1.0, 2.0)
base = models["fitted joints"]["rotated"]
print(f"struts: {target / volume(lattices['rotated']) - 1:+.0%} of volume")
for name, k in (("spread evenly", made((evenly,))[1]), ("a column", made((inside, 1.0), COLUMN)[1]),
                ("concentric", models["fitted joints"]["concentric"])):  # fmt: skip
    print(f"{name}: x{k / base:.2f}")
```

```text
struts: +13% of volume
spread evenly: x1.26
a column: x2.48
concentric: x2.32
```

The pattern does the work: 13 % more resin spread evenly would give a quarter more stiffness, where
around the load it more than doubles it. The place matters more than the shape of the zone: a
column under the square does a little better than the concentric blocks.

## 6. Where they give way

```python
result = tl.pressed(lattices["regular"], False, factor=factors["regular"])
stress = result[1].stress().max() / result[0] * tests["regular"]["peak"][0]
print(f"regular: {stress:.0f} MPa in its upright struts at the peak")

layer = lattices["soft_layer"]
down = tl.pressed(layer, False, factor=factors["soft_layer"])[1]
energy = np.einsum("mi,mij,mj->m", down.tips, down.elements.F, down.tips)  # of each strut
height = layer.nodes[layer.struts, 2].mean(axis=1)
low, high = layer.edges[2][2:4]  # the faces of the third layer
within = (height > low) & (height < high)
print(f"soft layer: {energy[within].sum() / energy.sum():.0%} of the energy in "
      f"{(high - low) / np.ptp(layer.nodes[:, 2]):.0%} of the height; its largest stress "
      f"{down.stress()[within].max() / down.stress()[~within].max():.1f} times that of the others")  # fmt: skip
```

```text
regular: 34 MPa in its upright struts at the peak
soft layer: 24% of the energy in 15% of the height; its largest stress 1.8 times that of the others
```

The upright struts of the regular lattice reach the peak near the tensile strength of the data sheet,
39 MPa, and at three quarters of the load at which the elastic frame buckles: its strength and its
buckling are close to each other. The others bend from the start, and an elastic frame does not foretell their
peaks: that needs the nonlinear law of the resin, which the paper does not give. Where the damage
starts is clear all the same: the soft layer takes more than its share of the energy, its members the
largest stresses, and the photographs of the paper show it crushed between blocks that stand.

## 7. What to take from it

- **Solve the cell before you choose it.** The estimate by the mean strain was right to 8 % on the
  cell that stretches; on the one that bends it was nearly five times too stiff, with the wrong sign
  of Poisson's ratio.
- **Fit the joints on the cell.** One factor does not serve a cell of straight struts and a cell of
  thick bent ones. Without joints the thicker cells gain 1.9, with fitted ones 2.3.
- **Thicken under the load.** The same resin adds five times more stiffness there than spread over the
  lattice.
- **Measure the displacement on the specimen**, not on the crosshead: stiff lattices hide their
  differences behind the machine. And test single struts of every diameter with the lattice: what
  is left of the gap lies in the thin ones.
- **Look at the whole curve.** The slope alone blamed the resin; the load that the struts stood without
  buckling cleared it.

## What is checked

The solid cells are computed on 72 voxels along a strut; on 96 to 100, the moduli of the regular
cell, of the same with its links and of the thickest one move by 2.3 % at most. Frames and solids
agree along the load by construction. The estimates of section 2 agree with the closed forms published
for the three orientations (`tests/test_tensegrity.py`). The edge of 10 mm is, for the cells on a
triangle, their height: the paper does not say so, its photographs do (specimens about 74 mm wide and
60 mm high), and with it the nodes of four cells lie under the square. The record has four curves of
the regular lattice, where the paper counts five specimens. `tests/test_tensegrity_lattices.py`
measures the shipped curves against the values of the paper.

## References

- A. Al Sabouni-Zawadzka, W. Gilewski, M. Martyniuk-Sienkiewicz, K. Kołodziejczak, M. Zawadzki
  (2027), A computational–experimental framework for the design of additively manufactured
  tensegrity-inspired metamaterials with graded mechanical properties, *European Journal of
  Mechanics - A/Solids* 123, 106532,
  [doi:10.1016/j.euromechsol.2026.106532](https://doi.org/10.1016/j.euromechsol.2026.106532).
- Their compression tests: Mendeley Data,
  [doi:10.17632/9ng522f6wf.1](https://doi.org/10.17632/9ng522f6wf.1), CC BY 4.0. Their closed forms of
  the modules: [doi:10.17632/754dkks3sg.1](https://doi.org/10.17632/754dkks3sg.1), CC BY 4.0.
