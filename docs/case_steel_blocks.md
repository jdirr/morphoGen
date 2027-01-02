# Case study: what a printed steel lattice weighs, and what its neighbours add

Zhang et al. (2027) printed blocks of 316L lattices by laser, 4 × 4 × 4 cells of 5 mm, and crushed
them. One lattice is a Schwarz P sheet, a surface that anyone can draw again; the others are struts
that branch like the seed heads of a dandelion. Nine of the thirteen blocks mix the sheet with the
struts: in layers, as a column through the middle, or as a core. The mixed blocks carry more
than the average of their parts, and the paper reads it as a synergy.

This case study computes the sheet alone, with no fitted number, and then asks what the
mixture adds. Two things come out. The printed blocks are a third to two thirds heavier than their
drawings, and only the weighed density gives the stress at which the sheet crushes. And a sheet
whose sides are held carries nearly twice what it carries free, which is what the layered blocks
show, and could be a good part of the synergy of the columns.

The numbers of the blocks are those that the paper prints, shipped in
`morphogen.validation.steel_blocks`; its curves are not published (the authors offer their data on
request). The snippets follow each other in one session and take about five minutes.

## 1. Thirteen blocks, drawn and weighed

```python
import numpy as np
from matplotlib.figure import Figure

from morphogen.validation import steel_blocks as sb

for (pattern, lattice), block in sb.BLOCKS.items():
    line = f"{pattern:8s} {lattice}: drawn {block.drawn:.1%}, weighed {block.weighed:.1%}"
    if pattern != "uniform":
        line += f", {block.weighed / sb.mixed(pattern, lattice) - 1:+.0%} on its parts"
    print(f"{line}, {block.surplus:.2f} times the drawing")
# uniform  P: drawn 18.1%, weighed 24.1%, 1.33 times the drawing
# uniform  A: drawn 29.2%, weighed 48.9%, 1.68 times the drawing
# uniform  B: drawn 25.2%, weighed 39.1%, 1.55 times the drawing
# uniform  C: drawn 29.2%, weighed 43.0%, 1.47 times the drawing
# layers   A: drawn 23.8%, weighed 36.7%, +0% on its parts, 1.54 times the drawing
# layers   B: drawn 22.5%, weighed 35.0%, +11% on its parts, 1.56 times the drawing
# layers   C: drawn 23.9%, weighed 37.0%, +10% on its parts, 1.54 times the drawing
# column   A: drawn 25.9%, weighed 42.2%, -1% on its parts, 1.63 times the drawing
# column   B: drawn 23.8%, weighed 37.9%, +7% on its parts, 1.59 times the drawing
# column   C: drawn 26.0%, weighed 39.5%, +3% on its parts, 1.52 times the drawing
# core     A: drawn 28.3%, weighed 44.0%, -4% on its parts, 1.56 times the drawing
# core     B: drawn 24.4%, weighed 40.4%, +9% on its parts, 1.65 times the drawing
# core     C: drawn 27.1%, weighed 42.1%, +3% on its parts, 1.55 times the drawing
```

The paper weighs its blocks, which is to its credit, and simulates them as drawn. The last column
matters for what follows: a block of half sheet and half struts should weigh the mean of the two
uniform blocks, and two of the three layered blocks weigh a tenth more.

## 2. How far the metal goes beyond the drawing

The sheet drawn at 18.1 % is 0.39 mm thick. To weigh 24.1 %, its surfaces must lie further out.
Other 316L lattices, scanned by tomography ([theory notes](theory.md) §387), say how a laser
machine does this: everywhere a little, and much more on the surfaces that look down.

```python
from morphogen.printing import as_built_part
from morphogen.validation.printed_lattices import steel_surface

sheet = sb.BLOCKS["uniform", "P"]
surface = steel_surface("316L")
as_scanned = as_built_part(sb.primitive(sheet.drawn), surface, shape=96).data.mean()
offset = sb.printed_offset()
print(f"with the surfaces of those lattices: {as_scanned:.1%}")
print(f"offset for {sheet.weighed:.1%}: {1e3 * offset:.0f} µm ({1e3 * surface.offset:.0f} there)")
# with the surfaces of those lattices: 21.3%
# offset for 24.1%: 50 µm (19 there)
```

The surfaces of the other machine explain half of the surplus. This one leaves 50 µm on every
surface, about one grain of its powder, if the metal under the overhangs is the same. One weighing
cannot tell more: pores in the steel and powder left in the block end in the same number.

Where this metal lies changes the crush little. The cell as built, its dross below, carries
3 % more at 1 % of compression, and 2 % more at 5 %, than a sheet thickened evenly to the same density
(§479). The sheet is therefore taken even in what follows.

## 3. The crush

An eighth of the cell, between its planes of symmetry, is crushed in large strains with the
strain hardening of the steel that the paper uses, $\sigma = 380 + 825\,p^{0.726}$ MPa, at the
density drawn, then at the density weighed:

```python
from morphogen.homogenization import energy_absorption

COMPRESSION = 0.45
SIZE = 0.7  # mm, the edge of the elements


def crushed(density, **options):
    path = sb.crush(density, COMPRESSION, size=SIZE, **options)
    return energy_absorption(path.strain[:, 2], path.stress[:, 2], density=density * sb.DENSITY)


def mean(curve):
    return curve.absorbed_up_to(COMPRESSION) / COMPRESSION


curves = {"as drawn": crushed(sheet.drawn), "as weighed": crushed(sheet.weighed)}
for name, curve in curves.items():
    print(f"{name}: {mean(curve):.1f} MPa, {mean(curve) / sheet.plateau - 1:+.0%}")
print(f"measured: {sheet.plateau} MPa")
# as drawn: 27.0 MPa, -45%
# as weighed: 45.0 MPa, -9%
# measured: 49.49 MPa
```

The density that was weighed gives the stress of the block within a tenth, and the density that
was drawn misses it by nearly half. The stress grows as the power 1.8 of the density here: an
error of a third in the mass is not a detail.

The tenth that is missing is there from the start (39.6 MPa at 1 % of compression, for a yield stress
of 44.0 in the paper), as with a steel a tenth stronger than the one of the law, which comes from
the literature and not from this printer. The block also hardens from 50 to 58 MPa, as far as the
efficiency curves of the paper tell, where the computed cell softens a little: its walls do
not touch before 60 % of compression, and its cells all fold together, which those of a block of
four need not do.

The modulus is another matter:

```python
from morphogen.homogenization import VOID, Material, homogenize

VOXELS = 64
elastic = Material(young=sb.STEEL["young"], poisson=sb.STEEL["poisson"])
image = sb.primitive(sheet.weighed).voxelize(VOXELS)
stiffness = homogenize(image, {0: VOID, 1: elastic}, properties=["stiffness"])
modulus = stiffness["stiffness.periodic"]["E3"]
print(f"modulus: {modulus / 1e3:.1f} GPa, {sheet.modulus / 1e3:.1f} measured")
# modulus: 11.0 GPa, 1.8 measured
```

A factor of six is not a matter of density. The paper does not say how it measured the strain; that
of the crosshead of a testing machine, which adds the compliance of the machine and the bedding of
the faces to that of a block 20 mm high, gives this kind of gap. None of the moduli of the blocks is used
here.

## 4. A sheet held on its sides

Free, the sheet spreads sideways as it is crushed: by 0.4 of its compression. Between two layers
that do not yield it cannot. The same cell, its lateral strains held at zero:

```python
curves["held on its sides"] = crushed(sheet.weighed, held=True)
gain = mean(curves["held on its sides"]) / mean(curves["as weighed"])
print(f"held: {mean(curves['held on its sides']):.1f} MPa, {gain:.2f} times the free sheet")
# held: 84.2 MPa, 1.87 times the free sheet
```

```python
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLOURS = {"as weighed": "#257de0", "held on its sides": "#f47230", "as drawn": "#00b894"}

fig = Figure(figsize=(7.0, 4.2), layout="constrained")
ax = fig.subplots()
ax.axhline(sheet.plateau, color=MUTED, lw=1.0, ls=(0, (4, 3)))
ax.text(1.0, sheet.plateau + 1.5, "measured, mean to 50 %", color=MUTED, fontsize=9)
for name, curve in curves.items():
    ax.plot(100 * curve.strain, curve.stress, color=COLOURS[name], lw=2.0)
    ax.annotate(name, (100 * curve.strain[-1], curve.stress[-1]), (6, 0), va="center",
                textcoords="offset points", color=INK, fontsize=9)  # fmt: skip
ax.set(xlim=(0, 58), ylim=(0, 100), xlabel="compression [%]", ylabel="nominal stress [MPa]")
ax.set_title("A Schwarz P sheet of printed 316L, crushed", loc="left", color=INK, fontsize=11)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig("steel_blocks_crush.png", dpi=110)
```

```{image} _static/cases/steel_blocks_crush.png
:alt: the stress of the Schwarz P sheet against its compression, at the density drawn, at the density weighed, and held on its sides, beside the mean stress measured
```

## 5. The blocks of two kinds of cells

Columns side by side take the same compression, and their stresses add up by their areas: a
quarter of sheet and three quarters of struts should carry the mean of the two uniform blocks in
these proportions. So should a core, for the most part. Layers take the same force instead: the
block carries what its weaker layer does until that layer is crushed. Each is estimated twice: with
the sheet as it was tested, and with the sheet held, its measured stress times the gain above.

```python
rows = {}
for (pattern, lattice), block in sb.BLOCKS.items():
    if pattern == "uniform":
        continue
    share = sb.SHARES[pattern]
    struts = sb.BLOCKS["uniform", lattice].plateau
    readings = []
    for alone in (sheet.plateau, gain * sheet.plateau):
        mixed = share * alone + (1 - share) * struts
        readings.append(min(alone, struts) if pattern == "layers" else mixed)
    rows[pattern, lattice] = *readings, block.plateau
    free, held, measured = rows[pattern, lattice]
    print(f"{pattern:7s} {lattice}: {free:5.1f} free, {held:5.1f} held, {measured:5.1f} measured")
# layers  A:  49.5 free,  92.7 held,  82.0 measured
# layers  B:  49.5 free,  91.5 held,  82.3 measured
# layers  C:  49.5 free,  92.7 held,  85.3 measured
# column  A:  94.0 free, 104.8 held, 109.9 measured
# column  B:  81.0 free,  91.8 held,  94.3 measured
# column  C:  90.5 free, 101.3 held, 106.5 measured
# core    A: 101.4 free, 106.8 held, 110.8 measured
# core    B:  86.3 free,  91.7 held, 120.0 measured
# core    C:  97.4 free, 102.8 held, 124.5 measured
```

```python
fig = Figure(figsize=(7.0, 4.4), layout="constrained")
ax = fig.subplots()
at = np.arange(len(rows))[::-1]
free, held, measured = np.array(list(rows.values())).T
ax.hlines(at, free, held, color="#cfcfcf", lw=2.0, zorder=1)
for values, colour, name in (
    (free, "#257de0", "from the parts, the sheet free"),
    (held, "#f47230", "the sheet held on its sides"),
    (measured, INK, "measured"),
):
    ax.scatter(values, at, s=64, color=colour, edgecolor="white", lw=1.5, label=name, zorder=2)
ax.set_yticks(at, [f"{pattern}, {lattice}" for pattern, lattice in rows])
ax.set(xlim=(40, 130), xlabel="mean stress to the densification [MPa]")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(left=False)
fig.legend(loc="outside upper left", ncols=3, frameon=False, fontsize=9)
fig.savefig("steel_blocks_mixed.png", dpi=110)
```

```{image} _static/cases/steel_blocks_mixed.png
:alt: the mean stress of nine blocks of two kinds of cells, measured and estimated from their parts with the sheet free or held on its sides
```

**Columns.** The three blocks carry 16 to 18 % more than the mean of their parts. With the sheet
entirely held, 3 to 5 % would be left, and two of the blocks weigh 3 and 7 % more than their parts.
The hold is thus large enough to explain most of the gain, but this does not show that it does. All the cells
of a column yield together, and the struts hold the sheet only if they spread less than it does.
Two sheets of different densities spread alike, and side by side they gain nothing (§480). The
strut lattices would have to be crushed on the computer too, and the paper does not give all
their dimensions.

**Layers.** With the free sheet, they should carry 49.5 MPa until the sheet is crushed, a quarter of
the height of the block. They carry 82 to 85: far more than free sheets allow, and nine tenths of
what held ones do. Here the hold has a cause that can be checked: the stronger layers hardly deform while
the sheet is crushed between them, and keep it from spreading. Blocks computed in full show the
same (§480): a light sheet in layers between dense ones carries 1.8 times what it does alone.

**Cores.** The first is within 4 %. The stresses of the two others are not comparable with the
rest: the densification strain that follows from the paper's own energies is 50 % for them and
43 % for the uniform blocks of struts, whose stress is still rising there. Means up to different compressions
favour the specimen that was crushed further; `equal_compression` compares curves up to the same
one, and needs the curves.

```python
for key in (("uniform", "B"), ("core", "B"), ("uniform", "C"), ("core", "C")):
    block = sb.BLOCKS[key]
    print(*key, f"{block.energy * block.weighed * sb.DENSITY / block.plateau:.1%}")
# uniform B 42.7%
# core B 50.5%
# uniform C 42.8%
# core C 50.5%
```

## What to keep

* Weigh the lattice before computing it. `part_offset_for_density` turns the mass into the
  offset of the surfaces, for any model.
* A uniform block is not the right reference for a layer between stronger ones. Crush the
  weaker cell on the computer twice, free and held: `block_curves`
  ([behaviours](behaviours.md#blocks-of-several-kinds-of-cells)) takes either curve, and the layered
  blocks computed in full lie between the two.
* A mean of parts that is exceeded is not yet a synergy: check the masses, then the compression up to which
  the energies are taken, then what the cells could hold.

Not settled: the hardening of the measured curve, for which the curves of the authors would be needed;
the steel of this printer, whose own tension tests the paper does not give; and the strut lattices
themselves, whose printed dimensions are incomplete, and which are taken here as measured.

*Zhang, Han, Ji, Chen, Fang, Zhao & Ren (2027), The effect of multi-dimensional gradient hybrid modes on the mechanical
properties of biomimetic dandelion lattice structures, Structures 95, 113946.*
