# Case study: printed bow-tie cells, a ratio that depends on its marks

A bow-tie cell widens when it is pulled: its Poisson's ratio is negative. Giorleo, Fiorentino
and Pandini (2026) printed nine shapes of it in nylon, with short or with continuous glass fibres,
and measured the ratio with a camera that followed marks on the cells. They also pulled five
rows of cells. This case study predicts the ratios from the drawing of the cell, with no
fitted number, and the stiffness that the continuous fibres add from the path that the
article shows for them.

In short:

* **The ratio of the cells of 30 and 40 mm follows from the drawing**: 11 of 12 predictions agree with
  the tests within their uncertainty.
* **That of the cells of 20 mm does not.** The tests widen more than the model, in the tables
  and on the photographs.
* **The marks matter as much as the shape.** Moved by a millimetre, they change the ratio of the
  smallest cells by a third or more.
* **In five rows, two ratios differ by a factor of 2.3 to 2.9**: between the marks of one cell, and over
  a period of the lattice. The tables of the article look like a mix of the two.
* **The stiffness that the continuous fibres give is computed 16 % too high on average**, if their
  path lies where the article shows it: behind a bead of plain nylon, not at the surface.

The snippets follow each other in one session and take about a minute.

## 1. The cells

```python
import numpy as np
from matplotlib.figure import Figure

from morphogen.homogenization import Material
from morphogen.homogenization.plane_specimens import PlaneCell, PlaneSpecimen
from morphogen.printing.lined_walls import LinedWalls, Lining
from morphogen.validation import compare
from morphogen.validation import printed_auxetics as pa

SIZE = 0.8  # mm, the elements: a fifth of the walls
tests = {(t.cell, t.reinforcement): t for t in pa.SINGLE_CELLS}
CELLS = sorted({t.cell for t in pa.SINGLE_CELLS})
cells = {cell: pa.specimen(*cell, size=SIZE) for cell in CELLS}
UNIT = Material(young=1.0, poisson=pa.POISSON)  # MPa: the ratios do not depend on it
small = {cell: PlaneSpecimen(body.mesh, UNIT).elongate(1.0) for cell, body in cells.items()}
for cell in CELLS:
    print(
        f"{cell}: {cells[cell].ratio(small[cell]):.3f} with the marks on the axes of the walls, "
        f"measured {tests[cell, 'short'].ratio[0]:.2f} and {tests[cell, 'continuous'].ratio[0]:.2f}"
    )
```

A cell is given by its width `B` between the axes of the side walls (20, 30 or 40 mm) and by the
angle `α` between its ligaments and these walls (60, 70 or 80°). The walls are 4 mm thick, the sheet
2 mm, the axes of the two apexes 10 mm apart. The drawing also gives the radii of the corners, 1 mm
inside and 2 mm outside: `auxetic_lattice` draws them with its `corner_radius`. `pa.specimen` cuts
one cell with its two stems out of the lattice and meshes it.

With small strains and marks on the axes of the walls, the nine ratios fall within 0.010 of the tests
on average. That looks like a success, and it is not one yet: the photographs show the marks
elsewhere, and the tests did not stop at small strains.

## 2. Where the marks were

```python
for photo in pa.PHOTOGRAPHS:
    print(f"figure {photo.figure}, {photo.cell}, {photo.rows} rows: {np.round(photo.insets, 1)} mm")
INSET, SPREAD = pa.mark_insets()
print("mean", np.round(INSET, 2), "standard deviation", np.round(SPREAD, 2))
body, response = cells[20.0, 60.0], small[20.0, 60.0]
for photo in pa.PHOTOGRAPHS[:3]:
    marks = photo.marks.shifted(body.centre)
    print(f"figure {photo.figure}: {body.ratio(response, marks):.3f}")
```

The article puts the marks "at the corners" of the cell. Six of its specimens can be measured on its
photographs. Their corner marks lie 0.9 ± 0.5 mm inside the axes across and 1.3 ± 0.5 mm along,
and their apex marks 1.3 ± 0.5 mm outside.

A millimetre counts because the corners turn. Along the side wall, the displacement across
changes quickly, and a mark placed lower sees less of the widening. The same 20 mm, 60° cell has
a ratio of −0.16, −0.23 or −0.14 with the marks of its three photographed specimens, and −0.21
with marks on the axes.

## 3. The photographs

Photographs at half and at the end of the test show how far these same marks moved. This is
the sharpest comparison: the marks are known, and so is the strain.

```python
STEPS = np.linspace(0.01, 8.01, 9)  # mm, the elongations
for photo in pa.PHOTOGRAPHS:
    if not photo.readings:
        continue
    several = photo.rows > 1
    body = pa.specimen(
        *photo.cell,
        rows=photo.rows,
        columns=len(photo.marks.above),
        size=1.4 * SIZE if several else SIZE,
    )
    pulled = PlaneSpecimen(body.mesh, UNIT).elongate(STEPS * (1.5 if several else 1), large=True)
    marks = photo.marks.shifted(body.centre)
    for reading in photo.readings:
        found = body.ratio_at(pulled, reading.along, marks)
        print(
            f"{photo.cell}, {photo.rows} rows, at {reading.along:.2f}: predicted {found:.3f}, "
            f"read {reading.ratio:.3f} ± {reading.error:.3f}"
        )
        if several:
            found = body.period_ratio_at(pulled, reading.period, marks)
            print(
                f"  over a period: predicted {found:.3f}, "
                f"read {reading.period_ratio:.3f} ± {reading.period_error:.3f}"
            )
```

| Specimen (plain nylon) | Strain between the apexes | Predicted | Read on the photographs |
|---|---|---|---|
| 20 mm, 60° | 0.21 | −0.096 | −0.139 ± 0.008 |
| 30 mm, 70° | 0.25 | −0.070 | −0.066 ± 0.005 |
| 40 mm, 80° | 0.30 | −0.021 | −0.028 ± 0.004 |
| 20 mm, 60°, five rows, between the marks | 0.12 | −0.066 | −0.110 ± 0.008 |
| the same, over a period of the lattice | 0.12 | −0.128 | −0.213 ± 0.014 |

The two larger cells are predicted. The cell of 20 mm widens 1.5 times more than the model alone,
and 1.7 times more in rows. It has the stubbiest ligaments of the three, 11.5 mm long for 4 mm
thick, and by then its strains reach 13 % in places, where nylon no longer follows an elastic law.
The study does not show that this is the cause.

At the end of the test, with strains of 0.4 to 0.6 between the apexes, the elastic model is out
of its range. It still gives the cell of 40 mm (−0.004, read −0.004 ± 0.002), but the marks of the
cell of 20 mm have moved closer than at the start (+0.19), which it misses altogether (−0.05).

## 4. The nine cells

```python
LINING = Lining(**pa.LINING)  # mm: the path that the article shows


def lined(body, matrix, lining=LINING):
    """The stiffness of walls of a polymer of modulus ``matrix`` (MPa) lined with filament."""
    polymer = Material(young=matrix, poisson=pa.POISSON)
    return LinedWalls(body.mesh, lining).stiffness(pa.glass_filament(matrix=matrix), polymer)


def interval(cell, stiffness):
    """The mean ratio over the interval of the tests, and what the scatter of the marks adds."""
    body = cells[cell]
    pulled = PlaneSpecimen(body.mesh, stiffness).elongate(np.linspace(0.01, 4.01, 6), large=True)
    offsets = [INSET, *(INSET + np.diag(SPREAD))]
    middle, *moved = (body.interval_ratio(pulled, body.marks.inset(*o)) for o in offsets)
    return middle, float(np.linalg.norm(np.array(moved) - middle))


ROUNDING = 0.005 / 3**0.5  # of the tables, given to 0.01
ratios = {}
for (cell, name), test in tests.items():
    solid = UNIT if name == "short" else lined(cells[cell], 350.0)
    found, inputs = interval(cell, solid)
    data = float(np.hypot(test.ratio[1] / pa.REPEATS**0.5, ROUNDING))
    ratios[cell, name] = compare(found, test.ratio[0], inputs=inputs, data=data)
for width in (20.0, 30.0, 40.0):
    some = [c for (cell, _), c in ratios.items() if cell[0] == width]
    print(
        f"B = {width:.0f} mm: mean error {np.mean([c.error for c in some]):+.3f}, "
        f"u_val {np.mean([c.uncertainty for c in some]):.3f}, "
        f"{sum(c.consistent() for c in some)} of {len(some)} within 2 u_val"
    )
```

```python
INK, BLUE, ORANGE, AQUA = "#191919", "#257de0", "#f47230", "#00b894"
figure = Figure(figsize=(10, 4.4), layout="constrained")
left, right = figure.subplots(1, 2)
body = cells[20.0, 60.0]
corners = body.mesh.nodes - body.centre
left.tripcolor(
    *corners.T,
    body.mesh.elements[:, :3],
    np.zeros(len(body.mesh.elements)),
    cmap="Greys",
    vmin=-0.25,
    vmax=1,
)
for marks, style in [
    (body.marks.shifted(-body.centre), {"mfc": "white", "mec": INK, "label": "axes of the walls"}),
    *(
        (p.marks, {"mfc": ORANGE, "mec": "white", "label": "read on three photographs"})
        for p in pa.PHOTOGRAPHS[:3]
    ),
]:
    points = np.vstack([marks.upper, marks.lower, marks.above, marks.below])
    left.plot(*points.T, "o", ms=8, **style)
handles, labels = left.get_legend_handles_labels()
left.legend(handles[:2], labels[:2], fontsize=8, frameon=False, loc="center")
left.set(aspect="equal", title="the marks of the cell of 20 mm, 60°")
left.axis("off")
right.plot([-0.27, 0.12], [-0.27, 0.12], color=INK, lw=1)
for width, colour in ((20.0, BLUE), (30.0, ORANGE), (40.0, AQUA)):
    for name, marker in (("short", "o"), ("continuous", "s")):
        some = [c for (cell, n), c in ratios.items() if cell[0] == width and n == name]
        right.errorbar(
            [c.measured for c in some],
            [c.simulated for c in some],
            xerr=[c.data for c in some],
            yerr=[c.inputs for c in some],
            fmt=marker,
            ms=8,
            lw=1,
            color=colour,
            mec="white",
            label=f"{width:.0f} mm, {name} fibres",
        )
right.set(
    xlim=(-0.27, 0.01),
    ylim=(-0.27, 0.12),
    xlabel="measured",
    ylabel="predicted",
    title="Poisson's ratio between the marks",
)
right.spines[["top", "right"]].set_visible(False)
right.legend(fontsize=8, frameon=False, loc="lower right")
figure.savefig("printed_auxetics_ratios.png", dpi=100)
```

```{image} _static/cases/printed_auxetics_ratios.png
:alt: left, a bow-tie cell with the marks on the axes of its walls and those read on three photographs, a millimetre or so inside its corners; right, the Poisson's ratios of the eighteen series of single cells predicted against measured, close to the diagonal for the cells of 30 and 40 mm and above it for those of 20 mm
```

Here the prediction follows the tests as they were made: marks at their mean places, a ratio averaged
between 10 and 25 % of strain. The article shades this interval for one specimen; that it is
the same for all, and counted between the apexes, is an assumption. The bars are what the scatter
of the marks changes.

| Width | Mean error | Validation uncertainty | Within 2 u_val |
|---|---|---|---|
| 20 mm | +0.083 | 0.041 | 3 of 6 |
| 30 mm | +0.017 | 0.021 | 5 of 6 |
| 40 mm | +0.010 | 0.013 | 6 of 6 |

In 15 of the 18 series the tests widen more than the model, by about 0.01 or more; the other three
agree to 0.01. The cells of 20 mm repeat what the photographs said. Their marks also make them a weak
test, with an uncertainty of 0.03 to 0.05 on ratios of 0.05 to 0.24.

The continuous fibres make the computed ratio 0.01 to 0.05 more negative. The tests show a change of the
same sign or none, except for one cell.

## 5. Five rows, and two ratios

```python
rows = {}
for cell in pa.THREE:
    body = pa.specimen(*cell, rows=5, columns=3, size=1.4 * SIZE)
    lattice = pa.periodic_cell(*cell, size=SIZE)
    for name in ("plain", "continuous"):
        solids = [UNIT if name == "plain" else lined(b, 350.0) for b in (body, lattice)]
        pulled = PlaneSpecimen(body.mesh, solids[0]).elongate(1.0)
        between = body.ratio(pulled, body.marks.inset(*INSET))
        infinite = PlaneCell(lattice.mesh, solids[1])
        rows[cell, name] = (between, infinite.moduli()["nu21"])
        axes = body.ratio(pulled), lattice.ratio(infinite)
        print(
            f"{cell}, {name}: between the marks {between:.3f}, over a period "
            f"{rows[cell, name][1]:.3f}; on the axes {axes[0]:.3f}, in an infinite lattice "
            f"{axes[1]:.3f}"
        )
```

| Cell | Computed between the marks | Computed over a period | Measured, plain | Measured, short fibres | Measured, continuous |
|---|---|---|---|---|---|
| 20 mm, 60° | −0.09 | −0.13 | −0.25, −0.22 | −0.18 | −0.20 |
| 30 mm, 70° | −0.10 | −0.21 | −0.10, −0.11 | −0.21 | −0.22 |
| 40 mm, 80° | −0.04 | −0.09 | −0.05, −0.06 | −0.09 | −0.12 |

(Computed at small strains, in the plain polymer. With the filament, the ratios are −0.18, −0.15 and
−0.06 between the marks, −0.31, −0.34 and −0.14 over a period.)

In a lattice, the length from apex to apex is not the period. The rest of the period lies along the
side walls of the next row, and the period is 2.7 to 3.2 times that length. The apexes take 74, 92 and
98 % of the elongation of the three cells. The strain between them is thus larger than that of the
lattice, while the width is the same: the homogenized ratio is 2.3 to 2.9 times that between marks
on the axes. The central cell of the five rows already has the ratio of an
infinite lattice (−0.056 for −0.056, −0.075 for −0.074, −0.034 for −0.034).

This sheds light on a result of the article. It reports that fibres double the ratio of the five rows of
30 mm, from −0.10 to −0.22, while they leave that of the single cell alone. Short fibres stiffen a
wall in all its parts, and an elastic model cannot give them such an effect. But −0.10 is the ratio
between the marks, and −0.21 the ratio over a period. The same goes for the cells of 40 mm.
**A change of the length that the strain refers to would explain it.** The article does not say so, and
its raw data would settle it.

The cell of 20 mm shows the same ambiguity on one specimen. The table gives −0.25 for the plain
one; the photographs give −0.110 between its marks, as the article defines the ratio, and −0.213 over
a period.

## 6. The stiffness

```python
shape = {cell: float(small[cell].stiffness[0]) for cell in CELLS}  # N/mm for 1 MPa
moduli = np.array([tests[cell, "short"].stiffness[0] / shape[cell] for cell in CELLS])
print(f"short fibres: {moduli.mean():.0f} ± {moduli.std(ddof=1):.0f} MPa")
gains = {(t.cell, t.rows): t.gain[0] for t in pa.COMPARED if t.reinforcement == "continuous"}
NYLON = float(
    np.mean(
        [tests[c, "continuous"].stiffness[0] / gains[c, 1] / shape[c] for c in pa.THREE],
    )
)
print(f"plain nylon in crossed lines: {NYLON:.0f} MPa")

WIDE = Lining(1.6, offset=0.13, share=0.5)  # the same axis, the volume of filament of the article
stiffness = {}
for name, lining in (("as shown", LINING), ("wide", WIDE)):
    for cell in CELLS:
        solid = lined(cells[cell], NYLON, lining)
        pulled = PlaneSpecimen(cells[cell].mesh, solid).elongate(1.0)
        stiffness[name, cell] = float(pulled.stiffness[0])
    over = [stiffness[name, c] / tests[c, "continuous"].stiffness[0] for c in CELLS]
    mean, scatter = np.exp(np.mean(np.log(over))), np.exp(np.std(np.log(over), ddof=1))
    print(f"paths {name}: computed over measured {mean:.2f}, scatter {scatter:.2f}")
for cell in pa.THREE:
    body = pa.specimen(*cell, rows=5, columns=3, size=1.4 * SIZE)
    solids = Material(young=NYLON, poisson=pa.POISSON), lined(body, NYLON)
    plain, fibres = (PlaneSpecimen(body.mesh, s).elongate(1.0).stiffness[0] for s in solids)
    single = stiffness["as shown", cell] / NYLON / shape[cell]
    print(
        f"{cell}: gain of a single cell {single:.1f}, measured {gains[cell, 1]}; "
        f"of five rows {fibres / plain:.1f}, measured {gains[cell, 5]}"
    )
```

```python
figure = Figure(figsize=(10, 4.2), layout="constrained")
left, right = figure.subplots(1, 2)
places = np.arange(3)
for name, column, colour in (("between the marks", 0, BLUE), ("over a period", 1, AQUA)):
    values = [rows[c, "plain"][column] for c in pa.THREE]
    left.hlines(values, places - 0.38, places + 0.38, color=colour, lw=2, label=f"computed, {name}")
for group, marker, colour, shift in (("plain", "o", INK, -0.15), ("fibres", "s", ORANGE, 0.15)):
    for i, cell in enumerate(pa.THREE):
        some = [
            t.ratio
            for t in pa.COMPARED
            if t.cell == cell
            and t.rows == 5
            and t.reinforcement.startswith("plain") == (group == "plain")
        ]
        left.errorbar(
            i + shift + 0.12 * np.array([-0.5, 0.5]),
            *zip(*some, strict=True),
            fmt=marker,
            ms=7,
            lw=1,
            color=colour,
            mec="white",
            label=f"measured, {group}" if i == 0 else None,
        )
left.set_xticks(places, [f"{b:.0f} mm, {a:.0f}°" for b, a in pa.THREE])
left.set(ylim=(-0.36, 0), title="Poisson's ratio of the central cell of five rows")
left.legend(fontsize=8, frameon=False, loc="lower right")
right.plot([10, 200], [10, 200], color=INK, lw=1)
measured = np.array([tests[c, "continuous"].stiffness for c in CELLS]).T
for name, colour, marker in (("as shown", BLUE, "o"), ("wide", AQUA, "^")):
    label = {"as shown": "path as the article shows it", "wide": "path of the volume it gives"}[
        name
    ]
    right.errorbar(
        measured[0],
        [stiffness[name, c] for c in CELLS],
        xerr=measured[1],
        fmt=marker,
        ms=8,
        lw=1,
        color=colour,
        mec="white",
        label=label,
    )
right.set(
    xscale="log",
    yscale="log",
    xlim=(10, 200),
    ylim=(10, 200),
    aspect="equal",
    xlabel="measured (N/mm)",
    ylabel="computed (N/mm)",
    title="stiffness of the cells with continuous fibres",
)
for set_ticks in (right.set_xticks, right.set_yticks):
    set_ticks([10, 20, 50, 100, 200], [10, 20, 50, 100, 200])
right.minorticks_off()
right.legend(fontsize=8, frameon=False, loc="upper left")
for axes in (left, right):
    axes.spines[["top", "right"]].set_visible(False)
figure.savefig("printed_auxetics_rows.png", dpi=100)
```

```{image} _static/cases/printed_auxetics_rows.png
:alt: left, the Poisson's ratios of the central cells of five rows, computed between the marks and over a period of the lattice, with the measured ones, the plain cells of 30 and 40 mm near the first and the reinforced ones near the second; right, the stiffness of the cells with continuous fibres computed against measured, a little above the diagonal with the path that the article shows and well above it with a wider path
```

**Short fibres.** The shape sets how the stiffness varies between the nine cells. One modulus
fits them all, 3.2 GPa with a scatter of 9 %, where the stiffness itself varies by a factor of 7.6.
It is less than half the 7.4 GPa of the data sheet, which a mould or a well-aligned bar may give and
these walls do not.

**Continuous fibres.** Two paths follow each wall, in ten of the twenty layers. The article shows them in
the view of the slicer: the axis runs 0.93 mm from the surface, behind one bead of nylon. The
modulus of the filament comes from its data sheet, 21 GPa. That of the nylon, 0.35 GPa, is
identified on three plain cells: a fifth of the 1.7 GPa of its data sheet, a gap that the article
does not explain. The rest is computed.

| Cell | Gain of a single cell, computed (measured) | Gain of five rows, computed (measured) |
|---|---|---|
| 20 mm, 60° | 4.1 (4.1) | 3.6 (3.0) |
| 30 mm, 70° | 4.8 (5.0) | 4.0 (3.3) |
| 40 mm, 80° | 5.1 (4.4) | 4.6 (3.4) |

Over the nine single cells, the computed stiffness is 1.16 times the measured one, with a scatter
between cells of 1.14. The gains of the rows are 20 to 36 % too high.

The place of the path decides. A bending wall is stiffened by what lies far from its middle, and
half a millimetre there counts for much. The volume of filament that the article gives asks for
paths half as wide again. They would make the cells 1.6 times too stiff: the tests side with
the picture, not with the volume.

## 7. What the study says, and what it does not

* **Predicted without a fitted number**: the ratios of the cells of 30 and 40 mm.
* **Not predicted**: those of the cells of 20 mm. For the one
  with photographs, the model gives 60 to 70 % of what they show.
* **Identified**: one modulus for each polymer, on the stiffness of the cells.
* **Assumed**: a Poisson's ratio of 0.35 for the polymers, the same interval of strain for all the tests,
  and marks placed on every specimen as on the six photographs.
* **Read by morphoGen**: the marks and their displacements, on the photographs of the article. The
  authors gave no uncertainty for their own tracking.
* **A ratio between marks needs its marks.** To compare two cells, or a cell with a computation, give
  the places of the marks and the length that each strain refers to. Marks placed to 0.2 mm would
  halve the uncertainty of this study or better.

The stiffness was taken from Table 5 of the article, not from its Tables 7 and 10: some of
their moduli do not agree with the curves of its figures (the modulus of the plain rows of 20 mm along
the contours is 34 MPa in Table 7 and about 81 MPa on Fig. 9). The gains of Table 10 are used here as printed.

References:

* Giorleo, L., Fiorentino, A., Pandini, S. (2026). Mechanical response of fused filament
  fabrication-printed auxetic metamaterials reinforced with short and continuous glass fibers.
  *Mater. Sci. Addit. Manuf.*
  [doi:10.36922/MSAM026440109](https://doi.org/10.36922/MSAM026440109) (CC BY).
* Masters, I. G., Evans, K. E. (1996). Models for the elastic deformation of honeycombs.
  *Compos. Struct.* 35, 403–422.
  [doi:10.1016/S0263-8223(96)00054-2](https://doi.org/10.1016/S0263-8223(96)00054-2).
