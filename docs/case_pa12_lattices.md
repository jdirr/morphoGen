# Case study: why small printed lattices are softer than they should be

A lattice is designed with the modulus of the polymer it is printed in, and theory says that
the size of its cell does not matter: an elastic solid knows no length, so a cell with struts
of half a millimetre and the same cell ten times larger have one modulus. Cobian et al. (2024)
sintered one cell of polyamide 12 at five sizes and crushed it. The largest was as stiff as
designed. The smallest was four times softer.

This case study follows the loss from the bulk polymer to the struts, to the cell and to the
lattice of a thousand cells, and removes the explanations one by one. Its data are those of the
paper and of its record on Zenodo (CC BY 4.0), which also holds 230 tensions of single struts
that the paper mentions without reporting them; `morphogen.validation.polyamide_lattices`
ships what morphoGen measured on every curve, and `fetch` downloads the curves.

The snippets follow each other in one session and take about two minutes.

## 1. One shape, five sizes

The cell has struts along the edges of a cube and along its body diagonals, seven diameters
from node to node, between two plates. Its struts have 0.5, 0.7, 1.0, 1.5 or 5.0 mm (the cells
of 0.7 mm have the dimensions of struts of 0.75, which are used here):

```python
import numpy as np
from matplotlib.figure import Figure

from morphogen.homogenization import VOID, Material, homogenize
from morphogen.validation import polyamide_lattices as pl

cells, strengths = {}, {}
for d in pl.CELLS:
    tests = [t for t in pl.pa12_tests("cell") if t.diameter == d]
    size = 0.75 if d == 0.7 else d
    cells[size] = np.mean([t.modulus for t in tests])
    strengths[size] = np.mean([t.strength for t in tests])
    print(
        f"{d} mm: {cells[size]:.0f} MPa, broken at {strengths[size]:.1f} MPa ({len(tests)} cells)"
    )
# 0.5 mm: 21 MPa, broken at 1.4 MPa (4 cells)
# 0.7 mm: 33 MPa, broken at 1.7 MPa (3 cells)
# 1.0 mm: 31 MPa, broken at 1.6 MPa (3 cells)
# 1.5 mm: 47 MPa, broken at 2.6 MPa (3 cells)
# 5.0 mm: 86 MPa, broken at 3.0 MPa (4 cells)
```

The moduli are the steepest slopes of the curves over 1 % of strain, on the clear height
between the plates; the paper gives 21, 29, 29, 44 and 84 MPa.

## 2. What the design gives

The bulk polymer has a modulus of 1590 MPa and a Poisson's ratio of 0.4 (the paper's values).
The FFT solver computes the cell with its plates; its strain is brought to the clear height, 7
of the 9 diameters:

```python
PER_DIAMETER = 8  # voxels across a strut
image = pl.cell_image(PER_DIAMETER)
bulk = Material(**pl.BULK)
result = homogenize(image, {0: VOID, 1: bulk}, properties=["stiffness"], tol=1e-5)
across = (image.data.shape[0] / PER_DIAMETER / 8.0) ** 2  # the margin around the cell
design = result["stiffness.periodic"]["E3"] * across * 7.0 / 9.0
print(f"as designed: {design:.1f} MPa (the paper: {pl.CELLS[0.5]['design']} MPa)")
for size, modulus in cells.items():
    print(f"{size} mm: {modulus / design:.0%} of the design")
# as designed: 85.0 MPa (the paper: 85.15 MPa)
# 0.5 mm: 25% of the design
# 0.75 mm: 38% of the design
# 1.0 mm: 37% of the design
# 1.5 mm: 56% of the design
# 5.0 mm: 101% of the design
```

The computation agrees with the paper's, made with another FFT code on 256³ voxels (12 voxels
per diameter give 82.7 MPa), and with the largest cell, whose struts are thick enough to be
bulk polymer. The model of the cell is therefore right, and so is the polymer's modulus: what
is wrong is to take this modulus for thin struts.

## 3. The surface is not to blame

Sintered struts are rough, not quite round and porous. `SINTERED_PA12` holds the surface of
struts built in layers of 0.1 mm from a powder of 55 µm. Its two free numbers, the excess of
the undersides and the offset of the beam, bring the struts to the diameters that the paper
measured on tomographies. The mechanical diameter is that of the round bar as stiff in tension
as the strut:

```python
from morphogen.lattices import SINTERED_PA12, effective_diameters

VOXEL = 0.03  # mm
ANGLES = {"H": 0.0, "T": 45.0, "V": 90.0}  # flat, oblique, upright
gaps, areas = [], []
for d, measured in pl.STRUT_DIAMETERS.items():
    size = 0.75 if d == 0.7 else d
    rows = effective_diameters(size, list(ANGLES.values()), SINTERED_PA12, seeds=(0,),
                               voxel_size=VOXEL, length=1.2, bending=False, tol=1e-3)  # fmt: skip
    for direction, row in zip(ANGLES, rows):
        gaps.append(row["volume"] - measured[direction])
        areas.append(row["factor"] ** 2)
        print(f"{d} mm {direction}: {row['volume']:.2f} mm, measured {measured[direction]:.2f}; "
              f"stiffness {row['factor'] ** 2:.0%}")  # fmt: skip
porosity = pl.POROSITY
print(f"diameters to {np.sqrt(np.mean(np.square(gaps))):.2f} mm; the struts keep "
      f"{min(areas):.0%} to {max(areas):.0%} of their stiffness, the pores take "
      f"about {2 * porosity:.0%}")  # fmt: skip
# 0.7 mm H: 0.79 mm, measured 0.82; stiffness 109%
# 0.7 mm T: 0.76 mm, measured 0.70; stiffness 96%
# 0.7 mm V: 0.73 mm, measured 0.75; stiffness 93%
# 1.0 mm H: 1.04 mm, measured 1.06; stiffness 107%
# 1.0 mm T: 1.01 mm, measured 0.98; stiffness 97%
# 1.0 mm V: 0.99 mm, measured 0.98; stiffness 95%
# 1.5 mm H: 1.53 mm, measured 1.50; stiffness 102%
# 1.5 mm T: 1.51 mm, measured 1.41; stiffness 98%
# 1.5 mm V: 1.48 mm, measured 1.49; stiffness 96%
# diameters to 0.04 mm; the struts keep 93% to 109% of their stiffness, the pores take about 6%
```

The surface takes a few per cent, and the pores, 3 % of the volume and isolated, about twice
their fraction. The paper came to the same answer by another way: the cells computed on their
own tomographies have between 90 % and 107 % of the modulus of the design.

## 4. The single struts

The record holds the tension of 230 struts, printed flat (H), oblique (T) and upright (V), at
four rates. Their strength is the measure to read: it owes nothing to the extension of the
crosshead, in which the ends of so small a specimen count as much as the strut. The bulk law
gives the strength of the thick polymer at each rate:

```python
from morphogen.homogenization.thermoplastics import POLYMERS, Thermoplastic

law = Thermoplastic(**POLYMERS["pa12_vertical"])


def bulk_strength(rate):
    """The largest nominal stress of the bulk polymer in tension at a strain rate (1/s)."""
    strain = np.linspace(0.0, 0.1, 60)
    return law.uniaxial(strain, strain / rate).stress.max()


struts = {}
for direction in "VTH":
    for d in (0.5, 0.7, 1.0, 1.5):
        size = 0.75 if d == 0.7 else d
        by_rate = {}
        for t in pl.pa12_tests("strut"):
            if t.diameter == d and t.direction == direction:
                by_rate.setdefault(t.rate, []).append(t.strength * (d / size) ** 2)
        struts[direction, size] = {
            rate: np.mean(values) / bulk_strength(rate) for rate, values in sorted(by_rate.items())
        }
for (direction, size), ratios in struts.items():
    print(direction, size, " ".join(f"{rate:g}/s {r:.0%}" for rate, r in ratios.items()))
# V 0.5 0.00278/s 51% 0.0167/s 65% 0.167/s 77% 1.67/s 52%
# V 0.75 0.00278/s 56% 0.0167/s 64% 0.167/s 54% 1.67/s 34%
# V 1.0 0.00278/s 83% 0.0167/s 77% 0.167/s 75% 1.67/s 52%
# V 1.5 0.00278/s 91% 0.0167/s 95% 0.167/s 88% 1.67/s 86%
# T 0.5 0.00278/s 17% 0.0167/s 18% 0.167/s 22% 1.67/s 9%
# T 0.75 0.00278/s 42% 0.0167/s 39% 0.167/s 34% 1.67/s 19%
# T 1.0 0.00278/s 66% 0.0167/s 59% 0.167/s 52% 1.67/s 48%
# T 1.5 0.00278/s 77% 0.0167/s 69% 0.167/s 67% 1.67/s 72%
# H 0.5 0.00278/s 23%
# H 0.75 0.00278/s 56% 0.0167/s 61% 0.167/s 51% 1.67/s 40%
# H 1.0 0.00278/s 33% 0.0167/s 47% 0.167/s 57% 1.67/s 30%
# H 1.5 0.00278/s 90% 0.0167/s 89% 0.167/s 86% 1.67/s 76%
```

The upright struts of 1.5 mm follow the bulk law: they gain a quarter of strength over three
decades of rate and keep about nine tenths of the bulk's. The thinner the strut, the weaker,
the oblique ones most and the upright ones least. The thin struts also break at the fastest
rate before they can use the strength that the rate gives: they have become brittle.

One number describes this loss roughly, the depth of a skin that is there but bears nothing: a
strut of diameter $d$ then works as one of $d - 2t$, and keeps $(1 - 2t/d)^2$ of its strength.

```python
from scipy.optimize import least_squares


def skin(sizes, kept):
    """The depth (mm) of the idle skin that leaves the fractions ``kept`` of the sections, and
    the root mean square of the gaps."""
    sizes, kept = np.asarray(sizes), np.asarray(kept)
    fit = least_squares(lambda t: (1.0 - 2.0 * t[0] / sizes) ** 2 - kept, [0.05])
    return fit.x[0], np.sqrt(np.mean(fit.fun**2))


depths = {}
for direction in "VTH":
    points = [(size, r) for (k, size), ratios in struts.items() if k == direction
              for rate, r in ratios.items() if rate < 1.0]  # fmt: skip
    depths[direction] = skin(*zip(*points))
    print(f"{direction}: a skin of {depths[direction][0]:.2f} mm, to {depths[direction][1]:.0%}")
# V: a skin of 0.06 mm, to 10%
# T: a skin of 0.13 mm, to 6%
# H: a skin of 0.11 mm, to 14%
```

The skin is one or two grains of powder deep, about one layer. The tomography does not see
it, for the grains are there; nor does the indentation of a grain, which is as stiff as the
bulk. What is missing lies between the grains, stuck without having melted together: the machine
draws struts thinner than about a millimetre with its contour pass alone, which brings less
heat than the pass that fills a section, and the paper finds more unmelted powder in them.

## 5. From the struts to the cell

The cell carries its load by the struts: a polymer that keeps a fraction of its section gives
the cell about that fraction of its modulus and of its strength. At collapse the four vertical
edges and the four diagonals, at the angle $\theta$ of $\cos\theta = 1/\sqrt3$ to the load,
all yield, which bounds the strength by
$4 \cdot \tfrac{\pi}{4} d^2 (1 + \cos\theta)\, \sigma_y / (8d)^2 = 0.077\, \sigma_y$:

```python
sizes = np.array(list(cells))
collapse = np.pi / 64.0 * (1.0 + 1.0 / np.sqrt(3.0)) * bulk_strength(pl.RATE)
kept = {
    "modulus": np.array(list(cells.values())) / design,
    "strength": np.array(list(strengths.values())) / collapse,
}
oblique = (1.0 - 2.0 * depths["T"][0] / sizes) ** 2
print("the skin of the oblique struts:", oblique.round(2))
for name, values in kept.items():
    depth, gap = skin(sizes, values)
    print(f"{name} of the cells:", values.round(2), f"a skin of {depth:.2f} mm, to {gap:.0%}")
# the skin of the oblique struts: [0.22 0.42 0.54 0.68 0.9 ]
# modulus of the cells: [0.25 0.38 0.37 0.56 1.01] a skin of 0.15 mm, to 10%
# strength of the cells: [0.42 0.5  0.47 0.77 0.89] a skin of 0.11 mm, to 8%
```

The struts, tested alone and in tension, thus foretell the cells: with the skin of the oblique
struts and no other number, the modulus of the five cells comes within 17 points of the
design's, and most of the factor of four between them is there. The skin is not the whole
story, since the cells of 1.0 mm are no stiffer than those of 0.75.

```python
fig = Figure(figsize=(10.0, 4.0), layout="constrained")
left, right = fig.subplots(1, 2, sharey=True)
line = np.geomspace(0.4, 6.0, 100)
for ax in (left, right):
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set(xscale="log", ylim=(0.0, 1.15), xlabel="diameter of the struts [mm]")
    ax.set_xticks([0.5, 0.75, 1.0, 1.5, 5.0], ["0.5", "0.75", "1", "1.5", "5"], minor=False)
    ax.set_xticks([], minor=True)
for direction, marker, colour in (("V", "^", "C0"), ("T", "D", "C1"), ("H", "s", "C2")):
    x = [size for k, size in struts if k == direction]
    y = [np.mean([r for rate, r in struts[direction, s].items() if rate < 1.0]) for s in x]
    label = {"V": "upright", "T": "oblique", "H": "flat"}[direction]
    left.plot(x, y, marker, color=colour, label=f"{label} struts")
    left.plot(line, (1.0 - 2.0 * depths[direction][0] / line) ** 2, color=colour, lw=1.0)
left.set(ylabel="fraction of the bulk", title="strength of the single struts")
right.plot(sizes, kept["modulus"], "o", color="k", label="modulus of the cells")
right.plot(sizes, kept["strength"], "o", color="k", mfc="none", label="strength of the cells")
right.plot(line, (1.0 - 2.0 * depths["T"][0] / line) ** 2, color="C1", lw=1.0,
           label="skin of the oblique struts")  # fmt: skip
right.set_title("the cells against their design")
for ax in (left, right):
    ax.legend(frameon=False, loc="lower right")
fig.savefig("pa12_lattices_size.png", dpi=110)
```

```{image} _static/cases/pa12_lattices_size.png
:alt: the strength of single struts and the modulus and strength of single cells of polyamide 12, over those of the bulk, against the diameter of the struts
```

## 6. A thousand cells

The paper also crushed lattices of 10 × 10 × 10 cells with struts of 0.5 and 1.0 mm. A frame of
beams computes them, its ends held as by plates that grip:

```python
from morphogen.lattices import analyze, displacement, fixed, lattice_structure

CELLS_ACROSS = 10
frame = lattice_structure(cells=(CELLS_ACROSS,) * 3, cell_size=7.0,
                          families=("cubic", "bcc"), radius=0.5)  # fmt: skip
height = 7.0 * CELLS_ACROSS
pressed = [
    fixed({"plane": {"z": "min"}}),
    displacement({"plane": {"z": "max"}}, [0, 0, -0.01 * height, 0, 0, 0]),
]
bent = analyze(frame, pressed, dict(pl.BULK), units="MPa mm")
force = bent.supports()[0]["force"][2]
lattice = force / (height + 1.0) ** 2 / 0.01
paper = pl.LATTICES[1.0]["computed"]
print(f"the lattice as designed: {lattice:.0f} MPa (the paper: {paper} MPa)")
for d in pl.LATTICES:
    measured = np.mean([t.modulus for t in pl.pa12_tests("lattice") if t.diameter == d])
    print(f"{d} mm: {measured:.0f} MPa, {measured / lattice:.0%} of the design; "
          f"its single cell {cells[d] / design:.0%}")  # fmt: skip
# the lattice as designed: 50 MPa (the paper: 47.95 MPa)
# 0.5 mm: 42 MPa, 84% of the design; its single cell 25%
# 1.0 mm: 36 MPa, 72% of the design; its single cell 37%
```

In the lattice the same struts keep three quarters of the design, and the thinnest are no
worse than the thicker (the four lattices of 0.5 mm scatter by 7 MPa; the paper reads 36 MPa for
both). The skin is therefore not a property of a diameter: it depends on the heat that the
strut receives. The laser passes over the same region again and again while it draws a
thousand cells, and the powder between them stays warm. The paper sees it in the polymer
itself, whose crystals in the lattices are those of annealed polyamide.

## 7. What to take from it

- **The size of the specimen is part of the material.** A sintered polymer has the modulus of
  its data sheet in sections of several millimetres. In the struts of single cells, half a
  millimetre to a millimetre and a half thick, it kept 25 to 56 % of it here.
- **Neither the design nor the scan shows the loss.** A computation on the tomography of the
  cell gives the modulus of the design to 10 %. A twin of the geometry needs the modulus of
  the strut as printed.
- **Strengths of single struts tell more than their moduli.** On struts of 5 mm the crosshead
  reads the ends of the specimen with the strut: the moduli of the upright struts even rise,
  from 760 to 990 MPa, as they get thinner, and would have hidden the effect.
- **Test a block of cells, not a cell.** The single cell is a pessimistic specimen of its
  lattice: 25 % and 37 % of the design against 84 % and 72 %. A block printed in the machine,
  the position and the density of the part is the specimen to calibrate on.

To design with it, give the struts the modulus that a block of cells measured, by its ratio to
the computed one, and keep the surface apart: `as_built` changes the diameters of the struts by
their angle ([struts as built](lattices.md#10-struts-as-built-by-powder-bed-fusion)), the
material carries the rest.

## What is checked

The design cell agrees with the published FFT computation within 1 % on the voxels of this
page, and within 3 % on finer ones; the frame agrees with the published finite elements of the
lattice within 5 %. The bulk law reproduces the published runs of its authors
([thermoplastic polymers](behaviours.md#thermoplastic-polymers)). What remains uncertain is the
comparison itself: three to five specimens of each size, from one machine and one powder, half
of it recycled; the skin is a description with one number, not a model of sintering. The paper
gives a volume fraction of 0.074 for the cells; their dimensions, used here, give 0.16 with the
edges whole.

## References

- L. Cobian, E. Maire, J. Adrien, U. Freitas, J. P. Fernandez-Blazquez, M. A. Monclus,
  J. Segurado (2024), Effect of sample dimensions on the stiffness of PA12 lattice materials
  fabricated using powder bed fusion, *Additive Manufacturing* 93, 104382,
  [doi:10.1016/j.addma.2024.104382](https://doi.org/10.1016/j.addma.2024.104382); its data:
  Zenodo, [doi:10.5281/zenodo.13747315](https://doi.org/10.5281/zenodo.13747315), CC BY 4.0.
- V.-D. Nguyen, F. Lani, T. Pardoen, X. P. Morelle, L. Noels (2016), A large strain hyperelastic
  viscoelastic-viscoplastic-damage constitutive model based on a multi-mechanism non-local
  damage continuum for amorphous glassy polymers, *International Journal of Solids and
  Structures* 96, 192–216,
  [doi:10.1016/j.ijsolstr.2016.06.008](https://doi.org/10.1016/j.ijsolstr.2016.06.008): the
  bulk law.
