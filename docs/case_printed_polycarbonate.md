# Case study: printed polycarbonate, its stiffness from its pores and its bonds

A part printed by extrusion is a stack of beads, and it is softer across them than along
them. How much of this comes from the voids between the beads, how much from the bonds that
hold them together, and how much from the polymer itself? This case study asks it for the
benchmark AMB2018-03 of NIST's AM Bench 2018, sheets of polycarbonate printed with all their
beads parallel (Cole et al. 2020). The porosity of the sheets, measured by tomography, sets
the shape of the beads; the stiffness of their stack is computed, and set against tension
tests at 0, 45 and 90 degrees from the beads, in the terms of ASME V&V 20.

The answer comes in three parts. The pores and the bonds that they leave explain the
stiffness across the beads, within the scatter of the tests. They do not explain why the
sheet is a fifth too soft along the beads, which no shape of pore can. And two traps lie on
the way: a scanner makes such pores look half as large as they are, and a grid of voxels
bonds beads that do not touch.

The snippets follow each other in one session and take about a minute.

## 1. Sheets of parallel beads, and what their tests say of each other

The sheets have 15 layers of 0.127 mm. Specimens 12.7 mm wide were cut from them, so that no
contour and no turn of a bead is left. `morphogen.validation.printed_polycarbonate` holds
the values of the paper's tables, and what morphoGen measured on its figures of the pores:

```python
import numpy as np
from matplotlib.figure import Figure
from scipy import ndimage

from morphogen import Domain
from morphogen.homogenization.postprocess import engineering_constants
from morphogen.validation import printed_polycarbonate as pc

for angle, tests in pc.TENSION.items():
    print(f"{angle}: E = {tests.young[0]:.2f} ± {tests.young[1]:.2f} GPa")
for name, (value, scatter) in pc.orthotropic_constants().items():
    print(f"{name} = {value:.3f} ± {scatter:.3f}")
```

Three tests at three angles overdetermine an elastic sheet, and these agree. The shear
modulus is 0.51 ± 0.11 GPa from the three Young's moduli, and 0.56 ± 0.10 GPa from the test at
45 degrees and its Poisson's ratio alone. The compliance that couples the two directions,
which must be the same read from either, is 0.167 ± 0.030 and 0.146 ± 0.063 per GPa. The paper
does not say what its ± stands for; it is taken as a standard deviation.

## 2. The beads that leave these pores

The tomography gives a porosity of 0.069. Beads laid side by side, their corners rounded,
leave voids of four arcs between them, and one rounding leaves this porosity. It also fixes
the height over which neighbours touch:

```python
section = pc.bead_section()
print(
    f"rounding {section.rounding:.2f}, bonded over {section.bonded:.0%} of the layer, "
    f"pores {2000 * section.pore:.0f} µm wide"
)
```

The beads touch over 26 % of the height of a layer, and their pores are 94 µm wide and high.
On the paper's figures, the median pore measures 62 by 48 µm. That is not a contradiction.
The voxels of the scans are 13.1 µm wide, a pore ends in cusps thinner than that, and a
single threshold cuts them off. The same scan of the model shows it, each voxel holding the
fraction of solid in it:

```python
VOXEL = pc.PRINTED_POLYCARBONATE["voxel"]
box = Domain(size=(VOXEL, 400 * VOXEL, 145 * VOXEL), periodic=False)
beads = section.model().generate(box)
scan = beads.voxelize(voxel_size=VOXEL, supersampling=6).data[0]
seen = scan < 0.5
labels, count = ndimage.label(seen, np.ones((3, 3)))
sizes = np.array(
    [[(s.stop - s.start) * VOXEL for s in pore] for pore in ndimage.find_objects(labels)]
)
width, height = np.median(sizes, axis=0)
print(
    f"seen by the scanner: {count} pores of {1000 * width:.0f} by {1000 * height:.0f} µm, "
    f"porosity {seen.mean():.3f}"
)

fine = beads.voxelize(voxel_size=VOXEL / 8).data[0]
part = (slice(0, 80), slice(0, 48))
figure = Figure(figsize=(10, 3.4), layout="constrained")
extent = (0.0, 80 * VOXEL, 0.0, 48 * VOXEL)
titles = ("the beads that leave a porosity of 0.069", "seen through voxels of 13.1 µm")
images = (fine[:640, :384] == 0, seen[part])
for axes, image, title in zip(figure.subplots(1, 2), images, titles, strict=True):
    axes.imshow(image.T, origin="lower", extent=extent, cmap="gray", interpolation="nearest")
    axes.set(title=title, xlabel="across the beads (mm)", ylabel="height (mm)")
figure.savefig("printed_pc_pores.png", dpi=100)
```

```{image} _static/cases/printed_pc_pores.png
:alt: the pores between rounded beads, white on black, four-pointed with thin ends, and the same pores as a tomograph shows them, small blocks of a few voxels
```

The scanner sees pores of 52 by 52 µm, within one voxel of those of the figures, and nine
tenths of the porosity. The bonds between the beads cannot be read from such a scan: taken
at its word, it would have them 60 % of a layer high instead of 26 %.

## 3. A grid of voxels bonds beads that do not touch

The stiffness of the stack is that of a periodic cell, one pitch by one layer. The cusps set
the same trap for the computation as for the scanner. An image sampled at the centres of its
voxels closes them, and each voxel closed is a bond that the beads do not have. `bead_image`
opens the voxels of the joints beyond the height bonded:

```python
VOXELS = 128  # across a bead
for voxels in (VOXELS // 2, VOXELS):
    closed = pc.sheet_moduli(pc.bead_stiffness(voxels=voxels, cusps=False))
    opened = pc.sheet_moduli(pc.bead_stiffness(voxels=voxels))
    for name, moduli in (("closed", closed), ("open", opened)):
        shown = ", ".join(f"{value:.3f} at {angle}°" for angle, value in moduli.items())
        print(f"{voxels} voxels, cusps {name}: E / Es = {shown}")
```

| Cell | 0° | 45° | 90° |
|---|---|---|---|
| Finite elements on the exact section | 0.931 | 0.702 | 0.611 |
| Cusps open, 128 voxels | 0.930 | 0.696 | 0.612 |
| `gap_sample`, 128 voxels | 0.931 | 0.689 | 0.606 |
| Cusps closed, 128 voxels | 0.932 | 0.778 | 0.713 |
| Cusps closed, 64 voxels | 0.931 | 0.814 | 0.765 |

The first row is the reference, a mesh that follows the arcs into their cusps (in
`tests/test_printed_polycarbonate.py`). With the cusps open, 128 voxels are within 1 % of it.
The third row is another way to the same end, written apart: `gap_sample`
([theory notes](theory.md) §373) gives the voxels that a thin gap crosses the stiffness of a
sheet cut along it. It is within 2 % here, and serves any beads, those whose layers cross among
them, where opening the joints of a cell serves only parallel ones.
With the cusps closed, 128 voxels are 17 % too stiff across the beads, and halving the voxels
removes only about a third of the error. Along the beads nothing changes: the modulus there is
that of the polymer times the fraction of solid, whatever the shape of the pores.

## 4. Against the tests

Two polymers are tried. The first is that of the moulded specimens, 2.73 GPa: the three
angles are then predictions. The second is the one that the test along the beads demands,
2.04 / 0.930 = 2.19 GPa: 45 and 90 degrees are then predictions, of the pores and the bonds
alone. The validation uncertainty gathers the scatter of the tests, that of the polymer, 1 %
for the numerics, and the inputs of the cell: the porosity (± 0.0076), the pitch (± 0.010 mm)
and Poisson's ratio (± 0.09).

```python
stiffness = pc.bead_stiffness(voxels=VOXELS)
results = {}
for polymer in ("moulded", "printed"):
    inputs = pc.cell_uncertainties(polymer=polymer, voxels=VOXELS)
    results[polymer] = pc.compare_moduli(stiffness, polymer=polymer, numerical=0.01, inputs=inputs)
    for angle, item in results[polymer].items():
        print(
            f"{polymer} polymer, {angle}°: {item.simulated:.2f} GPa computed, "
            f"{item.measured:.2f} measured, error {item.error:+.2f} ± {item.uncertainty:.2f}"
        )
constants = engineering_constants(stiffness)
young = pc.TENSION[0].young[0] / constants["E1"]
print(f"nu21 = {constants['nu21']:.2f}, G12 = {young * constants['G12']:.2f} GPa")
```

| | Measured (GPa) | Moulded polymer | Error | Printed polymer | Error |
|---|---|---|---|---|---|
| 0° | 2.04 ± 0.07 | 2.54 | +0.50 ± 0.14 | — | — |
| 45° | 1.44 ± 0.21 | 1.90 | +0.46 ± 0.25 | 1.53 | +0.09 ± 0.22 |
| 90° | 1.51 ± 0.20 | 1.67 | +0.16 ± 0.24 | 1.34 | −0.17 ± 0.22 |

With the polymer that the test along the beads demands, the two predictions lie within one
validation uncertainty of the tests. So do the constants that were not used: a shear modulus
of 0.56 GPa (0.51 and 0.56 measured) and a Poisson's ratio of 0.26 across the beads
(0.22 ± 0.09). With the moulded polymer, the modulus along the beads is 3.5 validation
uncertainties too high.

## 5. How well are the beads bonded?

The porosity fixes the height bonded only if the beads have the shape assumed. The cell is
now computed with other heights at the same porosity: beads rounder and pressed into each
other for more, beads that touch without holding for less. The ratios of the moduli to that
along the beads leave the polymer out:

```python
heights = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5])
computed = [pc.sheet_moduli(pc.bead_stiffness(bonded=b, voxels=VOXELS)) for b in heights]
ratios = {a: np.array([m[a] / m[0] for m in computed]) for a in (45, 90)}
along = pc.TENSION[0].young
bonds = {}
for angle, curve in ratios.items():
    value, scatter = pc.TENSION[angle].young
    measured = value / along[0]
    spread = measured * np.hypot(scatter / value, along[1] / along[0])
    bonds[angle] = np.interp([measured - spread, measured, measured + spread], curve, heights)
    low, middle, high = bonds[angle]
    print(
        f"{angle}°: E / E0 = {measured:.2f} ± {spread:.2f}, bonded over {middle:.0%} "
        f"of the layer ({low:.0%} to {high:.0%})"
    )

INK, BLUE, ORANGE, AQUA, VIOLET = "#191919", "#257de0", "#f47230", "#00b894", "#6a4ce2"
figure = Figure(figsize=(10, 3.9), layout="constrained")
left, right = figure.subplots(1, 2)
rows = [("measured", INK, "o", 0.0, {a: pc.TENSION[a].young for a in pc.ANGLES})]
for name, colour, marker, shift in (("printed", BLUE, "s", 0.16), ("moulded", ORANGE, "D", -0.16)):
    bars = {
        a: (item.simulated, np.hypot(item.inputs, item.numerical))
        for a, item in results[name].items()
    }
    rows.append((f"computed, {name} polymer", colour, marker, shift, bars))
for label, colour, marker, shift, bars in rows:
    x = [pc.ANGLES.index(a) + shift for a in bars]
    y, spread = np.array(list(bars.values())).T
    left.errorbar(x, y, spread, fmt=marker, ms=7, color=colour, capsize=3, lw=1.5, label=label)
left.set(
    xticks=range(3),
    xticklabels=[f"{a}°" for a in pc.ANGLES],
    xlabel="angle of the load from the beads",
    ylabel="Young's modulus (GPa)",
    ylim=(1.0, 3.0),
)
left.legend(fontsize=8, frameon=False)
for (angle, curve), colour in zip(ratios.items(), (AQUA, VIOLET), strict=True):
    right.plot(100 * heights, curve, color=colour, lw=2, label=f"computed, {angle}°")
    low, middle, high = np.interp(bonds[angle], heights, curve)
    right.errorbar(
        100 * bonds[angle][1],
        middle,
        [[middle - low], [high - middle]],
        fmt="o",
        ms=7,
        color=colour,
        capsize=3,
        lw=1.5,
        label=f"measured, {angle}°",
    )
right.axvline(100 * section.bonded, color="#666666", lw=1, ls="--")
right.text(100 * section.bonded + 0.8, 0.36, "beads side by side", color="#666666", fontsize=8)
right.set(
    xlabel="height bonded (% of a layer)",
    ylabel="Young's modulus over that along the beads",
    ylim=(0.3, 1.0),
)
right.legend(fontsize=8, frameon=False)
for axes in (left, right):
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(axis="y", color="0.92", lw=0.8)
    axes.set_axisbelow(True)
figure.savefig("printed_pc_moduli.png", dpi=100)
```

```{image} _static/cases/printed_pc_moduli.png
:alt: left, Young's moduli at 0, 45 and 90 degrees from the beads, measured and computed with two polymers; right, the moduli across the beads against the height bonded, with the two tests placed on their curves
```

The test at 90 degrees asks for beads bonded over 36 % of the layer (24 to 49 % within one
standard deviation), the one at 45 degrees for 21 % (12 to 35 %). Both hold between 24 and
35 %, and the 26 % that the porosity gives lies there. The micrographs of the paper agree in
kind: the surface of a specimen broken at 90 degrees shows beads bonded over a part of their
height, in places not at all.

## 6. What the study says, and what it does not

* **The pores and the bonds explain the anisotropy of the stiffness.** One measured number,
  the porosity, gives the shape of the beads, and the stiffness across them follows within
  the scatter of the tests. The scatter is wide, 13 to 15 % of each modulus: these tests would
  not tell this model from one wrong by a tenth.
* **They do not explain the level.** Along the beads the modulus is that of the polymer times
  0.93. The sheet is 20 % softer than that. The printed polymer may be softer than the moulded
  one, or the section that carries the load smaller than the one measured outside the
  specimen; the published data do not tell the two apart. The indentations of the paper do not
  point to a softer polymer: 2.5 to 4.6 GPa, on the first micrometre of the surface.
* **Neither the scan nor plain voxels show the bonds.** Both close or lose the cusps, and
  err in opposite ways: the scan loses porosity, the voxels add stiffness. Where rounded
  bodies touch, the size of the contact is an input to state, not a result to read from an
  image.
* **The shape of the pores is idealized.** The pores of the figures are rather triangular,
  flat on one side, as beads laid on a flat layer are; those of the model are symmetric.
* **The strength is not modelled.** Across the beads the sheets broke at 10.4 MPa, a fifth of
  their strength along them. That is the business of the welds, not of the elastic stack.

Reference: D. P. Cole, F. Gardea, T. C. Henry, J. E. Seppala, E. J. Garboczi, K. D. Migler,
C. M. Shumeyko, J. R. Westrich, S. V. Orski, J. L. Gair, *AMB2018-03: Benchmark physical
property measurements for material extrusion additive manufacturing of polycarbonate*,
Integrating Materials and Manufacturing Innovation 9, 358–375 (2020),
[doi:10.1007/s40192-020-00188-y](https://doi.org/10.1007/s40192-020-00188-y).
