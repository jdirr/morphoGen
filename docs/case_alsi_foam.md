# Case study: a closed-cell aluminium foam, its stiffness from its tomography

Closed-cell aluminium foams are made by melting a compacted powder of the alloy with a
foaming agent, titanium hydride, whose hydrogen blows the cells; they absorb impacts, damp
vibrations and stiffen light panels. Their stiffness is that of their walls and of the way
the walls are arranged, so that a tomography of a specimen should predict it. Schlüter et
al. (2025) checked this on three specimens of an AlSi10Mg foam: they scanned them by X-ray
microscopy, measured the modulus of their walls by nanoindentation, compressed them along
two axes while digital image correlation measured their strains, and computed their
stiffness by finite elements on meshes of the scans. They published all of it on Zenodo
under the CC BY 4.0 licence.

This case study does the computation again with morphoGen, from the same data:

* the three segmented volumes, their porosity, their cells and their walls;
* the modulus of the walls from the 306 indents, and its scatter;
* the moduli measured by the tests, from the strains of the correlation;
* the stiffness of each specimen by the FFT solver of voxel images, compressed between
  platens along x and y as in the tests; the effect of the resolution;
* the comparison with the tests, with the authors' own homogenization and simulations, and
  with the scaling of Gibson and Ashby.

`morphogen.validation.alsi_foam` holds the record: the files, their sums, their readers.
The archives of the record weigh 2.2 GB without the scans; `fetch` reads their tables of
contents by HTTP range requests and takes out only the members that the page reads, each
checked against its SHA-256 sum.

The snippets follow each other in one session and take about five minutes, and a minute
more to fetch the data the first time; the tests of morphoGen run them on blocks of
the specimens and coarser voxels.

## 1. The specimens

The voxels of the volumes are 60.6 µm wide, four times those of the scans (15.1 µm): the
size that the authors' meshes of them give (`af.VOXEL`). Each holds a plate of foam, its
thickness along z, in the air; x and y are the axes of the tests and of the authors'
tensors. `af.volume` cuts each to the box of its solid, 0 the pores and 1 the walls:

```python
import numpy as np
from matplotlib.figure import Figure

from morphogen.validation import alsi_foam as af

DATA = "alsi_foam"  # the folder of the data, fetched once
af.fetch(DATA)
specimens = {name: af.volume(DATA, name) for name in af.SPECIMENS}
for name, image in specimens.items():
    lx, ly, lz = image.size
    ends = 100 * image.data[[0, -1]].mean(axis=(1, 2))
    print(f"{name}: {image.shape} voxels, {lx:.2f} x {ly:.2f} x {lz:.2f} mm, "
          f"solid {image.data.mean():.3f}, sections {ly * lz:.1f} (x) and {lx * lz:.1f} (y) mm², "
          f"solid in the end slices along x {ends[0]:.1f} and {ends[1]:.1f} %")  # fmt: skip
# A: (367, 365, 50) voxels, 22.22 x 22.10 x 3.03 mm, solid 0.258, sections 66.9 (x) and 67.3 (y) mm², solid in the end slices along x 0.6 and 0.0 %
# B: (368, 369, 50) voxels, 22.28 x 22.34 x 3.03 mm, solid 0.280, sections 67.7 (x) and 67.5 (y) mm², solid in the end slices along x 0.0 and 0.0 %
# C: (370, 371, 60) voxels, 22.41 x 22.47 x 3.63 mm, solid 0.279, sections 81.6 (x) and 81.4 (y) mm², solid in the end slices along x 0.8 and 0.1 %
```

The specimens are plates of 22 × 22 mm, 3.0 and 3.6 mm thick, of porosities 0.72 to 0.74.
Their ends are not quite square to the axes: the last slice of each box touches a few walls.
Two numbers of the record do not match these images. The authors' box of A is 420 voxels
long along y, not 365: it reaches four voxels of specks 3.1 mm beyond the specimen
(`af.AUTHORS_BOXES`). And the workbook of the tests divides every force by a section of
110 mm², for the three specimens and both directions, where the sections imaged are 67 to
82 mm². The paper would say which section was measured; it is not read here, and the
moduli of the tests are given below both ways.

```python
fig = Figure(figsize=(9.6, 5.0), layout="constrained")
axes = fig.subplots(2, 3, height_ratios=(3.2, 1.0))
for (top, side), (name, image) in zip(axes.T, specimens.items(), strict=True):
    lx, ly, lz = image.size
    top.imshow(image.data[:, :, image.shape[2] // 2].T, origin="lower", cmap="Greys",
               extent=(0, lx, 0, ly))  # fmt: skip
    side.imshow(image.data[:, image.shape[1] // 2, :].T, origin="lower", cmap="Greys",
                extent=(0, lx, 0, lz))  # fmt: skip
    top.set(title=f"{name}: mid-plane z", xlabel="x (mm)", ylabel="y (mm)")
    side.set(title="mid-plane y", xlabel="x (mm)", ylabel="z (mm)")
fig.savefig("alsi_foam_sections.png", dpi=110)
mesh, voxels = af.AUTHORS_MESH["A"], specimens["A"].data.sum() * af.VOXEL**3
print(f"A: {voxels:.1f} mm³ of solid in the voxels, {mesh['solid']:.1f} mm³ in the authors' mesh")
# A: 383.6 mm³ of solid in the voxels, 440.1 mm³ in the authors' mesh
```

![sections of the three specimens of foam through their mid-planes](_static/cases/alsi_foam_sections.png)

The authors' meshes of the scans are not voxels: their surfaces wrap the walls of A with
15 % more metal than its voxels hold (`af.AUTHORS_MESH`).

## 2. Cells and walls

The mean intercept length of the pores along an axis is the mean length of the chords
that the axis cuts in them, a size of the cells; the local thickness of the walls is the
diameter of the largest ball inside them that holds each point:

```python
from morphogen.analysis import granulometry, mean_intercept_length

for name, image in specimens.items():
    _, pores = mean_intercept_length(image, 0)
    _, walls = mean_intercept_length(image, 1)
    thickness = 2.0 * granulometry(image, 1).mean_radius
    print(f"{name}: pores {pores[0]:.2f} {pores[1]:.2f} {pores[2]:.2f} mm, walls "
          f"{walls[0]:.2f} {walls[1]:.2f} {walls[2]:.2f} mm (x y z), local thickness "
          f"{thickness:.2f} mm = {thickness / af.VOXEL:.1f} voxels; "
          f"{image.size[2] / (pores[2] + walls[2]):.1f} cells across")  # fmt: skip
# A: pores 1.19 1.20 1.26 mm, walls 0.41 0.42 0.44 mm (x y z), local thickness 0.32 mm = 5.4 voxels; 1.8 cells across
# B: pores 1.09 1.10 1.15 mm, walls 0.42 0.43 0.45 mm (x y z), local thickness 0.32 mm = 5.3 voxels; 1.9 cells across
# C: pores 1.18 1.17 1.14 mm, walls 0.46 0.45 0.44 mm (x y z), local thickness 0.34 mm = 5.5 voxels; 2.3 cells across
```

The cells are as long along the three axes, within 6 %: the foam is not flattened in its
plates. The mean chords of its pores are 1.1 to 1.3 mm, its walls 0.32 to 0.34 mm thick
on average, five voxels of 60.6 µm. A plate holds two cells across its thickness. It is a
specimen, not a volume element of the material: its faces cut its cells open, and no part
of it can be taken for the foam. Its moduli are apparent moduli of the specimen; the
boundary conditions of a computation are those of the test, or they are not of this
specimen.

## 3. The walls

Each pattern of indents is a set of 153 points on rings across the walls, at 30 and 50 mN;
the modulus of each indent comes from the slope of its unloading (Oliver and Pharr 1992),
with a Poisson's ratio of 0.33 for the wall:

```python
indents = af.nanoindentation(DATA)
for name, values in indents.items():
    e, h = values["E"], values["h"]
    print(f"{name}, {af.PATTERNS[name][1]:.0f} mN: E {e.mean():.1f} ± {e.std(ddof=1):.1f} GPa, "
          f"median {np.median(e):.1f}, depth {np.median(h):.2f} µm, "
          f"correlation of E with the depth {np.corrcoef(h, e)[0, 1]:.2f}")  # fmt: skip
moduli = np.concatenate([values["E"] for values in indents.values()])
ES = 1e3 * float(np.median(moduli))  # MPa
print(f"all: median {ES / 1e3:.1f} GPa, quartiles {np.percentile(moduli, 25):.1f} and "
      f"{np.percentile(moduli, 75):.1f}")  # fmt: skip
# Circle3, 30 mN: E 65.7 ± 6.9 GPa, median 66.1, depth 0.61 µm, correlation of E with the depth -0.77
# Circle4, 50 mN: E 62.5 ± 8.4 GPa, median 63.6, depth 0.99 µm, correlation of E with the depth -0.83
# all: median 64.5 GPa, quartiles 62.1 and 67.7
```

The walls come out at 64.5 GPa, half the indents between 62.1 and 67.7 GPa; the walls of
the computations take this median (`ES`). The scatter is that of the wall at the scale of an
indent, a few micrometres: the alloy, melted to foam, solidifies as dendrites of aluminium
in a eutectic of aluminium and silicon, which an indent of a micrometre samples one at a
time. The deeper indents read lower moduli, at both forces (a correlation of −0.8): an
indent sinks deeper where the wall is softer, thinner or holds a pore under its surface,
and the few that sank far deeper than the others read the lowest moduli (the figure below).
So an indentation modulus is not the modulus of the bulk alloy: it holds the assumed
Poisson's ratio, the shape of the contact (pile-up around the tip changes its area), the
polish of the section and the wall under it, and it misses the pores of the wall smaller
than the voxels of the scan but larger than an indent, which soften the wall as the
computations see it.

## 4. The tests

The specimens were compressed between platens at 0.001 mm/s to 80 N, then to 350 N, along
x and along y (B along y to 80 N only); six line extensometers of the correlation measured
the strain on their faces, away from the platens. Their slope between a quarter and three
quarters of the peak of each ramp (`CompressionTest.modulus`; `moduli`: that of each
extensometer):

```python
tests = af.compression_tests(DATA)
measured = {}
for test in tests:
    slopes = test.moduli()
    print(f"{test.specimen} {test.axis} to {test.peak:3.0f} N: {test.modulus():5.0f} MPa, "
          f"extensometers {np.nanmin(slopes):5.0f} to {np.nanmax(slopes):5.0f}")  # fmt: skip
    if test.peak == 350.0 or (test.specimen, test.axis) not in measured:
        measured[test.specimen, test.axis] = test.modulus()
# A x to  80 N: 10024 MPa, extensometers  5579 to 17050
# A x to 350 N:  6113 MPa, extensometers  4998 to  7081
# A y to  80 N:  4167 MPa, extensometers  3324 to  4738
# A y to 350 N:  5454 MPa, extensometers  4186 to  6751
# B x to  80 N:  8606 MPa, extensometers  7552 to 10761
# B x to 350 N:  6085 MPa, extensometers  5615 to  7016
# B y to  80 N:  8779 MPa, extensometers  5088 to 20859
# C x to  80 N:  6293 MPa, extensometers  3841 to 14244
# C x to 350 N:  6419 MPa, extensometers  5040 to  7754
# C y to  80 N:  4591 MPa, extensometers  3980 to  4911
# C y to 350 N:  4889 MPa, extensometers  4156 to  5337
```

To 80 N the strains stay below 0.2 mstrain, and the moduli of the ramps scatter from 4.2 to
10.0 GPa; to 350 N they settle at 6.1 to 6.4 GPa along x and 4.9 to 5.5 GPa along y, over
the section of 110 mm², the six extensometers of a ramp within a quarter of their mean:
the walls under each extensometer differ, on a specimen two cells thick. The comparison
takes the ramps to 350 N, and B along y to 80 N, the least certain value.

```python
fig = Figure(figsize=(9.6, 3.8), layout="constrained")
left, right = fig.subplots(1, 2)
for (name, values), colour in zip(indents.items(), ("C0", "C3"), strict=True):
    left.plot(values["h"], values["E"], ".", color=colour,
              label=f"{name}, {af.PATTERNS[name][1]:.0f} mN")  # fmt: skip
left.axhline(ES / 1e3, color="k", lw=0.8, ls="--", label=f"median, {ES / 1e3:.1f} GPa")
left.set(xscale="log", xlabel="depth of the indent (µm)", ylabel="indentation modulus (GPa)",
         title="the walls")  # fmt: skip
left.set_xticks([0.3, 1.0, 3.0], ["0.3", "1", "3"])
left.minorticks_off()
left.legend(fontsize=8)
for test in tests:
    if test.peak == 350.0 or (test.specimen, test.axis) == ("B", "y"):
        top = int(np.nanargmax(test.strain))  # the end of the ramp
        right.plot(1e3 * test.strain[: top + 1], test.stress[: top + 1], lw=0.8,
                   label=f"{test.specimen} {test.axis}, {test.peak:.0f} N")  # fmt: skip
right.set(xlabel="mean strain of the extensometers (mstrain)", ylabel="force / 110 mm² (MPa)",
          title="the loading ramps")  # fmt: skip
right.legend(fontsize=8)
fig.savefig("alsi_foam_tests.png", dpi=110)
```

![the moduli of the indents against their depth, and the stress against the strain of the loading ramps](_static/cases/alsi_foam_tests.png)

## 5. The specimens compressed by the FFT solver

The FFT solver of morphoGen solves a periodic cell of trilinear voxels. A periodic cell of
the box of a specimen would join its two ends, whose slices hold under 1 % of solid: the
specimen would be cut across. The cell is made as the test is: the specimen, its rough ends
cut by five voxels (0.3 mm, as if ground flat), between two platens bonded to its ends, ten
times as stiff as the walls, with a layer of void on its sides, which leaves them free. A
strain imposed on the cell along the axis compresses the specimen between its platens; the
mean stress of the cell, over the section of the specimen, and the strain, over its length,
give its modulus. The walls are the indents' 64.5 GPa, and the volumes are coarsened by
three (voxels of 182 µm), each block of 27 voxels a phase as stiff as its fraction of
walls, which keeps the mass of the walls and their connections:

```python
from morphogen.homogenization import VOID, Loading, Material, make_problem
from morphogen.image import VoxelImage

COARSE = 3  # voxels of the volumes in a voxel of the computations
TRIM = 5  # voxels cut from each loaded end
NU = 0.33  # the Poisson's ratio of the walls, that of the indents
PLATEN = Material(young=10.0, poisson=NU)  # ten times the walls


def coarsened(solid, factor):
    """Blocks of factor³ voxels: the fraction of solid of each, as a phase whose modulus
    is that fraction of the walls' (phase k: k / factor³; 0: void)."""
    n = [s // factor * factor for s in solid.shape]
    blocks = solid[: n[0], : n[1], : n[2]].reshape(
        n[0] // factor, factor, n[1] // factor, factor, n[2] // factor, factor
    )
    return np.rint(blocks.sum(axis=(1, 3, 5))).astype(np.int32)


def compression(solid, axis, factor=COARSE, trim=TRIM, tol=1e-4):
    """E / Es of a block of foam (0/1 voxels) compressed along an axis between two platens
    bonded to its ends, its sides free: its ends cut by ``trim`` voxels, coarsened by
    ``factor``, a layer of void on its sides and a platen of two voxels on its ends, one
    periodic cell strained along the axis."""
    cut = [slice(None)] * 3
    cut[axis] = slice(trim, solid.shape[axis] - trim)
    phases = coarsened(solid[tuple(cut)], factor)
    block = phases.shape
    pad = [(0, 1)] * 3
    pad[axis] = (2, 0)
    cell = np.pad(phases, pad)
    platen = factor**3 + 1
    ends = [slice(None)] * 3
    ends[axis] = slice(0, 2)
    cell[tuple(ends)] = platen
    materials = {0: VOID, platen: PLATEN}
    materials.update({k: Material(young=k / factor**3, poisson=NU) for k in range(1, platen)})
    problem = make_problem(VoxelImage(cell, spacing=(af.VOXEL * factor,) * 3, periodic=True),
                           materials, "elastic", tol=tol)  # fmt: skip
    strain = np.zeros(6)
    strain[axis] = 1.0
    stress = problem.solve(Loading.strain(strain)).stress[axis, axis]
    sides = [k for k in range(3) if k != axis]
    area = np.prod([cell.shape[k] / block[k] for k in sides])
    return float(stress * area * block[axis] / cell.shape[axis])


computed = {}
for name, image in specimens.items():
    computed[name] = [compression(image.data, axis) for axis in (0, 1)]
    print(f"{name}: E/Es {computed[name][0]:.4f} and {computed[name][1]:.4f}, "
          f"E {ES * computed[name][0]:4.0f} and {ES * computed[name][1]:4.0f} MPa (x and y)")  # fmt: skip
# A: E/Es 0.0990 and 0.0927, E 6388 and 5981 MPa (x and y)
# B: E/Es 0.1067 and 0.1125, E 6890 and 7264 MPa (x and y)
# C: E/Es 0.1115 and 0.1159, E 7195 and 7484 MPa (x and y)
```

## 6. The resolution

Coarse voxels stiffen a foam whose walls are a few voxels thick: a wall of 0.32 mm is 1.8
voxels of 182 µm, and its trilinear voxels bend stiffer than a wall of many; the blocks
that hold a little metal bridge gaps that the fine voxels leave open. A block of A,
9.1 × 5.5 mm and the whole thickness, is compressed along x at the three resolutions:

```python
BLOCK = (slice(100, 250), slice(140, 230))  # a block of A inside it, along x and y
block = specimens["A"].data[BLOCK]
resolution = {}
for factor in (3, 2, 1):
    resolution[factor] = compression(block, 0, factor=factor, trim=0)
    print(f"voxels of {1e3 * af.VOXEL * factor:5.1f} µm: E/Es {resolution[factor]:.4f}")
FINE = resolution[1] / resolution[COARSE]
print(f"from {1e3 * af.VOXEL * COARSE:.0f} to {1e3 * af.VOXEL:.1f} µm: x {FINE:.3f}")
# voxels of 181.7 µm: E/Es 0.1134
# voxels of 121.1 µm: E/Es 0.0997
# voxels of  60.6 µm: E/Es 0.0771
# from 182 to 60.6 µm: x 0.680
```

The modulus falls by a third from 182 to 60.6 µm, and it has not settled: from 121 to
60.6 µm it still falls by 23 %. The scans themselves, four times finer, would take it lower
again, by an amount that these three grids cannot bound. The moduli of section 5 are
brought to the voxels of 60.6 µm by this ratio, the same for every specimen and direction:
an estimate, which computations of the whole specimens at 60.6 µm would replace.

## 7. Against the tests and the authors

The authors' homogenization gives the moduli of the box of each specimen and of its four
quarters (`af.homogenization`), under conditions that the record does not state. Their
linear elastic simulations of the tests give the force on the specimen for a displacement of
0.02 mm (`af.simulated_compression`); over the section and the length of the specimen it
is a modulus, as the computations of section 5 are:

```python
authors = {name: af.homogenization(DATA, name) for name in af.SPECIMENS}
simulated = {name: af.simulated_compression(DATA, name) for name in af.SPECIMENS}
rows = []
for name, image in specimens.items():
    lx, ly, lz = image.size
    quarters = np.array(
        [values["young"] for key, values in authors[name].items() if key != "whole"]
    )
    for k, axis in enumerate("xy"):
        length, section = (lx, ly * lz) if axis == "x" else (ly, lx * lz)
        u, fx, fy = simulated[name][axis]
        simulation = -(fx if axis == "x" else fy) * length / (u * section)
        test = measured.get((name, axis), np.nan)
        row = (name, axis, test, test * af.SECTION / section, ES * computed[name][k],
               FINE * ES * computed[name][k], authors[name]["whole"]["young"][k],
               quarters[:, k].min(), quarters[:, k].max(), simulation)  # fmt: skip
        rows.append(row)
        print("{} {}: tests {:.2f} {:.2f}, morphoGen {:.2f} {:.2f}, authors {:.2f} "
              "({:.2f} to {:.2f}), simulated {:.2f} GPa".format(*row[:2], *np.array(row[2:]) / 1e3))  # fmt: skip
# A x: tests 6.11 10.05, morphoGen 6.39 4.34, authors 6.65 (6.23 to 7.21), simulated 5.22 GPa
# A y: tests 5.45 8.92, morphoGen 5.98 4.07, authors 7.63 (6.95 to 8.34), simulated 4.45 GPa
# B x: tests 6.08 9.89, morphoGen 6.89 4.68, authors 7.48 (6.37 to 8.66), simulated 5.10 GPa
# B y: tests 8.78 14.31, morphoGen 7.26 4.94, authors 7.80 (6.44 to 9.03), simulated 4.84 GPa
# C x: tests 6.42 8.65, morphoGen 7.20 4.89, authors 7.95 (5.71 to 9.97), simulated 5.58 GPa
# C y: tests 4.89 6.61, morphoGen 7.48 5.09, authors 8.06 (5.75 to 10.12), simulated 5.59 GPa
```

| Specimen, axis | Tests, 110 mm² | Tests, section imaged | morphoGen, 182 µm | morphoGen, at 60.6 µm | Authors, homogenized (quarters) | Authors, simulated test |
|---|---|---|---|---|---|---|
| A x | 6.11 | 10.05 | 6.39 | 4.34 | 6.65 (6.23–7.21) | 5.22 |
| A y | 5.45 | 8.92 | 5.98 | 4.07 | 7.63 (6.95–8.34) | 4.45 |
| B x | 6.08 | 9.89 | 6.89 | 4.68 | 7.48 (6.37–8.66) | 5.10 |
| B y (80 N) | 8.78 | 14.31 | 7.26 | 4.94 | 7.80 (6.44–9.03) | 4.84 |
| C x | 6.42 | 8.65 | 7.20 | 4.89 | 7.95 (5.71–9.97) | 5.58 |
| C y | 4.89 | 6.61 | 7.48 | 5.09 | 8.06 (5.75–10.12) | 5.59 |

Young's moduli in GPa.

```python
def edges(density, modulus):
    """The fraction of the solid in the edges of closed cells that Gibson and Ashby's law
    E / Es = phi² rho² + (1 - phi) rho needs for a relative modulus (NaN beyond 0 to 1)."""
    root = 1.0 - 4.0 * (density - modulus)
    phi = (1.0 - np.sqrt(root)) / (2.0 * density) if root >= 0.0 else np.nan
    return phi if 0.0 <= phi <= 1.0 else np.nan


fig = Figure(figsize=(9.6, 4.0), layout="constrained")
left, right = fig.subplots(1, 2, width_ratios=(1.4, 1.0))
labels = ("tests, 110 mm²", "tests, section imaged", f"morphoGen, {1e3 * af.VOXEL * COARSE:.0f} µm",
          "morphoGen, estimated at 60.6 µm", "authors, homogenized", "authors, simulated")  # fmt: skip
values = np.array([[row[2], row[3], row[4], row[5], row[6], row[9]] for row in rows]) / 1e3
x = np.arange(len(rows))
for j, label in enumerate(labels):
    left.bar(x + 0.13 * (j - 2.5), values[:, j], 0.13, label=label)
left.set_xticks(x, [f"{row[0]} {row[1]}" for row in rows])
left.set(ylabel="Young's modulus (GPa)", title="each specimen along x and y", ylim=(0.0, 19.0))
left.legend(fontsize=7, ncols=2, loc="upper left")
rho = np.linspace(0.18, 0.34, 50)
right.plot(rho, rho**2, "k:", label="ρ², open cells")
right.plot(rho, rho, "k--", label="ρ, faces stretched")
for name, image in specimens.items():
    density = image.data.mean()
    picked = [row for row in rows if row[0] == name]
    right.plot(
        [density] * len(picked), [row[3] / ES for row in picked], "s", mfc="none", color="C1"
    )
    right.plot([density] * len(picked), [row[5] / ES for row in picked], "o", color="C3")
    shares = [f"{edges(density, row[k] / ES):.2f}" for k in (3, 5) for row in picked]
    print(f"{name}: rho {density:.3f}, rho² {density**2:.4f}; the share of the solid in the "
          f"edges that Gibson and Ashby need (x, y): tests {shares[0]} {shares[1]}, "
          f"morphoGen {shares[2]} {shares[3]}")  # fmt: skip
right.plot([], [], "s", mfc="none", color="C1", label="tests, section imaged")
right.plot([], [], "o", color="C3", label="morphoGen, at 60.6 µm")
right.set(xlabel="relative density ρ", ylabel="E / Es", yscale="log", title="Gibson and Ashby")
right.legend(fontsize=7)
fig.savefig("alsi_foam_moduli.png", dpi=110)
# A: rho 0.258, rho² 0.0665; the share of the solid in the edges that Gibson and Ashby need (x, y): tests 0.45 0.54, morphoGen 0.99 nan
# B: rho 0.280, rho² 0.0782; the share of the solid in the edges that Gibson and Ashby need (x, y): tests 0.53 0.22, morphoGen nan nan
# C: rho 0.279, rho² 0.0780; the share of the solid in the edges that Gibson and Ashby need (x, y): tests 0.63 0.82, morphoGen nan 0.99
```

![the moduli of the specimens along x and y, tested and computed, and against their density](_static/cases/alsi_foam_moduli.png)

## 8. What the comparison establishes

* **The same test, computed twice.** morphoGen's specimens between platens, at the
  resolution of the volumes, come out from 2 % above to 17 % below the authors' simulations
  of the same tests on the same volumes. Their meshes wrap the walls with 15 % more metal
  than the voxels, which alone would make them stiffer by more than that, and the modulus of
  their walls is not in the record: the two computations are consistent, and the record
  allows no closer check.
* **The tests are stiffer than both.** Over the workbook's section of 110 mm², the tests
  are from 4 % below to 41 % above morphoGen's estimates at 60.6 µm (B along y, to 80 N,
  78 % above); over the sections imaged, from 30 % to 2.3 times above (B along y, 2.9
  times). The computed strain is that of the whole length between the platens, where the
  extensometers measured the middle of the faces, away from the ends, whose cut cells yield
  more: the computation is softer for this too. Its platens bonded to the ends make it
  stiffer, a little. And its voxels have not converged (section 6): finer ones would soften
  it further.
* **The anisotropy is not predicted.** The tests find A and C stiffer along x than along y,
  by 12 % and 31 %; morphoGen finds A 7 % stiffer along x and C 4 % stiffer along y, and
  the authors' homogenization finds y the stiffer in all three. Two cells across the
  thickness and fifteen along the length make a specimen whose walls, not its material,
  decide such a difference: the extensometers of one ramp differ by up to a quarter of their
  mean, and the authors' quarters of C by up to 1.8 times.
* **The scaling of Gibson and Ashby.** With walls of 64.5 GPa, the specimens computed at
  60.6 µm lie within 7 % of the line ρ² of open cells, whose walls bend; most of them lie
  below it, where no share of the metal in the edges fits the law of closed cells (`nan` in
  the printout): their faces add nothing that stretches, as in foams whose faces are wavy,
  wrinkled or broken. The tests,
  over the sections imaged, would need 0.22 to 0.82 of the metal in the edges and the rest
  in faces that stretch.
* **What decides the comparison** is not the model: it is a number outside the images.
  The section that turns the force into a stress changes the measured moduli by 1.35 to
  1.64 times, more than the voxels (1.47 from 182 to 60.6 µm), the walls (the quartiles of
  the indents, −4 to +5 %) or the platens. A validation of the moduli computed from these
  scans needs the dimensions of the specimens as tested, and a strain computed where the
  extensometers measured it.

What the case does not establish: the stiffness of the foam as a material (the specimens are
two cells thick, and none of them is a volume element); the conditions of the authors'
homogenization, which their record does not state; a resolution at which the moduli of
these walls settle; the modulus of the walls as the computations see them, pores of a few
micrometres included, which no indent measures.

## References

* A. Schlüter, S. Harbusch, J. Mevert, A. Triebe, E. Kerscher, F. P. Schäfke, C. Klose,
  H. J. Maier, B. Blinn, T. Beck, R. Müller, Experimental and simulation-based
  characterization of the elastic material behavior of powder metallurgically produced
  AlSi10Mg foams, *Production Engineering* 20 (2025) 24, doi:10.1007/s11740-025-01403-5
  (open access, CC BY).
* A. Schlüter, J. Mevert, S. Harbusch, A. Triebe, Numerical homogenization and directional
  stiffness of powder metallurgically produced AlSi10Mg foams, Zenodo (2025),
  doi:10.5281/zenodo.16980358 (CC BY 4.0).
* L. J. Gibson, M. F. Ashby, *Cellular Solids: Structure and Properties*, 2nd edition,
  Cambridge University Press (1997).
* W. C. Oliver, G. M. Pharr, An improved technique for determining hardness and elastic
  modulus using load and displacement sensing indentation experiments, *Journal of
  Materials Research* 7 (1992) 1564–1583.
* M. Schneider, D. Merkert, M. Kabel, FFT-based homogenization for microstructures
  discretized by linear hexahedral elements, *International Journal for Numerical
  Methods in Engineering* 109 (2017) 1461–1489.
