# Case study: a closed-cell aluminium foam, its stiffness from its tomography

Closed-cell aluminium foams are made by melting a compacted powder of the alloy with a
foaming agent, titanium hydride, whose hydrogen blows the cells; they absorb impacts, damp
vibrations and stiffen light panels. Their stiffness is that of their walls and of the way
the walls are arranged, so that a tomography of a specimen should predict it. Schlüter et
al. (2026) checked this on three specimens of an AlSi10Mg foam: they scanned them by X-ray
microscopy, measured the modulus of their walls by nanoindentation, compressed them along
two axes while digital image correlation measured their strains, and computed their
stiffness by finite elements on meshes of the scans. They published all of it on Zenodo
under the CC BY 4.0 licence, and the paper under the same licence.

This case study does the computation again with morphoGen, from the same data:

* the three segmented volumes, their porosity, their cells and their walls;
* the modulus of the walls from the 306 indents, and its scatter;
* the thickness of the specimens, read through their raw scans;
* the moduli measured by the tests, from the strains of the correlation, as the paper
  measures them;
* the stiffness of each specimen by the FFT solver of voxel images, compressed between
  platens along x and y as in the tests; the effect of the resolution;
* the comparison with the tests, with the authors' own homogenization and simulations, and
  with the scaling of Gibson and Ashby.

`morphogen.validation.alsi_foam` holds the record: the files, their sums, their readers,
and the values of the paper with their tables (`af.PAPER`).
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

The volumes hold plates of 22 × 22 mm, 3.0 and 3.6 mm thick, of porosities 0.72 to 0.74.
Their ends are not quite square to the axes: the last slice of each box touches a few walls.
The authors' box of A is 420 voxels long along y, not 365: it reaches four voxels of specks
3.1 mm beyond the specimen (`af.AUTHORS_BOXES`; the paper's Table 4 gives its 25.43 mm).

The paper cut the specimens 22 × 22 × 5 mm (its section 2.1), and the workbook of the
tests divides every force by 110 mm², 22 × 5. The volumes are thinner, and their solid
starts and stops abruptly at their faces along z: they are cores of the plates, "cropped to
form a perfect cuboid", in the paper's words. The raw scans, 15.1 µm slices stacked along
z, show what the volumes leave out: each plate lies tilted by a few degrees in the stack, so
that its slices hold part of its section over a millimetre or two at each face and its whole
section in the middle. `af.SCANS` holds the share of metal of slices read through each scan
(`af.scan_slice` reads one, 10 MB, out of the archives); the integral of the share over the
stack, over that of a whole section, is the thickness of the plate, whatever its tilt
(`af.scan_thickness`):

```python
for name, image in specimens.items():
    scan = af.scan_thickness(name)
    print(f"{name}: metal over {scan['metal']:.1f} mm of the stack, a plate "
          f"{scan['thickness']:.2f} mm thick; the volume keeps {image.size[2]:.2f} mm, "
          f"{image.size[2] / scan['thickness']:.2f} of it")  # fmt: skip
# A: metal over 5.7 mm of the stack, a plate 4.72 mm thick; the volume keeps 3.03 mm, 0.64 of it
# B: metal over 5.3 mm of the stack, a plate 5.12 mm thick; the volume keeps 3.03 mm, 0.59 of it
# C: metal over 6.8 mm of the stack, a plate 5.01 mm thick; the volume keeps 3.63 mm, 0.73 of it
```

The plates are 5 mm thick, as cut, and the volumes, the authors' meshes with them, are
their cores, the slabs in which every slice holds the whole section. The tests' 110 mm² is
the section of the plates; the volumes are the part of them that can be computed. Their
moduli are those of a core, with the moduli of the plates only as far as a core and its
plate share their foam.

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
print(f"all: median {np.median(moduli):.1f} GPa, quartiles {np.percentile(moduli, 25):.1f} "
      f"and {np.percentile(moduli, 75):.1f}")  # fmt: skip
ES = af.PAPER["wall_modulus"]  # MPa, the paper's, as its computations
print(f"the paper: {ES / 1e3:.2f} GPa, the mean of its two patterns after it removed the "
      f"outlying indents: {af.PAPER['indents']['I'][0]} and {af.PAPER['indents']['II'][0]}")  # fmt: skip
# Circle3, 30 mN: E 65.7 ± 6.9 GPa, median 66.1, depth 0.61 µm, correlation of E with the depth -0.77
# Circle4, 50 mN: E 62.5 ± 8.4 GPa, median 63.6, depth 0.99 µm, correlation of E with the depth -0.83
# all: median 64.5 GPa, quartiles 62.1 and 67.7
# the paper: 64.74 GPa, the mean of its two patterns after it removed the outlying indents: 65.99 and 63.49
```

The median of the 306 indents is the paper's modulus of the walls within half a per cent;
the computations take the paper's value and its Poisson's ratio, 0.35 (its section 3.2),
as the authors' computations did, so that the two compare like with like (`ES`). The scatter is that of the wall at the scale of an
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
x and along y (B along y to 80 N only: the correlation of its ramp to 350 N failed); six
line extensometers of the correlation measured the strain on their faces, away from the
platens. The paper's modulus of a ramp is the slope of the nominal stress, the force over
110 mm², against the mean strain of the extensometers, between 0.2 and 0.6 MPa to 80 N and
between 0.2 and 3.2 MPa to 350 N (`CompressionTest.modulus`; `moduli`: that of each
extensometer), and its Table 9 gives them:

```python
tests = af.compression_tests(DATA)
ramps = {}
for test in tests:
    slopes = test.moduli()
    paper = af.PAPER["measured"].get((test.specimen, test.axis, int(test.peak)))
    ramps.setdefault((test.specimen, test.axis), []).append(test.modulus())
    print(f"{test.specimen} {test.axis} to {test.peak:3.0f} N: {test.modulus():5.0f} MPa "
          f"(the paper {1e3 * paper:5.0f}), extensometers {np.nanmin(slopes):5.0f} to "
          f"{np.nanmax(slopes):5.0f}")  # fmt: skip
measured = {key: float(np.mean(values)) for key, values in ramps.items()}  # as Table 10
# A x to  80 N:  7116 MPa (the paper  7060), extensometers  4661 to  9405
# A x to 350 N:  6109 MPa (the paper  6200), extensometers  4927 to  7285
# A y to  80 N:  4272 MPa (the paper  4280), extensometers  3394 to  4875
# A y to 350 N:  5065 MPa (the paper  5090), extensometers  3965 to  6130
# B x to  80 N:  9081 MPa (the paper  9080), extensometers  7736 to 11715
# B x to 350 N:  5261 MPa (the paper  6300), extensometers  4576 to  6088
# B y to  80 N:  9481 MPa (the paper  9510), extensometers  5755 to 20880
# C x to  80 N:  6374 MPa (the paper  6380), extensometers  3908 to 14331
# C x to 350 N:  6401 MPa (the paper  6540), extensometers  5005 to  7680
# C y to  80 N:  4769 MPa (the paper  4780), extensometers  4186 to  5132
# C y to 350 N:  4919 MPa (the paper  5060), extensometers  4223 to  5331
```

The workbook gives the paper's moduli: ten of the eleven ramps within 2.8 % of its Table 9,
seven of them within 1 %; B along x to 350 N comes out 16 % below it, 5.26 GPa for 6.30, which
the workbook does not explain. The strains stay below 0.6 mstrain, near the resolution of
the correlation, as the paper says, and the six extensometers of a ramp scatter by a third
of their mean and more: the walls under each differ, on a plate two cells thick. Along x and
y the ramps to 80 N and to 350 N differ by up to a third. The comparison takes, as the
paper's Table 10 does, the mean of the two ramps of each specimen and direction (`measured`;
B along y: its ramp to 80 N). The extensometers read the strain of the face of the plate
that the camera saw, the face of 22 × 22 mm opened by the cut (the paper's Figs. 1 and 4):
a surface that the cores of section 1 do not hold.

```python
fig = Figure(figsize=(9.6, 3.8), layout="constrained")
left, right = fig.subplots(1, 2)
for (name, values), colour in zip(indents.items(), ("C0", "C3"), strict=True):
    left.plot(values["h"], values["E"], ".", color=colour,
              label=f"{name}, {af.PATTERNS[name][1]:.0f} mN")  # fmt: skip
left.axhline(ES / 1e3, color="k", lw=0.8, ls="--", label=f"the paper's, {ES / 1e3:.2f} GPa")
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
give its modulus. The walls are the paper's 64.74 GPa, and the volumes are coarsened by
three (voxels of 182 µm), each block of 27 voxels a phase as stiff as its fraction of
walls, which keeps the mass of the walls and their connections:

```python
from morphogen.homogenization import VOID, Loading, Material, make_problem
from morphogen.image import VoxelImage

COARSE = 3  # voxels of the volumes in a voxel of the computations
TRIM = 5  # voxels cut from each loaded end
NU = af.PAPER["wall_poisson"]  # the Poisson's ratio of the walls, the paper's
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
# A: E/Es 0.0993 and 0.0930, E 6428 and 6018 MPa (x and y)
# B: E/Es 0.1072 and 0.1130, E 6938 and 7314 MPa (x and y)
# C: E/Es 0.1119 and 0.1165, E 7248 and 7540 MPa (x and y)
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
# voxels of 181.7 µm: E/Es 0.1139
# voxels of 121.1 µm: E/Es 0.1000
# voxels of  60.6 µm: E/Es 0.0773
# from 182 to 60.6 µm: x 0.679
```

The modulus falls by a third from 182 to 60.6 µm, and it has not settled: from 121 to
60.6 µm it still falls by 23 %. The scans themselves, four times finer, would take it lower
again, by an amount that these three grids cannot bound. The moduli of section 5 are
brought to the voxels of 60.6 µm by this ratio, the same for every specimen and direction:
an estimate, which computations of the whole specimens at 60.6 µm would replace.

## 7. Against the tests and the authors

The paper computes each core twice (its section 2.3), on meshes of 10-node tetrahedra of the
same volumes with walls of 64.74 GPa: homogenized, under displacements linear on the
boundary of its box and stresses averaged over the box (Table 5, the whole core and its
four quarters), and compressed as tested, solid cuboids on its loaded faces, the force
over its section and its length a modulus (Table 8), the computation of section 5. The
record also holds a homogenization and simulations of the tests (`af.homogenization`,
`af.simulated_compression`), but not the paper's: their moduli are above its tables, by
amounts that differ from one direction to the next:

```python
authors = af.PAPER["homogenized"]
for name in af.SPECIMENS:
    record = af.homogenization(DATA, name)["whole"]["young"] / 1e3
    forces = af.simulated_compression(DATA, name)
    above = [-forces[a][1 + k] / -af.PAPER["simulated"][name][a][0] for k, a in enumerate("xy")]
    print(f"{name}: the record's homogenization over Table 5's "
          f"{np.round(record / np.array(authors[name]), 2)}, its simulated forces over "
          f"Table 8's {np.round(above, 2)} (x y z; x y)")  # fmt: skip
# A: the record's homogenization over Table 5's [1.25 1.21 1.18], its simulated forces over Table 8's [1.12 1.1 ] (x y z; x y)
# B: the record's homogenization over Table 5's [1.24 1.24 1.18], its simulated forces over Table 8's [1.09 1.02] (x y z; x y)
# C: the record's homogenization over Table 5's [1.2  1.2  1.11], its simulated forces over Table 8's [1.32 1.34] (x y z; x y)
```

The record's homogenization is 11 to 25 % stiffer than the paper's, its simulated tests 2 to
34 %: another run, which the paper does not report. A later record of the paper's numerical
results (doi:10.5281/zenodo.17661589, its meshes of 1.5 voxels with 0.35 voxels at the
surfaces, as the paper's section 3.2 sets them) holds Table 5 to the digit, and Table 8's forces
for A and B but other forces again for C (220 and 258 N, where Table 8 gives 307 and 302 N).

The comparison takes the paper's tables:

```python
rows = []
for name, image in specimens.items():
    for k, axis in enumerate("xy"):
        quarters = [values[k] for key, values in authors.items() if key.startswith(f"{name}(")]
        row = (name, axis, measured[name, axis], ES * computed[name][k],
               FINE * ES * computed[name][k], 1e3 * authors[name][k], 1e3 * min(quarters),
               1e3 * max(quarters), 1e3 * af.PAPER["simulated"][name][axis][1])  # fmt: skip
        rows.append(row)
        print("{} {}: tests {:.2f}, morphoGen {:.2f} {:.2f}, homogenized {:.2f} ({:.2f} to {:.2f}), "
              "simulated {:.2f} GPa".format(*row[:2], *np.array(row[2:]) / 1e3))  # fmt: skip
# A x: tests 6.61, morphoGen 6.43 4.36, homogenized 5.34 (4.76 to 6.21), simulated 4.01 GPa
# A y: tests 4.67, morphoGen 6.02 4.08, homogenized 6.32 (5.91 to 7.42), simulated 4.67 GPa
# B x: tests 7.17, morphoGen 6.94 4.71, homogenized 6.01 (5.00 to 7.42), simulated 4.65 GPa
# B y: tests 9.48, morphoGen 7.31 4.96, homogenized 6.30 (5.23 to 7.53), simulated 4.75 GPa
# C x: tests 6.39, morphoGen 7.25 4.92, homogenized 6.62 (4.76 to 8.74), simulated 4.22 GPa
# C y: tests 4.84, morphoGen 7.54 5.12, homogenized 6.70 (4.88 to 8.74), simulated 4.17 GPa
```

| Specimen, axis | Tests (mean of the ramps) | morphoGen, 182 µm | morphoGen, at 60.6 µm | Paper, homogenized (quarters) | Paper, simulated test |
|---|---|---|---|---|---|
| A x | 6.61 | 6.43 | 4.36 | 5.34 (4.76–6.21) | 4.01 |
| A y | 4.67 | 6.02 | 4.08 | 6.32 (5.91–7.42) | 4.67 |
| B x | 7.17 | 6.94 | 4.71 | 6.01 (5.00–7.42) | 4.65 |
| B y (80 N) | 9.48 | 7.31 | 4.96 | 6.30 (5.23–7.53) | 4.75 |
| C x | 6.39 | 7.25 | 4.92 | 6.62 (4.76–8.74) | 4.22 |
| C y | 4.84 | 7.54 | 5.12 | 6.70 (4.88–8.74) | 4.17 |

Young's moduli in GPa; the tests over the cut section, 110 mm², the computations over the
sections of the cores.

```python
def edges(density, modulus):
    """The fraction of the solid in the edges of closed cells that Gibson and Ashby's law
    E / Es = phi² rho² + (1 - phi) rho needs for a relative modulus (NaN beyond 0 to 1)."""
    root = 1.0 - 4.0 * (density - modulus)
    phi = (1.0 - np.sqrt(root)) / (2.0 * density) if root >= 0.0 else np.nan
    return phi if 0.0 <= phi <= 1.0 else np.nan


fig = Figure(figsize=(9.6, 4.0), layout="constrained")
left, right = fig.subplots(1, 2, width_ratios=(1.4, 1.0))
labels = ("tests (Table 9)", f"morphoGen, {1e3 * af.VOXEL * COARSE:.0f} µm",
          "morphoGen, estimated at 60.6 µm", "paper, homogenized (Table 5)",
          "paper, simulated tests (Table 8)")  # fmt: skip
values = np.array([[row[2], row[3], row[4], row[5], row[8]] for row in rows]) / 1e3
x = np.arange(len(rows))
for j, label in enumerate(labels):
    left.bar(x + 0.15 * (j - 2.0), values[:, j], 0.15, label=label)
left.set_xticks(x, [f"{row[0]} {row[1]}" for row in rows])
left.set(ylabel="Young's modulus (GPa)", title="each specimen along x and y", ylim=(0.0, 12.5))
left.legend(fontsize=7, ncols=2, loc="upper left")
rho = np.linspace(0.18, 0.34, 50)
right.plot(rho, rho**2, "k:", label="ρ², open cells")
right.plot(rho, rho, "k--", label="ρ, faces stretched")
for name, image in specimens.items():
    density = image.data.mean()
    picked = [row for row in rows if row[0] == name]
    right.plot(
        [density] * len(picked), [row[2] / ES for row in picked], "s", mfc="none", color="C0"
    )
    right.plot([density] * len(picked), [row[4] / ES for row in picked], "o", color="C3")
    shares = [f"{edges(density, row[k] / ES):.2f}" for k in (2, 4) for row in picked]
    print(f"{name}: rho {density:.3f}, rho² {density**2:.4f}; the share of the solid in the "
          f"edges that Gibson and Ashby need (x, y): tests {shares[0]} {shares[1]}, "
          f"morphoGen {shares[2]} {shares[3]}")  # fmt: skip
right.plot([], [], "s", mfc="none", color="C0", label="tests")
right.plot([], [], "o", color="C3", label="morphoGen, at 60.6 µm")
right.set(xlabel="relative density ρ", ylabel="E / Es", yscale="log", title="Gibson and Ashby")
right.legend(fontsize=7)
fig.savefig("alsi_foam_moduli.png", dpi=110)
# A: rho 0.258, rho² 0.0665; the share of the solid in the edges that Gibson and Ashby need (x, y): tests 0.75 0.96, morphoGen 0.99 nan
# B: rho 0.280, rho² 0.0782; the share of the solid in the edges that Gibson and Ashby need (x, y): tests 0.77 0.57, morphoGen nan nan
# C: rho 0.279, rho² 0.0780; the share of the solid in the edges that Gibson and Ashby need (x, y): tests 0.85 nan, morphoGen nan 0.99
```

![the moduli of the specimens along x and y, tested and computed, and against their density](_static/cases/alsi_foam_moduli.png)

## 8. What the comparison establishes

* **The same test, computed twice.** morphoGen's cores between platens, brought to the
  voxels of 60.6 µm, come out from 13 % below to 23 % above the paper's simulations of the
  same tests on the same cores (Table 8): below for A along y, within 9 % for A along x and
  for B, above for C. The paper's meshes wrap the walls with 15 % more metal than the
  voxels, and their 10-node tetrahedra bend as the voxels of section 6 have not yet
  converged to: two discretizations of the same problem, which agree to that, and the
  record allows no closer check.
* **The boundary conditions.** The paper's homogenization, under linear displacements on
  the boundary of the box, is 1.29 to 1.61 times its simulated tests, the upper bound that
  such conditions give (its section 4); morphoGen's platen cell sides with its simulated
  tests. Neither computation is a property of the foam: the cores are two cells thick, and
  the paper's own quarters of a core spread by up to 1.8 times.
* **The tests are stiffer than the simulated tests.** Over the cut section of 110 mm², the
  tests are 0.95 to 1.91 times morphoGen's cores at 60.6 µm, and 1.00 to 2.00 times the
  paper's simulated tests; only A along y and C along y come near. The section is the plates'
  (section 1), so that the gap is not a matter of area: it lies between the plate and its
  core, or in the strain. The extensometers read the strain of the face of the plate,
  between masked bands near the platens, where the computations divide the platens'
  displacement by the length of the core; the face is the cut surface, which the cores leave
  out, as they leave out the slabs of the plates under it; and the strains stay near the
  resolution of the correlation. The comparison cannot tell these apart.
* **The anisotropy is not predicted.** The tests find A and C stiffer along x than along y,
  by 42 % and 32 %, and B stiffer along y by 32 %; morphoGen finds A 7 % stiffer along x and
  B and C 5 % and 4 % stiffer along y, the paper's homogenization y the stiffer in all three
  and its simulated tests at most 16 % apart, as its section 4 says. Two cells across the
  thickness and fifteen along the length make a plate whose walls, not its material, decide
  such a difference.
* **The scaling of Gibson and Ashby.** With walls of 64.74 GPa, the cores computed at
  60.6 µm lie within 7 % of the line ρ² of open cells, whose walls bend; most of them lie
  below it, where no share of the metal in the edges fits the law of closed cells (`nan` in
  the printout): their faces add nothing that stretches, as in foams whose faces are wavy,
  wrinkled or broken. The tests would need 0.57 to 0.96 of the metal in the edges, and
  C along y lies below the line too.

What the case does not establish: the stiffness of the foam as a material (the plates are
two cells thick, and none of them is a volume element); the moduli of the plates, of which
the computations hold the cores; a resolution at which the moduli of these walls settle;
the modulus of the walls as the computations see them, pores of a few micrometres included,
which no indent measures; and the reason why the tests are stiffer, which the paper leaves
open too.

## References

* A. Schlüter, S. Harbusch, J. Mevert, A. Triebe, E. Kerscher, F. P. Schäfke, C. Klose,
  H. J. Maier, B. Blinn, T. Beck, R. Müller, Experimental and simulation-based
  characterization of the elastic material behavior of powder metallurgically produced
  AlSi10Mg foams, *Production Engineering* 20 (2026) 24, published online 19 December 2025,
  doi:10.1007/s11740-025-01403-5 (open access, CC BY 4.0).
* A. Schlüter, J. Mevert, S. Harbusch, A. Triebe, Numerical homogenization and directional
  stiffness of powder metallurgically produced AlSi10Mg foams, Zenodo (2025),
  doi:10.5281/zenodo.16980358 (CC BY 4.0).
* Directional elastic properties and numerical homogenization of metal foams manufactured
  from AlSi10Mg, Zenodo (2025), doi:10.5281/zenodo.17661589 (CC BY 4.0): the paper's
  numerical results.
* L. J. Gibson, M. F. Ashby, *Cellular Solids: Structure and Properties*, 2nd edition,
  Cambridge University Press (1997).
* W. C. Oliver, G. M. Pharr, An improved technique for determining hardness and elastic
  modulus using load and displacement sensing indentation experiments, *Journal of
  Materials Research* 7 (1992) 1564–1583.
* M. Schneider, D. Merkert, M. Kabel, FFT-based homogenization for microstructures
  discretized by linear hexahedral elements, *International Journal for Numerical
  Methods in Engineering* 109 (2017) 1461–1489.
