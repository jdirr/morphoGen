# Case study: mixed-mode cracks in mortar, driven by their measured edges

The [six notched beams](case_mortar.md) of the previous case study broke in mode I under a
loading nose, and the model of fracture of morphoGen predicted their peak within twice the
uncertainty of the comparison. A crack that turns is a harder test. This case study takes
the mixed-mode tests of the CARPIUC benchmark of the LMT (Carpiuc 2015; Poncelet 2018,
2019): blocks of the same mortar, notched, glued between the plates of a hexapod and
pulled, sheared and rotated in their plane, whose cracks start, turn, branch and link up.
Sections 1 to 4 follow two of them in detail, section 5 sets three more against the same
model.
The benchmark gives the displacements that digital image correlation measured on two
lines of each face, the upper and lower edges of a section 200 × 150 mm, and asks the
simulations to prescribe them and to compare the forces and the cracks. Here the section
of pixels of `morphogen.fracture.section` (`SectionSpecimen`) follows these edges image
after image, breaks by the phase-field cohesive zone model of the beams, and is compared
with the measured forces, then with ASME V&V 20 on one quantity per test: the peak of the
shear force of the first propagation.

Poncelet (2018) published the data under the CC BY 4.0 licence (Zenodo,
doi:10.5281/zenodo.3233491). `morphogen.validation` holds them processed
(`mixed_mode_tests`): for every correlated image, the motion of each measured edge
reduced to an affine field, the forces and the torque. `fetch_mixed_mode_tests` downloads
the raw files and checks them, and `prepare_mixed_mode_tests` processes them again. The three
tests of section 5 are two more records of the same author and licence
(doi:10.5281/zenodo.2625006 and 10.5281/zenodo.2624327). The
pages cited below are those of the benchmark's description, a file of the same record.

The snippets follow each other in one session and take about twenty-five minutes at the sizes
of the page, most of it in the finest of the three grids of section 4.

## 1. The tests and their measured loading

```python
import numpy as np
from matplotlib.figure import Figure

from morphogen.validation import MIXED_MODE_TESTS, mixed_mode_tests

every = mixed_mode_tests()  # the five tests of the benchmark, by their number
tests = {number: every[number] for number in (1, 2)}
THICKNESS = MIXED_MODE_TESTS["block"]["thickness"]  # mm
EDGES = ("top", "bottom")


def relative(test, face="mean"):
    """The motion of the upper edge relative to the lower one, image after image: the shear
    and the tension at the middle of the edges (µm) and the rotation (µrad)."""
    top, bottom = test.edge("top", face), test.edge("bottom", face)
    return np.column_stack(
        [1e3 * (top[:, 0] - bottom[:, 0]), 1e3 * (top[:, 1] - bottom[:, 1]),
         1e6 * (top[:, 3] - bottom[:, 3])]
    )  # fmt: skip


for number, test in tests.items():
    motion = relative(test)
    faces = np.abs(relative(test, 1) - relative(test, 2)).max(axis=0)
    residual = max(float(np.median(r)) for r in test.residuals.values()) * 1e3
    print(
        f"test {number}: {test.steps} images over {test.time[-1] / 3600:.1f} h, "
        f"{np.isfinite(test.force[:, 0]).sum()} with forces; largest shear "
        f"{np.abs(motion[:, 0]).max():.0f} µm, tension {np.abs(motion[:, 1]).max():.0f} µm, "
        f"rotation {np.abs(motion[:, 2]).max():.0f} µrad; the faces differ by up to "
        f"{faces[0]:.0f} µm, {faces[1]:.0f} µm and {faces[2]:.0f} µrad; median residual "
        f"of the edges {residual:.1f} µm"
    )

figure = Figure(figsize=(10, 5.6), layout="constrained")
axes = figure.subplots(2, 2, sharex="col")
for column, (number, test) in enumerate(tests.items()):
    hours = test.time / 3600
    motion = relative(test)
    top = axes[0, column]
    top.plot(hours, motion[:, 0], "C1", label="shear (µm)")
    top.plot(hours, motion[:, 1], "C0", label="tension (µm)")
    top.plot(hours, motion[:, 2] / 10, "C2", label="rotation (10 µrad)")
    top.set(title=f"test {number}: the upper edge relative to the lower")
    bottom = axes[1, column]
    bottom.plot(hours, test.force[:, 0], "C1", label="shear force F_Y (kN)")
    bottom.plot(hours, test.force[:, 1], "C0", label="tensile force F_Z (kN)")
    bottom.plot(hours, test.torque, "C2", label="torque M_X (kN m)")
    bottom.set(xlabel="time (h)", title=f"test {number}: measured forces")
    for a in (top, bottom):
        a.axhline(0.0, color="0.6", lw=0.6)
        a.legend(fontsize=7)
figure.savefig("mixed_mode_loading.png", dpi=100)
```

```{image} _static/cases/mixed_mode_loading.png
:alt: the motion of the upper edge relative to the lower one and the measured forces of the two tests against time
```

The blocks are 200 × 200 × 50 mm (p. 1), cast from the batch of the beams. The first has
one notch 25 mm long and 5 mm wide, sawn at mid-height in its right side (as face 1 sees
it); the second has two notches 40 mm long, one in each side. The lower plate of the
machine is fixed and the upper one moves by three elementary displacements: a vertical
translation (tension), a horizontal one (shear) and a rotation in the plane (p. 2), at
about 0.01 µm/s, the loading changed by hand when the crack had run far enough. Two
cameras film the faces every 5 s (p. 3); the correlation of every 10th image of the first
test and every 20th of the second gives 667 and 227 loaded images over 9.3 and 6.3 hours.
The page counts these from 0, the unloaded reference (`test.image` holds the numbers of
the photographs: image 300 of the first test is its photograph 3021). A small passive
hexapod under the machine measures the forces and the torques applied to the specimen,
within 80 N and 20 N m (p. 3).

The first test starts with an elastic pre-test, then shears the block under a compression
that grows to 13 kN: a crack starts from the notch (to 4.2 h). Three times the sign of the
shear is then changed at a constant tension to turn the crack (steps 2, 4 and 6 of p. 4),
and a final tension opens it. The second test rotates the upper edge and shears it: a
crack starts from the right notch and runs upwards (to 2.5 h); unloaded, the block is
rotated the other way and sheared again, and a second crack starts from the left notch (to
4.8 h); unloaded again, a tension with a negative shear links the two cracks (p. 5).

The files give the displacements of 49 to 66 nodes of the correlation along each edge of
each face, image after image (in mm: the format of p. 7 and the values say so, against
the "micrometre" of p. 8). `morphogen.validation` reduces each edge to the affine field
that fits its nodes best, a translation, a stretch and a rotation. The nodes of the first
test leave a residual of 2.1 µm at most in median, under the noise of the correlation
(1.3 µm along z and 2.4 µm along y, p. 3); those of the second test are already affine in
their files. A rigid motion would leave out stretches of up to 129 µm/m, 12 µm at the
ends of an edge, and the nodes themselves would bring their noise to the section, which
the benchmark warns may localize damage along the edges (p. 8). The two faces of a block
do not move alike: the relative motions of their edges differ by up to 12 µm and
89 µrad. The section is driven by the mean of the two faces, the motion of the mid-plane
if the block deforms linearly through its thickness, and the difference of the faces is
one of the inputs weighed in section 4.

## 2. The model: a section driven by its edges

The section is the "resized sample" of the benchmark, 200 × 150 mm between the measured
edges (p. 7), on square pixels of 2.5 mm: the notches, 5 mm wide, fall on whole pixels.
It is in plane stress, the blocks being a quarter as thick as they are wide. Both
displacements of the nodes of its upper and lower edges follow the mean affine fields of
the two faces; the pixels within four widths of the phase field of these edges do not
break: the "undamageable areas" that the benchmark recommends against the noise of the
measured edges (pp. 7 and 8), which it also makes stiffer, and which here keep the
modulus of the mortar. The moment of the upper edge is taken about the centre of the
upper face of the block, 100 mm above the centre of the section, where the torques are
measured (p. 8).

The mortar is the benchmark's (p. 2): E = 20.03 GPa, a strength of 4.1 MPa read as the
tensile strength f_t (as in the reading compared in the previous case study), the
fracture energy of the six beams, G_F = 114.6 N/m, ν = 0.2 (not measured, p. 2) and the
softening of Cornelissen et al. (1986), with a phase field 5 mm wide, two pixels. Its
stress is degraded whole, in compression as in tension: the cracks do not close. The
benchmark notes that for the second test a model without closure gives almost the same
paths and forces as one with it (p. 5), and that for the first the forces of a model with
closure come closer to the measured ones (p. 4).

Why not the modulus of the beams, 32.4 GPa, the third reading of the previous case study?
Here the edges are prescribed, so the forces of the elastic section are proportional to E,
and the elastic pre-tests measure it through the same edges and the same load cell. A
least squares fit of the computed forces, per unit modulus, to the measured ones over the
pre-test of each test gives:

```python
from morphogen.fracture.section import SectionSpecimen

PIXEL = 2.5  # mm
LENGTH = 5.0  # mm: the width of the phase field
MORTAR = MIXED_MODE_TESTS["mortar"]
YOUNG = MORTAR["young"][0]  # MPa
STRENGTH = MORTAR["flexural_strength"][0]  # MPa, read as the tensile strength
TOUGHNESS = MORTAR["fracture_energy"][0]  # N/mm
POISSON = 0.2  # not measured


def specimen(test, pixel=PIXEL, young=YOUNG, strength=STRENGTH, toughness=TOUGHNESS):
    """The section 200 × 150 mm of a test on pixels in plane stress, its two edges driven,
    the moments taken about the centre of the upper face of the block (where the torques
    are measured); elastic if ``strength`` is None."""
    mortar = {"young": young, "poisson": POISSON}
    if strength is not None:
        mortar |= {"strength": strength, "toughness": toughness, "softening": "cornelissen"}
    return SectionSpecimen(
        test.phases(pixel),
        pixel,
        {0: None, 1: mortar},
        length=LENGTH,
        drives={edge: edge for edge in EDGES},
        origin=(-100.0, -75.0),
        pivots={"top": MIXED_MODE_TESTS["torque_point"]},
        plane="stress",
    )


def run(test, images, face="mean", tolerance=1e-3, snapshots=(), **options):
    """The section driven through ``images`` (its step k by the image images[k - 1]): the
    shear and tensile forces (kN) and the moment (kN m) on the upper edge, step after
    step, and the result."""
    result = specimen(test, **options).run(
        {edge: test.motion(edge, face, images) for edge in EDGES},
        len(images),
        staggered_tol=tolerance,
        snapshots=snapshots,
    )
    forces = result.forces["top"] * THICKNESS / 1e3
    return np.column_stack([forces, result.moments["top"] * THICKNESS / 1e6]), result


PRETEST = {1: 40, 2: 25}  # the images of the elastic pre-test of each test
fit = {}
for number, test in tests.items():
    images = np.arange(1, PRETEST[number] + 1)
    computed = run(test, images, young=1.0, strength=None)[0][1:, :2]  # kN per MPa
    measured = test.force[images]
    fit[number] = (measured * computed).sum(axis=0), (computed**2).sum(axis=0)
moduli = {
    f"test {number}, {name}": fit[number][0][i] / fit[number][1][i] / 1e3
    for number in fit
    for i, name in enumerate(("shear", "tension"))
}
together = sum(f[0].sum() for f in fit.values()) / sum(f[1].sum() for f in fit.values()) / 1e3
print({name: round(value, 1) for name, value in moduli.items()}, f"together {together:.1f} GPa")
```

| Pre-test | Shear force | Tensile force |
|---|---|---|
| test 1 (images 1 to 40) | 23.6 GPa | 18.1 GPa |
| test 2 (images 1 to 25) | 19.0 GPa | 31.4 GPa |

and 22.9 GPa for the four together. The benchmark's 20.03 GPa lies among them, and the
beams' 32.4 GPa above all but one. The page keeps the benchmark's modulus and takes its
distance to the joint fit, 2.8 GPa (14 %), as the standard uncertainty of E in section 4,
close to the standard deviation of the mean of the four fits (3.0 GPa). The spread of the
four fits says how much a few micrometres weigh: at 20 GPa, the notched sections carry 1.0
to 1.3 kN per micrometre of relative tension of their edges and 0.4 kN per micrometre of
shear, so that a micrometre of error on the edges, a tenth of the difference between the
faces, moves the tensile force by a kilonewton.

## 3. The whole tests, computed and measured

```python
RUNS = {1: np.arange(2, 668, 2), 2: np.arange(1, 228)}  # test 1: every second image
ENDS = {1: (300, 444, 590, 664), 2: (91, 171, 224)}  # images: the ends of the propagations
curves = {}
for number, test in tests.items():
    images = RUNS[number]
    steps = [int(np.searchsorted(images, end)) + 1 for end in ENDS[number]]
    forces, result = run(test, images, snapshots=steps)
    curves[number] = images, forces, result, steps
    print(
        f"test {number}: {len(images)} steps in {result.info['seconds']:.0f} s, "
        f"{result.iterations.sum()} alternate minimizations"
    )
    for step, end in zip(steps, ENDS[number], strict=True):
        print(
            f"   image {end} ({test.time[end] / 3600:.1f} h), measured / computed: "
            f"F_Y {test.force[end, 0]:.2f} / {forces[step, 0]:.2f} kN, "
            f"F_Z {test.force[end, 1]:.2f} / {forces[step, 1]:.2f} kN, "
            f"M_X {test.torque[end]:.2f} / {forces[step, 2]:.2f} kN m"
        )
    recorded = np.isfinite(test.force[images, 0])
    measured = np.column_stack([test.force, test.torque])[images][recorded]
    rms = np.sqrt(np.mean((forces[1:][recorded] - measured) ** 2, axis=0))
    print(
        f"   rms of computed - measured: F_Y {rms[0]:.2f} kN, F_Z {rms[1]:.2f} kN, "
        f"M_X {rms[2]:.2f} kN m"
    )

figure = Figure(figsize=(10, 7.5), layout="constrained")
axes = figure.subplots(3, 2, sharex="col")
labels = ("shear force F_Y (kN)", "tensile force F_Z (kN)", "torque M_X (kN m)")
for column, (number, test) in enumerate(tests.items()):
    images, forces, result, steps = curves[number]
    measured = np.column_stack([test.force, test.torque])
    for row, label in enumerate(labels):
        a = axes[row, column]
        a.plot(test.time / 3600, measured[:, row], "k", lw=1.2, label="measured")
        a.plot(test.time[np.r_[0, images]] / 3600, forces[:, row], "C3", lw=1, label="computed")
        a.axhline(0.0, color="0.6", lw=0.6)
        for end in ENDS[number]:
            a.axvline(test.time[end] / 3600, color="0.8", lw=0.8, ls=":")
        a.set(ylabel=label)
    axes[0, column].set_title(f"test {number}")
    axes[0, column].legend(fontsize=8)
    axes[2, column].set_xlabel("time (h)")
figure.savefig("mixed_mode_forces.png", dpi=100)
```

```{image} _static/cases/mixed_mode_forces.png
:alt: the shear and tensile forces and the torque of the two tests against time, measured and computed
```

The whole tests take 94 and 56 s (333 steps of two images and 227 of one). Through the
pre-tests and the first propagations, the computed forces follow the measured ones. In the
first test the shear force rises with the measured one to about 3 kN at 3 h, then goes on
to 5.1 kN where the block levels off at 4.0 kN; in the second it runs above the measured
one from the first hour and ends the first propagation at 5.3 kN, against 4.2 kN. The
tensile force of the model is ragged: the edges are prescribed, and a micrometre of their
noise is a kilonewton (section 2). In the first test it stays 3 to 5 kN below the measured
one up to 2.7 h, then follows the compression of the block, between −14 and −10 kN,
within 1 to 4 kN up to 6.5 h. In the second it rises to 8 kN during the second
propagation, where the block unloads from 4 to 0 kN, and both reach 13 kN at the end.

The later steps shear the cracks, and there the model departs. When the shear of the
first test is reversed under compression (4.2 to 6.2 h, and 8.4 to 9 h), the block
carries −5.5 and −5.3 kN and the model about −2 kN: the crack of the model, degraded
whole, carries neither compression nor shear across its faces, while that of the block
closes (p. 4) and carries both. The last step of the second test, a tension with a
negative shear, shears the block to −8.3 kN and the model to −3.3 kN while their tensile
forces agree (13.0 and 13.4 kN): the cracks of the model carry no shear, and the gap says
that those of the block still carry some. At the end of the first test, the block carries
a tension of 8.2 kN and the model none.

The torques say the same more strongly. In the second test the computed torque follows
the measured one within about 0.1 kN m up to the first unloading, and within 0.27 kN m
(root mean square) over the whole test. In the first it does not: it rises to 1.8 kN m
during the first propagation, where the measured torque stays near 0.4 kN m, and it hardly
moves when the measured one swings to −4.1 and −3.5 kN m with the reversed shears, under
compression, the edges rotated by 0.5 and 1.4 mrad relative to each other: a section whose
crack cannot close cannot carry the compressed side of that moment. The first part of the
gap, before the crack is long, is not explained here. Over the whole tests, the root mean
square differences are 1.75 and 1.93 kN on the shear force, 3.1 and 3.0 kN on the tensile
force, and 2.4 and 0.27 kN m on the torque.

```python
figure = Figure(figsize=(10, 4.6), layout="constrained")
axes = figure.subplots(2, 4)
for row, (number, test) in enumerate(tests.items()):
    images, forces, result, steps = curves[number]
    for column, (step, end) in enumerate(zip(steps, ENDS[number], strict=True)):
        a = axes[row, column]
        a.imshow(
            result.snapshots[step].T,
            origin="lower",
            cmap="magma_r",
            vmin=0.0,
            vmax=1.0,
            extent=(-100.0, 100.0, -75.0, 75.0),
        )
        a.set_title(f"test {number}, {test.time[end] / 3600:.1f} h", fontsize=9)
        a.set(xticks=(-100, 0, 100), yticks=(-75, 0, 75))
axes[1, 3].set_axis_off()
figure.savefig("mixed_mode_cracks.png", dpi=100)
```

```{image} _static/cases/mixed_mode_cracks.png
:alt: the damage of the section at the ends of the propagations of the two tests
```

The record gives the cracks as maps of the vertical displacement of face 1, at the end of
each propagation (Fig. 5 of p. 4 and Fig. 7 of p. 6) and through the tests (the files
`Test1_DIC_paths_face1.pdf` and `Test2_DIC_paths_face1.pdf` of the record), not as
coordinates: the comparison is by eye. Below, the positions are read on those maps within
about 5 mm, in the frame of the section (x to the right as face 1 sees it, y upwards from
the line of the notches); the cracks of the model are the bands where its damage exceeds
0.1, which lowers the stiffness by more than 80 %.

In the first test the crack of the model follows the sequence of the block's, a little
behind it. At 4.2 h both are short: about 20 mm from the tip of the notch on the map,
rising by 7 mm, and about 10 mm in the model, whose damage is 0.3 at most. At 6.2 h the
measured crack reaches the middle of the section, after a hump of about 10 mm above the
line of the notch near x = +48 mm and down to about 7 mm below it; the computed one runs
straight along the line to x ≈ +10 mm. After the second reversal (8.2 h) both have turned
up and to the left from the middle: the measured one from about (+3, −5) towards
(−30, +19) mm, the computed one from (+5, +2.5) to (−30, +20) mm. At the end both have a
branch that runs down and to the left at 25 to 30°: the measured one from the middle to
about (−51, −36) mm, the computed one from the top of its turn, (−17, +10) mm, to
(−60, −10) mm, about 25 mm higher.

In the second test the cracks of the model start where those of the block did and run
the same ways, shorter and flatter: from the tip of the right notch up and to the left,
to about (+17, +23) mm on the map (Fig. 7a) and to (+30, +10) mm in the model at 2.5 h;
from the tip of the left notch down and to the right, to about (−13, −19) mm (Fig. 7b)
and to (−20, −12.5) mm at 4.8 h. Their damage stays below 0.55: cohesive cracks, still
carrying stress. The last step separates the block along an arch that rises from the tip
of the left notch to the tip of the first crack, about 24 mm above the line of the notches
(Fig. 7d). In the model it grows neither crack, and leaves only a faint band of damage,
below 0.1, between their tips.

## 4. The uncertainties, and the comparison of V&V 20

The quantity compared is the largest shear force of the first propagation of each test, to
4.2 h in the first (image 300) and to 2.5 h in the second (image 91): a peak reached while
one crack grows from a notch, before the turns, the unloadings and the cracks that follow.
V&V 20 weighs the comparison error E = S − D, the simulated peak minus the measured one,
against the validation uncertainty

u_val = √(u_num² + u_input² + u_D²)

with these components:

* the **numerical** uncertainty u_num: three grids of pixels of 2.5, 1.25 and 0.83 mm (on
  which the notches fall) at the same width of the phase field, 5 mm; the grid convergence
  index of the finest, read as a band of two standard uncertainties, and the moves of the
  peak on the grid of 2.5 mm when the steps are halved (about 2.5 images per step instead
  of 5) and when the tolerance of the alternate minimization is divided by ten, added in
  quadrature. The simulated peak S is that of the finest grid;
* the uncertainty of the **inputs** u_input, on the grid of 2.5 mm: f_t, G_F and E raised
  by their standard uncertainties, one at a time: 0.28 MPa (0.4 MPa over √2 prisms),
  7.7 N/m (18.8 N/m over √6 beams) and 2.8 GPa (section 2); and the edges: the section
  driven by each face alone, the two peaks read as the ends of a uniform distribution
  (their difference over √12). Their effects add in quadrature;
* the uncertainty of the **data** u_D: the 80 N of the load cell (p. 3). Each test was run
  once: there is no scatter of repeated tests to add, and none of the scatter of the
  mortar from block to block is in u_D.

```python
from morphogen.structures.verification import grid_convergence
from morphogen.validation import compare, numerical_uncertainty

FIRST = {1: 300, 2: 91}  # the images that end the first propagation of each test
GRIDS = (2.5, 1.25, 5 / 6)  # mm: three pixels, on which the notches fall
STRIDE = 5  # images per step, about


def peak_shear(number, stride=STRIDE, **options):
    """The largest computed shear force (kN) of the first propagation of a test, the section
    driven to its end in steps of about ``stride`` images."""
    steps = round(FIRST[number] / stride)
    images = np.unique(np.linspace(0, FIRST[number], steps + 1).round().astype(int))[1:]
    return run(tests[number], images, **options)[0][:, 0].max()


measured = {n: float(np.max(tests[n].force[: FIRST[n] + 1, 0])) for n in tests}
uncertainties = {
    "f_t": MORTAR["flexural_strength"][1] / np.sqrt(2),
    "G_F": MORTAR["fracture_energy"][1] / np.sqrt(6),
    "E": abs(together * 1e3 - YOUNG),
}
results = {}
for number in tests:
    grids = {pixel: peak_shear(number, pixel=pixel) for pixel in GRIDS}
    convergence = grid_convergence(list(grids), list(grids.values()))
    simulated = grids[min(GRIDS)]
    base = grids[PIXEL]
    moves = {
        "steps": peak_shear(number, stride=STRIDE / 2) - base,
        "tolerance": peak_shear(number, tolerance=1e-4) - base,
    }
    numerics = {"grids": numerical_uncertainty(convergence["gci"], simulated)}
    numerics |= {name: abs(move) for name, move in moves.items()}
    u_num = float(np.sqrt(sum(value**2 for value in numerics.values())))
    raised = {
        "f_t": peak_shear(number, strength=STRENGTH + uncertainties["f_t"]),
        "G_F": peak_shear(number, toughness=TOUGHNESS + uncertainties["G_F"]),
        "E": peak_shear(number, young=YOUNG + uncertainties["E"]),
    }
    sensitivities = {name: (raised[name] - base) / uncertainties[name] for name in raised}
    effects = {name: abs(sensitivities[name]) * uncertainties[name] for name in raised}
    faces = {face: peak_shear(number, face=face) for face in (1, 2)}
    effects["faces"] = abs(faces[1] - faces[2]) / np.sqrt(12)
    u_input = float(np.sqrt(sum(value**2 for value in effects.values())))
    comparison = compare(
        simulated,
        measured[number],
        numerical=u_num,
        inputs=u_input,
        data=MIXED_MODE_TESTS["uncertainties"]["force"],
    )
    results[number] = grids, convergence, numerics, effects, comparison
    print(
        f"test {number}: measured {measured[number]:.3f} kN;",
        {round(pixel, 3): round(value, 3) for pixel, value in grids.items()},
        {name: round(value, 3) for name, value in numerics.items()},
        {name: round(value, 3) for name, value in effects.items()},
        comparison.to_dict(),
    )

figure = Figure(figsize=(10, 3.8), layout="constrained")
axes = figure.subplots(1, 2, sharex=True)
for a, (number, (_grids, _convergence, numerics, effects, comparison)) in zip(
    axes, results.items(), strict=True
):
    parts = {"u_num": comparison.numerical} | {f"  {n}": v for n, v in numerics.items()}
    parts |= {"u_input": comparison.inputs} | {f"  {n}": v for n, v in effects.items()}
    parts |= {"u_D": comparison.data, "u_val": comparison.uncertainty}
    colours = ["C0"] * (1 + len(numerics)) + ["C1"] * (1 + len(effects)) + ["C2", "C3"]
    a.barh(list(parts), list(parts.values()), color=colours)
    a.axvline(
        abs(comparison.error),
        color="k",
        ls="--",
        label=f"|E| = |S − D| = {abs(comparison.error):.2f} kN",
    )
    a.invert_yaxis()
    a.set(xlabel="standard uncertainty of the peak shear (kN)", title=f"test {number}")
    a.legend(fontsize=8)
figure.savefig("mixed_mode_validation.png", dpi=100)
```

```{image} _static/cases/mixed_mode_validation.png
:alt: the components of the validation uncertainty of the peak shear force of each test against the comparison error
```

The three grids give peaks of 5.130, 5.117 and 5.112 kN for the first test and 5.326,
5.288 and 5.278 kN for the second. They fall as the pixels shrink, by less than 1 %, and
the grid convergence indices of the finest grids, 0.23 and 0.30 %, are 0.006 and 0.008 kN
as standard uncertainties. Halving the steps and dividing the tolerance by ten move the
peaks by 0.008 and 0.001 kN in the first test and by 0.001 and 0.014 kN in the second, so
that u_num = 0.010 and 0.017 kN. The inputs give u_input = 0.69 and 0.49 kN, almost all of
it through E (0.64 and 0.46 kN), then the faces (0.24 and 0.16 kN), f_t (0.02 and
0.07 kN) and G_F (0.01 and 0.06 kN); the data give u_D = 0.08 kN.

| Test | S (kN) | D (kN) | E = S − D (kN) | u_num | u_input | u_D | u_val | E ± 2 u_val (kN) |
|---|---|---|---|---|---|---|---|---|
| 1 | 5.112 | 4.084 | +1.028 (+25 %) | 0.010 | 0.687 | 0.080 | 0.692 | [−0.36, 2.41] |
| 2 | 5.278 | 4.183 | +1.096 (+26 %) | 0.017 | 0.490 | 0.080 | 0.497 | [0.10, 2.09] |

The two errors are alike, a quarter of the measured peak, and the two verdicts are not.
The interval of the first test holds zero: at k = 2 its over-prediction is not told apart
from the uncertainties, but only because its modulus is uncertain; without E, its u_val
would be 0.26 kN. The interval of the second does not hold zero: its model over-predicts
the peak by at least 0.10 kN. At k = 1 neither interval holds zero. The input
uncertainties of f_t and G_F are those of the means of the batch; a single block departs
from them by the scatter of its batch, 0.4 MPa and 18.8 N/m. Taken so, they bring u_input
of the second test to 0.51 kN and its interval to [0.06, 2.13] kN: the verdict holds.

## 5. Three more tests

Two tests cannot tell a bias of the model from the scatter of the tests. Poncelet (2019)
published three more blocks of the same mortar, tested on the same machine and measured in
the same way.

```python
more = {number: every[number] for number in (3, 4, 5)}
LAST = {3: 70, 4: 91, 5: 127}  # images: the ends of the first shears
MORE_RUNS = {3: np.arange(1, 281), 4: np.arange(1, 92), 5: np.arange(1, 335)}  # every image
SHOWN = {3: (70, 120, 280), 4: (91,), 5: (127, 334)}  # images: the cracks drawn below
COARSER = 5  # images per step of the runs on the finer grid


def first_shear(number, stride=1, **options):
    """The largest computed shear force (kN) of the first shear of one of the three tests."""
    images = MORE_RUNS[number][MORE_RUNS[number] <= LAST[number]]
    images = np.union1d(images[::stride], LAST[number])
    return run(more[number], images, **options)[0][:, 0].max()


later, checks = {}, {}
for number, test in more.items():
    images = MORE_RUNS[number]
    steps = [int(np.searchsorted(images, image)) + 1 for image in SHOWN[number]]
    forces, result = run(test, images, snapshots=steps)
    later[number] = images, forces, result, steps
    early = images <= LAST[number]
    simulated = float(forces[1:][early, 0].max())
    peak = float(np.nanmax(test.force[: LAST[number] + 1, 0]))
    coarse = first_shear(number, stride=COARSER)
    numerics = {
        "grid": abs(first_shear(number, stride=COARSER, pixel=PIXEL / 2) - coarse),
        "tolerance": abs(first_shear(number, stride=COARSER, tolerance=1e-4) - coarse),
    }
    effects = {
        "f_t": first_shear(number, strength=STRENGTH + uncertainties["f_t"]) - simulated,
        "G_F": first_shear(number, toughness=TOUGHNESS + uncertainties["G_F"]) - simulated,
        "E": first_shear(number, young=YOUNG + uncertainties["E"]) - simulated,
        "faces": (first_shear(number, face=1) - first_shear(number, face=2)) / np.sqrt(12),
    }
    comparison = compare(
        simulated,
        peak,
        numerical=float(np.sqrt(sum(value**2 for value in numerics.values()))),
        inputs=float(np.sqrt(sum(value**2 for value in effects.values()))),
        data=MIXED_MODE_TESTS["uncertainties"]["force"],
    )
    checks[number] = numerics, effects, comparison
    print(
        f"test {number} ({test.name}): S {simulated:.3f}, D {peak:.3f} kN;",
        {name: round(float(value), 3) for name, value in (numerics | effects).items()},
        comparison.to_dict(),
        f"damage {result.damage[steps[0]]:.2f}; tension at the end, computed / measured: "
        f"{forces[-1, 1]:.2f} / {test.force[-1, 1]:.2f} kN",
    )

errors = {number: results[number][4] for number in tests}
errors |= {number: checks[number][2] for number in more}
slopes = {number: results[number][3]["E"] for number in tests}
slopes |= {number: checks[number][1]["E"] for number in more}
relative_errors = np.array([errors[n].error / errors[n].measured for n in errors])
asked = {n: (YOUNG - errors[n].error / slopes[n] * uncertainties["E"]) / 1e3 for n in errors}
print(
    "errors",
    relative_errors.round(3),
    f"mean {relative_errors.mean():.3f}, standard deviation {relative_errors.std(ddof=1):.3f}",
)
print("the modulus that would close each error (GPa)", {n: round(e, 1) for n, e in asked.items()})
seen = {number: moduli[f"test {number}, shear"] for number in tests}  # by the pre-tests
images = np.arange(1, 21)
for number, test in more.items():  # and, in the same way, by the first twenty images
    computed = run(test, images, young=1.0, strength=None)[0][1:, 0]
    seen[number] = (test.force[images, 0] * computed).sum() / (computed**2).sum() / 1e3
print(
    "the modulus that the start of each reads in shear", {n: round(e, 1) for n, e in seen.items()}
)
print("sum of (E / u_val)²", round(sum((c.error / c.uncertainty) ** 2 for c in errors.values()), 1))

figure = Figure(figsize=(10, 7.4), layout="constrained")
axes = figure.subplots(3, 3)
for column, (number, test) in enumerate(more.items()):
    images, forces, result, steps = later[number]
    hours = (test.time - test.time[0]) / 3600
    for row, label in enumerate(("shear force F_Y (kN)", "tensile force F_Z (kN)")):
        a = axes[row, column]
        a.plot(hours, test.force[:, row], "k", lw=1.2, label="measured")
        a.plot(hours[np.r_[0, images]], forces[:, row], "C3", lw=1, label="computed")
        a.axhline(0.0, color="0.6", lw=0.6)
        a.axvline(hours[LAST[number]], color="0.8", lw=0.8, ls=":")
        a.set(xlabel="time (h)", ylabel=label)
    axes[0, column].set_title(f"test {number} ({test.name})")
    a = axes[2, column]
    a.imshow(
        result.snapshots[steps[-1]].T,
        origin="lower",
        cmap="magma_r",
        vmin=0.0,
        vmax=1.0,
        extent=(-100.0, 100.0, -75.0, 75.0),
    )
    a.set(title="damage at the end", xticks=(-100, 0, 100), yticks=(-75, 0, 75))
axes[0, 0].legend(fontsize=8)
figure.savefig("mixed_mode_more.png", dpi=100)
```

```{image} _static/cases/mixed_mode_more.png
:alt: the shear and tensile forces of the three more tests against time, measured and computed, and the damage of the section at their ends
```

Every block has two notches, one in each side: 25 mm long in test 3 (IT1 in the records),
40 mm in tests 4 (P4) and 5 (NP2). Test 3 turns the upper edge about the middle of the block
while shearing it; its crack jumps right after the peak, the shear force falling from 6.84
to 3.31 kN from one image to the next, then the shear is reversed to turn the crack and the
centre of the rotation moves to one side to run it on. Test 4 shears and pulls the block in
proportion until it fails. Test 5 shears it first, then pulls it at a constant shear
displacement. The file of its forces repeats the shear force in the column of the tensile
one, so that only its shear is compared; the figure of the record puts its largest tensile
force at 16.8 kN. No torque was published for these three tests.

S is the largest force of a path that carries the noise of the edges from image to image, and
it depends on the images taken: with one in five, it falls by 0.2 kN in tests 4 and 5. The
three tests thus follow every image, and only their grids and tolerances are compared on every
fifth. The choice weighs on a verdict: with one image in five and the three grids of section 4,
test 4 gives E = −0.94 kN and an interval of [−1.87, −0.00] kN, just short of zero.

| Test | S (kN) | D (kN) | E = S − D (kN) | u_num | u_input | of which E | u_val | E ± 2 u_val (kN) |
|---|---|---|---|---|---|---|---|---|
| 1 (IT3) | 5.112 | 4.084 | +1.028 (+25 %) | 0.010 | 0.687 | 0.64 | 0.692 | [−0.36, 2.41] |
| 2 (IT2) | 5.278 | 4.183 | +1.096 (+26 %) | 0.017 | 0.490 | 0.46 | 0.497 | [0.10, 2.09] |
| 3 (IT1) | 7.815 | 6.844 | +0.971 (+14 %) | 0.061 | 0.657 | 0.64 | 0.665 | [−0.36, 2.30] |
| 4 (P4) | 3.751 | 4.492 | −0.741 (−16 %) | 0.016 | 0.495 | 0.47 | 0.502 | [−1.74, 0.26] |
| 5 (NP2) | 4.746 | 5.601 | −0.855 (−15 %) | 0.008 | 0.671 | 0.67 | 0.676 | [−2.21, 0.50] |

The three intervals hold zero, and the errors are not those of the first two tests: smaller,
and of the other sign in tests 4 and 5. The peaks hide a part of what the figure shows. In
test 4 the shear force of the model is only 40 to 50 % of the measured one through the first
two thirds of the images, and comes near it at the end, while its tensile force ends within
3 % (15.1 for 14.8 kN). In test 5 the measured shear falls from 5.6 to 2.9 kN while the block
is pulled, and that of the model stays near 4 kN: the block cracks, the model hardly does. In
test 3 the crack of the model links the two notches, but once the shear is reversed the block
carries 6 kN of it and the model next to nothing, as in the first test.

## 6. What the comparison says

* **The model has no constant bias.** After two tests, this page read their errors, +25 and
  +26 %, as an over-prediction by a quarter. The three others give +14, −16 and −15 %: the
  mean of the five errors is +7 %, and their standard deviation 21 %. Four of the five
  comparisons are consistent at k = 2; the second is not, by 0.10 kN.
* **The uncertainties do not account for the scatter.** The modulus makes almost all of each
  u_val, but the blocks are of one batch: another modulus moves the five peaks together. The
  one that would close each error runs from 13 to 24 GPa. With the best common one, 21.2 GPa,
  0.5 to 1.3 kN of the errors remain, where the other uncertainties are of 0.10 to 0.26 kN. So
  the consistency of four tests, each taken alone, says less than it seems: something that
  differs from one test to the next is missing from the budget. It may be the stiffness of each
  block, or an error of its edges: at about 0.4 kN per micrometre of relative shear (section
  2), 2 to 3 µm would do. The noise of the correlation, 2.4 µm along y for one node, is not
  enough, averaged over some fifty nodes; it would take an error that a whole edge shares, on
  both faces, which the difference of the faces does not see. The data do not say which it is.
* **Against its own stiffness, each block softens more than the model.** The moduli that the
  starts of the tests read in shear, fitted as in section 2, are 23.6, 19.0, 19.4, 50 and 26
  GPa: the two highest are those of the two tests that the model under-predicts, and each is
  above the modulus that would close the error of its test (15.5, 13.2, 15.7, 24.4 and 23.6
  GPa, by a linear extrapolation). Given the modulus that its own start reads, the model would
  thus over-predict the five peaks, by little in the fifth test. This is what a block that
  softens before its peak does; five tests, their moduli fitted on forces of 1.6 to 3.9 kN at
  most, do not prove it.
* **The peak weighs the stiffness more than the fracture.** With the edges prescribed,
  raising E by 14 % raises the peaks by 8 to 14 %, and raising f_t or G_F by their
  uncertainties raises them by 1.4 % at most; in the fifth test the peak is elastic, and
  neither moves it. A benchmark driven by its edges tests the stiffness of the section and
  the measurement of its edges before it tests the fracture: a prescribed force, or the
  stiffness of the machine and one displacement, would weigh the toughness more.
* **The paths follow the sequence of the tests, not its details.** The cracks of the model
  start where those of the blocks did and turn the same ways: in the first test it runs to
  the middle, turns up after the second reversal and branches down at the end; in the
  second, two cracks run from the notches, up and to the left and down and to the right.
  They run behind the measured ones, shorter and flatter, and the last step of the second
  test, which links the cracks of the block along an arch, leaves those of the model as
  they were.
* **Sheared cracks need faces in contact.** The crack of the model is degraded whole: it
  carries neither compression nor shear across its faces. Where the cracks of the block
  are sheared, closed (the reversed steps of the first test) or opening (the last step of
  the second), the model carries a third to a half of the measured shear force, and it
  misses the torque of the first test. The benchmark notes that the forces of the first
  test come closer with a model whose crack closes (p. 4). The peaks compared here come
  before these steps.
* **What is validated is narrow:** one quantity per test, the peak of the shear force of
  the first propagation; five tests, each run once, so that u_D holds only the load cell
  and the scatter of the mortar from block to block enters only through the inputs. The
  edges are prescribed as measured, their error weighed by the difference of the faces
  alone; ν is not measured and is left out of the inputs; the section is in plane stress,
  for a block a quarter as thick as it is wide. The paths are compared by eye, the record
  giving them as maps and not as coordinates.
