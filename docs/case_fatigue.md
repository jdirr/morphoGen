# Case study: the fatigue of titanium lattices in compression

An implant is loaded a million times a year, by each step of its bearer. Its porous part
must then last under cycles, and lattices of titanium of the same static strength do not
last alike: in the tests of the Delft group on Ti6Al4V ELI lattices melted by laser,
compressed between 10 % and 100 % of a peak stress (R = 0.1) at 15 Hz,

* the cubic lattice did not fail: no specimen of any of its four densities broke in a
  million cycles, even at 80 % of its yield stress (Amin Yavari et al. 2015);
* the diamond lattice failed: its longest life, at its lowest stress, was about 1.5 × 10⁵
  cycles, every stress at least 20 % of its yield stress;
* the rhombic dodecahedron failed sooner still: its endurance at a million cycles was
  about 12 % of its yield stress (Amin Yavari et al. 2013, as Wauthle et al. 2015 take
  it);

and the S–N curves of the four densities of the diamond, the stresses divided by the
yield stress of each lattice, fell on one curve. This case study reads why from the
fields of the perfect cells: which part of a cell is in tension when the lattice is
compressed, how much, and which criterion of fatigue tells the cells apart as the tests
do. It reuses the cells and the solver of the [sizing case study](case_implant.md), and
sets the endurance of the struts that it calibrates on one cell against coupons of the
alloy tested on their own (§5).

The snippets follow each other in one session and take about half an hour at the sizes
of the page, most of it in the six compressions in plasticity that give the yield
stresses; §5 fetches a record of 7 MB from figshare.

## 1. The cells, their yield stress and their field

Each cell is taken at the least and the largest density of its specimens. As in the
sizing case, its 0.2 % offset yield stress comes from a compression along an edge in
perfect plasticity; then its elastic field under a mean compression of 1 along the same
edge — the field of every load below the yield, scaled:

```python
import numpy as np
from matplotlib.figure import Figure

import morphogen as mg
from morphogen.homogenization import Loading, LoadingPath, Material, homogenize

ES, NU, SY = 122.3e3, 0.342, 980.0  # MPa: Ti6Al4V ELI melted by laser
VOID = Material(void=True)
TI64 = Material(young=ES, poisson=NU)
TI64_PLASTIC = Material(young=ES, poisson=NU, plasticity={"yield": SY})  # perfectly plastic
VOXELS = 64

# the cells tested and the least and the largest relative densities of their specimens
CELLS = {
    "cubic": (0.11, 0.34),
    "diamond": (0.11, 0.34),
    "rhombic_dodecahedron": (0.163, 0.336),
}


def voxels(kind, density):
    """The periodic unit cell (edge 1) of a lattice of struts, on voxels: 1 the struts."""
    model = mg.models.StrutLattice(cell=kind, volume_fraction=density)
    return model.generate(mg.Domain.cube(1.0, periodic=True), seed=0).voxelize(shape=VOXELS)


def yield_stress(image, increments=32):
    """The 0.2 % offset yield stress of a cell compressed along x (ISO 13314)."""
    out = homogenize(image, {0: VOID, 1: TI64}, properties=["stiffness"])
    modulus = 1.0 / np.linalg.inv(np.asarray(out["stiffness.periodic"]["tensor"]))[0, 0]
    path = LoadingPath.parse(f"t=0,1 n={increments} E11=0,-0.04")
    curve = homogenize(image, {0: VOID, 1: TI64_PLASTIC}, properties=[], paths={"c": path})
    strain, stress = -curve["c.periodic"].strain[:, 0], -curve["c.periodic"].stress[:, 0]
    gap = stress - modulus * (strain - 0.002)  # positive before the offset line
    k = int(np.argmax(gap < 0))
    return stress[k - 1] + gap[k - 1] / (gap[k - 1] - gap[k]) * (stress[k] - stress[k - 1])


def unit_field(image):
    """The stresses of the voxels of the struts (n x 6) under a mean compression of 1."""
    load = {"c": Loading.stress([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0])}
    out = homogenize(image, {0: VOID, 1: TI64}, properties=[], loadings=load, fields=True)
    stress = np.asarray(out["c.periodic"].solution.fields["stress"]).reshape(-1, 6)
    return stress[np.asarray(image.data).ravel() == 1]


def largest_principal(stress):
    """The largest principal stress of each row of Voigt stresses (11 22 33 23 31 12)."""
    t = np.zeros((len(stress), 3, 3))
    for k, (i, j) in enumerate([(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]):
        t[:, i, j] = t[:, j, i] = stress[:, k]
    return np.linalg.eigvalsh(t)[:, -1]


cells = {}
for kind, densities in CELLS.items():
    for density in densities:
        image = voxels(kind, density)
        cells[kind, density] = {"image": image, "yield": yield_stress(image),
                                "field": unit_field(image)}  # fmt: skip
        print(f"{kind:21s} {density:.3f}  yield stress {cells[kind, density]['yield']:6.1f} MPa")
# cubic                 0.110  yield stress   41.2 MPa
# cubic                 0.340  yield stress  152.7 MPa
# diamond               0.110  yield stress   12.4 MPa
# diamond               0.340  yield stress  118.5 MPa
# rhombic_dodecahedron  0.163  yield stress   23.3 MPa
# rhombic_dodecahedron  0.336  yield stress   96.1 MPa
```

## 2. Where the struts are in tension

At the yield stress of its lattice, the largest principal stress of each point, in units
of the yield stress of the alloy, shows where a crack may open: the sections below pass
through the point of each cell (at its largest density) where it is the largest:

```python
fig = Figure(figsize=(10.0, 3.6), layout="constrained")
axes = fig.subplots(1, 3)
for ax, kind in zip(axes, CELLS, strict=True):
    density = CELLS[kind][1]
    data = cells[kind, density]
    image = np.asarray(data["image"].data)
    tension = np.full(image.shape, np.nan)  # the pores blank
    tension[image == 1] = largest_principal(data["field"]) * data["yield"] / SY
    hot = np.unravel_index(np.nanargmax(tension), image.shape)
    shown = ax.imshow(tension[:, hot[1], :].T, origin="lower", cmap="RdBu_r",
                      vmin=-1.5, vmax=1.5, extent=(0, 1, 0, 1))  # fmt: skip
    ax.set(title=f"{kind.replace('_', ' ')}, density {density}", xlabel="x, along the load",
           ylabel="z")  # fmt: skip
fig.colorbar(shown, ax=axes, shrink=0.8, label="largest principal stress / σys")
fig.savefig("fatigue_tension.png", dpi=150)
```

![the largest principal stress in a section of each cell compressed at its yield stress](_static/cases/fatigue_tension.png)

In the cubic cell, the struts along the load are compressed — their largest principal
stress is about zero — and the struts across it idle: tension is found only where they
meet, a fraction of the yield stress of the alloy. In the diamond and the rhombic
dodecahedron every strut bends: one side of it is stretched as much as the other is
compressed, at the yield stress of the alloy and beyond.

## 3. Three readings of the same cycle

A cycle of the tests takes each point from 10 % to 100 % of its peak stress, in
proportion — the cells stay elastic below their yield. Three readings of that cycle, for
each cell at its yield stress:

* the largest principal stress at the peak, the tension that opens a crack (for a cycle
  of R = 0.1 at a point in tension, Smith, Watson and Topper's parameter is 0.67 times
  it);
* Crossland's criterion, the amplitude of the shear plus a share of the largest
  hydrostatic stress;
* Dang Van's criterion, the shear of the shaken-down grains plus a share of the
  hydrostatic stress at each instant.

Each is a field; its 99th percentile over the volume of the struts, in units of the
yield stress of the alloy, is the severity of the cell for that reading — the larger, the
shorter the lives at a given fraction of the yield stress. The criteria take a ratio of
the fatigue limits in torsion and in tension of 0.6, a usual value for titanium alloys;
the severities in units of the alloy's yield stress do not depend on the limits
themselves:

```python
from morphogen.benchmarks.solve import weighted_percentile
from morphogen.homogenization.fatigue import Crossland, DangVan, fatigue

R = 0.1  # the least over the largest stress of a cycle
readings = {
    "tension": lambda cycle: largest_principal(cycle[1]),
    "Crossland": lambda cycle: fatigue(cycle, Crossland.from_limits(1.0, 0.6)).equivalent,
    "Dang Van": lambda cycle: fatigue(cycle, DangVan.from_limits(1.0, 0.6)).equivalent,
}
severity = {}
for (kind, density), data in cells.items():
    peak = data["field"] * data["yield"]  # the peak of the cycle: the yield stress
    cycle = np.stack([R * peak, peak])
    weights = np.ones(len(peak))
    severity[kind, density] = {
        name: weighted_percentile(reading(cycle), weights, 0.99) / SY
        for name, reading in readings.items()
    }
    row = "  ".join(f"{name} {value:.2f}" for name, value in severity[kind, density].items())
    print(f"{kind:21s} {density:.3f}  {row}")
# cubic                 0.110  tension 0.18  Crossland 0.26  Dang Van 0.22
# cubic                 0.340  tension 0.23  Crossland 0.28  Dang Van 0.24
# diamond               0.110  tension 1.12  Crossland 0.32  Dang Van 0.38
# diamond               0.340  tension 1.25  Crossland 0.38  Dang Van 0.41
# rhombic_dodecahedron  0.163  tension 1.05  Crossland 0.29  Dang Van 0.36
# rhombic_dodecahedron  0.336  tension 1.16  Crossland 0.33  Dang Van 0.39
```

The severity of a cell changes little with its density, by any reading — by a tenth to a
quarter, where its yield stress grows four to ten times: the yield stress and the peaks
of the field grow together, so that the fraction of the yield stress at which a point
reaches a given stress hardly depends on the density — the collapse of the normalized
S–N curves of the tests. Between the cells, the readings part: by the tension, the
bending cells are five to six times as severe as the cubic one; by the shear, a fifth to
two thirds more.

## 4. The endurance of the cells, from one of them

The tests give the endurance of the rhombic dodecahedron at a million cycles: 12 % of
its yield stress. Each reading then fixes the stress of the alloy that lasts a million
cycles — the endurance of the as-built struts, rough and notched as they are — and
predicts the endurance of the other cells, the inverse of their severity:

```python
ENDURANCE = 0.12  # the rhombic dodecahedron: the stress of 10^6 cycles over its yield stress
TESTED = {"cubic": "no failure at 0.80", "diamond": "below 0.20",
          "rhombic_dodecahedron": "0.12, the calibration"}  # fmt: skip

predicted = {}
for name in readings:
    reference = np.mean(
        [severity["rhombic_dodecahedron", d][name] for d in CELLS["rhombic_dodecahedron"]]
    )
    for kind in CELLS:
        mean = np.mean([severity[kind, d][name] for d in CELLS[kind]])
        predicted[kind, name] = ENDURANCE * reference / mean

for kind in CELLS:
    row = "  ".join(f"{name} {predicted[kind, name]:.2f}" for name in readings)
    print(f"{kind:21s} {row}   tests: {TESTED[kind]}")
# cubic                 tension 0.65  Crossland 0.14  Dang Van 0.20   tests: no failure at 0.80
# diamond               tension 0.11  Crossland 0.11  Dang Van 0.11   tests: below 0.20
# rhombic_dodecahedron  tension 0.12  Crossland 0.12  Dang Van 0.12   tests: 0.12, the calibration

fig = Figure(figsize=(7.2, 3.6), layout="constrained")
ax = fig.subplots()
width = 0.26
for k, name in enumerate(readings):
    ax.bar(np.arange(len(CELLS)) + (k - 1) * width, [predicted[c, name] for c in CELLS],
           width, label=name)  # fmt: skip
ax.axhline(0.8, color="0.4", ls="--", lw=0.8)
ax.text(0.6, 0.83, "cubic: no failure at 0.8 in the tests", fontsize=8, color="0.3")
ax.set_xticks(range(len(CELLS)), [kind.replace("_", " ") for kind in CELLS])
ax.set(ylim=(0, 1.0), ylabel="endurance at 10⁶ cycles / yield stress",
       title="calibrated on the rhombic dodecahedron")  # fmt: skip
ax.legend(fontsize=8, loc="center right")
fig.savefig("fatigue_endurance.png", dpi=150)
```

![the endurance of the three cells predicted by three readings of the cycle](_static/cases/fatigue_endurance.png)

The readings by shear see three lattices nearly alike, the struts of each about as
sheared as those of the others at its yield stress, and predict the cubic lattice to
fail almost as soon as the others, at 14 % to 20 % of its yield stress. The tension
separates it: its struts along the load carry it by compression, which does not open
cracks, and its endurance comes out five times that of the bending cells, at 65 % of its
yield stress — the right order, on the safe side of the tests, which stopped at 80 % of
it with no specimen broken. The diamond comes out beside the rhombic dodecahedron, at
11 % of its yield stress, which its tests bear out: none of its specimens lasted a
million cycles at 20 % or more. The cells that bend are the ones that crack: in
compression, the fatigue of a lattice is that of the tension that the bending of its
struts makes.

## 5. The struts against coupons of the alloy

The endurance that §4 calibrates is that of the struts as built, read through one cell.
The alloy as built has also been tested on its own, in coupons melted by laser and left
with the surface of the process, at the ratio of the lattices' tests: FatigueData-AM2022
(Zhang & Xu 2023) gathers such tests out of the figures and tables of their articles. Its
workbook is fetched from figshare (7 MB, checked by its MD5 sum), and its coupons of
Ti-6Al-4V melted by laser on a powder bed, as built, not pressed hot, plain and loaded
along their axis at R = 0.1 in air are kept; the scaffolds, lattices, thin struts and
coupons wrapped in a porous layer that the record holds among them are left out
(`am_coupons.EXCLUDED`, [theory notes](theory.md) §318). The record gives each test by
the amplitude of its stress; a coupon at R = 0.1 is read by the largest stress of its
cycle, `σmax = 2 σa / (1 − R)`, as a strut's hot spot is at the peak of its own. An S–N
curve is fitted to the coupons of each study, and to all of them pooled, the run-outs kept
as lives longer than the tests ran ([theory notes](theory.md) §313):

```python
from morphogen.validation import am_coupons as ac

DATA = "am_coupons"  # a folder for the record (7 MB, fetched once)
coupons = ac.select(ac.tests(ac.fetch(DATA)), ratio=R)
rows = ac.strengths(coupons)  # each study, then all of them pooled: σmax at 10⁶ cycles, MPa
print(f"{'study (DOI)':31s} tests run-outs slope scatter  median characteristic")
for row in rows:
    note = "  extrapolated" if row.longest < 1e6 else ""  # its tests all ended before 10⁶
    print(f"{row.group:31s} {row.tests:5d} {row.runouts:8d} {row.slope:5.1f} {row.scatter:7.2f}  "
          f"{row.median:6.0f} {row.characteristic:14.0f}{note}")  # fmt: skip
pooled = rows[-1]
# study (DOI)                     tests run-outs slope scatter  median characteristic
# 10.1007/s10853-022-07019-9         12        2  18.8    0.60     429            364
# 10.1016/j.actamat.2022.118189      20        0   7.6    0.43     297            227
# 10.1016/j.addma.2021.102094         9        1   5.8    0.37     260            181
# 10.1016/j.addma.2022.103227         5        1   8.8    0.94     330            164
# 10.1016/j.ijfatigue.2016.05.001    11        1   5.3    0.43     217            139
# 10.1016/j.ijfatigue.2017.10.021    10        3  19.3    1.75     359            206
# 10.1016/j.ijfatigue.2020.105811    23        2   4.7    0.12     236            211
# 10.1016/j.mtcomm.2020.101396        9        0   5.0    0.06     270            238  extrapolated
# 10.1016/j.phpro.2014.08.120        24        4   5.6    0.57     245            153
# 10.3390/met11071022                15        0   4.0    0.29     136             96
# pooled                            138       14   4.0    0.70     229            108
```

The ten studies part widely: the medians of their coupons at a million cycles range from
136 to 429 MPa, a factor of three, and their heat treatments, machines, powders and
surfaces differ. Two of them, whose run-outs at 10⁷ and 5 × 10⁷ cycles stood near the
stresses of their failures, have nearly flat curves (slopes near 19), and the tests of one
all ended before 5 × 10⁴ cycles: its strength at a million is extrapolated. The pooled curve is that of a coupon of any of the
studies: its scatter, 0.70 decade of life, holds their differences, and its characteristic
strength — the stress that 95 % of the coupons outlast, read with a confidence of 75 % —
falls to 108 MPa, below half its median of 229 MPa.

Each reading of §3 turns the endurance calibrated on the rhombic dodecahedron into a
coupon: the cycle of a coupon, from 10 % to 100 % of its largest stress along its axis,
read as the cells are, gives the largest stress of the coupon whose reading is that of the
struts' hot spots at a million cycles:

```python
uniaxial = np.zeros((1, 6))
uniaxial[0, 0] = 1.0  # the peak of a coupon's cycle, along its axis
unit = {name: float(reading(np.stack([R * uniaxial, uniaxial]))[0])
        for name, reading in readings.items()}  # fmt: skip
struts = {}
for name in readings:
    reference = np.mean(
        [severity["rhombic_dodecahedron", d][name] for d in CELLS["rhombic_dodecahedron"]]
    )
    struts[name] = ENDURANCE * reference * SY / unit[name]  # σmax of a coupon of that reading
    print(f"{name:9s} {struts[name]:3.0f} MPa: {struts[name] / pooled.median:.2f} of the median, "
          f"{struts[name] / pooled.characteristic:.2f} of the characteristic; "
          f"{pooled.outlasting(struts[name]):.0%} last 10⁶ cycles there")  # fmt: skip
# tension   130 MPa: 0.57 of the median, 1.20 of the characteristic; 92% last 10⁶ cycles there
# Crossland 130 MPa: 0.57 of the median, 1.20 of the characteristic; 92% last 10⁶ cycles there
# Dang Van  137 MPa: 0.60 of the median, 1.27 of the characteristic; 90% last 10⁶ cycles there
```

The readings agree, the hot spots of the cells that bend being stressed nearly as a coupon
is: the struts as built last a million cycles as a coupon at 130 to 137 MPa does, 0.57 to
0.60 of the median coupon, a fifth to a quarter above the characteristic one. Nine coupons
in ten would outlast a million cycles at that stress, and of the ten studies only the
weakest comes near, at 136 MPa (Segurajauregi et al. 2021, whose coupons were neither
heat-treated nor machined).

From the coupons alone, without the tests of the lattices, each reading predicts the
endurance of each cell, as a fraction of its yield stress: the strength of the coupons in
the units of the reading, over the reading of the cell's hot spots at its yield stress
(its severity times the yield stress of the alloy):

```python
medians = [row.median for row in rows[:-1]]
from_coupons = {}
for kind in CELLS:
    for name in readings:
        mean = np.mean([severity[kind, d][name] for d in CELLS[kind]])
        per_mpa = unit[name] / (mean * SY)  # the lattice's endurance per MPa of the coupons
        from_coupons[kind, name] = (pooled.median * per_mpa, pooled.characteristic * per_mpa,
                                    min(medians) * per_mpa, max(medians) * per_mpa)  # fmt: skip
for kind in CELLS:
    row = "  ".join(f"{name} {from_coupons[kind, name][0]:.2f}" for name in readings)
    print(f"{kind:21s} {row}   tests: {TESTED[kind]}")
for kind in CELLS:
    median, characteristic, low, high = from_coupons[kind, "tension"]
    print(f"{kind:21s} tension: characteristic {characteristic:.2f}, the studies {low:.2f} to "
          f"{high:.2f}")  # fmt: skip
# cubic                 tension 1.14  Crossland 0.24  Dang Van 0.33   tests: no failure at 0.80
# diamond               tension 0.20  Crossland 0.19  Dang Van 0.19   tests: below 0.20
# rhombic_dodecahedron  tension 0.21  Crossland 0.21  Dang Van 0.20   tests: 0.12, the calibration
# cubic                 tension: characteristic 0.54, the studies 0.68 to 2.14
# diamond               tension: characteristic 0.09, the studies 0.12 to 0.37
# rhombic_dodecahedron  tension: characteristic 0.10, the studies 0.13 to 0.40

fig = Figure(figsize=(10.0, 3.9), layout="constrained")
left, right = fig.subplots(1, 2, width_ratios=(1.3, 1.0))
lives = np.array([c.cycles for c in coupons])
stress = np.array([c.maximum for c in coupons])
ran_out = np.array([c.runout for c in coupons])
left.loglog(lives[~ran_out], stress[~ran_out], "o", ms=4, color="#257de0", alpha=0.7,
            label="coupons")  # fmt: skip
left.loglog(lives[ran_out], stress[ran_out], "o", ms=4, mfc="none", color="#257de0",
            label="run-outs")  # fmt: skip
n = np.geomspace(5e3, 5e7, 60)
left.plot(n, pooled.fit.median.stress(n), color="#191919", lw=1.5, label="median, pooled")
left.plot(n, pooled.fit.characteristic.stress(n), "--", color="#191919", lw=1.2,
          label="characteristic (95 %, 75 %)")  # fmt: skip
left.plot([1e6] * len(medians), medians, "_", ms=9, mew=1.5, color="#191919",
          label="median of each study")  # fmt: skip
left.plot(1e6, struts["tension"], "*", ms=13, color="#f47230", label="the struts (§4)")
left.set(xlabel="cycles", ylabel="largest stress of the cycle (MPa)",
         title=f"{len(coupons)} coupons as built, {len(medians)} studies, R = 0.1")  # fmt: skip
left.legend(fontsize=7, loc="lower left")
measured = {"cubic": (0.80, "^", "no failure\nat 0.80"), "diamond": (0.20, "v", "below 0.20"),
            "rhombic_dodecahedron": (0.12, "o", "0.12")}  # fmt: skip
for k, kind in enumerate(CELLS):
    median, characteristic, low, high = from_coupons[kind, "tension"]
    right.errorbar(k - 0.12, median, yerr=[[median - low], [high - median]], fmt="none",
                   ecolor="#257de0", capsize=4)  # fmt: skip
    right.plot(k - 0.12, median, "o", ms=7, color="#257de0",
               label="median coupon (bars: the studies)" if k == 0 else None)  # fmt: skip
    right.plot(k - 0.12, characteristic, "D", ms=6, mfc="white", color="#257de0",
               label="characteristic coupon" if k == 0 else None)  # fmt: skip
    value, marker, text = measured[kind]
    right.plot(k + 0.12, value, marker, ms=9, color="#f47230", label="tests" if k == 0 else None)
    right.annotate(text, (k + 0.12, value), (8, -3), textcoords="offset points", fontsize=7)
right.set_yscale("log")
right.set_xticks(range(len(CELLS)), [kind.replace("_", "\n") for kind in CELLS])
right.set(xlim=(-0.5, 2.9), ylabel="endurance at 10⁶ cycles / yield stress",
          title="the lattices from the coupons, by tension")  # fmt: skip
right.legend(fontsize=7, loc="upper right")
fig.savefig("fatigue_coupons.png", dpi=150)
```

![the coupons as built with their S–N curves and the struts; the endurance of the three cells predicted from the coupons](_static/cases/fatigue_coupons.png)

The median coupon predicts the cells that bend to last a million cycles at a fifth of
their yield stress: the diamond at 0.19 to 0.20, at the bound below which its tests put
it, and the rhombic dodecahedron at 0.20 to 0.21, 1.7 times the 0.12 of its tests. By
tension, the coupons of every study put the rhombic dodecahedron above its tests, from
0.13 to 0.40, and the characteristic coupon below, at 0.10; and the cubic lattice at 1.14
of its yield stress with the median coupon — the tension of its struts does not limit it
below its yield, and its tests found it unbroken at 0.80 — and at 0.54 with the
characteristic coupon, on the safe side. By the readings of shear the cubic lattice comes
out at 0.24 and 0.33, which its tests refute, as in §4. The coupons bear out the order of the cells and the reading by
tension, and they place the endurance of the struts in their lower tail.

They cannot tell where the struts lose the rest. In the struts themselves: far thinner than
coupons of a few millimetres, so that their roughness and the notches of their nodes weigh
more; lying at angles to the layers, where 121 of the 138 coupons were built upright; many
of them at the peak stress at once. In the reading of the field: the 99th percentile on
voxels of 64³, in place of the peak at the true surface. Or in the alloy: the heat
treatment, machine and powder of the Delft lattices against those of the ten studies,
whose medians alone part by a factor of three. Nor can coupons cycled in tension say
whether cycles in compression crack the struts along the load of the cubic cell, which
parts the reading by tension from those of shear.

The effect of the diameter has been tested in another alloy: 316L melted by laser on a
powder bed, built upright and tested as built, in tension and compression (R = −1) to
10⁸ cycles (Trombley et al. 2025; [theory notes](theory.md) §389). There the thinner
specimens are the stronger: a median of 90 MPa at a diameter of 5.0 mm, 100 at 2.5 mm and
122 at 1.5 mm. So thinness as such need not cost strength to a strut, and the loss found
above is not to be put down to it without other evidence. But the thinnest specimens scatter
the most, and the stress that 95 % of them survive is no higher than that of the thick ones,
66 MPa (38 to 85) against 77 (67 to 85): it is the weakest struts, not the median one, that
a lattice depends on. The gain has two candidate causes that the tests cannot part, a
smaller stressed surface and a smaller residual stress in tension at the surface, and
neither carries over to a lattice as it stands: many struts together have a large surface,
and their residual stresses are those of their own building and heat treatment. The tests
stop at 1.5 mm, in upright specimens; they give no factor to correct a coupon of Ti-6Al-4V
into a strut.

## 6. What the case leaves out

The fields are those of perfect cells: the struts of the specimens are rough, wavy and
notched by the layers, which the endurance of the as-built alloy calibrated on one cell
only averages; against coupons of the alloy as built (§5) it is 0.57 to 0.60 of their
median, a loss that the case cannot share out between the struts, the reading of the
field and the alloys of the studies. The coupons are those of ten studies as
FatigueData-AM2022 gives them, read out of their figures: their surfaces as built could
be checked in six of the articles, not in four ([theory notes](theory.md) §318), and
their curves at a million cycles are lines of Basquin through the knee that some of them
show. The voxels of 64³ make the surfaces into stairs; the 99th percentile
over the volume, which the steps do not move much, stands for the peaks. Lives other
than a million cycles need the slope of the S–N curves, which the tests also give, or
the damage of the struts followed cycle by cycle, as Hedayati et al. (2016) do in finite
elements for the rhombic dodecahedron. And
the cubic lattice owes its life to a load along its struts: off its axis, where its
struts bend ([the sizing case](case_implant.md), §6), it would crack as the others do.

## References

* S. Amin Yavari, S. M. Ahmadi, R. Wauthle, B. Pouran, J. Schrooten, H. Weinans,
  A. A. Zadpoor, Relationship between unit cell type and porosity and the fatigue
  behavior of selective laser melted meta-biomaterials, *Journal of the Mechanical
  Behavior of Biomedical Materials* 43 (2015) 91–100, doi:10.1016/j.jmbbm.2014.12.015.
* S. Amin Yavari, R. Wauthle, J. van der Stok, A. C. Riemslag, M. Janssen, M. Mulier et
  al., Fatigue behavior of porous biomaterials manufactured using selective laser
  melting, *Materials Science and Engineering C* 33 (2013) 4849–4858.
* R. Wauthle, S. M. Ahmadi, S. Amin Yavari, M. Mulier, A. A. Zadpoor, H. Weinans,
  J. Van Humbeeck, J. P. Kruth, J. Schrooten, Revival of pure titanium for dynamically
  loaded porous implants using additive manufacturing, *Materials Science and
  Engineering C* 54 (2015) 94–100.
* R. Hedayati, H. Hosseini-Toudeshky, M. Sadighi, M. Mohammadi-Aghdam, A. A. Zadpoor,
  Computational prediction of the fatigue behavior of additively manufactured porous
  metallic biomaterials, *International Journal of Fatigue* 84 (2016) 67–79,
  doi:10.1016/j.ijfatigue.2015.11.017.
* B. Crossland, Effect of large hydrostatic pressures on the torsional fatigue strength
  of an alloy steel, *Proceedings of the International Conference on Fatigue of Metals*,
  Institution of Mechanical Engineers, London (1956) 138–149.
* K. Dang Van, B. Griveau, O. Message, On a new multiaxial fatigue limit criterion:
  theory and application, in *Biaxial and Multiaxial Fatigue*, EGF 3, Mechanical
  Engineering Publications, London (1989) 479–496.
* K. N. Smith, P. Watson, T. H. Topper, A stress–strain function for the fatigue of
  metals, *Journal of Materials* 5 (1970) 767–778.

* Z. Zhang, Z. Xu, Fatigue database of additively manufactured alloys, *Scientific Data* 10
  (2023) 249, doi:10.1038/s41597-023-02150-x; the data: figshare,
  doi:10.6084/m9.figshare.22337629.v2.
* M. Trombley, A. Birnbaum, J. Allison, The influence of section diameter on the ultrasonic
  fatigue response of 316L stainless steel manufactured via laser powder bed fusion,
  *Scientific Reports* 15 (2025) 13385, doi:10.1038/s41598-025-97031-1.

The coupons of §5, in the order of their DOIs:

* R. Xin, L. Lan, C. Bai, S. Gao, B. He, J. Wang, Fatigue properties of selective laser
  melted Ti-6Al-4V alloy subjected to laser shock processing, *Journal of Materials
  Science* 57 (2022) 9619–9630, doi:10.1007/s10853-022-07019-9.
* N. Macallister, T. H. Becker, Fatigue life estimation of additively manufactured
  Ti-6Al-4V: sensitivity, scatter and defect description in damage-tolerant models, *Acta
  Materialia* 237 (2022) 118189, doi:10.1016/j.actamat.2022.118189.
* S.-J. Lee, B. Rasoolian, D. F. Silva, J. W. Pegues, N. Shamsaei, Surface roughness
  parameter and modeling for fatigue behavior of additive manufactured parts: a
  non-destructive data-driven approach, *Additive Manufacturing* 46 (2021) 102094,
  doi:10.1016/j.addma.2021.102094.
* L. Bhandari, V. Gaur, On study of process induced defects-based fatigue performance of
  additively manufactured Ti6Al4V alloy, *Additive Manufacturing* 60 (2022) 103227,
  doi:10.1016/j.addma.2022.103227.
* D. Greitemeier, F. Palm, F. Syassen, T. Melz, Fatigue performance of additive
  manufactured TiAl6V4 using electron and laser beam melting, *International Journal of
  Fatigue* 94 (2017) 211–217, doi:10.1016/j.ijfatigue.2016.05.001.
* M. Benedetti, V. Fontanari, M. Bandini, F. Zanini, S. Carmignato, Low- and high-cycle
  fatigue resistance of Ti-6Al-4V ELI additively manufactured via selective laser melting:
  mean stress and defect sensitivity, *International Journal of Fatigue* 107 (2018)
  96–109, doi:10.1016/j.ijfatigue.2017.10.021.
* V.-D. Le, E. Pessard, F. Morel, S. Prigent, Fatigue behaviour of additively manufactured
  Ti-6Al-4V alloy: the role of defects on scatter and statistical size effect,
  *International Journal of Fatigue* 140 (2020) 105811, doi:10.1016/j.ijfatigue.2020.105811.
* M. B. Bezuidenhout, G. M. ter Haar, T. H. Becker, S. M. Rudolph, O. Damm, N. Sacks, The
  effect of HF-HNO3 chemical polishing on the surface roughness and fatigue life of laser
  powder bed fusion produced Ti6Al4V, *Materials Today Communications* 25 (2020) 101396,
  doi:10.1016/j.mtcomm.2020.101396.
* E. Wycisk, A. Solbach, S. Siddique, D. Herzog, F. Walther, C. Emmelmann, Effects of
  defects in laser additive manufactured Ti-6Al-4V on fatigue properties, *Physics
  Procedia* 56 (2014) 371–378, doi:10.1016/j.phpro.2014.08.120.
* U. Segurajauregi, A. Álvarez-Vázquez, M. Muñiz-Calvente, Í. Urresti, H. Naveiras,
  Fatigue assessment of selective laser melted Ti-6Al-4V: influence of speed manufacturing
  and porosity, *Metals* 11 (2021) 1022, doi:10.3390/met11071022.
