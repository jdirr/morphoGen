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
do. It reuses the cells and the solver of the [sizing case study](case_implant.md).

The snippets follow each other in one session and take about half an hour at the sizes
of the page, most of it in the six compressions in plasticity that give the yield
stresses.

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

## 5. What the case leaves out

The fields are those of perfect cells: the struts of the specimens are rough, wavy and
notched by the layers, which the endurance of the as-built alloy calibrated on one cell
only averages. The voxels of 64³ make the surfaces into stairs; the 99th percentile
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
