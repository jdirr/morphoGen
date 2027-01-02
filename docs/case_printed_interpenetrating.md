# Case study: PLA sheets filled with polyurethane, 48 composites crushed

Two solids can hold each other: a sheet of a stiff polymer that winds through a cube, and a soft one
that fills what it leaves. Khalil et al. (2026) printed 48 such composites, sheets of PLA on four triply
periodic surfaces in polyurethanes of three hardnesses, and crushed three specimens of each. This case
study asks three questions of their tests: which factors matter, how much the two phases give each
other, and whether the energy absorbed follows from cubes of each solid. Nothing is fitted on the
composites.

In short:

* The analysis of variance of the article comes out again from the means and the scatters that its
  figure shows. Every factor counts, the grade and the fraction far more than the topology.
* None of the 48 measured moduli is above that of perfectly bonded phases, and the mean gap is 22 %.
  With the two harder polyurethanes, 31 of the 32 designs do better than their two phases alone: bonded
  in part, or bonded with defects.
* With the softest one, 11 of 16 are below even the computed sum of the phases alone, and 7 are measured
  softer than their lattice without its filler. No interface explains that; something else differs in
  their print or in their tests.
* The energy absorbed to half the height is computed 20 % too high on average, from 0 to 67 %, against
  51 % for a rule of mixtures. The gap falls from 31 % at 20 % of PLA to 11 % at 50 %.
* Crushed together, the PLA absorbs 45 to 75 % of what it would in a solid cube, and the polyurethane
  1.1 to 2.2 times what it would in its own, in the computation.
* The model follows the grade and the fraction, not the topology: it finds the same energy for the four
  surfaces within 1 to 11 %, the tests within 5 to 42 %, in another order.

The data are morphoGen's readings of the figures of the article, whose supplement was not at hand. The
snippets follow each other in one session and take about a minute.

## 1. Which factors matter

```python
import numpy as np
from matplotlib.figure import Figure

from morphogen.validation import printed_interpenetrating as ip
from morphogen.validation.factorial import factorial_anova, same_exponent, scaling_law

FACTORS = ("topology", "grade", "fraction")
measured = {tuple(r[k] for k in FACTORS): r for r in ip.tests()}
effects = {}
for name in ip.PROPERTIES:
    found = effects[name] = factorial_anova(
        ip.specimens(name), name, FACTORS, log=True, covariance="HC3", tests=28
    )
    pairs = found.compare("grade", within=("topology", "fraction"), tests=192)
    hard = [p for p in pairs if (p.first, p.second) == ("85A", "95A")]
    print(
        f"{name}: partial eta2 "
        + ", ".join(f"{t.name} {t.eta2:.3f}" for t in found.terms)
        + f"; 95A above 85A in {sum(p.adjusted < 0.05 for p in hard)} of 16 pairs, "
        f"{100 * (min(p.effect for p in hard) - 1):+.0f} to "
        f"{100 * (max(p.effect for p in hard) - 1):+.0f} %"
    )
```

Three specimens of each of 4 × 3 × 4 designs leave 96 degrees of freedom to the scatter. The article
does not publish the specimens, but a mean and a standard deviation of three values say all that an
analysis of variance needs, and `ip.specimens` gives three values that have them. The analysis then finds
what the article states, from a picture:

| Property | 95A above 85A, pairs of 16 | Article | Ratio 95A / 85A | Article |
|---|---|---|---|---|
| Modulus | 13 | 13 | −4 to +138 % | |
| Yield stress | 9 | 9 | −6 to +79 % | |
| Mean stress, 20 to 40 % | 16 | 16 | +18 to +125 % | +19 to +126 % |
| Energy to 50 % | 16 | 16 | +17 to +126 % | +17 to +127 % |

(HC3 covariance, Bonferroni's adjustment for the 192 comparisons of the article.) Every factor and every
interaction counts, for the specimens of a design scatter little: this says that the differences are
real, not that they are large. The size is in the means: the fraction of PLA multiplies the modulus by
3.2 from 20 to 50 %, the grade by 1.8 from 85A to 64D, and the topology changes it by
32 % at most.

## 2. What the phases give each other

```python
computed = {tuple(r[k] for k in FACTORS): r for r in ip.computed()}
example = ip.moduli("gyroid", 0.4, "95A", voxels=32)  # one of them again, on a coarser grid
print({k: round(v) for k, v in example.items()})


def column(table, name, grade=None):
    return np.array([table[k][name] for k in measured if grade in (None, k[1])])


for grade in ip.GRADES:
    total, bonded, test = (
        column(computed, "sum", grade),
        column(computed, "bonded", grade),
        column(measured, "modulus", grade),
    )
    print(
        f"{grade}: bonded / sum {np.mean(bonded / total):.2f}, test / sum "
        f"{np.mean(test / total):.2f}, test / bonded {np.mean(test / bonded):.2f}"
    )
```

| TPU | Bonded / sum | Tests / sum | Tests / bonded | Tests below the sum |
|---|---|---|---|---|
| 85A | 1.16 | 0.90 | 0.78 | 11 of 16 |
| 95A | 1.43 | 1.13 | 0.79 | 1 of 16 |
| 64D | 1.81 | 1.36 | 0.76 | none |

`ip.computed` holds what `ip.campaign` found for the 48 designs in two hours and a quarter of one core:
one period of each, on 48 voxels per edge, its sheet and its solids as the article gives them. The
`sum` adds the modulus of the sheet alone to that of its complement alone. The article compares its
composites with the sum of the measured phases, and finds 4, 31 and 58 % more on average. The computed
sums are higher, since the lattices are.

```python
INK, SOFT = "#191919", "#666666"
COLOURS = dict(zip(ip.GRADES, ("#257de0", "#f47230", "#00b894"), strict=True))
figure = Figure(figsize=(10, 4.6), layout="constrained")
for axes, name, title, place in zip(
    figure.subplots(1, 2, sharey=True),
    ("sum", "bonded"),
    ("the phases alone, added up", "the bonded composite"),
    ((940, 560), (570, 620)),
    strict=True,
):
    axes.plot([0, 950], [0, 950], color=SOFT, lw=1)
    axes.text(*place, "computed = measured", fontsize=8, color=SOFT, ha="right")
    for grade, colour in COLOURS.items():
        axes.plot(
            column(computed, name, grade),
            column(measured, "modulus", grade),
            "o",
            ms=8,
            color=colour,
            mec="white",
            mew=1.5,
            label=f"TPU {grade}",
        )
    axes.set(xlim=(0, 950), ylim=(0, 950), aspect="equal", title=title)
    axes.set_xlabel("computed modulus, MPa")
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(color="#e8e8e8", lw=0.8)
    axes.set_axisbelow(True)
figure.axes[0].set_ylabel("measured modulus, MPa")
figure.axes[0].legend(frameon=False, loc="upper left")
figure.savefig("printed_interpenetrating_moduli.png", dpi=100)
```

```{image} _static/cases/printed_interpenetrating_moduli.png
:alt: the measured moduli of the 48 composites against the computed ones: left, against the sum of the phases alone, the composites of the two harder polyurethanes are above the diagonal and most of the softest one below it; right, against the bonded composite, all are below the diagonal
```

The sum is a floor, and the bonded composite a ceiling (§472 of the [theory notes](theory.md)): in any
bonded composite, each phase holds the other, and the whole is stiffer than the two apart. So a gain on
the sum is no sign of a special mechanism. What a test can tell is where it stands between the two: on
average 0.28 of the way with TPU 95A, and 0.45 with 64D.

The gap to the ceiling is larger than what the computation leaves open. The grid changes the bonded
moduli by 1 % at most (72 voxels per edge instead of 48, on four designs), the Poisson's ratio of the
polyurethanes, which the article does not give, by −3 to +6 % (from 0.45 to 0.495 for 0.48), the
scatter of the solid cubes by 1 to 3 %, the free sides of three cells by 1 to 3 %. The machine that
pressed them gives way a little, 0.0039 mm/kN, which the article does not take off. That would raise
the composites by 1 to 6 %, but the cube of PLA by 17 %, and so widen the gap. The lattices alone are
computed 13 % too stiff on average (median 7 %), the thinnest Neovius sheet 86 %.

## 3. The interface does not explain all

A perfect bond is one end of a range. At the other the two solids occupy the same places and do not
touch. Between them, they slide on each other without parting. All three are one computation on a mesh
that follows the sheet:

```python
from morphogen import Domain
from morphogen.homogenization import Interface, homogenize
from morphogen.mesh.conforming import conforming_mesh

cell = ip.lattice("gyroid", 0.4).generate(Domain.cube(ip.CELL, periodic=True))
mesh = conforming_mesh(cell, size=3.0, order=2, periodic=True)
bonds = {"bonded": None, "sliding": Interface(tangential=0.0), "apart": Interface(0.0, 0.0)}
held = {}
for name, law in bonds.items():
    found = homogenize(
        mesh, ip.materials("95A"), properties=["stiffness"], interfaces=law, tol=1e-5
    )
    held[name] = 1 / found["stiffness.periodic"]["compliance"][0, 0]
print({name: round(float(value)) for name, value in held.items()})
```

| Gyroid, 40 % of PLA, MPa | Bonded | Sliding | Apart | Tests |
|---|---|---|---|---|
| TPU 85A | 407 | 391 | 364 | 345 ± 5 |
| TPU 95A | 503 | 441 | 374 | 376 ± 6 |
| TPU 64D | 683 | 526 | 396 | 488 ± 31 |

With the two harder polyurethanes, a weak interface is a possible reason for the gap: the tests lie in
the range that it spans, at its very end with 95A. With 85A it is not: the tests lie below it. The
tests say so without any computation:

```python
alone = {(r["topology"], r["fraction"]): r["modulus"] for r in ip.tests(lattices=True)}
gains = [
    row["modulus"] - alone[topology, fraction]
    for (topology, grade, fraction), row in measured.items()
    if grade == "85A"
]
print(f"85A: {sum(g < 0 for g in gains)} of 16 softer than the lattice without its filler")
```

In 7 of the 16 designs, the sheet filled with TPU 85A is measured softer than the same sheet empty, by
up to 51 MPa (2 MPa for two of them, within the reading). A filler can only add stiffness, whatever
holds it. So the PLA of the composites is not that of the lattices printed alone, or the two tests are
not read alike. Voids left where the toolpaths of two materials meet, 4.7 to 7.4 % by the density of
the composites with 40 % of PLA, would do it; morphoGen does not predict them here.

## 4. The energy

```python
path = ip.crush("gyroid", 0.4, "95A", voxels=12)  # one of them again, on a coarser grid
curve = path.absorption()
print(f"{curve.energy_to(0.5):.1f} MJ/m3, {100 * path.value('W_1') / path.work():.0f} % in the PLA")
for grade in ip.GRADES:
    energy, test = column(computed, "energy", grade), column(measured, "energy", grade)
    fraction, share = column(computed, "fraction", grade), column(computed, "pla_share", grade)
    pla = fraction * ip.SOLIDS["PLA"].energy[0]  # what each phase would absorb as a solid cube
    tpu = (1 - fraction) * ip.SOLIDS[grade].energy[0]
    for name, value in (
        ("computed / measured", energy / test),
        ("rule of mixtures / measured", (pla + tpu) / test),
        ("share of the PLA", share),
        ("the PLA against its cube", share * energy / pla),
        ("the TPU against its cube", (1 - share) * energy / tpu),
    ):
        print(f"{grade}, {name}: {value.mean():.2f} ({value.min():.2f} to {value.max():.2f})")
```

| TPU | Computed / measured | Rule of mixtures / measured | Share of the PLA |
|---|---|---|---|
| 85A | 1.28 (1.00 to 1.67) | 1.83 | 53 to 82 % |
| 95A | 1.14 (1.03 to 1.34) | 1.40 | 36 to 71 % |
| 64D | 1.19 (1.07 to 1.36) | 1.31 | 26 to 60 % |

Each solid has the plastic law that gives its cube its modulus, its mean stress and its energy
(`plastic_law`, §475), and the cell is crushed to half its height in finite strains, its phases bonded.
The rule of mixtures adds the energies of the two cubes by volume, as if each phase were crushed as a
solid. In the computation neither is. The PLA absorbs 45 to 75 % of the energy that its volume would in
a cube, less where the sheet is thin and its filler soft, and the polyurethane, squeezed between the
folds of the sheet, 1.1 to 2.2 times its own.

```python
figure = Figure(figsize=(10, 4.6), layout="constrained")
left, right = figure.subplots(1, 2)
left.plot([0, 30], [0, 30], color=SOFT, lw=1)
left.text(18.5, 20, "computed = measured", fontsize=8, color=SOFT, ha="right")
for grade, colour in COLOURS.items():
    left.plot(
        column(computed, "energy", grade),
        column(measured, "energy", grade),
        "o",
        ms=8,
        color=colour,
        mec="white",
        mew=1.5,
        label=f"TPU {grade}",
    )
left.set(xlim=(0, 30), ylim=(0, 30), aspect="equal", title="energy absorbed to 50 %")
left.set_xlabel("computed, MJ/m³")
left.set_ylabel("measured, MJ/m³")
left.legend(frameon=False, loc="upper left")
strain = -100 * path.strain[:, 0]
soft, stiff = (path.phases[p]["work"] for p in (0, 1))
right.fill_between(strain, 0, stiff, color="#6a4ce2", alpha=0.85, lw=0)
right.fill_between(strain, stiff, stiff + soft, color=COLOURS["95A"], alpha=0.85, lw=0)
right.plot(strain, stiff, color="white", lw=2)
test = measured["gyroid", "95A", 0.4]["energy"]
right.plot([50], [test], "o", ms=9, color=INK, mec="white", mew=1.5, clip_on=False, zorder=3)
line = {"arrowstyle": "-", "color": SOFT, "lw": 1}
right.annotate("measured at 50 %", (50, test), (36, 15), ha="right", va="center", arrowprops=line)
right.text(44, 0.35 * stiff[-1], "in the PLA", ha="right", color="white")
right.text(46, 0.72 * test, "in the TPU", ha="right", color=INK)
right.set(xlim=(0, 50), ylim=(0, None), title="a gyroid, 40 % of PLA in TPU 95A")
right.set_xlabel("compression, %")
right.set_ylabel("computed energy absorbed, MJ/m³")
for axes in (left, right):
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(color="#e8e8e8", lw=0.8)
    axes.set_axisbelow(True)
figure.savefig("printed_interpenetrating_energy.png", dpi=100)
```

```{image} _static/cases/printed_interpenetrating_energy.png
:alt: left, the energy absorbed to 50 % by the 48 composites, measured against computed, all on the diagonal or below it; right, the computed energy of a gyroid of 40 % of PLA in TPU 95A along its crushing, more than half of it in the PLA, with the measured energy at 50 % below the computed total
```

The remaining gap has known candidates, and the tests do not separate them:

* the PLA. Its law cannot soften, so that it starts to flow 30 % below the measured yield stress of the
  cube to have the right energy, and it never breaks. The printed sheets do;
* the interfaces, perfect here, and the voids between the two materials;
* the grid and the steps, which count for little: on three designs, 26 voxels per edge instead of 20
  lower the energy by 0.2 to 1.3 %; on two, twenty steps instead of ten raise it by 0.7 and 0.9 %.

The tests separate the topologies more than the model does. At the same fraction and grade, the largest
measured energy is 5 to 42 % above the smallest, the computed one 1 to 11 %, and the order is not the
same. From 30 % of PLA on, the diamond absorbs the most in the tests, or as much as the first, and the
least in the computation. Moduli are ranked better: the order of the tests is found again with TPU 95A
from 30 % of PLA on and with 85A from 40 %, not with 64D. So the differences of energy between
topologies come from what the cell does not hold, such as the cracks of the sheets, the defects of
their print or the edges of a cube of three cells. The article saw such cracks: in the primitive filled
with TPU 85A, by 15 % of compression, and it is this one that the model overestimates the most from 30
to 50 % of PLA, by 27 to 53 %.

## 5. Exponents that four points cannot tell apart

```python
lattices = {}
for row in ip.tests(lattices=True):
    lattices.setdefault(row["topology"], []).append((row["fraction"], row["modulus"]))
groups = {name: tuple(zip(*points, strict=True)) for name, points in lattices.items()}
for name, points in groups.items():
    print(name, scaling_law(*points).report())
print(same_exponent(groups))
```

The article gives each topology its exponent, 1.45 to 1.93, on four fractions each. Their intervals
overlap, and one exponent for the four, 1.67, is not excluded (p = 0.08): the tests do not settle
which topology is the most sensitive to the fraction. Three specimens of each lattice, which the article
has, would say more than the four means that it plots.

## What this does not say

* The numbers are readings of bars, to 3 MPa and 0.08 MJ/m³. The supplement of the article and its
  curves would replace them, and give the lattices alone their energies, which the phases alone could
  then be compared with.
* The interfaces are linear. Interfaces that open and rub while a composite is crushed can be computed
  (`CohesiveCell`), but their strength is not in the article.
* One period stands for three. A cube of 18 mm has free sides, where the last cells bulge.
