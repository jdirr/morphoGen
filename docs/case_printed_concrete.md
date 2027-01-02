# Case study: printed concrete, its layer interfaces from one bending test

A wall of printed concrete is a stack of filaments, and it is weaker where they meet. How weak
depends on the test that asks. This case study takes the strength of the bulk from cast
beams, the strength of the interface from one kind of beam, broken across the layers in
three-point bending, and predicts from these two numbers the tests that were not used:
four-point bending, splitting, direct tension, and the other orientations. The tests are
those of the interlaboratory study of RILEM TC 304-ADC, 30 laboratories and 34 mixes, whose
database is open (Bos et al. 2025; Wolfs et al. 2025).

In short:

* **Four-point bending follows, about a tenth too strong on average**, for the cast beams and for
  the interfaces alike. The interface found in one bending test ranks the mixes in the other.
* **Splitting does not.** The model puts it 42 % too high in cast concrete and 30 % too high
  across the layers. As the cast specimens miss as much, the interface is not the cause.
* **The moduli are a plain miss.** Printed concrete is 8 to 13 % softer than cast; the
  pores that its density gives explain 1 to 2 %.
* **In compression, the direction of the pores explains little.** Walls are 1.16 times stronger pressed
  along the filaments than across them; pores all along the filaments would give 1.03.

One mix is another matter: from mix to mix the predictions scatter by a factor of 1.3 to 1.6, and
most of them lie outside twice their validation uncertainty.

The snippets follow each other in one session and take about five minutes.

## 1. The tests

```python
import numpy as np
from matplotlib.figure import Figure

from morphogen.validation import printed_concrete as pc

tests = pc.printed_concrete_tests()
cast = pc.test_series(tests, "bending3", "CAST")
print(f"{len(tests)} specimens of {len({t.mix for t in tests})} mixes")


def series(test, orientation):
    """The specimens of a test at mortar scale, at the age of the cast beams of their mix."""
    return pc.test_series(tests, test, orientation, reference=cast)


def ratios(weak, strong):
    """The mean strengths of one series over those of another, for the mixes that have both."""
    return np.array([weak[m].mean / strong[m].mean for m in weak if m in strong])


for test, code in (("bending3", "U.W"), ("bending4", "U.W"), ("splitting", "W/U")):
    found = ratios(series(test, code), series(test, "CAST"))
    print(
        f"{test} {code} over cast: {found.mean():.2f} ± {found.std(ddof=1):.2f}, {len(found)} mixes"
    )
```

`morphogen.validation.printed_concrete` holds one line for each specimen: a number for its mix,
its test, orientation, age, dimensions, strength and density. The names of the laboratories
and of the people, which the database also holds, are left out. Only the default process is
kept: specimens cast, or printed without a pause, and cured in water. This page uses
the specimens at mortar scale, 25 to 60 mm deep, and compares series of a mix whose ages
differ by 11 % at most.

The directions are `u`, along the filaments, `v`, across them in the layer, and `w`, the
vertical. In bending, `U.W` is a force along `u` on a beam whose axis is `w`: its tension
pulls the layers apart. In splitting the direction of the tension comes first, so that `W/U`
(a cube) and `W.U/V` (a cylinder) pull them apart. Averaged over the mixes, the interfaces keep
0.78 of the cast strength in three-point bending, 0.66 in four-point bending and 0.87 in
splitting, but not of the same mixes.

One reading of the source matters here. In uniaxial tension the database has the specimens pulled
along `w` weaker than those pulled along `u` in the four mixes tested. Table 2 of Wolfs et al.
(2025) prints the same two means at mortar scale, 1.21 and 2.40 MPa, against the other
direction each. The two rows of the table look exchanged; this page follows the database.

## 2. One curve for each test

```python
LENGTHS = np.geomspace(0.125, 128.0, 6)  # E G_F / (f_t² D)
GRID = {"pixels": 40, "width": 0.0625}  # of the phase field, over the depth and in depths
curves = pc.StrengthCurves.compute(LENGTHS, **GRID)
for test, values in curves.ratios.items():
    print(test, np.round(values, 2))
```

The strength that a standard computes from the peak force is not the tensile strength
`f_t`. A crack in concrete still pulls while it opens, so that the beam carries more than its
first crack. For a given shape and softening law, the ratio of the two depends only on
`E G_F / (f_t² D)`, with `G_F` the fracture energy and `D` the depth (Hillerborg et al. 1976).
The curve of each test gives it, here with the softening of Cornelissen et al. (1986): a beam
under one force carries 1.1 to 2.5 times `f_t`, a split cube 1.07 to 1.2 times.

The same curve serves the interface. A crack in a plane of symmetry stays in it, and in these
tests the interface lies there: the specimen breaks as if all of it had the strength and the
fracture energy of the interface.

In bending, one cohesive crack opens at mid-span of an elastic beam (`CrackPlane`). Splitting is
computed by the phase-field model of morphoGen (`SectionSpecimen`), because the wedges under
the strips stop a straight crack. The two models can be compared on a beam with a weaker layer:

```python
ratio, length = 0.6, 2.4
for name, inner in (("one force", None), ("two forces", 1.0)):
    layered = pc.bending_ratio(length, inner=inner, layer=(ratio, ratio), **GRID) / ratio
    crack = pc.CrackPlane(inner=inner).strength(length / ratio)
    print(f"{name}: phase field with a weak layer {layered:.3f}, one cohesive crack {crack:.3f}")
```

The phase field is 8 % above the single crack. The difference halves, to 4 %, when the field is
made a third thinner (60 pixels). `CrackPlane` changes by less than 0.2 % between 40 and 80 pixels.

The choice of the single crack deserves a word, because it was made with the results in sight.
A first version of this study computed bending with the phase field on a beam without a weaker
layer. The field then damages several sections at once, the more of them the thinner it is, and the
strength grew with each finer grid: 1.69, 1.83 and 1.92 times `f_t` for 40, 60 and 80 pixels. That
is why it was replaced. It also gave four-point bending 25 % too strong, where the single crack
gives 13 %.

## 3. What is identified

```python
mixes = pc.concretes(tests)
ENERGY = pc.FRACTURE_ENERGY["bulk"]  # N/mm, and its standard uncertainty
identified = {m: mix.strengths(curves, ENERGY[0]) for m, mix in mixes.items()}
bulk = np.array([f for f, _ in identified.values()])
part = np.array([i / f for f, i in identified.values() if np.isfinite(i)])
print(
    f"bulk: {np.median(bulk):.1f} MPa, from {bulk.min():.1f} to {bulk.max():.1f}, {len(bulk)} mixes"
)
print(
    f"interface over bulk: {np.median(part):.2f}, from {part.min():.2f} to {part.max():.2f}, "
    f"{len(part)} mixes"
)
```

Two strengths are identified for each mix, on three-point bending only: that of the bulk from
the cast beams, that of the interface from the `U.W` beams. Three things are not identified:

| Input | Where it comes from | Uncertainty |
|---|---|---|
| Young's modulus | the cast specimens of the mix, else the median of the other mixes | their mean and 5 %, else their scatter |
| Fracture energy of the bulk | **literature**: 100 N/m | ± 30 N/m |
| Fracture energy of the interface | **assumed**: that of the bulk times the ratio of the strengths | section 8 |

The study did not measure fracture energies. The value covers a cast mortar for printing
(93 N/m, Tang et al. 2024) and a concrete (124 N/m, Kim et al. 2017). The interfaces of the same
two papers kept 60 to 72 % of the energy of the cast material, and 27 to 84 % after a pause of 15 to
60 minutes.

The interface keeps 0.78 of the tensile strength of the bulk (median). In seven of the 28 mixes it
is as strong as the bulk or within 6 % of it: they show no weak interface in this test.

## 4. What is predicted

```python
TARGETS = {
    "cast": [("bending4", "CAST"), ("splitting", "CAST"), ("tension", "CAST")],
    "across the layers": [
        ("bending4", "U.W"),
        ("splitting", "W/U"),
        ("splitting", "W.U/V"),
        ("tension", "W"),
    ],
    "in the layers": [
        ("bending3", "V.U"),
        ("bending3", "W.U"),
        ("splitting", "V/W"),
        ("splitting", "U/V"),
        ("tension", "U"),
    ],
}
NUMERICAL = {"bending3": 0.01, "bending4": 0.01, "splitting": 0.03, "tension": 0.0}
SHAPE = {"splitting": 0.05}  # the width of the strips, not known


def predictions(test, code, curves=curves, leave=(), **options):
    """A target of every mix, but those to ``leave``: its prediction against its measured mean."""
    across = code in pc.ACROSS_LAYERS.get(test, ())
    errors = {"numerical": NUMERICAL[test], "shape": SHAPE.get(test, 0.0)}
    return {
        m: pc.predict(mixes[m], s, curves, **errors, **options)
        for m, s in series(test, code).items()
        if m in mixes and m not in leave and (mixes[m].layer or not across)
    }


results = {target: predictions(*target) for targets in TARGETS.values() for target in targets}
for group, targets in TARGETS.items():
    for target in targets:
        items = results[target]
        mean, error, scatter = pc.bias(items.values())
        middle = np.median([c.simulated / c.measured for c in items.values()])
        held = sum(c.consistent() for c in items.values())
        print(
            f"{group}, {' '.join(target)}: {len(items)} mixes, predicted / measured "
            f"{mean:.2f} (× or ÷ {1 + error:.2f}), median {middle:.2f}, scatter {scatter:.2f}, "
            f"{held} within 2 u_val"
        )
```

| Target | Mixes | Predicted / measured | Scatter between mixes | Within 2 u_val |
|---|---|---|---|---|
| **Cast** | | | | |
| four-point bending | 18 | 1.13 (× or ÷ 1.06) | 0.25 | 8 |
| splitting | 15 | 1.42 (× or ÷ 1.11) | 0.43 | 4 |
| direct tension | 2 | 1.37 | — | 1 |
| **Across the layers** | | | | |
| four-point bending, `U.W` | 20 | 1.10 (× or ÷ 1.06) | 0.27 | 7 |
| splitting, `W/U` | 12 | 1.30 (× or ÷ 1.09) | 0.30 | 7 |
| splitting, `W.U/V` | 3 | 1.16 | — | 2 |
| direct tension, `W` | 2 | 1.17 | — | 1 |
| **In the layers**, predicted as cast | | | | |
| three-point bending, `V.U` | 30 | 0.98 (× or ÷ 1.05) | 0.28 | 11 |
| three-point bending, `W.U` | 30 | 0.99 (× or ÷ 1.06) | 0.30 | 11 |
| splitting, `V/W` | 14 | 1.78 (× or ÷ 1.12) | 0.45 | 4 |
| splitting, `U/V` | 14 | 1.83 (× or ÷ 1.12) | 0.43 | 4 |
| direct tension, `U` | 2 | 1.16 | — | 1 |

The means are geometric, with their standard uncertainty between the mixes; the scatter is the
standard deviation of the logarithm. `u_val` is the validation uncertainty of ASME V&V 20 for
one mix, from the scatter of its specimens, Young's modulus, the fracture energy, the
strips and the numerics.

```python
INK, BLUE, ORANGE, AQUA = "#191919", "#257de0", "#f47230", "#00b894"
COLOURS = {"cast": BLUE, "across the layers": ORANGE, "in the layers": AQUA}
figure = Figure(figsize=(10, 4.4), layout="constrained")
for axes, test, title in zip(
    figure.subplots(1, 2),
    ("bending4", "splitting"),
    ("four-point bending", "splitting"),
    strict=True,
):
    line = np.array([0.7, 30.0])
    axes.fill_between(line, line / 1.25, line * 1.25, color="0.93", lw=0, label="± 25 %")
    axes.plot(line, line, color=INK, lw=1)
    for group, targets in TARGETS.items():
        found = [c for t in targets if t[0] == test for c in results[t].values()]
        if not found:
            continue
        axes.errorbar(
            [c.measured for c in found],
            [c.simulated for c in found],
            xerr=[c.data for c in found],
            yerr=[np.hypot(c.inputs, c.numerical) for c in found],
            fmt={"cast": "o", "across the layers": "s", "in the layers": "^"}[group],
            ms=6,
            lw=0.8,
            color=COLOURS[group],
            mec="white",
            mew=0.6,
            label=group,
        )
    axes.set(
        xscale="log",
        yscale="log",
        xlim=line,
        ylim=line,
        aspect="equal",
        title=title,
        xlabel="measured (MPa)",
        ylabel="predicted from three-point bending (MPa)",
    )
    ticks = [1, 2, 5, 10, 20]
    axes.set_xticks(ticks, ticks)
    axes.set_yticks(ticks, ticks)
    axes.minorticks_off()
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(fontsize=8, frameon=False, loc="upper left")
figure.savefig("printed_concrete_predictions.png", dpi=100)
```

```{image} _static/cases/printed_concrete_predictions.png
:alt: predicted against measured strengths of the mixes, in four-point bending close to the diagonal and in splitting mostly above it
```

**Bending agrees with bending.** Beams along the filaments are as strong as cast ones on average,
and four-point bending is predicted 10 to 13 % too strong. The printed interfaces add nothing to
this error: the cast beams have it too.

**Splitting is over-predicted everywhere**, most of all in the layers (1.8), where printed
concrete splits below its cast strength although it bends as well as cast.

**Single mixes are poorly predicted.** Fewer than half of the four-point predictions lie within
twice their validation uncertainty, which is 5 to 7 % of the strength. The scatter
is four times that. Something that varies between the laboratories is missing from the budget. Two
mixes show it: the cast beams of mixes 28 and 34 are 2.4 and 2.3 times stronger under one force
than under two. No softening law gives that: the model gives 1.1. They are
kept in every number above; without mix 28 the cast four-point beams are at 1.09.

Direct tension rests on two mixes, and says little.

## 5. Does the interface of one test rank the mixes in another?

```python
figure = Figure(figsize=(10, 4.0), layout="constrained")
left, right = figure.subplots(1, 2)
for test, colour, name in (
    ("bending3", BLUE, "bending, one force"),
    ("bending4", ORANGE, "bending, two forces"),
    ("splitting", AQUA, "splitting of a cube"),
):
    left.plot(LENGTHS, curves.ratios[test], "o-", color=colour, lw=2, ms=4, label=name)
left.axhline(1.0, color="#666666", lw=1, ls="--")
left.set(
    xscale="log",
    xlabel="$E\\,G_F / (f_t^2 D)$",
    ylabel="nominal strength over tensile strength",
    title="the curves of the model",
)

for target, reference, colour, marker in (
    (("bending4", "U.W"), "bending4", ORANGE, "s"),
    (("splitting", "W/U"), "splitting", AQUA, "^"),
):
    weak, strong = series(*target), series(reference, "CAST")
    common = [m for m in results[target] if m in strong and m in results[reference, "CAST"]]
    measured = np.log([weak[m].mean / strong[m].mean for m in common])
    computed = np.log(
        [results[target][m].simulated / results[reference, "CAST"][m].simulated for m in common]
    )
    rest = np.std(measured - computed, ddof=1)
    print(
        f"{reference}: {len(common)} mixes, weak over cast {np.exp(measured.mean()):.2f} measured, "
        f"{np.exp(computed.mean()):.2f} predicted; scatter {np.std(measured, ddof=1):.2f} about "
        f"a constant, {rest:.2f} about the predictions, "
        f"correlation {np.corrcoef(measured, computed)[0, 1]:.2f}"
    )
    right.plot(np.exp(measured), np.exp(computed), marker, color=colour, ms=7, label=reference)
right.plot([0.1, 2.0], [0.1, 2.0], color=INK, lw=1)
right.set(
    xlim=(0.1, 1.8),
    ylim=(0.1, 1.8),
    aspect="equal",
    xlabel="measured",
    ylabel="predicted from three-point bending",
    title="strength across the layers over cast strength",
)
for axes in (left, right):
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(fontsize=8, frameon=False)
figure.savefig("printed_concrete_interfaces.png", dpi=100)
```

```{image} _static/cases/printed_concrete_interfaces.png
:alt: left, the nominal strength over the tensile strength of three tests, rising with the toughness in bending and nearly flat in splitting; right, the ratio of the strength across the layers to the cast strength of each mix, predicted against measured
```

In four-point bending, yes. The ratio of the interface to the cast strength runs from 0.3 to 1
between the mixes. The prediction follows it, with a correlation of 0.91 (0.84 without mix 28,
the lowest), and leaves a scatter of 0.20 where a constant ratio would leave 0.36. The mean ratio is
right too: 0.65 predicted, 0.63 measured.

In splitting, weakly. The correlation is 0.72 on ten mixes, and the scatter left is 0.31 against
0.42. The mean is missed: the interfaces keep 0.80 of the cast strength in splitting, where
bending predicts 0.63. An interface looks better in splitting than in bending.

## 6. The moduli

```python
modulus = {
    code: pc.test_series(tests, "modulus", code, reference=None) for code in ("CAST", "U", "W")
}
density = pc.density_ratios(tests)
for code in ("U", "W"):
    found = ratios(modulus[code], modulus["CAST"])
    print(
        f"E along {code} over cast: {np.median(found):.2f} (median), "
        f"{found.mean():.2f} ± {found.std(ddof=1) / len(found) ** 0.5:.2f}, {len(found)} mixes"
    )
lost = 1.0 - np.median(list(density.values()))
print(f"pores that the density gives: {lost:.3f}")
for shape, (along, across) in pc.porous_moduli(lost).items():
    print(f"{shape}: {along:.3f} along u, {across:.3f} along w")
```

The data hold Young's modulus of cast and printed specimens, but no scan of their pores. What they
do hold is the density: printed specimens are 0.8 % lighter than cast ones (median). If
that is porosity, two shapes bracket its effect: round pores, or gaps along the filaments.
**The shape is an assumption**, as no open tomography of these or similar specimens was found.

| | Along `u` | Along `w` |
|---|---|---|
| Measured, printed over cast (median) | 0.92 | 0.87 |
| Predicted, round pores | 0.98 | 0.98 |
| Predicted, gaps along the filaments | 0.99 | 0.98 |

The prediction fails. It explains at most a fifth of the loss of stiffness. To lose 13 % across the
layers, gaps would have to fill about 4 % of the volume, five times what the density allows. Thin
unbonded areas would soften the stack without a loss of density, and so would a softer paste at
the interfaces; these tests cannot tell them apart.

## 7. Compression, and the pores

The database also holds cubes and prisms pressed along `u`, `v` and `w`. None of the above uses them.

```python
from scipy.stats import spearmanr

press = {"U": pc.test_series(tests, "compression", "U", reference=None)}
for code in ("V", "W", "CAST"):
    press[code] = pc.test_series(tests, "compression", code, reference=press["U"])
for first, second in (("U", "V"), ("U", "W"), ("U", "CAST"), ("V", "CAST"), ("W", "CAST")):
    r = pc.strength_ratio(press[first], press[second])
    print(
        f"{first} over {second}: {r.mean:.2f} (× or ÷ {1 + r.uncertainty:.2f}), "
        f"above 1 in {r.above} mixes of {r.count}"
    )
layered = {m for m, (_, interface) in identified.items() if np.isfinite(interface)}
common = sorted(layered & set(press["U"]) & set(press["V"]))
weak = [identified[m][1] / identified[m][0] for m in common]
gap = [press["U"][m].mean / press["V"][m].mean for m in common]
print(f"rank correlation with the interface in bending: {spearmanr(weak, gap).statistic:.2f}")
```

| | Mean ratio | Above 1 |
|---|---|---|
| `u` over `v` | 1.16 (× or ÷ 1.03) | 24 mixes of 32 |
| `u` over `w` | 1.07 (× or ÷ 1.03) | 24 of 32 |
| `u` over cast | 0.89 (× or ÷ 1.04) | 7 of 27 |
| `v` over cast | 0.77 (× or ÷ 1.05) | 3 of 27 |
| `w` over cast | 0.83 (× or ÷ 1.05) | 5 of 27 |

Printed concrete is weakest when pressed across the filaments in their layer, not on the layers. The
strength of the interface in bending does not say by how much: over the 27 mixes that have both, the
two are unrelated (rank correlation −0.08).

Zhang et al. (2027) scanned a printed wall, and explain such differences by the pores: flat, along the
filament in the middle half of each layer, across it below and above. How much can they explain?
Two things bound it: how well the pores are aligned, and what perfectly aligned pores would do.

```python
import morphogen as mg

for shares in pc.FILAMENT_PORES["shares"]:  # of a layer, from its bottom
    print(f"order across the filaments: {pc.pore_order(shares):+.2f}")


def pressed(orientation, seed=1, side=7.5, voxels=24):
    """The strengths along u, v and w (MPa) of a periodic cell with 2 % of flat pores."""
    model = mg.models.LayeredPores(
        layer_height=side,
        porosity=0.02,
        diameter={"type": "uniform", "low": 0.8, "high": 1.6},
        axes=(2.0, 1.0, 0.6),
        orientation=orientation,
        gap=0.1,
    )
    cell = model.generate(mg.Domain.cube(side, periodic=True), seed=seed)
    return pc.cell_strengths(cell.voxelize(shape=voxels), step=1.25e-4)


u, v, w = pressed({"type": "aligned", "direction": [1, 0, 0]})
print(f"all along u: {u:.1f}, {v:.1f}, {w:.1f} MPa; u over v {u / v:.3f}, u over w {u / w:.3f}")
```

The order is 1 for pores all across the filaments, −1 for pores all along them, 0 without a preferred
direction. In the top layer of the wall it is +0.12 at the bottom and between −0.04 and +0.02 above.
Where two layers meet, the paper reports more than twice as many pores across as along: about +0.2.
In the whole wall the pores within 30 degrees of `u` and those within 30 degrees of `v` have the same
volume, within 3 %. **On the published numbers, these pores are weakly aligned**, and one way in one
part of a layer, the other way in the next.

A cell of concrete of 59.5 MPa, its pores assumed (2 %, 0.8 to 1.6 mm, semi-axes 2 : 1 : 0.6), then
gives, on 32³ voxels and three realizations:

| Pores | Along `u` | Along `v` | Along `w` | `u` over `v` | `u` over `w` |
|---|---|---|---|---|---|
| all along `u` | 57.0 | 55.1 | 51.6 | 1.03 (1.03 to 1.04) | 1.10 (1.09 to 1.13) |
| any direction of the layer | 55.8 | 55.5 | 51.2 | 1.01 (0.99 to 1.02) | 1.09 (1.07 to 1.11) |
| across, along, across, in the zones of the scan | 56.1 | 56.2 | 52.2 | 1.00 (0.99 to 1.00) | 1.08 (1.07 to 1.08) |
| **measured**, 32 mixes | | | | 1.16 (× or ÷ 1.03) | 1.07 (× or ÷ 1.03) |

**The direction of the pores does not explain the difference between `u` and `v`.** Pores all along the
filaments, far more aligned than in the scan, give 3 % of the 16 %. Once the zones of a layer are put
together they give nothing. At the orders of the scan, 0.2 at most, each zone would give less than 1 %.

The sign deserves a word. In these cells concrete is strongest when pressed along the long axis of its
pores and weakest along the short one, as Bubeck et al. (2017) measured on basalts. Zhang et al.
conclude the opposite from their computations, that a load along the pores is the most harmful.

**Their flatness gives a difference of the right size between `u` and `w`**, 8 to 10 % for 7 %
measured. That is no proof: the proportions and the 2 % were assumed. And the cells are weakest along
`w`, the walls along `v`. Whatever weakens the walls across the filaments is not in these cells, which
leave out the joints between filaments side by side and between layers. These tests cannot say whether
it is the joints.

Nor does the one wall with both a scan and tests settle it. Its cubes give `u` over `v` 0.87 at the top
of the wall and 1.04 at the bottom, where the 32 mixes give 1.16.

The voxels matter little. For the first realization with all its pores along `u`, `u` over `v` is 1.033
on 24³ voxels, 1.036 on 32³ and 1.035 on 48³.

## 8. What the assumptions change

```python
def biases(**options):
    """Predicted over measured strengths, cast and across the layers."""
    keys = [("bending4", "CAST"), ("bending4", "U.W"), ("splitting", "CAST"), ("splitting", "W/U")]
    return ", ".join(
        f"{' '.join(k)} {pc.bias(predictions(*k, **options).values())[0]:.2f}" for k in keys
    )


CUBES = ("bending3", "bending4", "splitting")
print("as above:", biases())
for energy in (0.05, 0.15):
    print(f"G_F = {1000 * energy:.0f} N/m:", biases(energy=(energy, 0.0)))
print("without mix 28:", biases(leave=(28,)))
print("without mix 28, the interface as tough as the bulk:", biases(leave=(28,), exponent=0.0))
for strip in (0.05, 0.2):
    other = pc.StrengthCurves.compute(LENGTHS, names=CUBES, strip=strip, **GRID)
    print(f"strips of {strip} D:", biases(curves=other))
linear = pc.StrengthCurves.compute(LENGTHS, names=CUBES, softening="linear", **GRID)
print("linear softening:", biases(curves=linear))
elastic = pc.StrengthCurves(LENGTHS, {k: np.ones(len(LENGTHS)) for k in curves.ratios})
print("no softening:", biases(curves=elastic))
```

| Assumption | Four-point, cast | Four-point, `U.W` | Splitting, cast | Splitting, `W/U` |
|---|---|---|---|---|
| As above | 1.13 | 1.10 | 1.42 | 1.30 |
| Fracture energy 50 N/m | 1.13 | 1.10 | 1.59 | 1.45 |
| Fracture energy 150 N/m | 1.14 | 1.11 | 1.33 | 1.21 |
| Interface as tough as the bulk (without mix 28) | 1.09 | 1.10 | 1.38 | 1.22 |
| Strips of 0.05 `D` | 1.13 | 1.10 | 1.38 | 1.26 |
| Strips of 0.2 `D` | 1.13 | 1.10 | 1.55 | 1.42 |
| Linear softening | 1.15 | 1.12 | 1.19 | 1.09 |
| No softening: strengths compared as computed by the standards | 1.29 | 1.25 | 1.89 | 1.76 |

The result on four-point bending holds whatever the assumption, because both beams depend on them
alike. The result on splitting does not. The energy, the strips and above all the shape of the
softening move it: with a linear law, unusual for concrete, half of the excess goes. The
softening explains a good part of the gap between bending and splitting in any case,
since without it the excess would be 89 % in cast concrete.

A last computation was made after the results were known, and is a hypothesis, not a
prediction. Four-point bending pulls on more material than three-point bending, and is more likely
to find a weak spot. Weibull's weakest link gives the size of the effect from the scatter of
the beams:

```python
spread = [s.scatter for s in cast.values()]
exponent = 1.2 / np.median(spread)
four = (1.0 + exponent / 3.0) ** (1.0 / exponent)
print(f"scatter of cast beams {np.median(spread):.3f}, Weibull exponent about {exponent:.0f}")
print(f"three over four points by the volume under tension: {four:.2f}")
```

That is the size of the error on four-point bending, 9 to 13 %. Splitting, which pulls on more
material still, would move the same way. Testing it asks for beams of several sizes from one mix.

## 9. What the study says, and what it does not

* **Identified**: the tensile strengths of the bulk (31 mixes) and of the interface (28 mixes), on
  three-point bending alone.
* **Predicted well on average**: four-point bending, cast and across the layers, and the
  beams along the filaments.
* **Predicted badly**: splitting in every orientation, and the moduli.
* **Not explained**: why walls pressed across the filaments are the weakest. The direction of the pores
  gives a fifth of it at most.
* **Assumed**: the fracture energies, the softening law, the width of the strips, and the shape and the
  amount of the pores. None of them was measured on these mixes.
* **Bending and splitting do not measure the same weakness.** A design that needs the tensile
  strength of an interface should not take it from one test and use it with the other.
* **The study does not validate the model for one mix.** Its agreement is one of averages over
  laboratories.

`fetch_printed_concrete` downloads the database, and `prepare_printed_concrete` makes the table of
this page from it, checking each strength against its force and dimensions.

References:

* RILEM TC 304-ADC, *Database of the interlaboratory study on mechanical properties of 3D printed
  concrete (ILS-mech)*, Zenodo (2024),
  [doi:10.5281/zenodo.12200570](https://doi.org/10.5281/zenodo.12200570), CC BY 4.0.
* F. Bos et al., *Mechanical properties of 3D printed concrete: a RILEM TC 304-ADC
  interlaboratory study — approach and main results*, Materials and Structures 58, 183 (2025),
  [doi:10.1617/s11527-025-02686-x](https://doi.org/10.1617/s11527-025-02686-x).
* R. Wolfs et al., *… — flexural and tensile strength*, Materials and Structures 58, 182 (2025),
  [doi:10.1617/s11527-025-02687-w](https://doi.org/10.1617/s11527-025-02687-w).
* V. Mechtcherine et al., *… — compressive strength and modulus of elasticity*, Materials and
  Structures 58, 181 (2025),
  [doi:10.1617/s11527-025-02688-9](https://doi.org/10.1617/s11527-025-02688-9).
* Y. Tang, J. Xiao, T. Ding, H. Liu, M. Zhang, *Trans-layer and inter-layer fracture behavior of
  extrusion-based 3D printed concrete under three-point bending*, Engineering Fracture Mechanics
  296, 109836 (2024),
  [doi:10.1016/j.engfracmech.2023.109836](https://doi.org/10.1016/j.engfracmech.2023.109836).
* K. Kim, S. Park, W. Kim, Y. Jeong, J. Lee, *Evaluation of shear strength of RC beams with
  multiple interfaces formed before initial setting using 3D printing technology*, Materials 10,
  1349 (2017), [doi:10.3390/ma10121349](https://doi.org/10.3390/ma10121349).
* A. Hillerborg, M. Modéer, P.-E. Petersson, *Analysis of crack formation and crack growth in
  concrete by means of fracture mechanics and finite elements*, Cement and Concrete Research 6,
  773–781 (1976).
* A. Bubeck, R. J. Walker, D. Healy, M. Dobbs, D. A. Holwell, *Pore geometry as a control on rock
  strength*, Earth and Planetary Science Letters 457, 38–48 (2017),
  [doi:10.1016/j.epsl.2016.09.050](https://doi.org/10.1016/j.epsl.2016.09.050).
* C. Zhang et al., *Governing role of layered pore orientation induced by the extrusion-deposition
  process in mechanical anisotropy of 3D printed concrete*, Cement and Concrete Research 213, 108512
  (2027), [doi:10.1016/j.cemconres.2026.108512](https://doi.org/10.1016/j.cemconres.2026.108512).
