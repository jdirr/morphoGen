# Case study: printed columns held by stays and by mycelium

A slender column bends sideways long before its material is crushed. Ou et al. (2024) printed small
lattices of columns with thin diagonal stays that hold them, and multiplied their strength by more than
four. Panjalipoursangari et al. (2026) printed deeper stays, and grew a composite of hemp and
mycelium in the cells. This case study predicts their peak loads from the drawings and from published
properties of the materials. Nothing is fitted on the tests.

In short:

* **The plain lattices are predicted within 7 %.**
* **With deep stays, the computed peaks are 9 to 14 % too low.**
* **With thin stays, two strands laid in the air, the computed peak is 1.5 times too high.** The test
  corresponds to stays with a third of their nominal stiffness. Their breaking does not explain it.
* **The fill triples the strength of the plain lattice, computed as measured.** With stays, the model
  finds a quarter more; the tests show 4 to 5 %.
* **The load that remains after the peak follows from the yielding of the walls**, without any break.
* **At equal mass, the fill does not pay.** The same mass of thicker walls would bear nine times
  more. Stays do pay: 3.6 to 4.6 times more at equal mass.

The snippets follow each other in one session and take about two minutes.

## 1. The tests

```python
import numpy as np
from matplotlib.figure import Figure

from morphogen.printing import compare_footprints
from morphogen.validation import stayed_lattices as sl

for test in sl.TESTS:
    print(f"{test.year} {test.name:20s} {test.peak:6.0f} N")
```

Each lattice has five columns of three cells of 20 mm. Its walls are 0.8 mm thick and 8 mm deep, its stays
0.4 mm thick. The depth of the stays varies: two strands of 0.4 mm in 2024, then 4 mm ("50 %") and 5.6
mm ("70 %") in 2026. The paper of 2024 also tests single cells of 50 mm, with walls of 1.2 mm.

Neither paper tests the material of its prints. That of 2024 quotes 3.5 GPa and 60 MPa for
polylactic acid: these are the modulus and the yield stress used here. The fill is the material
`mycelium_hemp` of the [library](library.md). Its modulus, 0.6 MPa, is deduced from another paper
on the same fungus.

## 2. The peak loads

`press` follows a lattice between two platens in large rotations, and keeps only stable states. A real
print is never straight: each wall bows by a thousandth of its length, to a side drawn at random,
then by five thousandths.

```python
YIELDS = {"strength": sl.STRENGTH, "hardening": 0.0}  # MPa
STEPS, SEEDS, SHARES = 20, (0, 1, 2), (1e-3, 5e-3)


def press(test, shortening, share=SHARES[0], seed=0, **options):
    model = test.model()
    shift = model.wavy(share, seed)
    return model.press(shortening, steps=STEPS, imperfection=shift, **options)


paths, peaks = {}, {}
for test in sl.TESTS:
    seeds, end = (SEEDS[:1], 1.0) if test.filled else (SEEDS, 0.8)
    paths[test] = [press(test, end, share, s, **YIELDS) for share in SHARES for s in seeds]
    found = peaks[test] = np.array([path.peak for path in paths[test]])
    print(
        f"{test.year} {test.name:20s} measured {test.peak:5.0f} N, computed {found[0]:5.0f} N "
        f"({min(found):.0f} to {max(found):.0f})"
    )
```

| Lattice | Measured (N) | Computed (N) | With the other imperfections |
|---|---|---|---|
| single cell, 2024 | 17 | 16 | 15 to 16 |
| single cell with strands, 2024 | 76 | 89 | 76 to 89 |
| plain, 2024 | 92 | 86 | 81 to 86 |
| with strands, 2024 | 425 | 635 | 588 to 635 |
| plain, 2026 | 88 | 86 | 81 to 86 |
| stays of 50 %, 2026 | 934 | 850 | 793 to 862 |
| stays of 70 %, 2026 | 1022 | 883 | 823 to 892 |
| plain, filled | 254 | 269 | 257 |
| stays of 50 %, filled | 982 | 1080 | 968 |
| stays of 70 %, filled | 1068 | 1111 | 1003 |

The loads of the plain lattices depend on the modulus alone. Their agreement says that the quoted
modulus holds for the prints.

**The mean of the filled plain lattices is not that of their first peaks.** On the figure 7 of the
paper, each of the three curves has a first peak near 1.7 mm and a second, higher one between 6 and 10 mm.
The printed mean, 254 N, is that of the second peaks. The first ones have a mean of 232 N: the fill
multiplies the load at which the columns buckle by 2.6, not by 2.9. The model gives 264 N at 0.5 mm, 14 % more.

## 3. How deep should stays be?

```python
DEPTHS = np.array([0.0, 0.1, 0.2, 0.4, 0.8, 1.5, 2.5, 4.0, 5.6, 8.0])  # mm
FILLED = np.array([0.0, 0.2, 0.8, 2.5, 4.0, 8.0])


def lattice(depth, filled=False):
    return sl.StayedTest("", 2026, 0.0, depth, filled=filled)


bare = np.array([press(lattice(d), 0.8, **YIELDS).peak for d in DEPTHS])
held = np.array([press(lattice(d, True), 1.0, **YIELDS).peak for d in FILLED])
strands = next(t for t in sl.TESTS if t.name == "strands")
like = np.interp(strands.peak, bare, DEPTHS)
print(f"the strands, {strands.stay_depth} mm deep, hold like stays of {like:.2f} mm")
after = {
    t: press(t, 2.5, **YIELDS) for t in sl.TESTS if not (t.cell or t.filled) and t.name != "plain"
}
after[sl.TESTS[4]] = press(sl.TESTS[4], 2.5, **YIELDS)
for test, path in after.items():
    low, high = sl.AFTER_PEAK[test.stay_depth]
    print(
        f"{test.name:11s} at 2.5 mm: measured {low:.0f} to {high:.0f} N, "
        f"computed {float(path.force_at(2.5)):.0f} N"
    )
```

Little depth is enough. Stays of 0.4 mm give more than half of what those of 8 mm do, and beyond
about 2 mm the curve is nearly flat. On paper, stays of 1.5 mm bear 764 N, nine tenths of the load
of those of 4 mm, for less than half of their mass.

This steep start is also why the strands are hard to predict: their stiffness counts there. The test
corresponds to stays of 0.29 mm, about a third of the two strands. Three causes were looked at:

* **Strands that break** do not lower the peak, even at a strain of 0.5 %: they break after it.
* **Strands that sag** lower it, but not enough: a sag of 0.8 mm, twice their width, leaves 480 N.
* **Strands that are softer than the walls**, or that slip where they join them, would explain it: the
  drawing of 2024 shows them entering the ends of the walls by 0.1 mm only. The papers give no measurement of it.

The single cell does not show this. Its columns are longer, and even soft stays hold them.

```python
INK, GREY, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
figure = Figure(figsize=(10, 4.4), layout="constrained")
left, right = figure.subplots(1, 2, width_ratios=[1.15, 1])
left.plot(DEPTHS, bare, color=BLUE, lw=2, label="computed")
left.plot(FILLED, held, color=ORANGE, lw=2, label="computed, filled")
for test, found in peaks.items():
    if test.cell:
        continue
    colour, side = (ORANGE, 0.08) if test.filled else (BLUE, -0.08)
    place = test.stay_depth + side
    left.plot([place, place], [found.min(), found.max()], color=colour, lw=5, alpha=0.3)
    left.plot(place, test.peak, "o", ms=8, color=colour, mec="white", zorder=3)
left.plot([], [], "o", ms=8, color=BLUE, mec="white", label="measured")
left.plot([], [], "o", ms=8, color=ORANGE, mec="white", label="measured, filled")
line = {"arrowstyle": "-", "color": GREY, "shrinkB": 6}
left.annotate("two strands", (0.72, 425), (1.7, 412), color=INK, fontsize=9, arrowprops=line)
left.set(xlabel="depth of the stays (mm)", ylabel="peak load (N)", title="Peak load")
left.set(ylim=(0, 1250), xlim=(-0.2, 8.2))
left.legend(fontsize=8, frameon=False, loc="lower right", ncols=2)
names = {0.0: "plain", 0.8: "strands", 4.0: "50 % stays", 5.6: "70 % stays"}
shades = {0.0: GREY, 0.8: "#00b894", 4.0: BLUE, 5.6: INK}
for test, path in after.items():
    depth = test.stay_depth
    right.plot(path.shortening, path.force, color=shades[depth], lw=2, label=names[depth])
for place, (depth, (low, high)) in zip((2.56, 2.7, 2.84, 2.98), sl.AFTER_PEAK.items()):
    right.plot([place, place], [low - 2, high + 2], color=shades[depth], lw=5)
right.text(2.52, 390, "measured\nat 2.5 mm", fontsize=8, color=INK)
right.set(xlabel="shortening (mm)", ylabel="load (N)", title="Without a fill, computed")
right.set(xlim=(0, 3.1), ylim=(0, 1000))
right.legend(fontsize=8, frameon=False)
for axes in (left, right):
    axes.spines[["top", "right"]].set_visible(False)
figure.savefig("stayed_lattices_peaks.png", dpi=100)
```

```{image} _static/cases/stayed_lattices_peaks.png
:alt: left, the peak load against the depth of the stays, computed with and without a fill and measured, the curve steep below 1 mm and flat beyond 2 mm, the lattice with two strands well below it; right, the load against the shortening computed for the four lattices without a fill, with the ranges measured at 2.5 mm, which the curves reach
```

After the peak, the load of the stayed lattices falls to about a quarter of it. The computed loads end
within the measured ranges, that of the plain lattice 2 N above. The walls yield in a few hinges, which
then bend under a constant moment. The photographs show broken stays too, but the level does not need
them. They show in the jumps of some curves, and in one specimen that fell to 100 N.

```python
figure = Figure(figsize=(10, 2.9), layout="constrained")
plain, stayed = sl.TESTS[4], sl.TESTS[5]
shown = [
    (after[plain], -1, "plain, 2.5 mm"),
    (after[stayed], int(np.argmax(after[stayed].force)), "50 % stays, at the peak"),
    (after[stayed], -1, "50 % stays, 2.5 mm"),
]
for axes, (path, step, title) in zip(figure.subplots(1, 3), shown):
    place, body = path.moved(step), path.lattice
    for chain, kind in zip(body.chains, body.frame.metadata["kinds"]):
        axes.plot(*place[chain].T, color=ORANGE if kind == 2 else INK, lw=1 if kind == 2 else 2)
    axes.set(aspect="equal", xlim=(-5, 105), ylim=(-1, 63))
    axes.set_title(f"{title}: {path.force[step]:.0f} N")
    axes.axis("off")
figure.savefig("stayed_lattices_shapes.png", dpi=100)
```

```{image} _static/cases/stayed_lattices_shapes.png
:alt: computed shapes drawn to scale, the walls black and the stays orange: the plain lattice at 2.5 mm, its columns bowed to one side from platen to platen; the one with stays of 50 % at its peak, almost straight, its stays a little bowed; the same at 2.5 mm, the half row next to one platen folded and the others straight again
```

The plain lattice bows as a whole. With stays, the model folds half of one row and the others straighten
again. On the photographs the folding spreads over one or two rows, with broken stays: the model
gets the load, not all of the shape.

The shortenings are not compared. In the tests of stayed lattices the peaks come at 0.7 to 1.2 mm, in
the model at 0.4 mm: the ends of the columns settle on the platens, and the papers do not measure by
how much.

## 4. What the fill does

```python
for test in sl.TESTS:
    if test.filled:
        print(f"{test.name}: the fill carries {paths[test][0].fill_share:.1%} of the load")
```

The fill carries 3 % of the load of the plain lattice, and 0.4 % with stays. It works by holding the walls
straight, as the soft core of a sandwich holds its skins. In the plain lattice, nothing else holds them: the
load triples.

With stays, the model finds a further quarter, 27 and 26 %. The tests show 5 and 4 %. No single modulus
of the fill explains both: 0.1 MPa would add 6 % to the lattice with stays of 50 %, but only 37 % to
the plain one, where the tests show 160 %. The model bonds the fill to the walls without a flaw. The
curves of these tests start 2 to 8 mm late, as if the specimens first had to settle, and the
photographs show the fill cracked and detached along the walls.

The modulus itself is uncertain. The impacts of section 5 imply that the fill weighs 9 to 10 g, or about
210 kg/m³: 2.7 times the density of the composite whose modulus is used here. Packed so, it is likely stiffer,
which would only widen the gap of the stayed lattices.

The ends of the fill count too. The model bonds them to the platens; if they slide there, the plain
lattice bears 213 N instead of 269, and 192 N if they do not touch them.

The model does not describe the second peak of the filled plain lattices, nor the loads kept up to
20 mm: there the fill is crushed and the walls touch each other. One of the five filled lattices of 70 % peaks
near 600 N on the figure 9 of the paper; the printed mean, 1068 N, seems to leave it out.

## 5. Strength for the same mass, and for the same impact

The paper of 2026 divides the gain in load by the gain in environmental impact: 2.4 for the fill, 8.4 and 8.5
for the stays. But a lattice with thicker walls also gains load for its impact, and much faster: the
load at which a wall buckles grows as the cube of its thickness. The right question is what
that mass, or that impact, would have given as plain walls.

```python
tests = [t for t in sl.TESTS if t.year == 2026]
versus = compare_footprints([t.footprint() for t in tests], [t.peak for t in tests], exponent=3)
print(versus)
for test, row in zip(tests, versus.rows):
    print(
        f"{test.name:20s} at equal mass {row['equal_mass']:.2f}, "
        f"at equal warming {row['equal_impact']['GWP']:.2f}"
    )
```

| Lattice | Load | Mass | Load at equal mass | Load at equal warming |
|---|---|---|---|---|
| stays of 50 % | × 10.6 | × 1.32 | × 4.6 | × 5.3 |
| stays of 70 % | × 11.6 | × 1.48 | × 3.6 | × 4.5 |
| plain, filled | × 2.9 | × 2.94 | × 0.11 | × 1.7 |
| stays of 50 %, filled | × 11.1 | × 3.31 | × 0.31 | × 3.6 |
| stays of 70 %, filled | × 12.1 | × 3.35 | × 0.32 | × 3.2 |

The last two columns compare with a plain lattice made as heavy, or with as much impact, by thicker walls.

* **Stays pay in both counts.** Those of 50 % pay more than those of 70 %, as the flat curve of section 3
  says.
* **The fill triples the mass, and loses at equal mass.** Its density is low, but it fills a volume
  twelve times that of the walls.
* **The fill gains a little for the warming**, because nearly all of it comes from the electricity of the
  printer, which the fill does not need. Filling the stayed lattices loses there too.

The fill may be worth its mass for other reasons: it insulates, and it keeps a load over a long crushing.
Neither is counted here.

## 6. What the study says, and what it does not

* **Predicted without a fitted number**: the plain lattices, the stayed ones within 14 %, the filled
  ones within 10 % of the printed means (14 % of the first peaks), and the load that remains after
  the peak.
* **Not predicted**: the lattice with thin strands, and how little the fill adds to stays.
* **Assumed**: the modulus and the strength quoted for the polymer, the same in the walls and in the
  stays; a modulus of the fill deduced from another paper, for a lighter composite, and a Poisson's ratio of 0.2; a fill bonded
  to the walls and the platens; platens on which the columns turn freely (held from turning, the
  plain lattice would bear 121 N).
* **Read by morphoGen** on the figures of 2026: the first peaks of the filled plain lattices and the loads at
  2.5 mm, to about 10 N.
* **What would help most**: a tension test of a printed strand with its two joints, and the
  modulus of the fill in the moulds.

References:

* Ou, Y., Köllner, A., Dönitz, A. G., Richter, T. E., Völlmecke, C. (2024). Material extrusion
  additive manufacturing of novel lightweight collinear stayed polymer lattices. *Int. J. Mech.
  Mater. Des.* 20, 991–1007.
  [doi:10.1007/s10999-024-09709-5](https://doi.org/10.1007/s10999-024-09709-5) (CC BY).
* Panjalipoursangari, N., Ou, Y., Müller, W. H., Völlmecke, C. (2026). Mechanical characterization of
  mycelium-bound composites with material-extrusion manufactured biopolymer lattice
  reinforcement. *Proc. Appl. Math. Mech.* 26, e70301.
  [doi:10.1002/pamm.70301](https://doi.org/10.1002/pamm.70301) (CC BY).
