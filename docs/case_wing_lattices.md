# Case study: lattice wings that survive the loss of any joint

Sharqi, Silber, Cesnik and Kotov (2026) filled the wingbox of a light aircraft with three
lattices, a square one, a graded hexagonal one and a disordered one from a Voronoi pattern,
and sized their struts for 183 load cases. They sized them again so that the wing survives the
loss of any one joint. The two ordered lattices then weighed 67 % and 73 % more, the disordered
one 21 % more. The authors leave a question open: does the disordered lattice pay less because it is
disordered, or because more struts meet at its joints?

This case study builds the three wings from the description in the paper, sizes them with
morphoGen, and adds lattices that change one thing at a time.

In short:

* Sized whole, the square and the hexagonal wing weigh what the paper says, within 0.4 %. Sized for the loss
  of any joint they are 3 % heavier than the paper's, and pay 72 and 79 % for it.
* Disorder does not make the loss cheap. An ordered lattice with as many joints as the Voronoi one and the same
  rules of connection pays 14 %; with its joints moved at random 17, then 22 %; three Voronoi lattices
  pay 25 to 29 %. Disorder also makes the wing heavier, whole or not.
* Two things make it cheap. The first is the number of joints: a lost joint is a smaller part of a finer wing. The
  square pattern pays 32 % with 270 joints instead of 72 % with 90. The second is the least section allowed,
  20 mm²: many struts of a fine lattice are thicker than its loads ask for, and that metal serves when a joint is
  lost. With 2 mm² the fine lattices pay 45 to 66 % instead of 14 to 40 %, the coarse ones about as much as before.
* The lightest of these wings that survives the loss of any joint is the square pattern with 270 joints,
  18.3 kg; the Voronoi ones weigh 24.5 to 27.0 kg.
* The electrical resistance of the wing shows that a joint is lost, not whether it matters.

The snippets follow each other in one session and take about a minute. The designs for the loss of
any joint take minutes each to compute; they are shipped with morphoGen, and checked again here.

## 1. The wing and its loads

```python
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

from morphogen.lattices import StrutNetwork
from morphogen.validation import wing_lattices as w

conditions = w.flight_conditions()
factors = [c.factor for c in conditions]
print(f"{len(conditions)} flight conditions, {min(factors):.1f} to {max(factors):.1f} g")
print(f"lift slope {w.lift_slope():.2f} per radian (the paper: {w.LIFT_SLOPE})")
```

The half-wing is 4 m long, its chord falls from 1 m to 0.5 m, its box is 16 cm deep. The 61
conditions are those of its flight envelope: maneuvers from −2 to 5 g, gusts from −3.9 to 6 g, and
rolls with the aileron down or up. Each comes with three distributions of the lift: 183 load cases. The
paper tabulates the speeds and the load factors; the rebuilt ones agree to the last digit.

The struts are of aluminium (70 GPa), with sections of 20 to 500 mm² and at most a ratio of 4
at a joint. A design keeps to a stress of 200 MPa, two thirds of every buckling load, and a
deflection of 25 cm near the tip.

## 2. The lattices

```python
lattices = w.controls()
PAPER = ("square", "hexagonal", "voronoi 0")
for name, lattice in lattices.items():
    print(f"{name:22} {len(lattice.nodes):4} joints {len(lattice.struts):5} struts, "
          f"{lattice.coordination:.1f} at a joint")
```

The square and the hexagonal lattices have the joints and the struts of the paper. The random points of
its Voronoi lattice are not published: three samples drawn by the same rules stand for it, `voronoi 0`
to `voronoi 2`. They can only be compared with the paper as a family.

The other lattices are controls:

| Lattice | What it changes |
|---|---|
| `ordered` | no disorder: a regular staggered grid with the grading, the rules of connection and almost the number of joints of the Voronoi lattice |
| `ordered, disorder 0.5` and `1` | that grid with its joints moved at random, by up to a quarter or half of its spacing |
| `voronoi 0, sparse`, `ordered, sparse` | the same joints, each with one diagonal to the other skin instead of three |
| `square 26 x 4` | the square pattern with as many joints as the Voronoi lattice |

## 3. Sized whole, then hit

The square lattice takes seconds to size:

```python
square = w.size_wing(lattices["square"])
print(f"{square.mass:.2f} kg (the paper: {w.PUBLISHED['square']['whole']} kg)")
```

The other designs are read from morphoGen's file. Each joint is then lost in turn, with the struts
that meet there, and the wing checked under the 183 cases, as the paper judges a damaged one: a stress
of 250 MPa, two thirds of the buckling load of the frame, and the deflection.

```python
designs = {(d.lattice, d.any_joint): d for d in w.designs() if d.least_area == w.LEAST_AREA}
reports = {name: w.check_wing(lattices[name], designs[name, False].areas) for name in PAPER}
for name, report in reports.items():
    paper = w.PUBLISHED[name.split()[0]]
    print(f"{name}: {designs[name, False].mass:.2f} kg (the paper: {paper['whole']}), "
          f"{report.fails.sum()} of {report.n_hits} joints critical (the paper: {paper['failing']})")
```

```python
figure = Figure(figsize=(3 * len(PAPER), 4.4), layout="constrained")
axes = figure.subplots(2, len(PAPER), sharex=True, sharey=True, squeeze=False)
for column, name in enumerate(PAPER):
    lattice, report = lattices[name], reports[name]
    plan = lattice.nodes[:, [1, 0]]
    lost = np.array([hit.joints[0] for hit in report.hits])
    for row, skin in enumerate(("upper", "lower")):
        ax = axes[row, column]
        ends = (lattice.struts < lattice.skin).sum(axis=1)
        flat = lattice.struts[ends == (2 if skin == "upper" else 0)]
        ax.add_collection(LineCollection(plan[flat], color="0.8", lw=0.6))
        here = (lost < lattice.skin) == (skin == "upper")
        for fails, label, style in (
            (False, "wing survives its loss", {"c": "white", "ec": "0.5", "s": 12}),
            (True, "critical joint", {"c": "#dc3c3d", "ec": "white", "s": 26}),
        ):
            places = plan[lost[here & (report.fails == fails)]]
            ax.scatter(*places.T, lw=0.6, zorder=3, label=label, **style)
        ax.set(aspect="equal", xlim=(-0.1, 4.1), ylim=(2.2, -0.1), xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
        ax.set_ylabel(f"{skin} skin" if column == 0 else "")
    axes[0, column].set_title(f"{name}: {report.fails.sum()} of {report.n_hits}", fontsize=10)
figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center",
              ncols=2, frameon=False)
figure.savefig("wing_lattices_critical.png", dpi=150)
```

```{image} _static/cases/wing_lattices_critical.png
:alt: plan views of the two skins of a square, a hexagonal and a Voronoi wingbox, the joints whose loss the wing does not survive in red
:width: 100%
```

The masses of the square and the hexagonal wing are the paper's within 0.4 %, and about as many joints
are critical. The three Voronoi samples weigh 21.0, 20.5 and 19.6 kg, the paper's 19.7 kg, and 40 to 46
of their 252 joints are critical where the paper finds 28.

Where the loads are large, near the root, almost every joint of the square lattice is critical; near
the tip, most are not. The sizing has left nothing to spare: a strut that carries its share of the load
at the limit cannot take that of a lost neighbour.

## 4. Sized for the loss of any joint

```python
names = [name for name in lattices if (name, True) in designs]
figure = Figure(figsize=(7, 0.42 * len(names) + 1.1), layout="constrained")
ax = figure.add_subplot()
for i, name in enumerate(names):
    whole, any_joint = designs[name, False].mass, designs[name, True].mass
    ax.plot([whole, any_joint], [i, i], color="0.75", lw=2, zorder=1)
    ax.annotate(f"+{100 * (any_joint / whole - 1):.0f} %", (any_joint, i), xytext=(8, 0),
                textcoords="offset points", va="center", fontsize=9, color="0.3")
for any_joint, color, label in (
    (False, "#257de0", "whole"), (True, "#f47230", "for the loss of any joint")
):
    masses = [designs[name, any_joint].mass for name in names]
    ax.scatter(masses, range(len(names)), s=60, c=color, label=label, zorder=3)
ax.set_yticks(range(len(names)), [f"{n} ({len(lattices[n].nodes)} joints)" for n in names])
ax.invert_yaxis()
ax.set(xlabel="mass of the lattice (kg)", xlim=(12, 36))
ax.grid(axis="x", color="0.92")
ax.set_axisbelow(True)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(length=0)
figure.legend(loc="outside upper center", ncols=2, frameon=False)
figure.savefig("wing_lattices_masses.png", dpi=150)
```

```{image} _static/cases/wing_lattices_masses.png
:alt: the masses of eleven lattice wings sized whole and for the loss of any joint, and the mass that the second asks for over the first
:width: 90%
```

The square wing pays 72 % and the hexagonal one 79 % (the paper: 67 and 73 %). Both are 3 % heavier than the
paper's. Ours keep the targets of a design after every loss too: 200 MPa, and two thirds of the buckling load of
each strut on its own. The limits by which the paper judges a damaged wing are looser, and for these alone we
found a square wing of 21.5 kg and a hexagonal one of 22.2 kg that survive every loss as well (they are not
shipped). The paper's masses lie between these and ours.

The Voronoi samples pay 25 to 29 %, the paper's 21 %. As in the paper, the disordered lattice pays the least
of the three. But an ordered lattice with the same rules of connection pays half as much, and the lightest of all
for the loss of any joint is a fine square one.

## 5. What makes the premium small

```python
for row in w.study():
    print(f"{row['lattice']:22} {1e6 * row['least_area']:3.0f} mm² at least, {row['joints']} joints, "
          f"{row['coordination']:4.1f} struts at each: {row['whole']:.1f} kg whole, "
          f"{row['any_joint']:.1f} kg for any joint, {100 * row['premium']:.0f} % more")
```

The masses in kilograms, with the least section of the paper, 20 mm², and with a tenth of it:

| Lattice | Joints | Struts at a joint | Whole | Any joint | More by | Whole, 2 mm² | Any joint, 2 mm² | More by |
|---|---|---|---|---|---|---|---|---|
| `square` | 90 | 7.0 | 13.6 | 23.3 | 72 % | 13.0 | 23.1 | 77 % |
| `hexagonal` | 120 | 8.8 | 17.9 | 32.1 | 79 % | 17.1 | 31.9 | 86 % |
| `voronoi 0` | 268 | 9.7 | 21.0 | 27.0 | 29 % | 16.7 | 24.7 | 48 % |
| `voronoi 1` | 268 | 10.0 | 20.5 | 26.3 | 29 % | | | |
| `voronoi 2` | 268 | 9.8 | 19.6 | 24.5 | 25 % | | | |
| `ordered` | 264 | 9.6 | 17.2 | 19.6 | 14 % | 12.7 | 18.4 | 45 % |
| `ordered, disorder 0.5` | 264 | 9.6 | 17.6 | 20.5 | 17 % | | | |
| `ordered, disorder 1` | 264 | 9.6 | 18.5 | 22.7 | 22 % | | | |
| `voronoi 0, sparse` | 268 | 7.4 | 20.2 | 27.8 | 38 % | 18.7 | 27.7 | 48 % |
| `ordered, sparse` | 264 | 7.5 | 16.1 | 22.4 | 40 % | 14.1 | 21.7 | 53 % |
| `square 26 x 4` | 270 | 7.8 | 13.9 | 18.3 | 32 % | 9.9 | 16.5 | 66 % |

**Disorder.** `ordered` and `voronoi 0` have almost as many joints, and the same rules of connection. The
ordered one is lighter whole (17.2 against 21.0 kg) and pays half as much for the loss of any
joint. Moving its joints at random, in two steps, makes it heavier and the loss dearer (one sample of each).

**The number of joints.** The square pattern pays 32 % instead of 72 % with three times as many joints, and 66 %
instead of 77 % with the small least section. With either section the lattices of 264 to 270 joints pay less than
those of 90 and 120: 14 to 40 % and 45 to 66 %, against 72 to 79 and 77 to 86 %. A lost joint is a smaller part of a
finer wing.

**The least section.** Sized whole, 50 to 69 % of the struts of the fine lattices are at the least section of 20 mm²,
in the two coarse ones less than 30 %. They are thicker than the loads ask for, and ready for those of a lost
neighbour. With 2 mm² the whole wing is lighter and has less to spare: the Voronoi lattice pays 48 % instead of
29, the ordered one 45 instead of 14, the fine square pattern 66 instead of 32. For the coarse lattices little
changes.

**The connections.** With one diagonal at each joint instead of three, on the same joints, the ordered lattice
pays 40 % instead of 14 %, the Voronoi lattice 38 % instead of 29 %. Most of this is the least section
again, for fewer struts leave less metal to spare: with 2 mm² it is 53 % against 45 %, and 48 % for both
Voronoi lattices. More diagonals do make the wing that survives lighter, by 3 kg with 2 mm² and by
2.8 and 0.8 kg with 20. And the hexagonal lattice, with almost nine struts at a joint, pays the most of all.

**A share can mislead.** A wing that is heavy when whole pays a smaller part of its mass. In kilograms, the loss of any
joint costs the fine square wing 4.5, the ordered one 2.3, the Voronoi one 6.1, and the square and hexagonal ones of
the paper 9.7 and 14.2.

## 6. Would the resistance of the wing tell?

A lattice of metal conducts. Would the resistance between its root and its tip show that a joint is
lost, and that the loss matters?

```python
for name, report in reports.items():
    lattice, areas = lattices[name], designs[name, False].areas
    tip = np.flatnonzero(lattice.nodes[:, 1] > w.SPAN - 1e-9)
    wing = StrutNetwork(lattice.frame(areas), [(np.flatnonzero(lattice.root), tip)],
                        resistivity=2.8e-8)
    change = np.array([wing.without(hit)[0] / wing.resistance[0] - 1 for hit in report.hits])
    critical = report.fails
    print(f"{name}: {1e3 * wing.resistance[0]:.2f} mΩ, a lost joint adds {100 * change.min():.2f} "
          f"to {100 * change.max():.1f} %; critical joints {100 * np.median(change[critical]):.1f} %, "
          f"the others {100 * np.median(change[~critical]):.1f} % (medians)")
```

It shows the loss: every lost joint raises the resistance, by one to four percent at the median, though by as
little as 0.02 % in the Voronoi wing. It does not show whether the loss matters. In the square and hexagonal
wings the critical joints change it *less* than the others, in the Voronoi wing a little more. Nearly every critical loss ends in buckling (61 of the 62 of the square
wing), which depends on how the struts bend: the current knows nothing of it. The paper says so
of its own resistance, which a lost bracing strut leaves almost unchanged, and designs with another
estimate. The exact change at each broken strut is that of the [guide](lattices.md), section 14.

## 7. What the study says, and what it does not

It answers the question for this wing, these loads and this kind of hit: disorder does not help, and the
connections count mostly through the metal that they leave to spare. The Voronoi lattice survives the loss of a
joint at little cost because it has many joints and because its struts cannot be thinner than 20 mm². An ordered
lattice as fine does it with less mass.

It does not say that fine lattices are safer against any damage. A hit takes one joint here, however
small its part of the wing; a hole of a given size takes several joints of a fine lattice. The joints weigh
nothing in the model, and are not checked: a wing with 270 joints instead of 90 pays for them in the
workshop.

The targets count too, not the lattice alone. With the looser limits alone the hexagonal wing needs 10 kg less, and the
order of the lattices, which we did not compute there, may be another one.

Each design is a local minimum of the mass. Sized again for the loss of any joint from random first sections,
five of the lattices come back to the same mass within 0.4 %. The random points of the paper's Voronoi
lattice are not published, so that its own masses could not be computed again, only those of lattices like it.

References:

* Sharqi, B., Silber, I., Cesnik, C. E. S., Kotov, N. A. (2026). From graph science to damage-tolerant
  design of lattice structures. [arXiv:2612.47337](https://arxiv.org/abs/2612.47337).
* Pratt, K. G., Walker, W. G. (1954). A revised gust-load formula and a re-evaluation of V-G data taken
  on civil transport airplanes from 1933 to 1950. NACA Report 1206.
