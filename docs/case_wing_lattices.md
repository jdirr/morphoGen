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

@SHORT@

The snippets follow each other in one session and take about a minute. The designs for the loss of
any joint take minutes each to compute; they are shipped with morphoGen, and checked again here.

## 1. The wing and its loads

```python
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

from morphogen.lattices import StrutNetwork, joint_hits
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
that meet there, and the wing checked under the 183 cases, as the paper judges it: a stress of
250 MPa, buckling of every strut and of the frame, and the deflection.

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

@ANY@

## 5. What makes the premium small

@WHY@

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

It shows the loss: every lost joint raises the resistance, by a percent or two at the median. It does not
show whether the loss matters. In the square wing the critical joints change it *less* than the others, in
the Voronoi wing a little more. A current flows by all the paths at once and shares itself among them; the
wing fails by the buckling of one strut, which the current knows nothing of. The paper says the same
of its own measure, and keeps the mechanical analysis for the verdict. The exact change at each
broken strut is that of the [guide](lattices.md), section 14.

## 7. What the study says, and what it does not

@SAYS@

References:

* Sharqi, B., Silber, I., Cesnik, C. E. S., Kotov, N. A. (2026). From graph science to damage-tolerant
  design of lattice structures. [arXiv:2612.47337](https://arxiv.org/abs/2612.47337).
* Pratt, K. G., Walker, W. G. (1954). A revised gust-load formula and a re-evaluation of V-G data taken
  on civil transport airplanes from 1933 to 1950. NACA Report 1206.
