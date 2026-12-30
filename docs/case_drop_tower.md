# Case study: a striker dropped on a printed lattice

A soft lattice under a falling weight passes a part of the blow to what it protects. How large
the peak of the force is depends on the polymer, which relaxes while it is hit, and on the ribs, which
buckle. This case study computes both with a frame of beams in large rotations and a striker of
finite mass, and sets the result against drop-tower tests of a printed lattice at three speeds
(Zhai, Heye-Smith, Mao and Arruda 2026).

In short:

* **The peak of the force is 15 to 26 % above the tests**, with nothing fitted on them. It also
  comes a quarter to two fifths too early.
* **Its growth with the speed is close**: from the slowest to the fastest impact, 4.7 times,
  where the tests give 5.1. The stiffness of the lattice alone would give 7.9: the buckling of the
  ribs caps the force.
* **The thickness of the ribs decides the rest.** The paper gives it as drawn. A twentieth of a
  millimetre moves the peaks by 28 to 48 %, more than the gap to the tests.

The snippets follow each other in one session and take about two minutes.

## 1. The tests

```python
import numpy as np
from matplotlib.figure import Figure

from morphogen.validation import drop_tower as dt

for momentum, test in dt.TESTS.items():
    print(
        f"M* = {momentum}: {test['speed']} m/s, peak {test['peak']} N at "
        f"{1e3 * test['peak_time']:.1f} ms, the paper's computation {test['computed_peak']} N"
    )
```

The specimen is a re-entrant honeycomb of a photopolymer, 53.5 mm wide, 30 mm high and 30 mm
deep, printed in one piece with a stiff plate on its top. Its ribs are 0.35 mm thick. It stands
on a platen that records the force, and a guided weight falls on the plate.

The paper reports its forces without dimensions, `F* = F l / (N m v²)`, and gives neither the
mass `m` of the weight nor its speeds `v`. Both are inferred here:

* the mass, 0.25 kg, from the force of the weight at rest at the end of the records;
* the speeds, 0.24, 0.75 and 2.07 m/s, from `F*` and the peaks read on the published curves.

The peaks and their times are **digitised** on one typical curve for each impact, good to about
2 %. The peak of the force rests on `m v²`, which the paper fixes. A mass off by a fifth, at the same
`m v²`, moves it by 5 % at most.

## 2. The polymer

```python
for reading in dt.READINGS:
    law = dt.solid(reading)
    print(
        f"{reading}: {law.instantaneous:.0f} MPa at once, "
        f"{law.relaxation(1e-3):.0f} MPa after a millisecond, {law.relaxed:.1f} MPa in the end"
    )
```

The modulus relaxes over seven decades of time, a thousandfold, and the impacts fall in the middle
of it. The numbers are those of ribs much deeper than thick, which bend in plane strain; the shear
modulus relaxes, the bulk modulus does not.

The paper leaves a factor of two open. Its relaxation series ends at a Young's modulus of 1.2 MPa,
its hyperelastic law at 0.6 MPa. This page takes the second, `"hyperelastic"`, because the
first gives a peak twice that of the paper's own computation of the slowest impact. **That choice
rests on the paper's computation, not on its tests.**

## 3. The lattice

```python
CHOICES = {"elements": 2}  # beams per rib
frame = dt.specimen(**CHOICES)
print(f"{len(frame.elements)} beams, {frame.n_nodes} nodes")
```

The frame has two beams for each rib, free to turn as far as the impact takes them
(`NonlinearFrame`). Where ribs meet, the polymer fills the corner and stiffens them. The beams are
therefore rigid over 0.4 thicknesses from each node. This length was set on finite elements of the
whole specimen in plane strain, 204 N/mm for a compression at once, and not on the tests.

It matters. Beams that run to the points where their axes meet are a fifth softer, and their peaks
come within 6 % of the tests: a better agreement, for a wrong reason.

## 4. The impacts

```python
IMPACTS = {10.5: 6e-3, 34.0: 6e-3, 103.0: 6e-3}  # s, how long each is followed
STEPS = 30
drops = {
    momentum: dt.impact(momentum, frame=frame, steps=STEPS, duration=duration)
    for momentum, duration in IMPACTS.items()
}
quick = {momentum: dt.estimate(momentum, d.info["stiffness"]) for momentum, d in drops.items()}
for row in dt.compare(drops):
    drop = drops[row["momentum"]]
    print(
        f"M* = {row['momentum']}: {row['morphogen']:.1f} N at {1e3 * row['morphogen time']:.2f} ms, "
        f"{row['morphogen / measured']:.2f} times the test; "
        f"by the stiffness alone {quick[row['momentum']].peak_force:.1f} N; "
        f"ribs touch: {drop.info['touch'] or 'no'}"
    )
```

| Impact `M*` | Test | Paper's computation | morphoGen | morphoGen / test | Stiffness alone |
|---|---|---|---|---|---|
| 10.5 | 11.8 N, 4.6 ms | 12.0 N | 14.8 N, 2.8 ms | 1.26 | 16.6 N |
| 34 | 28.9 N, 3.0 ms | 27.6 N | 36.3 N, 2.4 ms | 1.26 | 48.5 N |
| 103 | 60.2 N, 2.5 ms | 56.2 N | 69.4 N, 1.6 ms | 1.15 | 132 N |

```python
INK, GREY = "#191919", "#666666"
COLOURS = {10.5: "#257de0", 34.0: "#f47230", 103.0: "#00b894"}
figure = Figure(figsize=(10, 4.0), layout="constrained")
left, right = figure.subplots(1, 2, width_ratios=(3, 2))
for momentum, drop in drops.items():
    test, colour = dt.TESTS[momentum], COLOURS[momentum]
    left.plot(1e3 * drop.times, drop.force, color=colour, lw=2, label=f"M* = {momentum:g}")
    left.plot(1e3 * test["peak_time"], test["peak"], "o", color=colour, ms=8, mec="white")
left.plot([], [], "o", color=GREY, ms=8, mec="white", label="peak of the test")
left.set(xlabel="time (ms)", ylabel="force on the support (N)", title="computed, and the tests")
speeds = [dt.TESTS[m]["speed"] for m in drops]
SERIES = {
    "stiffness alone": ([q.peak_force for q in quick.values()], "--", GREY),
    "morphoGen": ([d.peak_force for d in drops.values()], "s-", COLOURS[10.5]),
    "tests": ([dt.TESTS[m]["peak"] for m in drops], "o-", INK),
}
for name, (peaks, style, colour) in SERIES.items():
    right.plot(speeds, peaks, style, color=colour, lw=2, ms=7, mec="white", label=name)
right.set(xlabel="speed of the striker (m/s)", ylabel="peak of the force (N)", title="its growth")
for axes in (left, right):
    axes.set(xlim=(0, None), ylim=(0, None))
    axes.grid(axis="y", color="0.92", lw=0.8)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(fontsize=8, frameon=False)
figure.savefig("drop_tower_impacts.png", dpi=100)
```

```{image} _static/cases/drop_tower_impacts.png
:alt: left, the force on the support against time for three impacts, computed, with the peaks of the tests lower and later; right, the peak of the force against the speed of the striker, where the stiffness alone grows twice as fast as the tests and the model follows them from a little above
```

The model is a little too strong at every speed, and its peaks come early. The shape of the growth is
what it explains. A linear specimen passes a force in proportion to the speed; the ribs of this one
buckle, and from then on they push back with a nearly constant force. In the fastest impact that halves
the peak.

The ribs of the model do not see each other. They would first touch in the fastest impact, near 5 ms,
long after the peak. Beyond, the stroke of the model is not that of the specimen.

## 5. The thickness of the ribs

```python
STANDARD = 0.025  # mm, the assumed uncertainty of the printed thickness
PEAK = {10.5: 4e-3, 34.0: 3.2e-3, 103.0: 2e-3}  # s, past the peak
other = {
    t: {
        m: dt.impact(m, thickness=t, steps=STEPS, duration=duration, **CHOICES).peak_force
        for m, duration in PEAK.items()
    }
    for t in (0.30, 0.40)
}
for momentum, drop in drops.items():
    slope = (other[0.40][momentum] - other[0.30][momentum]) / 0.10  # N/mm
    peak, test = drop.peak_force, dt.TESTS[momentum]["peak"]
    inputs = np.hypot(slope * STANDARD, 0.03 * peak)  # the thickness, the speed
    uncertainty = np.sqrt(inputs**2 + (0.03 * peak) ** 2 + (0.02 * test) ** 2)
    print(
        f"M* = {momentum}: {other[0.30][momentum]:.1f} N at 0.30 mm, "
        f"{other[0.40][momentum]:.1f} N at 0.40 mm, a power {slope * dt.THICKNESS / peak:.1f}; "
        f"error {peak - test:+.1f} N for u_val = {uncertainty:.1f} N"
    )
```

| Impact `M*` | 0.30 mm | 0.35 mm, as drawn | 0.40 mm | Test | Error, in `u_val` |
|---|---|---|---|---|---|
| 10.5 | 10.6 N | 14.8 N | 19.8 N | 11.8 N | 1.3 |
| 34 | 24.3 N | 36.3 N | 50.9 N | 28.9 N | 1.0 |
| 103 | 43.9 N | 69.4 N | 102.7 N | 60.2 N | 0.6 |

The stiffness of a rib in bending goes as the cube of its thickness, and so does the force at which
it buckles. The peaks follow a power of 2.2 in the slowest impact to 3 in the fastest.

`u_val` is the validation uncertainty of ASME V&V 20, from the thickness (0.025 mm, **assumed**: the
paper does not say what was printed), the speeds and the numerics (3 % each) and the readings (2 %).
All three errors lie within twice of it. This is a weak statement: with ribs known to 0.025 mm, these
tests could not tell this model from one wrong by a third.

Thinner ribs would close the gap, but nothing says that they were thinner. The one other clue
points the other way: the specimen weighs 24.8 g, a third to a half more than its drawing does.

## 6. What the study says, and what it does not

* **The mechanism holds.** A relaxing solid, ribs that buckle and a striker of finite mass give the
  growth of the peak over a ninefold range of speeds.
* **The level is not explained.** All three errors have the same sign, and the paper's own
  computations are closer to its tests (−7 to +2 %). Their details, the relaxed modulus above all,
  are not all published.
* **The peaks come early**, which a specimen too stiff would explain, and the thickness with it.
* **The impulse is not compared.** That of the fastest test falls short of the momentum that
  the weight brings, and the paper does not say how the end of the contact was read.
* **An estimate needs care with slender ribs.** `drop_estimate` takes a stiffness and answers at once.
  It is 12 % above the full computation in the slowest impact and 91 % in the fastest.

References: X. Zhai, K. Heye-Smith, X. Mao, E. M. Arruda, *Experimental realization of an optimized
visco-elastic auxetic metamaterial for enhanced impact mitigation*, Extreme Mechanics Letters 86,
102492 (2026), [doi:10.1016/j.eml.2026.102492](https://doi.org/10.1016/j.eml.2026.102492);
X. Zhai, X. Mao, E. M. Arruda, International Journal of Solids and Structures 324, 113659 (2026),
[doi:10.1016/j.ijsolstr.2025.113659](https://doi.org/10.1016/j.ijsolstr.2025.113659).
