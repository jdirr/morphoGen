# Case study: thin walls built by laser, sound and cracked

Directed energy deposition builds a part bead on bead: a laser melts the powder that a
nozzle blows into its spot, and the head follows a toolpath, layer after layer. A thin wall
is one bead wide. The European project INTEGRADDE published the walls that its partners
built, with their toolpaths, their process logs and their tomographies (Gonzalez-Val,
Lodeiro and Diez 2021, Zenodo, doi:10.5281/zenodo.5031586, CC BY 4.0). Thirteen of them,
built by AIMEN and scanned by CEA, are the same part in 316L stainless steel, built with a
few settings. Their tomographies show what the record does not mention: six are cracked.
Three pairs share a toolpath, a power and a speed to the last digit, one wall sound and the
other cracked.

This case study reads these walls with morphoGen:

* the cracks of the thirteen walls, measured in their tomographies: how many, how long, how
  they lie against the travel of the laser, how deep they go;
* what they cost in stiffness, along the wall, up it and in shear;
* the walls as built: their thickness and the relief of their faces, and its cost;
* the heat: where the thermocouples of the plate were, found from the first layers, and the
  temperature of the plate during the whole build, calibrated on one coupon and predicted
  for three others;
* the measure of one coupon from its raw scan, from start to end.

`morphogen.validation.ded_coupons` holds the record: the files and their sums, their
readers, and what morphoGen measured in them, shipped with it, so that sections 1 to 6 need
no download. Section 7 fetches the scan and the toolpath of one coupon (0.4 GB). The
snippets follow each other in one session and take about a quarter of an hour, most of it
the stiffness of the cracked walls (section 3). The tests of morphoGen run them on coarser
grids.

## 1. The coupons

The part is a wall 50 mm high closed on itself: an arc of 180° on a radius of 41 mm, 128.8
mm long, closed by a side with a notch, 233.6 mm around. The coupons differ by the power and
the speed of the laser, by the height of the layers, by the travel, reversed from layer to
layer or always the same, and by the places where the layers start, stacked at the middle of
the arc or scattered around the loop:

```python
import numpy as np
from matplotlib.figure import Figure

from morphogen.validation import ded_coupons as dc

for n, c in dc.COUPONS.items():
    print(f"{n:2d}: {c.power:.0f} W{' controlled' if c.controlled else ''}, {c.speed:.0f} mm/s, "
          f"{c.layers} layers of {c.layer:.2f} mm, travel "
          f"{'reversed' if c.alternate else 'the same'}, starts "
          f"{'stacked' if c.stacked else 'scattered'}")  # fmt: skip
# 1: 850 W, 6 mm/s, 72 layers of 0.70 mm, travel reversed, starts stacked
# 2: 650 W controlled, 6 mm/s, 72 layers of 0.70 mm, travel reversed, starts stacked
# 3: 650 W controlled, 10 mm/s, 109 layers of 0.46 mm, travel reversed, starts stacked
# 4: 850 W, 6 mm/s, 72 layers of 0.70 mm, travel reversed, starts scattered
# 5: 650 W, 10 mm/s, 109 layers of 0.46 mm, travel reversed, starts scattered
# 6: 850 W, 6 mm/s, 72 layers of 0.70 mm, travel reversed, starts stacked
# 7: 850 W, 6 mm/s, 72 layers of 0.70 mm, travel reversed, starts stacked
# 8: 650 W, 10 mm/s, 109 layers of 0.46 mm, travel reversed, starts stacked
# 9: 850 W, 6 mm/s, 72 layers of 0.70 mm, travel reversed, starts scattered
# 10: 850 W, 6 mm/s, 72 layers of 0.70 mm, travel reversed, starts scattered
# 11: 650 W, 10 mm/s, 109 layers of 0.46 mm, travel reversed, starts scattered
# 12: 850 W, 6 mm/s, 72 layers of 0.70 mm, travel the same, starts stacked
# 13: 850 W, 6 mm/s, 72 layers of 0.70 mm, travel the same, starts scattered
```

Coupons 2 and 3 had their power driven by a controller; the power given for them is that of
their toolpath. The pairs `dc.TWINS` have the same settings; 1 and 7, 4 and 10, 5 and 11
also have the same file of toolpath but for its header.

## 2. The cracks

The wall of each coupon is straightened along its toolpath, and the grey levels of its
middle 1.2 mm averaged through the thickness: on this sheet, a crack is a dark line a tenth
of a millimetre wide. The lines are found by filters turned to every direction, followed
along their ridge, and kept if they stand out of the noise; the same search for *bright*
lines, which no crack makes, gives the number to expect by chance
(`morphogen.analysis.crack_maps`; section 7 does it again on one coupon). `dc.crack_map`
returns the cracks found on the arc of each coupon, from 2 mm above the foot of the wall to
2.5 mm below its top. The crack density is Budiansky and O'Connell's for cracks through a
sheet, ``ρ = Σ a² / A`` with ``a`` the half-length:

```python
maps = {n: dc.crack_map(n) for n in dc.COUPONS}
for n, m in maps.items():
    false = dc.MEASURED[n]["false"]
    print(f"{n:2d}: {len(m):3d} cracks ({false} bright lines), {100 * m.number_density:.2f} per "
          f"cm², density {m.density:.3f}, median length {np.median(m.lengths):.1f} mm, longest "
          f"{m.lengths.max():.1f}, median opening {1e3 * np.median(m.openings):.0f} µm")  # fmt: skip
# 1:   1 cracks (1 bright lines), 0.02 per cm², density 0.000, median length 2.2 mm, longest 2.2, median opening 6 µm
# 2:  35 cracks (10 bright lines), 0.75 per cm², density 0.009, median length 1.8 mm, longest 6.1, median opening 10 µm
# 3:  23 cracks (48 bright lines), 0.53 per cm², density 0.010, median length 2.3 mm, longest 5.2, median opening 19 µm
# 4:  19 cracks (5 bright lines), 0.37 per cm², density 0.004, median length 1.8 mm, longest 4.2, median opening 7 µm
# 5:  15 cracks (29 bright lines), 0.30 per cm², density 0.003, median length 1.5 mm, longest 3.3, median opening 22 µm
# 6:  27 cracks (3 bright lines), 0.62 per cm², density 0.008, median length 2.0 mm, longest 3.9, median opening 8 µm
# 7: 129 cracks (7 bright lines), 3.06 per cm², density 0.089, median length 2.9 mm, longest 7.5, median opening 36 µm
# 8: 192 cracks (15 bright lines), 4.11 per cm², density 0.076, median length 2.5 mm, longest 5.2, median opening 62 µm
# 9:  10 cracks (8 bright lines), 0.20 per cm², density 0.002, median length 1.7 mm, longest 2.7, median opening 8 µm
# 10: 170 cracks (16 bright lines), 3.56 per cm², density 0.081, median length 2.9 mm, longest 5.8, median opening 37 µm
# 11: 192 cracks (22 bright lines), 3.90 per cm², density 0.067, median length 2.4 mm, longest 6.8, median opening 68 µm
# 12: 159 cracks (24 bright lines), 3.92 per cm², density 0.094, median length 2.9 mm, longest 8.0, median opening 49 µm
# 13: 164 cracks (22 bright lines), 3.53 per cm², density 0.086, median length 2.8 mm, longest 7.7, median opening 44 µm
```

Six coupons hold 129 to 192 cracks, three to four per square centimetre, most of them 2 to 4
mm long, three to eight layers. The seven others hold few lines. In coupons 1, 3, 5 and 9
there are no more, or hardly more, than the bright ones: they are sound as far as this can
tell. Coupons 2, 4 and 6 have some more dark lines than bright ones, perhaps a few short
cracks, at densities at least seven times lower than those of the cracked walls. The maps of
three cracked walls and of their sound twins:

```python
SOUND, CRACKED = "#257de0", "#f47230"
fig = Figure(figsize=(9.6, 7.2), layout="constrained")
axes = fig.subplots(3, 2, sharex=True, sharey=True)
for row, (a, b) in zip(axes, ((1, 7), (4, 10), (5, 11)), strict=True):
    for ax, n in zip(row, (a, b), strict=True):
        m, c = maps[n], dc.COUPONS[n]
        for (s0, z0), (s1, z1) in m.ends:
            ax.plot([s0, s1], [z0, z1], color=CRACKED if c.cracked else SOUND, lw=1.0)
        if c.stacked:
            ax.axvspan(58.6, 70.6, color="0.92", lw=0)
        ax.set(aspect="equal", xlim=(5, 124), ylim=(0, 50))
        ax.set_title(f"coupon {n}: {c.power:.0f} W, {c.speed:.0f} mm/s, starts "
                     f"{'stacked' if c.stacked else 'scattered'}", fontsize=9)  # fmt: skip
        ax.spines[["top", "right"]].set_visible(False)
for ax in axes[-1]:
    ax.set_xlabel("along the toolpath (mm)")
for ax in axes[:, 0]:
    ax.set_ylabel("up the wall (mm)")
fig.savefig("ded_walls_maps.png", dpi=110)
```

![the cracks of three pairs of walls of the same settings, one sound and one cracked](_static/cases/ded_walls_maps.png)

The cracks cover the whole arc. In the band about the middle of the arc where the layers of
1, 7 and 8 all start (grey), the scans show the seam of the starts, which the search leaves
out.

They stand up, across the beads: a solidification front climbs from the layer below and
turns towards the laser that pulls it. Where the travel is reversed from layer to layer, the
lean of one layer undoes that of the next; where it is always the same, it should remain.
The lean of the cracks from the vertical, weighted by their lengths, positive towards the
arc's end:

```python
for n in (7, 8, 10, 11, 12, 13):
    m = maps[n]
    mean = np.average(m.angles, weights=m.lengths)  # from the vertical
    spread = np.sqrt(np.average((m.angles - mean) ** 2, weights=m.lengths))
    print(f"{n:2d}: travel {'reversed' if dc.COUPONS[n].alternate else 'the same'}, "
          f"lean {mean:+.1f}°, spread {spread:.1f}°")  # fmt: skip
# 7: travel reversed, lean -0.6°, spread 10.4°
# 8: travel reversed, lean +0.4°, spread 7.6°
# 10: travel reversed, lean -0.4°, spread 5.3°
# 11: travel reversed, lean +1.2°, spread 6.5°
# 12: travel the same, lean +10.8°, spread 9.2°
# 13: travel the same, lean +8.0°, spread 8.4°
```

In the four walls of reversed travel the mean lean is within 1.3° of the vertical; in the
two of constant travel, 12 and 13, it is 8° and 11°, along the travel. The cracks follow the
direction of the beads: they come from the deposition, not from the handling of the walls.

What made one twin crack and not the other, the record does not say: the settings are the
same, the powder, the substrate and the state of the machine are not documented.

## 3. How deep the cracks go, and what they cost

A tomography averaged through the wall does not say whether a crack crosses it.
`dc.crack_depths` returns the limits of each crack through the thickness, from the metal
missing at each depth along its line:

```python
for n in (7, 8, 10, 11, 12, 13):
    limits, thickness = dc.crack_depths(n)
    deep = np.diff(limits, axis=1)[:, 0] / thickness
    outer = limits[:, 0] <= -thickness / 2 + 0.15
    inner = limits[:, 1] >= thickness / 2 - 0.15
    q = 100 * np.percentile(deep, [25, 50, 75])
    print(f"{n:2d}: wall {thickness:.2f} mm, depth {q[0]:.0f} / {q[1]:.0f} / {q[2]:.0f} % of it "
          f"(quartiles); reach the outer face {100 * outer.mean():.0f} %, the inner "
          f"{100 * inner.mean():.0f} %, both {100 * (outer & inner).mean():.0f} %")  # fmt: skip
# 7: wall 3.07 mm, depth 43 / 54 / 69 % of it (quartiles); reach the outer face 16 %, the inner 16 %, both 5 %
# 8: wall 3.09 mm, depth 46 / 56 / 63 % of it (quartiles); reach the outer face 41 %, the inner 1 %, both 1 %
# 10: wall 2.69 mm, depth 53 / 64 / 79 % of it (quartiles); reach the outer face 45 %, the inner 28 %, both 9 %
# 11: wall 2.99 mm, depth 47 / 60 / 68 % of it (quartiles); reach the outer face 43 %, the inner 1 %, both 1 %
# 12: wall 3.02 mm, depth 44 / 57 / 74 % of it (quartiles); reach the outer face 21 %, the inner 16 %, both 3 %
# 13: wall 3.00 mm, depth 47 / 59 / 74 % of it (quartiles); reach the outer face 23 %, the inner 24 %, both 5 %
```

Half of the cracks go through less than two thirds of the wall. At most one in ten crosses
it, and between a third and three quarters of them reach neither face, where neither an eye
nor a dye would find them.

The stiffness of the walls follows from the maps: `CrackMap.stiffness` computes the periodic
moduli of a sheet with these cracks by the FFT solver, each crack a slot one voxel wide
between its limits, at two voxel sizes and extrapolated to a crack without width. The band
of the starts is cut out (`joined`). A crack closes at its tips as an ellipse does, below
what the voxels of a scan can see: from the profile of the openings, the cracks are 1.24
times as long as they are seen (section 7). The moduli are given for both lengths:

```python
SPACING = 0.3  # mm, the voxels of the finer of the two grids
cost = {}
for n in (7, 8, 10, 11, 12, 13):
    m = dc.crack_map(n, joined=True)
    limits, thickness = dc.crack_depths(n)
    for longer in (1.0, 1.24):
        middle = limits.mean(axis=1, keepdims=True)
        deep = np.clip(middle + longer * (limits - middle), -thickness / 2, thickness / 2)
        cost[n, longer] = m.stretched(longer).stiffness(SPACING, thickness=thickness, depths=deep)
    seen, whole = cost[n, 1.0], cost[n, 1.24]
    print(f"{n:2d}: modulus along the wall {seen['young_along']:.2f} (tips added "
          f"{whole['young_along']:.2f}), up it {seen['young_up']:.2f} ({whole['young_up']:.2f}), "
          f"shear {seen['shear']:.2f} ({whole['shear']:.2f}) of the sound wall")  # fmt: skip
# 7: modulus along the wall 0.81 (tips added 0.65), up it 0.99 (0.99), shear 0.91 (0.83) of the sound wall
# 8: modulus along the wall 0.87 (tips added 0.75), up it 1.00 (1.00), shear 0.93 (0.88) of the sound wall
# 10: modulus along the wall 0.80 (tips added 0.67), up it 1.00 (1.00), shear 0.91 (0.84) of the sound wall
# 11: modulus along the wall 0.85 (tips added 0.76), up it 1.00 (1.00), shear 0.93 (0.88) of the sound wall
# 12: modulus along the wall 0.81 (tips added 0.64), up it 0.99 (0.97), shear 0.91 (0.82) of the sound wall
# 13: modulus along the wall 0.82 (tips added 0.66), up it 0.99 (0.99), shear 0.92 (0.84) of the sound wall
```

A cracked wall loses 13 to 20 % of its stiffness along the travel with the cracks as they
are seen, 24 to 36 % with their tips added, and next to nothing up the wall, to which the
cracks are parallel. The wall thus becomes orthotropic. If all of the cracks went through
the wall, their map would be that of a sheet:

```python
for n in (7, 10):
    m = dc.crack_map(n, joined=True)
    sheet = m.stiffness(SPACING)
    dilute = m.moduli()
    print(f"{n:2d}: cracks through the wall {sheet['young_along']:.2f} along it; "
          f"Kachanov's sum over non-interacting cracks {dilute['young_along']:.2f}")  # fmt: skip
# 7: cracks through the wall 0.59 along it; Kachanov's sum over non-interacting cracks 0.65
# 10: cracks through the wall 0.62 along it; Kachanov's sum over non-interacting cracks 0.66
```

The loss would be about twice as large: it takes the depth of the cracks, not only their
map, to know what they cost. The grid counts for little: with voxels of 0.2 mm, coupon 10
keeps 0.81 of its modulus in place of 0.80; with pixels of 0.1 mm, the moduli of the two
sheets change by less than 0.01.

## 4. The walls as built

The toolpath asks for a wall 2 mm thick. The faces of the scans give what was built: the
median thickness of the thirteen walls, and for four of them the relief of each face, a
random field identified on the scan (its deviation, its lengths along the wall and up it)
and a ripple of the layers (`morphogen.printing.deposited_walls`):

```python
from morphogen.printing.deposited_walls import COUPONS_316L

thick = [m["thickness"] for m in dc.MEASURED.values()]
print(f"thickness {min(thick):.2f} to {max(thick):.2f} mm")
for n, w in COUPONS_316L.items():
    for side, face in (("outer", w.right), ("inner", w.left)):
        print(f"{n:2d} {side}: rms {1e3 * face.rms:.0f} µm, lengths {face.along:.1f} mm along, "
              f"{face.up:.1f} up; ripple {1e3 * face.ripple:.0f} µm, one per "
              f"{w.period} layers of {w.layer:.2f} mm")  # fmt: skip
# thickness 2.65 to 3.09 mm
# 5 outer: rms 59 µm, lengths 1.4 mm along, 2.7 up; ripple 2 µm, one per 2 layers of 0.48 mm
# 5 inner: rms 289 µm, lengths 0.9 mm along, 1.2 up; ripple 7 µm, one per 2 layers of 0.48 mm
# 9 outer: rms 65 µm, lengths 9.3 mm along, 1.1 up; ripple 13 µm, one per 2 layers of 0.69 mm
# 9 inner: rms 176 µm, lengths 1.0 mm along, 0.6 up; ripple 20 µm, one per 2 layers of 0.69 mm
# 10 outer: rms 63 µm, lengths 7.1 mm along, 1.5 up; ripple 10 µm, one per 2 layers of 0.69 mm
# 10 inner: rms 172 µm, lengths 0.9 mm along, 0.8 up; ripple 11 µm, one per 2 layers of 0.69 mm
# 11 outer: rms 64 µm, lengths 2.3 mm along, 8.3 up; ripple 3 µm, one per 2 layers of 0.47 mm
# 11 inner: rms 308 µm, lengths 0.8 mm along, 1.2 up; ripple 0 µm, one per 2 layers of 0.47 mm
```

The walls are 2.7 to 3.1 mm thick, a third to a half more than asked. Their outer face is
the smoother, with streaks along the beads; the inner one is three to five times rougher,
covered with lumps a millimetre wide, as grains of powder that stick to it would leave. In
these four walls, whose travel is reversed from layer to layer, the ripple is slight, and
repeats every *two* layers: once per return trip of the laser.

What this relief costs: a wall drawn after coupon 10, and the thickness of the even plate
that would be as stiff, computed on its voxels and by the closed form of a plate of varying
section:

```python
from morphogen.homogenization import Material, homogenize
from morphogen.homogenization.materials import VOID
from morphogen.printing.deposited_walls import section_moduli

VOXEL = 0.1  # mm
wall = COUPONS_316L[10]
right, left, _ = wall.faces(16.0, 14.0, VOXEL, seed=0)
closed = section_moduli(left - right, 0.5 * (left + right))
image = wall.image(16.0, 14.0, VOXEL, seed=0)
tensor = homogenize(image, {0: VOID, 1: Material(young=1.0, poisson=0.3)}, solver="fft",
                    properties=("stiffness",), tol=1e-4)["stiffness.periodic"]["tensor"]  # fmt: skip
force = image.shape[2] * VOXEL * np.asarray(tensor)[np.ix_([0, 1, 5], [0, 1, 5])]
even = 1.0 / np.linalg.inv(force)[[0, 1], [0, 1]]
print(f"mean thickness {closed['mean']:.3f} mm; as stiff along the wall as an even plate of "
      f"{even[0]:.3f} mm ({closed['tension_along']:.3f} by the closed form), up it "
      f"{even[1]:.3f} ({closed['tension_up']:.3f})")  # fmt: skip
# mean thickness 2.684 mm; as stiff along the wall as an even plate of 2.615 mm (2.645 by the closed form), up it 2.588 (2.639)
```

The relief takes 3 to 4 % off the stiffness of the mean thickness; the closed form, which
takes each line of the wall as a bar, sees half of it. Along the travel, the cracks cost at
least five times more. The thickness counts more than both: a computation on the 2 mm of the
drawing would find a wall a quarter less stiff than the one built, were it sound.

## 5. Where the thermocouples were

Four coupons (4, 5, 10 and 11) have four thermocouples on their plate; the record does not
give their places, nor the size of the plate. Both can be found from the first layers, when
the wall is but a line on the plate: each sensor rises when the laser passes, the later and
the less the farther it lies. `locate_sensors` fits the exact temperature of a plate under a
source that follows the logged path. A sensor inside of the loop reads much as one outside
does: the fit is begun on both sides, then compared on the layer that follows, which it was
not fitted to:

```python
from morphogen.laser.deposition_heat import locate_sensors
from morphogen.laser.heat import ThermalProperties

STEEL = ThermalProperties(conductivity=17.0, density=7800.0, heat_capacity=540.0)
GUESSES = {
    "outside": {1: (-18, 4), 2: (-18, 8), 3: (1, -46), 4: (4, -50)},
    "inside": {1: (-20, -4), 2: (-11, 0), 3: (2, -37), 4: (7, -36)},
}  # mm, in the frame of the machine
RADIUS = 2.7  # mm, that of the source: twice the deviation of its Gaussian
fits, first = {}, {n: dc.first_layers(n) for n in dc.LOGS}
for n, q in first.items():
    c, t = dc.COUPONS[n], q["path"][:, 0]
    end = (2 if c.speed == 6.0 else 3) * dc.period(n)  # the layers fitted
    seen, after = (t > 0) & (t <= end), (t > end) & (t <= end + dc.period(n))
    for side, guess in GUESSES.items():
        fit = locate_sensors(t[seen], q["rises"][:, seen], q["path"],
                             [guess[k] for k in dc.THERMOCOUPLES[n]], radius=RADIUS, speed=c.speed,
                             diffusivity=STEEL.diffusivity, hold=["diffusivity"], thickness=12.0,
                             search=4.0)  # fmt: skip
        miss = fit.predict(t[after], q["path"], RADIUS, speed=c.speed) - q["rises"][:, after]
        fits[n, side] = fit
        print(f"{n:2d} {side:7s}: plate {fit.thickness:.1f} mm thick, absorbed "
              f"{100 * fit.absorptivity(c.power, STEEL.rho_c):.0f} % of the power; the next layer "
              f"predicted to {np.sqrt(np.nanmean(miss**2)):.0f} °C (rms) on a rise of "
              f"{np.nanmean(q['rises'][:, after]):.0f}")  # fmt: skip
# 4 outside: plate 12.1 mm thick, absorbed 50 % of the power; the next layer predicted to 15 °C (rms) on a rise of 83
# 4 inside : plate 1.5 mm thick, absorbed 5 % of the power; the next layer predicted to 16 °C (rms) on a rise of 83
# 5 outside: plate 10.3 mm thick, absorbed 61 % of the power; the next layer predicted to 15 °C (rms) on a rise of 83
# 5 inside : plate 9.8 mm thick, absorbed 61 % of the power; the next layer predicted to 23 °C (rms) on a rise of 83
# 10 outside: plate 12.7 mm thick, absorbed 56 % of the power; the next layer predicted to 24 °C (rms) on a rise of 94
# 10 inside : plate 11.4 mm thick, absorbed 48 % of the power; the next layer predicted to 48 °C (rms) on a rise of 94
# 11 outside: plate 10.5 mm thick, absorbed 62 % of the power; the next layer predicted to 14 °C (rms) on a rise of 92
# 11 inside : plate 10.9 mm thick, absorbed 57 % of the power; the next layer predicted to 21 °C (rms) on a rise of 92
```

The predictions are better from outside of the loop for coupons 5, 10 and 11. For coupon 4
they are alike, but the fit begun inside needs a plate 1.5 mm thick that takes 5 % of the
power. Begun outside, the four separate fits agree on a plate 10 to 13 mm thick that takes
50 to 62 % of it. The sensors stood outside of the loop:

```python
for n in dc.LOGS:
    fit = fits[n, "outside"]
    away = fit.distances(first[n]["path"][:, 1:3])
    print(f"{n:2d}: " + ", ".join(f"T{k} ({x:.0f}, {y:.0f}) {d:.0f} mm from the path"
          for k, (x, y), d in zip(dc.THERMOCOUPLES[n], fit.positions, away, strict=True)))  # fmt: skip
fig = Figure(figsize=(9.6, 4.6), layout="constrained")
(plan, plot) = fig.subplots(1, 2, width_ratios=(1, 1.25))
loop = first[10]["path"][first[10]["path"][:, 0] < 38.8]
plan.plot(*loop[:, 1:3].T, color="0.7", lw=4, solid_joinstyle="round")
for marker, n in zip("osD^", dc.LOGS, strict=True):
    plan.plot(*fits[n, "outside"].positions.T, marker, ms=7, mfc="none", mec="0.2",
              label=f"coupon {n}")  # fmt: skip
plan.set(aspect="equal", xlabel="x (mm)", ylabel="y (mm)")
plan.set_title("the path and the sensors found", fontsize=10)
plan.legend(fontsize=8, frameon=False, loc="center", bbox_to_anchor=(0.5, 0.4))
q, c, fit = first[11], dc.COUPONS[11], fits[11, "outside"]
t = q["path"][:, 0]
model = fit.predict(t, q["path"], RADIUS, speed=c.speed)
for k, colour in ((0, SOUND), (2, CRACKED)):
    plot.plot(t, q["rises"][k], ".", color=colour, ms=4, label=f"T{k + 1} read")
    plot.plot(t, model[k], color=colour, lw=1.5, label=f"T{k + 1} computed")
plot.axvline(3 * dc.period(11), color="0.4", lw=0.8, ls="--")
plot.annotate("fitted | predicted", (3 * dc.period(11), 0.97), xycoords=("data", "axes fraction"),
              ha="center", va="top", fontsize=8, backgroundcolor="w")  # fmt: skip
plot.set(xlabel="time (s)", ylabel="rise of the plate (°C)", ylim=(0, 380))
plot.set_title("coupon 11, its first five layers", fontsize=10)
plot.legend(fontsize=8, frameon=False)
for ax in (plan, plot):
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig("ded_walls_sensors.png", dpi=110)
# 4: T1 (-17, 5) 5 mm from the path, T2 (-15, 7) 7 mm from the path, T3 (1, -49) 8 mm from the path, T4 (2, -49) 8 mm from the path
# 5: T2 (-18, 5) 5 mm from the path, T3 (2, -44) 4 mm from the path, T4 (15, -47) 8 mm from the path
# 10: T1 (-16, 2) 3 mm from the path, T2 (-16, 5) 6 mm from the path, T3 (0, -45) 4 mm from the path, T4 (6, -49) 8 mm from the path
# 11: T1 (-17, 4) 4 mm from the path, T2 (-17, 6) 6 mm from the path, T3 (1, -44) 3 mm from the path, T4 (16, -46) 8 mm from the path
```

![the places of the thermocouples found about the path, and two of them read and computed](_static/cases/ded_walls_sensors.png)

The sensors make two pairs at the same two places on the four plates, by the edge of the
notch and by the middle of the arc, 3 to 8 mm away from the path. The record gives nothing
to check these places against. On readings made up with noise, flashes and gaps, the fit
finds the places within 0.3 mm (the tests of morphoGen); here, where the plate is not
infinite nor its properties constant, the scatter between the coupons gives the order of the
error, if the sensors were at the same places: up to 3 mm for T1 and T2, 5 mm for T3, whose
readings flash on coupon 4. T4 is found at three different places along the arc, 8 mm from
the path each time.

## 6. The plate during the build

As the wall grows, the laser goes away from the plate: the thermocouples peak in the first
ten minutes, then come down by 50 to 80 °C while the power stays the same. `grow_wall`
computes the wall averaged along its length, layer after layer, on a plate taken at one
temperature: the heat goes down the wall, is kept by the metal added, and leaves by the
faces. Two values of the plate are not known, its heat capacity and its loss to the machine.
They are fitted on coupon 4, and used unchanged for the three others, whose power, speed,
layers and thickness are their own and whose absorbed power is that of their first layers
(section 5):

```python
from scipy.optimize import least_squares

from morphogen.laser.deposition_heat import BasePlate, foot_resistance, grow_wall

WALL = ThermalProperties(conductivity=24.0, density=7800.0, heat_capacity=560.0,
                         convection=10.0, emissivity=0.1)  # fmt: skip
FAR = {n: [k for k, d in enumerate(fits[n, "outside"].distances(first[n]["path"][:, 1:3]))
           if d > 4.5] for n in dc.LOGS}  # the sensors away from the path  # fmt: skip


def plate(n, capacity, loss):
    """The temperature of the plate of a coupon at the end of each layer."""
    c, (ends, read) = dc.COUPONS[n], dc.plate_temperatures(n)
    taken = c.power * fits[n, "outside"].absorptivity(c.power, STEEL.rho_c)
    foot = foot_resistance(6.0, 233.6, 12.0, STEEL.conductivity)
    wall = grow_wall(taken, 233.6, dc.MEASURED[n]["thickness"], c.layer, c.layers, dc.period(n),
                     WALL, heating=233.6 / c.speed, plate=BasePlate(capacity, loss, foot),
                     ambient=np.nanmean(read[:, 0]), times=ends[1:])  # fmt: skip
    return ends[1:], np.nanmean(read[FAR[n]][:, 1:], axis=0), wall


def miss(q):
    _, read, wall = plate(4, *np.exp(q))
    return (wall.plate - read)[3:]


capacity, loss = np.exp(least_squares(miss, np.log([400.0, 2.5]), diff_step=0.02).x)
print(f"the plate: {capacity:.0f} J/K, {loss:.1f} W/K, fitted on coupon 4")
fig = Figure(figsize=(9.6, 3.2), layout="constrained")
for ax, n in zip(fig.subplots(1, 4, sharey=True), dc.LOGS, strict=True):
    t, read, wall = plate(n, capacity, loss)
    gap = (wall.plate - read)[3:]
    print(f"{n:2d}: rms {np.sqrt(np.mean(gap**2)):.0f} °C, mean {gap.mean():+.0f}; at the end the "
          f"top of the wall at {wall.top[-1]:.0f} °C, {wall.down[-1]:.0f} W into the plate, "
          f"{wall.down.max():.0f} at most")  # fmt: skip
    ax.plot(t / 60, read, color="0.55", lw=3, label="read")
    ax.plot(t / 60, wall.plate, color=SOUND, lw=1.5, label="computed")
    ax.set_title(f"coupon {n}, {'fitted' if n == 4 else 'predicted'}", fontsize=10)
    ax.set_xlabel("time (min)")
    ax.spines[["top", "right"]].set_visible(False)
    if n == 4:
        ax.set(ylabel="plate (°C)", ylim=(0, 205))
        ax.legend(fontsize=8, frameon=False)
fig.savefig("ded_walls_plate.png", dpi=110)
# the plate: 435 J/K, 3.0 W/K, fitted on coupon 4
# 4: rms 3 °C, mean -0; at the end the top of the wall at 907 °C, 205 W into the plate, 410 at most
# 5: rms 7 °C, mean -6; at the end the top of the wall at 784 °C, 199 W into the plate, 373 at most
# 10: rms 7 °C, mean -4; at the end the top of the wall at 996 °C, 217 W into the plate, 454 at most
# 11: rms 24 °C, mean -22; at the end the top of the wall at 801 °C, 199 W into the plate, 377 at most
```

![the temperature of the plates of four coupons during their builds, read and computed](_static/cases/ded_walls_plate.png)

Coupons 5 and 10 are predicted within 7 °C over 45 minutes, the rise, the maximum and the
slow cooling. Coupon 11 is computed 22 °C too cold, 40 °C at the maximum: its plate took
more heat than that of coupon 5, built with the same settings and in the same time, and
nothing in the record says why. The cooling is that of a longer and longer way down the
wall: half of the heat that entered the plate at first still does at the end, the rest
leaves by the faces of the wall and stays in its metal.

The two values of the plate are effective ones, and the conductivity and the emissivity of
the wall were chosen, not fitted. A wall that conducts more and radiates more gives the same
plate: with 18 W/(m K) and an emissivity of 0.05, or 30 and 0.3, the plate fitted again on
coupon 4 predicts the others as well, within 2 °C. The top of the wall at the end does not
come out the same: 800 to 1000 °C here, 960 to 1230 and 620 to 770 with these. No sensor
measured it: the thermocouples of the plate do not tell the temperature of the wall.

## 7. One coupon from its scan

What sections 2 and 3 used is shipped; this is how it was made. `dc.fetch` reads the
toolpath and the scan of a coupon out of the archive of the record (11.9 GB) by range
requests. `dc.wall` lays the toolpath on the scan, then samples the wall along it, across it
and up; `dc.cracks` finds the lines of the sheet of its middle, and `dc.depths` follows them
through the thickness:

```python
from morphogen.analysis.crack_maps import CrackMap, opening_profile

DATA = "ded_coupons"  # the folder of the data, fetched once
COUPON = 10
dc.fetch(DATA, COUPON)
straight, lie = dc.wall(DATA, COUPON)
found, false = dc.cracks(straight, COUPON)
limits, thickness = dc.depths(straight, COUPON, found)
print(f"the path lies {lie.rms:.2f} mm from the middle of the wall (rms); the wall is "
      f"{thickness:.2f} mm thick; {len(found)} cracks, {len(false)} bright lines")  # fmt: skip
same = np.abs(found.ends - maps[COUPON].ends).max() if len(found) == len(maps[COUPON]) else np.inf
print(f"the map shipped, within {same:.2f} mm")
# the path lies 0.17 mm from the middle of the wall (rms); the wall is 2.69 mm thick; 170 cracks, 16 bright lines
# the map shipped, within 0.00 mm
```

The cracks of its sheet, and their openings along their lengths, averaged over all of them:

```python
grey, spacing, origin, skip = dc.sheet(straight, COUPON)
at = np.array([0.0, 0.25, 0.5, 0.75, 0.9])  # from the middle of a crack to its end
here = CrackMap(found.ends - np.asarray(origin), found.area, found.size, found.openings,
                found.contrast, found.noise)  # fmt: skip
_, profile = opening_profile(grey, spacing, here, positions=at)
print("opening over its mean:", " ".join(f"{v:.2f}" for v in profile))
fig = Figure(figsize=(9.6, 6.9), layout="constrained")
axes = fig.subplots(2, 1, sharex=True)
low, high = np.nanpercentile(grey, [0.5, 99.5])
box = (origin[0], origin[0] + grey.shape[0] * spacing[0], origin[1],
       origin[1] + grey.shape[1] * spacing[1])  # fmt: skip
for ax in axes:
    ax.imshow(grey.T, origin="lower", cmap="Greys_r", vmin=low, vmax=high, extent=box)
    ax.set_ylabel("up the wall (mm)")
for (s0, z0), (s1, z1) in found.ends:
    axes[1].plot([s0, s1], [z0, z1], color=CRACKED, lw=1.2)
axes[0].set_title(f"coupon {COUPON}: the middle of its wall, straightened", fontsize=10)
axes[1].set_title("the cracks found", fontsize=10)
axes[1].set_xlabel("along the toolpath (mm)")
fig.savefig("ded_walls_sheet.png", dpi=90)
# opening over its mean: 1.10 1.08 1.01 0.87 0.74
```

![the middle of a cracked wall straightened out of its tomography, and the cracks found in it](_static/cases/ded_walls_sheet.png)

The openings do not fall at once at the ends of the lines: they are rounded, as those of an
ellipse are, and unlike those of a slot of even width. A crack that closes as an ellipse is
found 1.24 times shorter than it is: the filter follows it to half of its response, which it
reaches before its tips. The true lengths lie between the two that section 3 computes,
nearer to the second if the cracks close as those of a loaded elastic solid do.

## 8. What it says, and what it does not

* **Six of thirteen walls are cracked**, a fact the record does not state, and settings
  alone do not decide it: three of them have a sound twin.
* **Most cracks are inside.** One in ten at most crosses the wall; a third to three quarters
  touch no face.
* **They cost stiffness in one direction**: a seventh to a fifth of the modulus along the
  travel as they are seen, a quarter to a third with their tips, and none up the wall.
* **The relief costs a few per cent**, and the walls are a third to a half thicker than
  their design.
* **The process logs are enough** to find where the thermocouples probably were, and one
  coupon calibrates the plate of two others within 7 °C, of the last with 22 °C missing.

Nothing here is compared with a mechanical test: the record has none. The voxels are 0.1 mm
wide, as wide as the cracks: an opening is the metal missing on a line, not a width seen,
and cracks thinner or shorter than a millimetre and a half are missed. The inner faces were
only seen by the tomography. The stiffness takes the cracks open, without friction; under
compression they close, and the loss along the wall vanishes in part. The plate at one
temperature in section 6 is an effective value of a plate whose size is not documented.

## References

* C. Gonzalez-Val, B. Lodeiro, M. Diez (2021), *Metal Additive Manufacturing Open
  Repository*, version 2.0, Zenodo,
  [doi:10.5281/zenodo.5031586](https://doi.org/10.5281/zenodo.5031586), CC BY 4.0.
* B. Budiansky, R.J. O'Connell (1976), Elastic moduli of a cracked solid, *Int. J. Solids
  Struct.* 12, 81–97.
* M. Kachanov (1992), Effective elastic properties of cracked solids: critical review of
  some basic concepts, *Appl. Mech. Rev.* 45, 304–335.
* D. Rosenthal (1946), The theory of moving sources of heat and its application to metal
  treatments, *Trans. ASME* 68, 849–866.
