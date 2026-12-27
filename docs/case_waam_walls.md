# Case study: twelve steel walls welded bead by bead, their heat, hardness and shape

A wall built by an arc and a wire is heated again by every bead laid on it, so its foot and
its top do not have the same history, nor the same hardness. This case study computes both,
the temperatures by the finite volumes of `morphogen.laser.GrowingPart` and the hardness by
the metallurgy of `morphogen.laser.MulticycleSteel`, and asks of each the question that
matters before it is used: *calibrated on one wall, does it predict the others?* For the
temperatures, yes, with one exception. For the hardness, no: the published laws alone are
far off, and with one number fitted they do no better than copying the hardness measured on
another wall. A last section measures the shape of the walls on their scans.

The walls are those of the *Wire-arc Additive Manufacturing Open Repository* (AIMEN,
Fraunhofer SCAI and EBAMS; [Zenodo 17608626](https://doi.org/10.5281/zenodo.17608626), CC BY
4.0): six of ER70S-6 (`M1`) and six of ER110S-G (`M2`), one bead per layer, 185 mm long on
plates of 250 × 150 × 12 mm, with a dwell of 0, 30, 60, 90, 120 or 240 s between the layers.
Three thermocouples follow the plate, `T1` under the wall and `T2` and `T3` on either side of
it. `morphogen.validation.waam_walls` ships the layers, the temperatures every 20 s, the
indents and the measures of the scans; `fetch` and `prepare` make these files again from the
raw ones.

The snippets follow each other in one session and take about ten minutes.

## 1. The walls

```python
import numpy as np
from matplotlib.figure import Figure

from morphogen.validation import waam_walls as ww

walls = ww.waam_walls()
for name, wall in walls.items():
    last = wall.interpass[-1, wall.used].mean()
    print(f"{name:7s}{len(wall.starts)} layers of {wall.layer_height:.2f} mm, "
          f"{wall.width:.1f} mm wide, {np.mean(wall.powers):.0f} W, "
          f"{last:3.0f} °C at the last layer")  # fmt: skip
# M1_0   32 layers of 1.24 mm, 6.6 mm wide, 1930 W, 269 °C at the last layer
# M1_30  32 layers of 1.49 mm, 5.5 mm wide, 1904 W, 184 °C at the last layer
# M1_60  32 layers of 1.53 mm, 5.4 mm wide, 1894 W, 152 °C at the last layer
# M1_90  32 layers of 1.54 mm, 5.3 mm wide, 1895 W, 124 °C at the last layer
# M1_120 32 layers of 1.56 mm, 5.3 mm wide, 1894 W, 106 °C at the last layer
# M1_240 32 layers of 1.58 mm, 5.2 mm wide, 1896 W,  66 °C at the last layer
# M2_0   27 layers of 1.43 mm, 5.8 mm wide, 1934 W, 281 °C at the last layer
# M2_30  27 layers of 1.66 mm, 5.0 mm wide, 1920 W, 174 °C at the last layer
# M2_60  27 layers of 1.72 mm, 4.8 mm wide, 2006 W, 161 °C at the last layer
# M2_90  27 layers of 1.70 mm, 4.8 mm wide, 1930 W, 123 °C at the last layer
# M2_120 27 layers of 1.72 mm, 4.8 mm wide, 1930 W,  99 °C at the last layer
# M2_240 27 layers of 1.74 mm, 4.7 mm wide, 1956 W,  71 °C at the last layer
```

The arc's power is nearly the same in all; what the dwell changes is the temperature that each bead
finds, and with it the shape of the wall, 6.6 mm wide without a dwell and 5.2 mm with 240 s.
One thermocouple is left out, `T1` of the 60 s wall, which reads some 70 K below the two
others on that wall alone.

## 2. The temperatures

Two numbers of the model are not in the record: the share of the arc's power that enters the
metal, and the exchange of the plate with its support. The film of the bare faces
(8 W m⁻² K⁻¹) and their emissivity (0.7) are given. `calibrate` fits the two on the
thermocouples of one wall. The walls of ER110S-G, but one, stop their log with their last
layer; without the cooling that follows, the two numbers cannot be told apart, and `calibrate`
refuses them. We calibrate on the 60 s wall of ER70S-6, as an earlier simulation of these
walls did (Chandrasekhar & Barati Farimani 2026), and predict the eleven others:

```python
CALIBRATED = "M1_60"
efficiency, support = ww.calibrate(walls[CALIBRATED])
print(f"efficiency {efficiency:.2f}, support {support:.0f} W/m²K")
results = {name: wall.compute(efficiency, support) for name, wall in walls.items()}
errors = {name: ww.thermal_errors(walls[name], r) for name, r in results.items()}
for name, e in errors.items():
    print(f"{name:7s}between the layers {e['interpass']:4.1f} K "
          f"(mean error {e['bias']:+5.1f} K), last layer {e['last']:+5.1f} K")  # fmt: skip
# efficiency 0.72, support 23 W/m²K
# M1_0   between the layers 47.9 K (mean error  +9.3 K), last layer +35.4 K
# M1_30  between the layers  9.4 K (mean error  +7.0 K), last layer +18.5 K
# M1_60  between the layers  8.1 K (mean error  +6.5 K), last layer +10.3 K
# M1_90  between the layers 10.0 K (mean error +10.0 K), last layer  +8.0 K
# M1_120 between the layers  3.7 K (mean error  +2.4 K), last layer  -0.7 K
# M1_240 between the layers  4.4 K (mean error  +0.2 K), last layer  -3.7 K
# M2_0   between the layers 47.5 K (mean error -47.5 K), last layer -14.8 K
# M2_30  between the layers 15.3 K (mean error  +1.7 K), last layer +19.4 K
# M2_60  between the layers  4.0 K (mean error  -3.7 K), last layer  -2.2 K
# M2_90  between the layers  4.7 K (mean error  -0.7 K), last layer  +2.4 K
# M2_120 between the layers  8.8 K (mean error  +4.2 K), last layer  +4.9 K
# M2_240 between the layers  6.8 K (mean error  -6.8 K), last layer  -9.4 K
```

```python
BLUES = ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0a2c5c")
fig = Figure(figsize=(9.6, 4.2), layout="constrained")
for ax, steel in zip(fig.subplots(1, 2, sharey=True), ("M1", "M2"), strict=True):
    for colour, name in zip(BLUES, (n for n in walls if n.startswith(steel)), strict=True):
        wall, layer = walls[name], np.arange(len(walls[name].starts)) + 1
        ax.plot(layer, results[name].interpass[:, wall.used].mean(axis=1), color=colour, lw=2)
        measured = wall.interpass[:, wall.used].mean(axis=1)
        ax.plot(layer, measured, "o", color=colour, ms=4, mec="white", mew=0.5)
        ax.annotate(f"{wall.dwell:.0f} s", (layer[-1], measured[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8)  # fmt: skip
    ax.set(title={"M1": "ER70S-6 (M1)", "M2": "ER110S-G (M2)"}[steel], xlabel="layer")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.92")
    ax.margins(x=0.08)
fig.axes[0].set_ylabel("temperature of the plate as the layer starts (°C)")
fig.axes[0].plot([], [], "o", color="0.4", ms=4, label="measured")
fig.axes[0].plot([], [], color="0.4", lw=2, label=f"computed, calibrated on {CALIBRATED}")
fig.axes[0].legend(frameon=False, loc="upper left", fontsize=8)
fig.savefig("waam_walls_interpass.png", dpi=150)
```

![the temperature of the plates as each layer starts, measured and computed, for twelve walls](_static/cases/waam_walls_interpass.png)

With a dwell, the nine walls that the model had not seen are predicted within 4 to 15 K, for
rises of 50 to 170 K, the other steel as well as this one. The two walls without a dwell are
not: 48 K off. Their plates warm faster than the model allows from the first layers on, and
no choice of the two numbers mends it:

```python
from morphogen.laser.deposition import CARBON_STEEL

for name in ("M1_0", "M2_0"):
    wall = walls[name]
    insulated = CARBON_STEEL.with_(emissivity=0.0)
    all_in = wall.compute(1.0, 0.0, convection=0.0, properties=insulated)
    measured, most = (v[2].round().astype(int) for v in (wall.interpass, all_in.interpass))
    print(f"{name}: the third layer starts at {measured} °C, "
          f"and with all the power and no loss at {most} °C")  # fmt: skip
# M1_0: the third layer starts at [ 86 190 179] °C, and with all the power and no loss at [178 165 165] °C
# M2_0: the third layer starts at [168 153 154] °C, and with all the power and no loss at [151 134 134] °C
```

Even with the whole electrical power in the metal and no loss at all, the plate of `M2_0`
could not be as warm as its thermocouples say after two layers. The logged power, the place
of the thermocouples or their contact must differ from the record there; the data do not say
which. The later layers, where losses rule, come back within 15 to 35 K.

Is the 60 s wall a lucky choice? The same exercise from every wall that can be calibrated:

```python
others = {name: wall for name, wall in walls.items() if wall.dwell > 0}
for name in ("M1_0", "M1_30", "M1_90", "M1_120", "M1_240", "M2_60"):
    p = ww.calibrate(walls[name])
    e = [ww.thermal_errors(w, w.compute(*p))["interpass"] for n, w in others.items() if n != name]
    print(f"on {name:7s}efficiency {p[0]:.2f}, support {p[1]:2.0f} W/m²K: "
          f"the others with a dwell within {min(e):.0f} to {max(e):.0f} K")  # fmt: skip
# on M1_0   efficiency 0.72, support 36 W/m²K: the others with a dwell within 6 to 17 K
# on M1_30  efficiency 0.69, support 21 W/m²K: the others with a dwell within 3 to 15 K
# on M1_90  efficiency 0.71, support 23 W/m²K: the others with a dwell within 3 to 15 K
# on M1_120 efficiency 0.69, support 17 W/m²K: the others with a dwell within 4 to 17 K
# on M1_240 efficiency 0.78, support 23 W/m²K: the others with a dwell within 4 to 19 K
# on M2_60  efficiency 0.74, support 19 W/m²K: the others with a dwell within 3 to 18 K
```

The efficiency comes out between 0.69 and 0.78 whichever wall is used, and the errors stay
of the same size.

## 3. The hardness, by published laws alone

The six walls of ER70S-6 were cut 20 mm from one end and indented along two lines. Their feet
are hard, 249 to 296 HV at the most, and their bodies soft, near 175 HV, whatever the dwell.
`section_history` follows the metal of that section, and `MulticycleSteel` its phases:
austenite again above `Ac1`, the growth of its grains, then ferrite, pearlite, bainite or
martensite as it cools ([theory notes](theory.md) §366). Every law is a published one, and the
model had been checked on the hardness of another steel, EN3B, cooled at 0.1 to 50 K/s: 14 HV
off in the root mean square.

```python
steels = {name: wall for name, wall in walls.items() if len(wall.hardness)}
histories = {n: ww.section_history(w, efficiency, support) for n, w in steels.items()}
free = {n: ww.hardness_profile(w, histories[n]) for n, w in steels.items()}
for name, wall in steels.items():
    rms, bias = ww.hardness_error(wall, *free[name][:2])
    mean = wall.hardness[wall.heights > 0].mean()
    flat = ww.hardness_error(wall, [0, 60], [mean, mean])[0]
    print(f"{name:7s}{rms:3.0f} HV off, {bias:+3.0f} HV in the mean "
          f"(the scatter of the indents about their own mean: {flat:.0f} HV)")  # fmt: skip
# M1_0    49 HV off, +27 HV in the mean (the scatter of the indents about their own mean: 25 HV)
# M1_30   62 HV off, +49 HV in the mean (the scatter of the indents about their own mean: 23 HV)
# M1_60   69 HV off, +54 HV in the mean (the scatter of the indents about their own mean: 35 HV)
# M1_90   70 HV off, +58 HV in the mean (the scatter of the indents about their own mean: 31 HV)
# M1_120  74 HV off, +59 HV in the mean (the scatter of the indents about their own mean: 36 HV)
# M1_240  58 HV off, +45 HV in the mean (the scatter of the indents about their own mean: 30 HV)
```

This fails: the computed profiles are farther from the indents than a constant would be. The
phases say why. The laboratory's report on the etched sections (`Micros` in the record)
describes bainite inside columnar grains lined with ferrite at the foot, small equiaxed grains
of ferrite and very fine pearlite at mid-height, and ferrite with what may be bainite at the
top:

```python
def phases(profiles):
    """Shares of ferrite with pearlite, and of bainite, at the foot and at mid-height."""
    for name, (heights, _, parts) in profiles.items():
        soft, top = parts["ferrite"] + parts["pearlite"], steels[name].height
        foot, middle = heights < 4.0, np.abs(heights - 0.5 * top) < 0.1 * top
        print(f"{name:7s}foot: ferrite and pearlite {soft[foot].mean():.2f}, "
              f"bainite {parts['bainite'][foot].mean():.2f}; mid-height: "
              f"{soft[middle].mean():.2f}, {parts['bainite'][middle].mean():.2f}")  # fmt: skip


phases(free)
# M1_0   foot: ferrite and pearlite 0.05, bainite 0.36; mid-height: 0.77, 0.22
# M1_30  foot: ferrite and pearlite 0.02, bainite 0.20; mid-height: 0.37, 0.61
# M1_60  foot: ferrite and pearlite 0.04, bainite 0.28; mid-height: 0.29, 0.67
# M1_90  foot: ferrite and pearlite 0.04, bainite 0.27; mid-height: 0.25, 0.71
# M1_120 foot: ferrite and pearlite 0.04, bainite 0.28; mid-height: 0.24, 0.73
# M1_240 foot: ferrite and pearlite 0.04, bainite 0.28; mid-height: 0.22, 0.78
```

The foot is computed as martensite and bainite, too hard a mixture, and the middle of the five
walls with a dwell as bainite for the most part, where there is hardly any.

## 4. One number fitted, and what it is worth

The hardness of the body turns on the size of the austenite grains when it cools: large
grains delay the ferrite and leave the metal to the bainite. `grain` replaces their computed
growth by one size, fitted on one wall. The fair question is again what it predicts on the
others, and the fair rival is not a constant but a copy: the profile *measured* on the
calibrated wall, taken as it is for the others.

```python
GRAINS = (4, 6, 8, 10, 12, 14, 16, 20, 30)  # µm
fitted = {(n, g): ww.hardness_profile(w, histories[n], grain=g)
          for n, w in steels.items() for g in GRAINS}  # fmt: skip


def errors_of(even):
    """The errors of the profiles, as computed or evened out over each layer."""
    out = {}
    for (n, g), (heights, hardness, _) in fitted.items():
        profile = ww.layer_mean(steels[n], heights, hardness) if even else (heights, hardness)
        out[n, g] = ww.hardness_error(steels[n], *profile)[0]
    return out


rms, rms_even = errors_of(False), errors_of(True)
for name, wall in steels.items():
    unseen, line = [n for n in steels if n != name], f"on {name:7s}"
    for label, table in (("model", rms), ("over each layer", rms_even)):
        grain = min(GRAINS, key=lambda g: table[name, g])
        values = [table[n, grain] for n in unseen]
        line += f"{label} ({grain} µm) {np.mean(values):.0f} HV off, "
    copy = [ww.hardness_error(steels[n], *ww.transferred_profile(wall))[0] for n in unseen]
    print(line + f"copy {np.mean(copy):.0f} ({min(copy):.0f} to {max(copy):.0f})")
# on M1_0   model (6 µm) 25 HV off, over each layer (6 µm) 23 HV off, copy 23 (18 to 26)
# on M1_30  model (6 µm) 24 HV off, over each layer (8 µm) 19 HV off, copy 16 (11 to 21)
# on M1_60  model (10 µm) 20 HV off, over each layer (10 µm) 18 HV off, copy 15 (8 to 27)
# on M1_90  model (10 µm) 21 HV off, over each layer (10 µm) 19 HV off, copy 14 (9 to 24)
# on M1_120 model (10 µm) 20 HV off, over each layer (10 µm) 17 HV off, copy 14 (9 to 26)
# on M1_240 model (10 µm) 21 HV off, over each layer (10 µm) 19 HV off, copy 17 (12 to 27)
```

The computed hardness swings by some 40 HV from one part of each layer to the other, and the
heights of the indents, known to 0.3 mm, do not say where in a layer they lie. The model is
therefore judged twice: as computed, and evened out over each layer (`layer_mean`), which is
the kinder of the two.

```python
GRAIN = min(GRAINS, key=lambda g: rms[CALIBRATED, g])
fig = Figure(figsize=(9.6, 6.0), layout="constrained")
for ax, (name, wall) in zip(fig.subplots(2, 3, sharex=True, sharey=True).flat, steels.items()):
    up = wall.heights > 0
    for profile, colour, label in (
        (free[name], "#f47230", "published laws alone"),
        (fitted[name, GRAIN], "#257de0", f"grains of {GRAIN} µm, fitted on {CALIBRATED}"),
    ):
        ax.plot(*profile[:2], color=colour, lw=0.8, alpha=0.35)
        ax.plot(*ww.layer_mean(wall, *profile[:2]), color=colour, lw=2, label=label)
    if name != CALIBRATED:
        ax.plot(*ww.transferred_profile(steels[CALIBRATED]), color="#00b894", lw=2, ls="--",
                label=f"indents of {CALIBRATED}, copied")  # fmt: skip
    ax.plot(wall.heights[up], wall.hardness[up], "o", color="0.3", ms=4, mec="white", mew=0.5,
            label="indents")  # fmt: skip
    ax.set_title(f"dwell of {wall.dwell:.0f} s")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.92")
fig.supxlabel("height above the plate (mm)")
fig.supylabel("hardness (HV0.3)")
handles, labels = fig.axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside upper center", ncols=4, frameon=False, fontsize=9)
fig.savefig("waam_walls_hardness.png", dpi=150)
```

![the hardness of six walls against the height: indents, published laws, one fitted grain, and the profile of another wall](_static/cases/waam_walls_hardness.png)

Thin lines: the profiles as computed; thick ones: evened out over each layer.

One fitted size brings the error down 2.2 to 4.5 times, below the scatter of the indents on
five walls of the six. It gives the soft body and the hard foot, and, though only the hardness
was fitted, the phases that the report describes:

```python
phases({name: fitted[name, GRAIN] for name in steels})
# M1_0   foot: ferrite and pearlite 0.19, bainite 0.58; mid-height: 0.91, 0.08
# M1_30  foot: ferrite and pearlite 0.14, bainite 0.55; mid-height: 0.86, 0.12
# M1_60  foot: ferrite and pearlite 0.19, bainite 0.53; mid-height: 0.89, 0.07
# M1_90  foot: ferrite and pearlite 0.17, bainite 0.55; mid-height: 0.89, 0.07
# M1_120 foot: ferrite and pearlite 0.18, bainite 0.52; mid-height: 0.87, 0.09
# M1_240 foot: ferrite and pearlite 0.19, bainite 0.53; mid-height: 0.83, 0.17
```

But the copy, which knows nothing of welding, does better: 14 to 17 HV off from the walls with a
dwell, against 20 to 24 for the model, or 17 to 19 evened out over each layer. Only from the
wall without a dwell are the two level, at 23 HV. On these walls the metallurgical model has not
earned its use as a predictor. The profiles simply do not depend much on the dwell, and a model
has to beat that.

Three more reasons for care:

* the fitted size, 6 to 10 µm, is not a measured grain. It stands for whatever the model lacks
  at the second and third heatings of each layer: the growth law is an isothermal one, which
  its authors say overestimates short holds, the bainite is not tempered, and the columnar
  grains of the solidification are left out. Hotter reheating alone is not the answer:
  raising every temperature by 10 or 20 % left the published laws 46 to 78 HV off on the
  three walls tried (30, 120 and 240 s);
* the heights of the indents were read off photographs, to about 0.3 mm, which matters in the
  first millimetres, where the hardness falls by 100 HV;
* there is one section per wall, one steel and one arc power. A change of the wire or of the
  power, where a copy has nothing to say, is where such a model could earn its place; these
  data cannot test it.

## 5. The shape of the walls

The walls were scanned once out of their clamps. `morphogen.analysis.walls.measure_wall` finds
the two faces of a scan and measures them ([theory notes](theory.md) §367); the twelve scans
take 1 GB, so their measures are shipped, and `measure_scan` makes them again:

```python
shapes = ww.wall_shapes()
for name, wall in walls.items():
    s = shapes[name]
    metal = s["volume"] / (s["height"] - 3.0) / s["length"] * wall.layer_height / ww.SECTION
    print(f"{name:6s} {s['thickness']:.2f} mm thick, {s['foot']:.1f} at the foot and "
          f"{s['top']:.1f} at the top; {100 * metal:3.0f} % of the wire; waves of "
          f"{s['waviness']:.2f} mm; a plate of {s['machined']:.1f} mm "
          f"({100 * s['share']:.0f} %)")  # fmt: skip
# M1_0   6.86 mm thick, 5.4 at the foot and 8.0 at the top; 103 % of the wire; waves of 0.58 mm; a plate of 3.8 mm (55 %)
# M1_30  5.45 mm thick, 5.0 at the foot and 5.8 at the top;  99 % of the wire; waves of 0.37 mm; a plate of 3.5 mm (64 %)
# M1_60  5.18 mm thick, 5.0 at the foot and 5.4 at the top;  96 % of the wire; waves of 0.34 mm; a plate of 3.4 mm (66 %)
# M1_90  5.06 mm thick, 4.9 at the foot and 5.3 at the top;  94 % of the wire; waves of 0.32 mm; a plate of 3.3 mm (65 %)
# M1_120 4.95 mm thick, 4.9 at the foot and 5.1 at the top;  93 % of the wire; waves of 0.31 mm; a plate of 3.2 mm (64 %)
# M1_240 4.93 mm thick, 5.0 at the foot and 5.0 at the top;  95 % of the wire; waves of 0.27 mm; a plate of 3.4 mm (68 %)
# M2_0   6.44 mm thick, 4.9 at the foot and 7.2 at the top; 110 % of the wire; waves of 0.34 mm; a plate of 3.9 mm (61 %)
# M2_30  5.59 mm thick, 4.8 at the foot and 5.6 at the top; 108 % of the wire; waves of 0.39 mm; a plate of 3.0 mm (54 %)
# M2_60  5.29 mm thick, 4.8 at the foot and 5.5 at the top; 106 % of the wire; waves of 0.35 mm; a plate of 3.1 mm (58 %)
# M2_90  5.09 mm thick, 4.6 at the foot and 5.3 at the top;  96 % of the wire; waves of 0.34 mm; a plate of 3.2 mm (63 %)
# M2_120 4.95 mm thick, 4.6 at the foot and 5.1 at the top; 101 % of the wire; waves of 0.33 mm; a plate of 2.9 mm (58 %)
# M2_240 5.00 mm thick, 4.7 at the foot and 5.0 at the top; 102 % of the wire; waves of 0.34 mm; a plate of 3.1 mm (62 %)
```

* **The scans find the metal of the wire** within 10 %, a check of the measure and of the
  widths that the heat model takes from the same balance. The count starts 3 mm above the plate
  and misses what the holes of the scans hide, up to 6 % of the faces on `M2`.
* **Without a dwell the wall spreads.** It is 5.4 mm thick at the foot and 8.0 at the top on
  `M1_0`, where its melted metal also ran down the faces. With 90 s or more the walls are 5 mm
  thick, and gain 0.7 mm at the most from the foot to the top.
* **The faces are wavy**, by 0.27 to 0.39 mm (root mean square; 0.58 on `M1_0`). Their
  correlation falls to 0.2 over 6 to 7 mm along the wall and 2 to 5 mm up it.
* **A flat plate keeps 54 to 68 % of the thickness.** It is the thickest one with parallel faces
  inside the wall, over some 160 mm by 40 mm, one point in a thousand left as a mark. The
  deepest troughs of the waves set it: with the bow of the wall taken off, it changes by 0.2 mm
  at the most. Allow 1 to 1.5 mm per face to machine such walls.

**One cut section flatters a wall.**
[Kazanas et al. (2012)](https://doi.org/10.1177/0954405412437126) judge a wall on the thickest
plate that fits inside a polished section: 3.8 mm in a vertical wall of steel that took 7 mm² of
wire per bead. The sections of the walls of this page (8.2 mm² per bead), one every 2 mm along the
scans, agree: 3.8 to 4.2 mm for the walls with a dwell (the median of each), 75 to 79 % of the
thickness, 0.5 to 0.7 mm off each face. Over the whole wall the plate must also clear the troughs
of all the other sections. It falls to 2.9 to 3.5 mm, 0.8 to 1.3 mm off each face: an allowance
measured on one section is 0.3 to 0.6 mm short.

A review of the process
([Williams et al. 2016](https://doi.org/10.1179/1743284715Y.0000000073)) gives a cone of 2.5 mm
meant for 2 mm once machined, 0.25 mm off each face. That would not clean the walls of this page,
which need 0.4 to 1.2 mm per face even with a tenth of the points left as marks. The review also
expects to buy less than 1.5 times the metal of the part at medium rates of deposition (3 kg/h for
steel; 2.3 here). On their thickness alone, eleven of the twelve walls ask for more, up to 1.9
times that of their plate.

For the stiffness, by contrast, the waves matter little: the plate as stiff in tension or in
bending is within 5 % of the mean thickness (`tension_low` to `bending_high`).

```python
SHADES = ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0a2c5c")
fig = Figure(figsize=(9.6, 4.2), layout="constrained")
left, right = fig.subplots(1, 2)
for colour, (name, wall) in zip(SHADES, steels.items()):
    height, width = ww.wall_widths(name)
    left.plot(width, height, color=colour, lw=2, label=f"{wall.dwell:.0f} s")
left.set(xlabel="mean thickness (mm)", ylabel="height above the plate (mm)", title="ER70S-6 (M1)")
left.legend(title="dwell", frameon=False, fontsize=8)
for steel, colour, marker in (("M1", "#257de0", "o"), ("M2", "#f47230", "s")):
    chosen = [w for n, w in walls.items() if n.startswith(steel)]
    at = [w.interpass[-1, w.used].mean() for w in chosen]
    right.plot(at, [shapes[w.name]["thickness"] for w in chosen], marker, color=colour, ms=7,
               mec="white", label={"M1": "ER70S-6 (M1)", "M2": "ER110S-G (M2)"}[steel])  # fmt: skip
right.set(xlabel="temperature of the plate as the last layer starts (°C)",
          ylabel="mean thickness (mm)", title="all the walls")  # fmt: skip
right.legend(frameon=False, loc="upper left")
for ax in (left, right):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="0.92")
fig.savefig("waam_walls_shape.png", dpi=150)
```

![the mean thickness of six walls against the height, and of twelve walls against the temperature of their plate](_static/cases/waam_walls_shape.png)

The thickness goes with the temperature between the layers, the two steels on one trend. The
dwell sets both here, so this does not show that the temperature alone commands the shape;
but it is the temperature that section 2 predicts.

## 6. What to take from it

* The temperatures between the layers of a wall can be computed within some 15 K after a
  calibration on one wall with a dwell, across the two steels and dwells of 30 to 240 s.
* Without a dwell, the record contradicts its own power in the first layers; compare the
  later ones only.
* Do not use the hardness of `MulticycleSteel` for a wall without indents of the same wire to
  set its grains, and compare it with those indents, copied, before trusting it further.
* A wall of one bead is no plate: once machined flat, these walls would keep 54 to 68 % of their
  thickness.
