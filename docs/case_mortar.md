# Case study: six notched beams of mortar, computed and measured

A model that cracks a beam is checked twice. *Verification* asks whether the code solves
its equations: the [sections in bending](fracture.md) do, against their closed forms.
*Validation* asks whether these equations describe the material, by comparing the
computed beam with beams that were broken. This case study does the second, for the
phase-field cohesive zone model of `morphogen.fracture` and six beams of one mortar. It
reads the comparison as ASME V&V 20 (2009) does: the comparison error, weighed against
the uncertainty of the numerics, of the inputs and of the data.

The beams are those of Carpiuc's thesis (2015), cast for her mixed-mode tests:
70 × 70 × 284 mm, notched to mid-depth by a saw cut 5 mm wide, and broken in three-point
bending over a span of 210 mm under a controlled deflection, three of them 168 hours
after they left the water and three after 12 hours. Poncelet (2018) published their
force–deflection curves under the CC BY 4.0 licence. `morphogen.validation` holds them,
thinned to a few hundred points each, with their work, peak and slope kept within 0.3 %;
`fetch_mortar_beams` downloads the raw files and checks them.

The snippets follow each other in one session and take about an hour at the sizes of the
page, most of it in the finest of the three grids of section 4.

## 1. The beams

```python
import numpy as np
from matplotlib.figure import Figure

from morphogen.validation import MORTAR_BEAMS, mortar_beams

BEAM, PRISM, MORTAR = (MORTAR_BEAMS[key] for key in ("beam", "prism", "mortar"))
beams = mortar_beams()
for beam in beams:
    print(
        f"test {beam.test}, {beam.hours:3.0f} h out of water: peak {beam.peak:4.0f} N "
        f"at {beam.peak_deflection:.3f} mm, slope {beam.stiffness() / 1e3:4.1f} kN/mm, "
        f"G_F {beam.fracture_energy() * 1e3:5.1f} N/m"
    )
peaks = np.array([beam.peak for beam in beams])
slopes = np.array([beam.stiffness() for beam in beams])
reached = np.array([beam.peak_deflection for beam in beams])
print(
    f"peak {peaks.mean():.0f} ± {peaks.std(ddof=1):.0f} N "
    f"at {reached.mean():.3f} ± {reached.std(ddof=1):.3f} mm, "
    f"slope {slopes.mean() / 1e3:.1f} ± {slopes.std(ddof=1) / 1e3:.1f} kN/mm"
)
```

| Test | Out of water | Peak (N) | Deflection at the peak (mm) | Slope (kN/mm) | G_F (N/m) | G_F of the thesis (N/m) |
|---|---|---|---|---|---|---|
| 1 | 168 h | 1827 | 0.026 | 68.9 | 86.5 | 88.3 |
| 2 | 168 h | 1765 | 0.032 | 75.3 | 125.2 | 129.9 |
| 3 | 168 h | 1539 | 0.030 | 68.4 | 121.3 | 124.7 |
| 4 | 12 h | 1559 | 0.026 | 82.8 | 92.7 | 95.0 |
| 5 | 12 h | 1428 | 0.037 | 66.8 | 129.6 | 133.4 |
| 6 | 12 h | 1512 | 0.023 | 73.9 | 113.4 | 116.5 |

The peaks scatter by 10 % (1605 ± 156 N, one standard deviation), the deflections at the
peak by 18 % (0.029 ± 0.005 mm), the slopes by 8 % (72.7 ± 6.0 kN/mm). The slope is that
of the first loading, between 20 % and 60 % of the peak: two beams were unloaded and
reloaded before their peak. The fracture energy is that
of RILEM (1985): the work of the force down to the end of the curve, plus the work of the
weight of the beam between the supports, divided by the area of the ligament. It comes out
2 to 4 % below the energies of the thesis (its Table D.1, mean 114.6 N/m). The curves alone
do not explain this gap, and the model takes the thesis's mean.

## 2. The mortar, and two readings of its tests

The mortar was characterized on 40 × 40 × 160 mm prisms, in the three-point bending of
EN 196-1 (span 100 mm) and then in compression on their halves. At the rate of the beams'
tests, two prisms gave a modulus of 20.03 GPa, from the deflection measured by digital
image correlation, and a strength of 4.1 ± 0.4 MPa, which the thesis calls a tensile
strength. The compressive strength is 79.9 MPa.

This strength is a *flexural* strength. R_f = 1.5 F l / b³ is the largest stress of a
linear elastic prism at the peak force F, and a quasi-brittle material bends to a higher
nominal stress than it carries in tension, by the zone where it softens. A first reading
therefore identifies the tensile strength f_t of the model on the prism of EN 196-1. A
second reading takes 4.1 MPa as f_t, as the thesis's own simulations did (with 3.9 MPa,
the mean of its five prisms at both rates, and E = 21 GPa).

The model is the one of the [sections in bending](fracture.md): pixels of 1 mm in plane
stress, a phase field 2.5 mm wide, and the softening of Cornelissen et al. (1986), whose
tail is that of concrete. Poisson's ratio, not measured, is taken as 0.2. The deflection is
read by a yoke at mid-depth, relative to the supports, as the beams' sensor read it,
without the indentation under the nose:

```python
from morphogen.fracture import BendingSpecimen

PIXEL = 1.0  # mm
LENGTH_SCALE = 2.5  # mm: the width of the phase field
STEPS = 125
GRIDS = (1.25, 5 / 6, 5 / 9)  # mm: three pixels, in a ratio of 1.5
E_PRISMS, STRENGTH = 20.03e3, 4.1  # MPa: the prisms at the rate of the beams
TOUGHNESS = 114.6e-3  # N/mm: the mean fracture energy of the beams


def specimen(geometry, young, strength, toughness=TOUGHNESS, softening="cornelissen", pixel=PIXEL):
    """A beam of mortar on pixels in plane stress, notched if its geometry says so (the
    pixels whose centres fall in the saw cut), its deflection read at mid-depth."""
    nx, ny = round(geometry["length"] / pixel), round(geometry["depth"] / pixel)
    x = (np.arange(nx) + 0.5 - 0.5 * nx) * pixel
    y = (np.arange(ny) + 0.5) * pixel
    phases = np.ones((nx, ny), dtype=int)
    cut = np.abs(x)[:, None] < 0.5 * geometry.get("notch_width", 0.0)
    phases[cut & (y < geometry.get("notch", 0.0))[None, :]] = 0
    mortar = {
        "young": young,
        "poisson": 0.2,
        "strength": strength,
        "toughness": toughness,
        "softening": softening,
    }
    return BendingSpecimen(
        phases,
        pixel,
        {0: None, 1: mortar},
        length=LENGTH_SCALE,
        span=geometry["span"],
        plane="stress",
        gauge=0.5 * geometry["depth"],
    )


def flexural_strength(tensile, young=E_PRISMS):
    """R_f = 1.5 F l / b³ of the prism of EN 196-1, computed at a tensile strength."""
    result = specimen(PRISM, young, tensile).run(0.1, STEPS // 2, stop=0.5)
    assert np.argmax(result.force) < len(result.force) - 1, "the peak is beyond the path"
    return 1.5 * result.peak * PRISM["thickness"] * PRISM["span"] / PRISM["depth"] ** 3


# the tensile strength whose prism bends to 4.1 MPa, by secants
low, high = 1.5, 2.5
r_low, r_high = flexural_strength(low), flexural_strength(high)
for _ in range(4):
    guess = high + (STRENGTH - r_high) * (high - low) / (r_high - r_low)
    low, r_low, high, r_high = high, r_high, guess, flexural_strength(guess)
    if abs(r_high - STRENGTH) < 0.005:
        break
tensile = high
print(f"f_t = {tensile:.2f} MPa: R_f / f_t = {STRENGTH / tensile:.2f}")
```

The prism bends to 4.1 MPa when f_t is 1.80 MPa: R_f/f_t = 2.3. This large ratio follows
from Hillerborg's characteristic length E G_F/f_t² = 0.71 m, eighteen times the depth of
the prism. Such a small prism is far from brittle, and its nominal strength is far above
its tensile strength.

## 3. The notched beam computed

The beam is computed for each reading of the prisms. A third reading takes the modulus
from the slope of the beams themselves: the elastic beam is linear in E, so one elastic
computation gives the modulus whose slope is the mean of the six.

```python
THICKNESS = BEAM["thickness"]


def notched_beam(
    young,
    tensile,
    softening="cornelissen",
    toughness=TOUGHNESS,
    pixel=PIXEL,
    stop=0.05,
    steps=STEPS,
    tolerance=1e-3,
):
    """The deflection (mm) and the force (N) of the notched beam, and its result: the nose
    pushed down by 0.5 mm in ``steps``, the alternate minimization of each step stopped when
    the damage moves by less than ``tolerance``, the path ended when the force has fallen
    below ``stop`` times its peak."""
    model = specimen(BEAM, young, tensile, toughness, softening, pixel)
    result = model.run(0.5, steps, staggered_tol=tolerance, stop=stop)
    return result.gauge, result.force * THICKNESS, result


elastic = specimen(BEAM, E_PRISMS, None, None).run(0.01, 1)
E_BEAMS = E_PRISMS * slopes.mean() / (elastic.gauge_stiffness * THICKNESS)
print(f"the modulus of the slope of the beams: {E_BEAMS / 1e3:.1f} GPa")

readings = {
    "the prisms as measured": (E_PRISMS, tensile),
    "4.1 MPa as the tensile strength": (E_PRISMS, STRENGTH),
    "the modulus of the beams": (E_BEAMS, STRENGTH),
}
curves = {name: notched_beam(*values) for name, values in readings.items()}
curves["the same, linear softening"] = notched_beam(E_BEAMS, STRENGTH, "linear")
for name, (deflection, force, result) in curves.items():
    print(
        f"{name}: peak {force.max():4.0f} N ({force.max() / peaks.mean() - 1:+.0%}) "
        f"at {deflection[np.argmax(force)]:.3f} mm, "
        f"elastic slope {result.gauge_stiffness * THICKNESS / 1e3:4.1f} kN/mm"
    )

figure = Figure(figsize=(10, 3.8), layout="constrained")
left, right = figure.subplots(1, 2, width_ratios=(1.3, 1))
for beam in beams:
    left.plot(beam.deflection, beam.force / 1e3, color="0.75", lw=1)
left.plot([], [], color="0.75", lw=1, label="the six beams")
for (name, (deflection, force, _)), colour in zip(curves.items(), ("C0", "C1", "C3", "C2")):
    left.plot(deflection, force / 1e3, color=colour, lw=1.6, label=name)
left.set(xlim=(0.0, 0.3), ylim=(0.0, 2.3), xlabel="deflection (mm)", ylabel="force (kN)")
left.legend(fontsize=8)
damage = curves["the modulus of the beams"][2].damage_field
right.imshow(
    damage.T,
    origin="lower",
    cmap="magma_r",
    vmin=0.0,
    vmax=1.0,
    extent=(0.0, BEAM["length"], 0.0, BEAM["depth"]),
)
right.set(
    xlim=(92.0, 192.0),
    xlabel="x (mm)",
    ylabel="y (mm)",
    title="the damage at the end, modulus of the beams",
)
figure.savefig("mortar_curves.png", dpi=100)
```

```{image} _static/cases/mortar_curves.png
:alt: the force against the deflection of the six beams and of the model in four readings, and the crack of the model
```

| Reading | E (GPa) | f_t (MPa) | Peak (N) | Against the beams | Deflection at the peak (mm) | Elastic slope (kN/mm) |
|---|---|---|---|---|---|---|
| the six beams | | | 1605 ± 156 | | 0.029 ± 0.005 | 72.7 ± 6.0 |
| the prisms as measured | 20.03 | 1.80 | 967 | −40 % | 0.051 | 45.0 |
| 4.1 MPa as the tensile strength | 20.03 | 4.1 | 1613 | +1 % | 0.062 | 45.0 |
| the modulus of the beams | 32.4 | 4.1 | 1789 | +11 % | 0.046 | 72.7 |
| the same, linear softening | 32.4 | 4.1 | 2048 | +28 % | 0.058 | 72.7 |

With the modulus of the prisms, the model is 38 % softer than the beams (45.0 against
72.7 kN/mm). The prisms' modulus came from a deflection over a span of 2.5 depths, where
shear adds a third to bending. A two-dimensional prism of modulus E, read by
Euler–Bernoulli's formula, gives 0.74 E, so the prisms would say 27.1 GPa if that formula
was used. This is still 16 % below the 32.4 GPa of the beams.

With the prisms' strength read as a flexural strength, the model reaches 60 % of the
measured peaks, far outside their scatter. Read as a tensile strength, it gives the
measured peak (+1 %), but twice as late (0.062 mm against 0.029 mm): with the modulus of
the prisms, the agreement of the peak is a coincidence of a beam too soft and a mortar
too strong. With the modulus of the beams, the slope is right by construction, and the
peak comes 11 % high and still late (0.046 mm): the model bends more than the beams
before its peak, its process zone growing over a longer part of the loading, and its
softening starts more gently than theirs. The beams carry a nominal stress of 5.9 MPa on
their net section at the peak (1.5 F S / (B (D − a)²)), 44 % above the flexural strength of
the prisms, although a notch only lowers the nominal strength. Under that reading, the
beams and the prisms do not describe the same mortar. The case study does not decide why:
the ages and the drying of the two kinds of specimen differ.

## 4. The uncertainties, and the comparison of V&V 20

The third reading is the one compared. Its modulus and its fracture energy come from the
beams themselves (their slope and their RILEM energy), and its tensile strength is the one
input from elsewhere, so the peak force is the quantity that the comparison validates.
V&V 20 weighs the comparison error E = S − D, the simulated peak minus the mean measured
peak, against the validation uncertainty

u_val = √(u_num² + u_input² + u_D²)

with these components:

* the **numerical** uncertainty u_num: three grids of pixels of 1.25, 0.83 and 0.56 mm
  (a ratio of 1.5, on which the depth, the notch and the ligament fall on pixels) at the
  same width of the phase field, at least two pixels; the grid convergence index of the
  finest (Roache; the function of the [verification of parts](structures.md)), read as a
  band of two standard uncertainties. The simulated peak S is that of the finest grid;
* the uncertainty of the **inputs** u_input: each input raised by its standard
  uncertainty, one at a time. These are 0.28 MPa for f_t (0.4 MPa over √2 prisms),
  7.7 N/m for G_F (18.8 N/m over √6 beams) and 3.4 % for E (the scatter of the six slopes
  over √6). Their effects on the peak add in quadrature;
* the uncertainty of the **data** u_D: the scatter of the six peaks over √6. The error
  of the testing machine is not known and is left out.

```python
from morphogen.structures.verification import grid_convergence
from morphogen.validation import compare, input_uncertainty, numerical_uncertainty

grids = {pixel: notched_beam(E_BEAMS, STRENGTH, pixel=pixel, stop=0.5)[1].max() for pixel in GRIDS}
convergence = grid_convergence(list(grids), list(grids.values()))
simulated = grids[min(GRIDS)]
print({round(pixel, 3): round(peak) for pixel, peak in grids.items()}, convergence)

# the steps halved and the tolerance of the alternate minimization divided by ten
base = curves["the modulus of the beams"][1].max()
moves = {
    "steps": notched_beam(E_BEAMS, STRENGTH, stop=0.5, steps=2 * STEPS)[1].max() - base,
    "tolerance": notched_beam(E_BEAMS, STRENGTH, stop=0.5, tolerance=1e-4)[1].max() - base,
}
numerics = {"grids": numerical_uncertainty(convergence["gci"], simulated)}
numerics |= {name: abs(move) for name, move in moves.items()}
u_num = float(np.sqrt(sum(value**2 for value in numerics.values())))
print({name: round(value, 1) for name, value in numerics.items()}, f"u_num = {u_num:.1f} N")

uncertainties = {
    "f_t": MORTAR["flexural_strength"][1] / np.sqrt(2),
    "G_F": MORTAR["fracture_energy"][1] / np.sqrt(6),
    "E": E_BEAMS * slopes.std(ddof=1) / slopes.mean() / np.sqrt(6),
}
raised = {
    "f_t": notched_beam(E_BEAMS, STRENGTH + uncertainties["f_t"], stop=0.5),
    "G_F": notched_beam(E_BEAMS, STRENGTH, toughness=TOUGHNESS + uncertainties["G_F"], stop=0.5),
    "E": notched_beam(E_BEAMS + uncertainties["E"], STRENGTH, stop=0.5),
}
sensitivities = {name: (raised[name][1].max() - base) / uncertainties[name] for name in raised}
u_input = input_uncertainty(sensitivities, uncertainties)
comparison = compare(simulated, peaks, numerical=u_num, inputs=u_input)
print(comparison.to_dict())

figure = Figure(figsize=(6.4, 3.8), layout="constrained")
axes = figure.subplots()
parts = {"u_num": u_num} | {f"  {name}": value for name, value in numerics.items()}
parts |= {"u_input": u_input} | {
    f"  {name}": abs(sensitivities[name]) * uncertainties[name] for name in raised
}
parts |= {"u_D": comparison.data, "u_val": comparison.uncertainty}
axes.barh(list(parts), list(parts.values()), color=["C0"] * 4 + ["C1"] * 4 + ["C2", "C3"])
axes.axvline(
    abs(comparison.error),
    color="k",
    ls="--",
    label=f"|E| = |S − D| = {abs(comparison.error):.0f} N",
)
axes.invert_yaxis()
axes.set(xlabel="standard uncertainty of the peak (N)")
axes.legend(fontsize=8)
figure.savefig("mortar_validation.png", dpi=100)
```

```{image} _static/cases/mortar_validation.png
:alt: the components of the validation uncertainty of the peak force against the comparison error
```

The three grids give peaks of 1814, 1781 and 1758 N. The peak falls as the pixels shrink,
at an observed order of 0.93, towards 1709 N, and the grid convergence index of the finest
grid is 3.5 %, 31 N as a standard uncertainty. Halving the steps moves the peak by 0.8 N
and dividing the tolerance by ten moves it by 7.8 N, so u_num = 32 N. The inputs give
u_input = 75 N, mostly through f_t (71 N, against 24 N for G_F and 10 N for E), and the
data give u_D = 64 N. The comparison error is E = 1758 − 1605 = +153 N (+9.6 %), against
u_val = 104 N: the interval of the model's error at k = 2 is [−54, 361] N. It holds zero,
so the comparison is consistent: at this coverage, the over-prediction of the model is
not told apart from the uncertainties. At one standard uncertainty (k = 1) it would be.

## 5. What the comparison says

* **The reading of the inputs weighs more than the numerics.** Read as a flexural or as a
  tensile strength, one number of the characterization moves the predicted peak by two
  thirds (from 967 to 1613 N), and the modulus of the prisms or of the beams moves the
  slope by 62 % (from 45.0 to 72.7 kN/mm). The grids move the peak by 1 to 2 % from one
  to the next.
* **The model of the third reading over-predicts the peak by 10 %** (+6.5 % extrapolated
  to fine pixels), with E and G_F calibrated on the beams and f_t = 4.1 MPa. This is
  within twice the validation uncertainty, whose largest part is the tensile strength
  measured on two prisms: more prisms would narrow the comparison more than finer grids.
* **Right in force, wrong in deflection.** The model peaks at 0.046 mm, against
  0.029 ± 0.005 mm. Compared in the same way, this deflection would lie far outside its
  uncertainties: the process zone of the model grows before its peak more than that of
  the beams. A validation on the peak alone does not see it.
* **The softening law is part of the model.** Linear softening raises the peak by a further
  15 %. A notched beam peaks while its process zone is short, on the first part of the
  softening, and Cornelissen's law starts 2.7 times steeper than the linear one (its first
  slope is 1.354 f_t²/G_F, against 0.5 f_t²/G_F).
* **What is validated is narrow:** one quantity (the peak), one geometry, one mortar,
  six beams. The modulus and the fracture energy come from the same beams as the data, so
  their errors correlate with those of the data. V&V 20 weighs this with terms of
  correlation that are left out here.
