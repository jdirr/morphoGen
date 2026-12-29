# Case study: a polyurethane adhesive, fitted and tested on coupons it has not seen

A hyperelastic law fitted to tension tests fits them: with two or three parameters, the
curves of a rubber or of a soft adhesive are matched within a few per cent. The question
that a design asks is another one: how well does the fitted law predict a test that it
was not fitted to? This case study asks it in three ways for one material. It holds out a
coupon, then a batch, then the whole range of strain beyond the tests, and it shows that
the three answers differ by an order of magnitude.

The material is PS, a two-component polyurethane adhesive for the strengthening of
masonry, concrete and timber. Nowak et al. (2026) identified its behaviour by the
virtual fields method on a T-shaped specimen, and pulled eighteen dumb-bells of ISO 527
type 1A to break, six at each of the strain rates 0.1, 1 and 10 per minute. The three
rates gave the same curves, so the eighteen dumb-bells are replicates of one behaviour,
which broke at strains from 18 % to 61 %. The authors published the curves with the paper
under the CC BY 4.0 licence; `morphogen.validation` holds them, and
`fetch_polyurethane_curves` downloads the files and checks them.

The snippets follow each other in one session and take about a minute.

## 1. The eighteen dumb-bells

The curves give the Cauchy stress against the engineering strain. Their nominal stress,
the force over the initial section of the incompressible dumb-bell, is the Cauchy stress
over the stretch:

```python
import numpy as np
from matplotlib.figure import Figure

from morphogen.homogenization import Hyperelasticity, fit_hyperelasticity
from morphogen.validation import (
    POLYURETHANE,
    cross_validate,
    polyurethane_curves,
    stable_range,
)

curves = polyurethane_curves()
for batch, rate in POLYURETHANE["rates"].items():
    breaks = np.array([curve.break_strain for curve in curves if curve.batch == batch])
    print(
        f"{rate:4} /min: broken at {breaks.min():.0%} to {breaks.max():.0%} "
        f"(mean {breaks.mean():.0%})"
    )
```

The slowest dumb-bells broke between 18 % and 37 % (28 % on average, as the paper says),
the fastest between 41 % and 61 %. At a given strain, the stresses of the eighteen
scatter by 4 % (one standard deviation), and the means of the three rates differ by less
than 2 %. Each curve bends down: the adhesive softens as it is stretched, where a rubber
would stiffen. Its nominal stress still rises up to the break of every dumb-bell, by 1.2
to 8 MPa per unit of stretch at the end of the curve: no dumb-bell necked.

## 2. Four laws, fitted to all the curves

Four laws of `morphogen.homogenization` are fitted to the nominal stresses of the
incompressible solid in uniaxial tension (`fit_hyperelasticity`): the neo-Hookean solid,
Mooney and Rivlin's, Yeoh's and Ogden's with two terms. The error of a law on a curve is
the root mean square of its gap to the curve, divided by the largest stress of the curve;
its error on several curves is the mean of theirs:

```python
LAWS = {
    "neo-Hookean": ("neo_hookean", {}),
    "Mooney-Rivlin": ("mooney_rivlin", {}),
    "Yeoh": ("yeoh", {}),
    "Ogden, two terms": ("ogden", {"terms": 2}),
}


def fitter(model, options):
    """The function that fits a law to curves, for the cross-validation."""

    def fit(some):
        stretch = np.concatenate([curve.stretch for curve in some])
        nominal = np.concatenate([curve.nominal for curve in some])
        found = fit_hyperelasticity(model, {"uniaxial": (stretch, nominal)}, **options)
        return found.law(bulk=1e4)

    return fit


def nominal(law, stretch):
    return law.nominal_stress("uniaxial", stretch, incompressible=True)


def error(law, some):
    """The mean over curves of the RMS gap of the law, relative to each curve's peak."""
    gaps = [
        np.sqrt(np.mean((nominal(law, c.stretch) - c.nominal) ** 2)) / c.nominal.max() for c in some
    ]
    return float(np.mean(gaps))


fitted = {name: fitter(*spec)(curves) for name, spec in LAWS.items()}
for name, law in fitted.items():
    print(f"{name}: {error(law, curves):.1%} on the curves it was fitted to")
```

## 3. Three ways to hold data out

The first way holds out one dumb-bell at a time, the other seventeen fitted
(`cross_validate`, each curve its own group). The second holds out one rate at a time, the
two others fitted. The third fits the slowest rate alone, whose dumb-bells broke below
37 %, and predicts the fastest, which went to 61 %. Its error is split in two: on the part
of the fast curves within the range of the fitted ones, and on the part beyond it.

```python
ONE_COUPON, ONE_RATE, SHIFT, WITHIN, BEYOND = (
    "one coupon held out",
    "one rate held out",
    "slow to fast",
    "within",
    "beyond",
)
slow = [curve for curve in curves if curve.batch == 1]
fast = [curve for curve in curves if curve.batch == 3]
reach = max(curve.stretch.max() for curve in slow)
scores = {}
for name, spec in LAWS.items():
    fit = fitter(*spec)
    on_slow = fit(slow)
    inside = [
        np.abs(nominal(on_slow, c.stretch) - c.nominal)[c.stretch <= reach] / c.nominal.max()
        for c in fast
    ]
    outside = [
        np.abs(nominal(on_slow, c.stretch) - c.nominal)[c.stretch > reach] / c.nominal.max()
        for c in fast
    ]
    scores[name] = {
        ONE_COUPON: np.mean(list(cross_validate(curves, fit, error).values())),
        ONE_RATE: np.mean(
            list(cross_validate(curves, fit, error, groups=lambda c: c.batch).values())
        ),
        SHIFT: error(on_slow, fast),
        WITHIN: float(np.sqrt(np.mean(np.concatenate(inside) ** 2))),
        BEYOND: float(np.sqrt(np.mean(np.concatenate(outside) ** 2))),
    }
    print(name, {key: f"{value:.1%}" for key, value in scores[name].items()})
```

## 4. Where a fitted law stops being a material

A law fitted to tension tests is a material only where the force on a bar rises with its
stretch. Where the force falls, a homogeneous bar necks at once, whatever the tests said
(`stable_range`: the first maximum of the nominal stress). The laws fitted to all the
curves and to the slowest rate are read up to twice the length, beside the
Mooney–Rivlin law of the virtual fields method (`C10 = −5.023`, `C01 = 9.103` MPa):

```python
STRETCH = np.linspace(1.0, 2.0, 1001)
virtual = Hyperelasticity("mooney_rivlin", POLYURETHANE["virtual_fields"]).law(bulk=1e4)
print(
    f"virtual fields: {error(virtual, curves):.1%} on all the curves, "
    f"{error(virtual, slow):.1%} on the slowest, stable up to "
    f"{stable_range(STRETCH, nominal(virtual, STRETCH)):.3f}"
)
for name, spec in LAWS.items():
    on_slow = fitter(*spec)(slow)
    print(
        f"{name}: stable up to {stable_range(STRETCH, nominal(fitted[name], STRETCH)):.3f} "
        f"fitted to all, {stable_range(STRETCH, nominal(on_slow, STRETCH)):.3f} fitted "
        f"to the slowest rate (its tests reach {reach:.3f})"
    )

COLOURS = dict(zip(LAWS, ("C2", "C1", "C4", "C0"), strict=True))
figure = Figure(figsize=(10, 3.8), layout="constrained")
left, right = figure.subplots(1, 2, width_ratios=(1.2, 1))
for curve in curves:
    left.plot(
        curve.stretch,
        curve.nominal,
        color=("0.15", "0.55", "0.75")[curve.batch - 1],
        lw=0.8,
    )
line = STRETCH[STRETCH <= 1.7]
for name in LAWS:
    on_slow = fitter(*LAWS[name])(slow)
    left.plot(line, nominal(on_slow, line), color=COLOURS[name], lw=1.6, ls="--", label=name)
left.axvline(reach, color="k", lw=0.8, ls=":")
left.set(
    ylim=(0.0, 5.0),
    xlabel="stretch",
    ylabel="nominal stress (MPa)",
    title="fitted to the slowest rate (dark), up to its reach (dotted)",
)
left.legend(fontsize=8)
splits = (ONE_COUPON, ONE_RATE, WITHIN, BEYOND)
x = np.arange(len(splits))
for k, name in enumerate(LAWS):
    right.bar(
        x + 0.2 * (k - 1.5),
        [100 * scores[name][split] for split in splits],
        0.2,
        color=COLOURS[name],
        label=name,
    )
labels = (
    "a coupon\nheld out",
    "a rate\nheld out",
    "slow to fast,\nwithin reach",
    "slow to fast,\nbeyond",
)
right.set(xticks=x, xticklabels=labels, yscale="log", ylabel="error (%)")
right.set_yticks([2, 5, 10, 20, 50, 100], labels=["2", "5", "10", "20", "50", "100"])
right.minorticks_off()
right.tick_params(axis="x", labelsize=8)
right.legend(fontsize=8)
figure.savefig("polyurethane_holdout.png", dpi=100)
```

```{image} _static/cases/polyurethane_holdout.png
:alt: the curves of eighteen dumb-bells and four laws fitted to the slowest rate, and the errors of the laws held out in four ways
```

## 5. What the three answers say

| Law | All the curves | A coupon held out | A rate held out | Slow to fast, within reach | Beyond | Stable up to: fitted to all, to the slowest |
|---|---|---|---|---|---|---|
| neo-Hookean | 15.9 % | 16.1 % | 16.7 % | 10.9 % | 42.9 % | 2.0, 2.0 |
| Mooney-Rivlin | 3.4 % | 3.6 % | 4.9 % | 2.6 % | 16.2 % | 1.430, 1.349 |
| Yeoh | 4.0 % | 4.5 % | 5.4 % | 2.9 % | 79.5 % | 1.368, 2.0 |
| Ogden, two terms | 3.5 % | 3.8 % | 7.1 % | 2.6 % | 16.8 % | 1.425, 1.345 |

The slowest dumb-bells reach a stretch of 1.372, the fastest 1.613. The law of the virtual
fields method misses all the curves by 7.7 % (the slowest by 3.2 %) and is stable up to
1.298.

* **A held-out coupon tests the scatter, not the law.** Each law misses a dumb-bell that
  it was not fitted to by what it misses those it was fitted to, within half a point.
  Seventeen replicates of one behaviour predict the eighteenth.
* **A held-out rate tests the law a little more.** Fitted to two rates and scored on the
  third, the laws miss by 0.8 to 3.6 points more: the rates broke at different strains,
  and the law fitted to the slower ones meets the larger strains of the fastest.
* **A held-out range tests the law.** Fitted to the slowest rate and read on the fastest,
  the four laws miss by 3 to 11 % within the stretches of the fit and by 16 to 80 % beyond
  them. Yeoh's law, within 3 % inside, misses by 80 % outside: the cubic term that bends
  its curve down inside the range sends it up outside it.
* **A good fit can be an unstable material.** Fitted to all the curves, the laws of Mooney
  and Rivlin, of Yeoh and of Ogden stop rising at stretches of 1.43, 1.37 and 1.43, within
  the range of the tests they were fitted to: a bar of these laws would neck there at
  once, while the force of every dumb-bell kept rising up to its break. That of the
  virtual fields method stops at 1.30, a strain of 30 %, as the paper warns. Only the
  neo-Hookean solid stays stable, and it misses the curves by 16 %.
* **Validate on the conditions of use.** The range of the tests and the range of stability
  are what a fitted law carries with it. Within both, an error on held-out coupons says
  how well the law predicts; outside either, it says nothing.

## 6. The same adhesive as a T, its law found again from its fields

The parameters of the virtual fields method above come from another specimen: a bar pulled at
its top and held at its bottom, whose leg on one side is held too, followed by image correlation.
The record holds its displacements (30 425 points, 63 images) and its force, so that the
identification can be done again, with `morphogen.behaviours.identify_fields` ([theory
notes](theory.md), §406), and judged on the eighteen dumb-bells, which take no part in it.
This snippet downloads 125 MB, reads them with h5py and is not run with the others:

```{code-block} python
from morphogen.behaviours import HyperelasticSheet, identify_fields
from morphogen.validation import fetch_polyurethane_fields, polyurethane_field_test

fetch_polyurethane_fields("adhesive")
test = polyurethane_field_test("adhesive")  # 2.3 mm thick, 32.5 µm per pixel
start = HyperelasticSheet({"c10": 2.0, "c20": 0.01, "c30": 0.01})
fit = identify_fields(start, test, fields="mesh", taper=True)
print(fit.table())
print(fit.law.tension([1.02, 1.05, 1.1, 1.2, 1.3]))  # nominal stress, MPa
```

**The scale of the images first**, since the stresses go as its inverse. The table of the paper
gives 21 µm per pixel, and it does not describe this recording. The outline of the points against
the drawing, the 12 mm of the leg (370 pixels) and the travel of the grip (some 340 pixels for
11.1 mm) all give 32.5 µm; at 21 µm the images would be too small to show the whole specimen, as
they do. An earlier version of this page used the 21 µm of the table.

Two laws, each with three choices of the virtual displacements that weigh the measured fields.
"Taper": the relative change of the thickness from the middle of the specimen to its edge, across
and along the pull, found with the law (`taper=True`). "Balance": the part of the equilibrium that
the law leaves over the whole specimen. The last column is the error of §2 on the dumb-bells, over
their strains up to 0.3, then the error that a single factor on the law would leave:

| Law | Virtual fields | Parameters (MPa) | Taper | Force of the T | Balance | Dumb-bells |
|---|---|---|---|---|---|---|
| Yeoh | sensitivity | 2.35, −3.20, 2.72 | | 3.2 % | 15.7 % | 21 %; × 1.46: 3.1 % |
| Yeoh | uniform | 2.48, −3.87, 4.02 | | 1.0 % | 15.6 % | 20 %; × 1.42: 3.3 % |
| Yeoh | mesh | 2.58, −4.92, 5.30 | | 2.6 % | 14.6 % | 23 %; × 1.47: 5.9 % |
| Yeoh | mesh | 2.62, −3.78, 3.55 | −0.14, −0.16 | 1.5 % | 12.2 % | 17 %; × 1.32: 3.2 % |
| Mooney-Rivlin | sensitivity | −5.49, 8.03 | | 8.8 % | 57 % | 36 %; × 2.05: 11 % |
| Mooney-Rivlin | uniform | −5.43, 8.24 | | 0.4 % | 59 % | 30 %; × 1.74: 8.0 % |
| Mooney-Rivlin | mesh | 1.92, −0.17 | | 9.2 % | 28 % | 21 %; × 1.39: 10 % |

* **Yeoh's law is found from the T, and has the shape of the curves of the dumb-bells** within 3 %.
  Its level is not theirs: the adhesive of the T comes out 1.3 times softer (1.4 to 1.5 if its
  thickness is taken as even). The mean thickness of the specimen, the batch, the rate, or the
  strain of the dumb-bells, taken from the machine, could each explain it; the record does not say
  which. At the 21 µm of the table the gap would vanish, but the images exclude that scale.
* **Mooney and Rivlin's law is not found, because this adhesive does not follow it.** Its
  parameters change with the virtual displacements, to the point of their signs. A twin of the
  test by finite elements (`examples/polyurethane_twin.py`) shows that the specimen is not to
  blame: from a sheet that follows this law, 2 and 1 MPa come back as 1.93 and 0.95, the taper
  found with them. From a sheet of Yeoh's law, a fit of Mooney and Rivlin's gives a negative `c10`
  and a large `c01`, the signs published.
* **The force alone does not tell.** The fit of Mooney and Rivlin's law that follows the force the
  best (0.4 %) leaves 59 % of the balance. A good match on the test fitted is, here too, no
  validation; look at `fit.balance_error()`.
