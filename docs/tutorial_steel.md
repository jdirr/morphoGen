# Tutorial: a steel, from its tests to its bricks

A stainless steel is tested at room temperature: a tension to 4 % and three cycles of
±0.8 %, both at a strain rate of 10⁻³ /s. Which behaviour explains these curves, with
which parameters, and how well do the tests tell each of them? This tutorial answers
with the bricks of `morphogen.behaviours`: the elasticities, yield criteria, isotropic
and kinematic hardenings, flow rules, Kelvin units and dashpots of the books of Lemaitre
& Chaboche and of Besson, Cailletaud, Chaboche, Forest & Blétry. They are assembled by
hand (in Python, in a configuration or as a rheological formula of springs, sliders and
dashpots), calibrated on the curves, then *searched for*: the assembly that explains
the tests with the fewest parameters. The behaviour found is written for Z-set (its
Z-mat material file), read back, and taken as the matrix of a composite.

The snippets follow each other in one session. The search of the bricks takes about a
minute and a half, the composite under a minute, the rest a few seconds each (the first
run of a kernel compiles it, once).

## 1. The tests, as data files

A test is a history of one component of the strain, or of the stress, at a material
point, with the response measured. Here the measures are made: the responses of a
behaviour kept aside until the end, with a scatter of 1 % of the largest stress. In a
study they are the files of the laboratory: columns of time, strain and stress, which
`Experiment.from_csv` recognizes by their usual names (`scale_strain=0.01` reads strains
in percent; without times, `rate` gives them).

```python
import numpy as np
from morphogen.behaviours import (
    ArmstrongFrederick,
    Behaviour,
    Experiment,
    Isotropic,
    Mechanism,
    Voce,
    cyclic,
    tension,
)

kept_aside = Behaviour.chain(Isotropic(195e3, 0.3), [
    Mechanism(160, isotropic=[Voce(80, 10)], kinematic=[ArmstrongFrederick(60e3, 500)])
])  # fmt: skip
rng = np.random.default_rng(1)


def measure(test, name):
    """The response of the behaviour kept aside to a test, with a scatter, in a file."""
    stress = test.run(kept_aside).response
    stress = stress + 0.01 * np.abs(stress).max() * rng.standard_normal(stress.size)
    stress[0] = 0.0  # the natural state
    test.with_measured(stress).to_csv(name)


measure(tension(0.04, 1e-3, points=30), "tension.csv")
measure(cyclic(0.008, 1e-3, cycles=3, points=6), "cycles.csv")
tests = [
    Experiment.from_csv("tension.csv", kind="tension"),
    Experiment.from_csv("cycles.csv", kind="cyclic"),
]
print([(t.control, t.n_points) for t in tests])  # driven by the strain; 31 and 73 points
```

## 2. A first behaviour, assembled by hand

The simplest behaviour that yields and remembers the direction of its last flow (the
Bauschinger effect of the cycles) is a spring in series with a slider and a spring side
by side: a linear kinematic hardening, Prager's. As a rheological formula (`-` puts
elements in series, `|` side by side):

```python
from morphogen.behaviours import calibrate

prager = Behaviour.from_formula("spring(195e3) - (slider(200) | spring(5e3))")
print(prager.parameters())  # E, nu, R0 (the slider) and C1 (the spring beside it)
first = calibrate(prager, tests, free=["R0", "C1"])
print(first.table())
```

Young's modulus stays that of the elastic slopes; the yield stress and the modulus of
the backstress are fitted by least squares on the gaps of each test relative to its
largest measure. The best Prager misses the curves by 12 %: a straight hardening
cannot both rise steeply after the yield and level off at 4 %, and the loops of the
cycles are rounded where its own are angular. The formula is also a drawing:
`rheology.svg(prager)` draws the network (`morphogen behaviour export` writes it in a
file `.svg`), and the tool *A behaviour of bricks* of the interface shows it.

## 3. Which bricks? A search

Instead of guessing the next brick, `discover` lets the tests choose. Starting from the
elasticity (its modulus from the first points), it adds one brick at a time — a yield
stress, a linear or Voce isotropic hardening, a Prager or Armstrong–Frederick backstress
(and, for tests that tell a time, Norton flows, Kelvin units and dashpots) — calibrates
each assembly and keeps those that lower Schwarz's information criterion,
BIC = n ln(mse) + (k + 1) ln(n), with n points and k parameters (the variance of the gaps
is one more): a brick must pay for its parameters. The two best assemblies of each round
go on to the next (a beam search: a brick that explains much alone does not hide a better
pair), until no brick pays:

```python
from morphogen.behaviours import discover
from morphogen.behaviours.calibration import structure

found = discover(
    tests, moves=["plasticity", "linear", "voce", "prager", "armstrong_frederick"], max_rounds=3
)
print(found.table())  # every assembly tried; * marks the path kept
print(structure(found.law), f"{found.best.error:.2%}")
```

A yield stress alone misses the curves by 10 %, with a Voce isotropic hardening by 8 %,
with the saturating backstress of Armstrong and Frederick by 3 %. Both together come
down to the scatter, 0.8 % (a linear hardening beside the backstress comes close, with a
parameter fewer: the criterion prefers Voce by a little), and the third round finds
nothing that pays: a linear term, a second Voce term or a second backstress lower the
gap by less than their parameters cost. The assembly found, *elastic + mechanism(R0,
voce, armstrong_frederick)*, is that of the behaviour kept aside: the rate-independent
core of Chaboche's model. The search is the tool *Identification on curves* of the
tab **Behaviours** of the interface too (its data from files, from columns pasted, or
from demonstrations), and `morphogen behaviour discover` on the command line (section
5).

## 4. How well do the tests tell the parameters?

The gap is that of the scatter, but are the parameters those of the steel? The
calibration estimates the standard error of each (from the Jacobian of the gaps at the
solution) and their correlations:

```python
print(found.best.table())
```

The search freed Young's modulus too (195.5 ± 1 GPa). The yield stress (160 ± 1.5 MPa)
and the backstress (C1 = 60.4 ± 1.5 GPa, D1 = 502 ± 9) are well told, but Q1 and b1, the
amplitude and the rate of the isotropic hardening, come out at 115 ± 41 MPa and 6 ± 3,
with a correlation of −0.997: three cycles cumulate a plastic strain of 0.08, the start
of the hardening, and many pairs (Q1, b1) draw the same start. The cure is a test that
goes further, not a better optimizer: twenty cycles saturate the hardening (a plastic
strain of 0.5):

```python
measure(cyclic(0.008, 1e-3, cycles=20, points=4), "cycles_20.csv")
tests.append(Experiment.from_csv("cycles_20.csv", kind="cyclic"))
fit = calibrate(found.law, tests, free=["R0", "Q1", "b1", "C1", "D1"])
print(fit.table())
print({name: kept_aside.parameters()[name] for name in fit.free})  # the steel's own
```

```python
from morphogen.behaviours.calibration import plot

fig = plot(fit, title="the bricks found, on the three tests")
fig.savefig("steel_fit.png", dpi=110)
```

```{image} _static/tutorial/steel_fit.png
:alt: the three tests of the steel (markers) and the responses of the behaviour found (lines)
:class: tutorial-figure
```

Every parameter is now within 1 % of the steel's (Q1 = 80.1 ± 0.5 MPa, b1 = 9.9 ± 0.2),
and the gaps of the three tests are those of the scatter. The dotted lines of the
figure are the responses of the start, the behaviour found on the first two tests:
their hardening overshoots from the fourth cycle on. The table of a calibration lists
the parameters poorly told (a relative error above one half) and the pairs correlated
beyond 0.95 (here C1 and D1, at 0.96: the cycles reach the saturation C1/D1 of the
backstress more surely than its initial slope C1); when it does, the next test to run is
the one that loads them differently.

## 5. For Z-set, the command line and the interface

A behaviour of bricks is a material of morphoGen (`Material(bricks=...)`): its points
are integrated by the same compiled kernels in the solvers of voxels and of finite
elements. It is also written as a material file of Z-mat (the `gen_evp` behaviour of
Z-set, its potentials of flow, criteria and hardening terms), read back, and run by the
command line:

```python
from pathlib import Path

from morphogen.homogenization import Material, zmat

steel = Material(bricks=fit.law)
zmat.write_zmat(steel, "steel.mat", title="a stainless steel, identified on three tests")
print(Path("steel.mat").read_text(encoding="utf-8"))
again, _ = zmat.zmat_bricks(zmat.read_zmat("steel.mat")[0])
print(again.parameters() == fit.law.parameters())  # the same behaviour
```

The steel goes to Z-set as a `gen_evp` behaviour of one potential `ev` (a viscous flow,
named as the manual of Z-mat advises), its isotropic hardening `nonlinear` and its
backstress `nonlinear`. The identification itself goes too, for Z-set's own optimizer
and integration: the material file with the variables `?R0`, `?Q1`... in place of the
parameters identified, the three tests as simulations (`simulate.inp`), their measures
(`.exp`) and `optimize.inp` (Levenberg and Marquardt's method from the values found,
between the bounds of the calibration), run by `Zrun -o optimize` in the folder:

```python
written = zmat.zset_identification(fit.law, tests, "zset", free=fit.free)
print(written["optimization"].read_text(encoding="utf-8"))
```

The same steps from the command line, on the same files:

```bash
morphogen behaviour discover tension.csv cycles.csv --moves plasticity,linear,voce,prager,armstrong_frederick -o found
morphogen behaviour fit found/law.yaml tension.csv cycles.csv cycles_20.csv --free R0,Q1,b1,C1,D1 -o fitted --zset fitted/zset
morphogen behaviour show fitted/law.yaml
morphogen behaviour export fitted/law.yaml -o steel.mat
morphogen behaviour run steel.mat --test cyclic:amplitude=0.01,cycles=5 -o run
```

and in the interface, the section **Materials & behaviours**: the tool *A behaviour of
bricks* of the tab **Behaviours** builds one from a classic behaviour, a formula, its
bricks, a material file of Z-mat or a behaviour of the workspace, and runs its tests;
*Identification on curves* fits its parameters, or searches its bricks, on data files.
Both keep the behaviour in the workspace, where *Material point* and *Loading path of a
morphology* (tab **Mechanics**) take it.

## 6. The steel in a composite

The behaviour identified is now the matrix of a steel reinforced by a fifth of titanium
carbide particles (elastic, 450 GPa), cycled at ±0.6 % on 12³ voxels:

```python
import morphogen as mg
from morphogen.homogenization import LoadingPath, homogenize, simulate_point

carbide = Material(young=450e3, poisson=0.19)
model = mg.models.BooleanSpheres(radius=0.25, volume_fraction=0.2)
micro = model.generate(mg.Domain(size=1.0, periodic=True), seed=3)
path = LoadingPath.parse("t=0,1,3,5 n=5,10,10 E11=0,0.006,-0.006,0.006")
image = micro.voxelize(shape=12)
out = homogenize(image, {0: steel, 1: carbide}, properties=[], paths={"cycle": path})
loop = out["cycle.periodic"]
alone = simulate_point(steel, path)  # the steel alone, along the same path
print(loop.stress[:, 0].max(), alone.stress[:, 0].max())
```

```python
from matplotlib.figure import Figure

fig = Figure(figsize=(4.8, 3.4), layout="constrained")
ax = fig.subplots()
ax.plot(alone.strain[:, 0], alone.stress[:, 0], "-", label="the steel alone")
ax.plot(loop.strain[:, 0], loop.stress[:, 0], "o-", ms=3, label="with 20 % of carbides")
ax.set_xlabel("strain 11")
ax.set_ylabel("stress 11 (MPa)")
ax.legend()
fig.savefig("steel_composite.png", dpi=110)
```

```{image} _static/tutorial/steel_composite.png
:alt: the stress-strain loops of the steel alone and of the steel with carbides
:class: tutorial-figure
```

The carbides raise the loop by about a twentieth (308 against 290 MPa at the last
peak): the steel yields at the first point of the path already, and round particles
that do not flow hinder little a matrix that flows around them (fibres along the load
would carry far more). At each voxel of the steel, the kernels of its bricks follow the
backstress and the isotropic hardening of the behaviour identified, as at the material
point. Twelve voxels across hold three or four particles of three voxels of radius: a
first look, which finer voxels and larger cells would sharpen (the [first
tutorial](tutorial.md), section 5, and [how large is a representative
volume?](tutorial_rve.md)).

## Where next

* The [behaviours of bricks](bricks.md) in the guide: every brick and its
  parameters, the formulas, the tests of a material point, the calibration and the
  search; the [theory notes](theory.md) (§206) give their equations.
* [Z-set and Z-mat](zmat.md): the material files read and written, and what each
  becomes.
* [A resin that creeps](tutorial_resin.md): the same search on creep and relaxation
  tests, where springs and dashpots replace the sliders.
