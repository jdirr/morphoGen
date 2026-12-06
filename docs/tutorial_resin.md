# Tutorial: a resin that creeps — springs and dashpots

Held under a constant stress, a resin creeps; held at a constant strain, it relaxes: its
strain under a load depends on how long the load has been there. Its behaviour is a
network of springs (the elasticity) and dashpots (the viscosity): the linear
viscoelasticity of Maxwell, Kelvin and Voigt, Zener and Burgers, which the bricks of
`morphogen.behaviours` assemble from rheological formulas. This tutorial compares the
classical networks, searches the one that explains the creep and relaxation tests of a
resin, asks the tests whether it is linear, and makes it the matrix of a composite of
glass beads. The [steel tutorial](tutorial_steel.md) does the same with sliders, for
plasticity.

The snippets follow each other in one session, in about a minute: the search takes
about fifteen seconds, the composite twenty, the rest a few seconds each.

## 1. Four networks under one creep

In a rheological formula, `-` puts elements in series and `|` side by side: a spring of
modulus `E` (MPa), a dashpot of viscosity `eta` (MPa s, `sigma = eta deps/dt`), a
Norton element of `K` and `n` (`deps/dt = (sigma/K)^n`), a slider of yield stress `sy`.
The four classical networks under a creep of 30 MPa, reached in two seconds and held
for half an hour:

```python
import numpy as np
from matplotlib.figure import Figure

from morphogen.behaviours import Behaviour, creep, relaxation

networks = {
    "Maxwell": "spring(3e3) - dashpot(1e7)",
    "Zener": "spring(3e3) - (spring(1e3) | dashpot(1e5))",
    "Burgers": "spring(3e3) - dashpot(1e7) - (spring(1e3) | dashpot(1e5))",
    "Norton": "spring(3e3) - norton(2000, 3)",
}
held = creep(30.0, 2e3, points=40)
fig = Figure(figsize=(4.8, 3.4), layout="constrained")
ax = fig.subplots()
for name, text in networks.items():
    law = Behaviour.from_formula(text)
    response = held.run(law)
    ax.plot(response.times[1:], response.strain[1:, 0], label=name)
    print(f"{name:8s} {law.parameters()}")
ax.set_xscale("log")
ax.set_xlabel("time (s)")
ax.set_ylabel("strain 11")
ax.legend()
fig.savefig("resin_networks.png", dpi=110)
```

```{image} _static/tutorial/resin_networks.png
:alt: the creep strain of four networks of springs and dashpots against the time
:class: tutorial-figure
```

The spring in series gives each the same instantaneous strain, 30/3000 = 1 %. Maxwell's
dashpot then flows at a constant rate, sigma/eta = 3·10⁻⁶ /s, without end. The Kelvin
unit of Zener's network (the spring and the dashpot side by side) adds a delayed strain
of sigma/E = 3 % over its delay time, eta/E = 100 s, then stops: a solid. Burgers'
network does both: the delayed strain, then the steady flow. The Norton element flows
like Maxwell's dashpot, at a rate that grows as the cube of the stress. Each network is
a behaviour of bricks: its springs and dashpots in series are the elasticity and the
Kelvin units of a chain, its elements side by side its branches
(`law.describe()` lists them, `rheology.svg(law)` draws them).

## 2. The tests of a resin

A resin is tested in creep at 20 and 40 MPa and in relaxation at 1 %, each held for half
an hour. The measures are made here, the responses of a resin kept aside with a scatter
of 1 % of their largest value; in a study they are read from files
(`Experiment.from_csv("creep_20.csv", kind="creep")`, the strain against the time under
the stress of the file):

```python
kept_aside = Behaviour.from_formula(
    "spring(3.2e3) - dashpot(2e7) - (spring(1.2e3) | dashpot(1.5e5))"
)
rng = np.random.default_rng(2)
tests = []
for test in (
    creep(20.0, 2e3, points=30),
    creep(40.0, 2e3, points=30),
    relaxation(0.01, 2e3, points=30),
):
    measured = test.run(kept_aside).response  # a strain in creep, a stress in relaxation
    measured = measured + 0.01 * np.abs(measured).max() * rng.standard_normal(measured.size)
    measured[0] = 0.0
    tests.append(test.with_measured(measured))
```

## 3. The search of the network

`discover` adds one element at a time to the spring of the first points — here a
dashpot in series (Maxwell's flow) or a Kelvin unit (a delayed strain) — calibrates
each network and keeps those that lower the information criterion, until none does
(the [steel tutorial](tutorial_steel.md), section 3, explains the search):

```python
from morphogen.behaviours import discover, rheology
from morphogen.behaviours.calibration import structure

found = discover(tests, moves=["dashpot", "kelvin"])
print(found.table())
print(structure(found.law), f"{found.best.error:.2%}")
print(rheology.exact_formula(found.law))
```

The spring alone misses the tests by 28 %, with a dashpot in series (Maxwell's
network) by 19 %, with a Kelvin unit (Zener's) by 1.2 %; with both (Burgers') the gap
is that of the scatter, 0.9 %, and a second Kelvin unit pays no more (the two best
networks of each round go on, here Maxwell's and Zener's: both lead to Burgers', and
the stars mark one of the paths). The search finds
the network of the resin kept aside, and `exact_formula` writes it back as the formula
that builds it, with the numbers found: within 1 % of the resin's for the spring and
the Kelvin unit, within 15 % for the dashpot, whose flow over half an hour is a tenth of
the strain. Without `moves`, the search tries every brick, the plastic ones (a yield
stress, hardenings) and the creep mechanisms (Norton flows) too: it finds the same
network in a few minutes, none of the others paying.

```python
from morphogen.behaviours.calibration import plot

fig = plot(found, title="the network found, on the tests of the resin")
fig.savefig("resin_fit.png", dpi=110)
```

```{image} _static/tutorial/resin_fit.png
:alt: the creep and relaxation tests of the resin (markers) and the responses of the network found (lines)
:class: tutorial-figure
```

## 4. Is the resin linear?

In linear viscoelasticity the strain is proportional to the stress: the creep at 40 MPa
is twice that at 20 MPa, at every time. A Norton element in place of the dashpot asks
the tests, its exponent free:

```python
from morphogen.behaviours import calibrate

nonlinear = Behaviour.from_formula("spring(3e3) - norton(1e7, 1.5) - (spring(1e3) | dashpot(1e5))")
fit = calibrate(nonlinear, tests)
print(fit.table())
```

The exponent comes back at 1 within its standard error: the resin is linear over the
stresses tested, and the linear dashpot (one parameter fewer) is the one to keep. The
table warns that `K` is poorly told and correlated with `n` at −0.998: the tests tell
the rate of flow at 20 to 40 MPa, not how it would change far from these stresses;
creep tests at stresses further apart would tell `n` closer.

## 5. Glass beads in the resin

The network found is now the matrix of a composite with 30 % of glass beads (elastic,
70 GPa), crept at 30 MPa on 12³ voxels. A loading path prescribes the stress `S11` (the
other components free of stress), on segments that follow the creep in time:

```python
import morphogen as mg
from morphogen.homogenization import LoadingPath, Material, homogenize, simulate_point

resin = Material(bricks=found.law)
glass = Material(young=70e3, poisson=0.22)
model = mg.models.BooleanSpheres(radius=0.25, volume_fraction=0.3)
micro = model.generate(mg.Domain(size=1.0, periodic=True), seed=3)
path = LoadingPath.parse("t=0,2,20,200,2000 n=2,4,6,8 S11=0,30,30,30,30")
image = micro.voxelize(shape=12)
out = homogenize(image, {0: resin, 1: glass}, properties=[], paths={"creep": path})
composite = out["creep.periodic"]
alone = simulate_point(resin, path)  # the resin alone, under the same stress
print(composite.strain[[2, -1], 0], alone.strain[[2, -1], 0])  # loaded, and at the end
```

```python
fig = Figure(figsize=(4.8, 3.4), layout="constrained")
ax = fig.subplots()
ax.plot(alone.times[1:], alone.strain[1:, 0], "-", label="the resin alone")
ax.plot(composite.times[1:], composite.strain[1:, 0], "o-", ms=3, label="with 30 % of glass")
ax.set_xscale("log")
ax.set_xlabel("time (s)")
ax.set_ylabel("strain 11 under 30 MPa")
ax.legend()
fig.savefig("resin_composite.png", dpi=110)
```

```{image} _static/tutorial/resin_composite.png
:alt: the creep of the resin alone and of the resin with glass beads
:class: tutorial-figure
```

The beads lower the instantaneous strain by a factor of 1.7, and the creep that
follows by a factor of 2: the longer the load is held, the softer the resin and the
larger its contrast with the glass, so the share of the load that the beads carry grows
with time. This is the principle of correspondence of linear viscoelasticity at work
(the composite is, at each time, nearly the elastic composite of the moduli of its
phases at that time), which the voxels follow without being told. The increments of the
last segment are long beside the delay of the Kelvin unit (225 s against 126 s): the
implicit integration stays stable, and more increments would round the curve.

## 6. The resin for Z-set

A network of springs and dashpots is a linear viscoelastic behaviour: its relaxation
functions in shear and in bulk are sums of exponentials (Prony series), which
`rheology.prony` computes exactly from the network (the zeros of the compliance of each
chain). Z-set's `linear_viscoelastic` behaviour takes them (`**G0`, `**G_inf`, `**K0`,
`**K_inf`, a `**shear` or `**volumic` term of `tau` and `omega` each), and the resin goes
to Z-set as one, then comes back as the generalized Maxwell model of bricks:

```python
from pathlib import Path

from morphogen.homogenization import zmat

series = rheology.prony(found.law)
print(series.shear_inf, series.shear)  # G_inf, the terms (G_i, tau_i)
zmat.write_zmat(Material(bricks=found.law), "resin.mat", title="the resin, Burgers' network")
print(Path("resin.mat").read_text(encoding="utf-8"))
back = zmat.zmat_material("resin.mat").bricks
held = creep(30.0, 2e3, points=30)
print(np.abs(held.run(back).response - held.run(found.law).response).max())
```

The dashpot in series leaves no long-term modulus (`G_inf = K_inf = 0`: a fluid), and the
two terms of each function mix the delay of the Kelvin unit and the flow of the dashpot:
their times are neither of them, and the generalized Maxwell model creeps as the network.

## Where next

* The [steel tutorial](tutorial_steel.md): sliders and hardenings, a search on tensile
  and cyclic tests, the parameters that the tests tell, Z-set and the command line.
* The [behaviours of bricks](bricks.md) in the guide and the [theory
  notes](theory.md) (§206): every brick, the formulas and the identification.
* The tab **Behaviours** of the interface: *A behaviour of bricks* from the classic
  networks (Maxwell, Zener, Burgers, Bingham, Norton) or a formula, *Identification on
  curves* on data files (its demonstration *burgers* runs these tests on the Burgers
  network of section 1).
