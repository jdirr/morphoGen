# Behaviours of bricks

A behaviour of bricks is a constitutive law put together from elementary pieces: an
elasticity, inelastic mechanisms (a yield criterion, an initial yield stress, isotropic
and kinematic hardening terms, a flow rule), Kelvin units and dashpots. These are the
bricks of the books of Lemaitre & Chaboche (*Mechanics of Solid Materials*, 1990) and of
Besson, Cailletaud, Chaboche, Forest & Blétry (*Non-Linear Mechanics of Materials*,
2010), and of the `gen_evp` behaviour of Z-set. The package `morphogen.behaviours`
assembles them (in Python, in a configuration or as a rheological formula of springs,
dashpots and sliders), runs the tests of a material point on them, identifies their
parameters on measured curves, and searches the bricks themselves: the assembly that
explains the tests with the fewest parameters. Every assembly is integrated by the same
compiled kernels (an implicit scheme, Newton's method, a consistent tangent), at the
material points of the tests and at the points of the solvers of voxels and finite
elements, where a behaviour of bricks is a material like any other
(`Material(bricks=...)`).

Two tutorials follow a study through: [a steel, from its tests to its
bricks](tutorial_steel.md) (plasticity, cycles, Z-set) and [a resin that
creeps](tutorial_resin.md) (springs and dashpots); the [theory notes](theory.md) (§206)
give the equations and how they were checked.

## The bricks

A behaviour is a set of branches side by side (their stresses add up): chains, each an
elasticity in series with mechanisms and Kelvin units, and dashpots alone. A mechanism
flows when its criterion of `sigma - X` exceeds its size `R0 + R(p)`, `p` its cumulated
inelastic strain and `X` the sum of its backstresses.

| Kind | Brick | Parameters | In Z-mat's `gen_evp` | What it does |
|---|---|---|---|---|
| elasticity | `Isotropic` | `young`, `poisson` | `**elasticity isotropic` | isotropic elasticity |
| | `Cubic` | `c11`, `c12`, `c44` | `**elasticity cubic` | cubic elasticity in the axes of the sample |
| | `Anisotropic` | a 6 × 6 stiffness | `**elasticity anisotropic` | any elasticity (Voigt order 11, 22, 33, 23, 31, 12) |
| | `ShearBulk` | `shear`, `bulk` | the branches of `***behavior linear_viscoelastic` | isotropic elasticity by its shear and bulk moduli, either of which may be zero |
| criterion | `mises` | | `*criterion mises` | von Mises, `J(sigma - X) = sqrt(3/2 s : s)` |
| | `hill` | `h11`, `h22`, `h33`, `h12`, `h23`, `h31` | `*criterion hill` (`hill1` ... `hill6`) | Hill's quadratic anisotropy |
| | `drucker_prager` | `alpha`, `dilatancy` | `*criterion linear_drucker_prager` (`K 1`) | the yield stress falls with the mean stress, the flow dilates |
| flow | `plastic` | | `*flow plasticity` | rate-independent: the criterion stays at its size while it flows |
| | `norton` | `K`, `n` | `*flow norton` | `dp/dt = <f/K>^n` |
| | `garofalo` | `K`, `n`, `rate`, `q` | `*flow hyperbolic`, `sellars_tegart` | a hyperbolic sine: Norton's at low stresses, exponential at high ones |
| | `double_norton` | `K1`, `n1`, `K2`, `n2` | `*flow double_norton`, `flow_sum` | two Norton flows side by side: two regimes of creep |
| | `norton_exp` | `K`, `n`, `alpha` | `*flow norton_exp` | Norton's times an exponential of the stress (Lemaitre & Chaboche) |
| | `strain_hardening` | `K`, `n`, `m`, `v0` | `*flow strain_hardening` | a creep flow that slows down (or speeds up) with the strain |
| | `modified_visco` | `K0`, `Q`, `b`, `n`, `alpha` | `*flow modified_visco`, `norton_hardening` | `norton_exp` with a viscosity `K = K0 + Q (1 - exp(-b p))` that hardens or softens |
| isotropic hardening | `linear` | `H` | `*isotropic linear` | `R = H p` |
| | `voce` | `Q`, `b` | `*isotropic nonlinear` | `R = Q (1 - exp(-b p))`, saturating (`Q < 0`: softening) |
| | `power` | `K`, `n`, `e0` | `*isotropic power_law` | Swift's `R = K ((e0 + p)^n - e0^n)` (Ludwik's for a small `e0`) |
| | `table` | `points` | `*isotropic by_point`, `linear_pp` | points `(p, R)` joined by straight lines, constant after the last one |
| kinematic hardening | `prager` | `C` | `*kinematic linear` | linear, `dX = 2/3 C deps_p` |
| | `armstrong_frederick` | `C`, `D` (`M`, `m`) | `*kinematic nonlinear` | saturating at `C/D`: `dX = 2/3 C deps_p - D X dp`, with a static recovery `- C (J(X)/M)^m X/J(X) dt` when `M > 0` |
| | `ohno_wang` | `C`, `D`, `m` | | a recovery that grows as a power of the backstress: less ratcheting |
| | `burlet_cailletaud` | `C`, `D`, `eta` | `*kinematic nonlinear_evrad` | a recovery along the normal (Armstrong–Frederick's for `eta = 1`) |
| | `nonlinear_phi` | `C`, `D`, `phim`, `omega` | `*kinematic nonlinear_phi` | a recovery `phi(p) D X dp` that goes from `D` to `phim D` at the rate `omega` |
| other | `slider(sy)` | `sy` | | in a formula: a mechanism of yield stress `sy` |
| | `kelvin` | `young`, `viscosity` | `***behavior linear_viscoelastic` | a spring and a dashpot side by side, in series in a chain: a delayed strain |
| | `dashpot` | `viscosity` | | in series: a linear viscous flow (Maxwell's); alone, a viscous branch |

The isotropic terms of a mechanism add up, and so do its backstresses; a chain takes
several mechanisms (two-mechanism models) and Kelvin units; a thermal `expansion`
strains the behaviour under a change of temperature. `morphogen.behaviours.bricks` lists
them in its tables (`CRITERIA`, `FLOWS`, `ISOTROPIC`, `KINEMATIC`, and `ZMAT` for their
names in Z-mat), the tool *Catalogue of the bricks* of the interface shows them with
their equations and their keywords in Z-mat. The bricks, their parameters and their
conventions (the static recovery, the tables that saturate) are those of the *Z-set
Materials manual* (version 9.1, 2020), so that a behaviour goes to Z-set and comes back
unchanged (see [Z-mat](zmat.md)).

## Assembling a behaviour

In Python, from the bricks:

```python
from morphogen.behaviours import (
    ArmstrongFrederick,
    Behaviour,
    Isotropic,
    Mechanism,
    Norton,
    Voce,
)

chaboche = Behaviour.chain(Isotropic(200e3, 0.3), [
    Mechanism(200, flow=Norton(120, 6), isotropic=[Voce(80, 12)],
              kinematic=[ArmstrongFrederick(40e3, 300)])
])  # fmt: skip
print("\n".join(chaboche.describe()))
print(chaboche.parameters())  # E, nu, R0, K, n, Q1, b1, C1, D1
```

The same behaviour as a configuration (the section `bricks` of a material, in a run, a
YAML file of the command line or the interface):

```yaml
elasticity: {young: 200000.0, poisson: 0.3}
mechanisms:
- yield: 200
  criterion: mises
  flow:
    norton: {K: 120, n: 6}
  isotropic:
  - voce: {Q: 80, b: 12}
  kinematic:
  - armstrong_frederick: {C: 40000.0, D: 300}
```

and as a rheological formula, where `-` puts elements in series and `|` side by side:
`spring(E)`, `dashpot(eta)`, `slider(sy)` and `norton(K, n)` (a Norton element). A
slider with a spring beside it is a mechanism with a linear backstress (Prager's), with
a dashpot beside it a viscoplastic one (Bingham's); a spring with a dashpot beside it,
in series, is a Kelvin unit; networks side by side at the top are branches:

```python
from morphogen.behaviours import rheology

prager = Behaviour.from_formula("spring(200e3) - (slider(250) | spring(2e3))")
burgers = Behaviour.from_formula("spring(3e3) - dashpot(1e7) - (spring(1e3) | dashpot(1e5))")
zener = Behaviour.from_formula("spring(1e3) | spring(2e3) - dashpot(2e5)")  # two branches
print(rheology.exact_formula(burgers))  # the formula that builds it back
print(rheology.exact_formula(chaboche))  # None: Voce and Armstrong-Frederick are no elements
print(rheology.formula(rheology.network(chaboche)))  # its skeleton of springs and sliders
svg = rheology.svg(chaboche, title="Chaboche")  # the drawing of its network
```

The springs and the dashpots of a formula take the Poisson's ratio `poisson` of
`from_formula` (0.3 by default) to go to three dimensions; `Kelvin` and `Dashpot`
written as bricks are deviatoric by default (no viscous change of volume).
`Behaviour.from_config`, `to_config` and `with_parameters` (new numbers by name)
complete the round trips.

## Tests of a material point

A test (`Experiment`) is a history of one component of the strain or of the stress, the
others free of stress, with the response measured or not. The usual ones are made by
functions, and data files are read by `Experiment.from_csv` (columns of time, strain and
stress found by their names, `scale_strain` and `scale_stress` to convert them, `rate`
when the times are missing):

```python
from morphogen.behaviours import Experiment, creep, cyclic, relaxation, tension

tests = [
    tension(0.05, 1e-3),  # to 5 % at 1e-3 /s
    cyclic(0.01, 1e-3, cycles=3),  # +/- 1 %, three cycles
    creep(300.0, 1e4),  # 300 MPa held 10^4 s
    relaxation(0.01, 1e4),  # 1 % held 10^4 s
]
for test in tests:
    response = test.run(chaboche)
    print(test.label(), response.stress[-1, 0], response.strain[-1, 0], response.plastic[-1])
measured = tests[0].with_measured(tests[0].run(chaboche).response)
measured.to_csv("tension.csv")
again = Experiment.from_csv("tension.csv", kind="tension")
```

`shear` loads the component 12, `history(times, strain=...)` or `stress=...` any
history (with a `temperature` for the thermal strains), `cyclic(..., control="stress",
mean=...)` the stress-controlled cycles of ratcheting.

## Identification of the parameters

`calibrate` finds the parameters whose responses are closest to the measures, in the
least-squares sense: the gaps relative to the largest measure of each test, each test
counted by its weight whatever its number of points. The trust-region method of SciPy
works on the logarithms of the positive parameters (within `span` decades of their
start, or between `bounds`); its Jacobian by finite differences evaluates the perturbed
sets of parameters together, in parallel. Z-set's other optimizers of identification
are there too: `method="nelder_mead"` (the simplex, without derivatives) and
`method="evolution"` (a differential evolution over the box of the bounds, a global
search that escapes the local minima, then polished by the trust region). The result
tells how well each parameter is known:

```python
from morphogen.behaviours import calibrate

start = chaboche.with_parameters({"R0": 150.0, "Q1": 40.0, "b1": 30.0})
fit = calibrate(start, [measured], free=["R0", "Q1", "b1"])
print(fit.table())  # start, value found, standard error; the gaps before and after
print(fit.poorly_determined(), fit.correlated(), fit.criterion("bic"))
```

The standard errors and the correlations are those of the linearized model at the
solution: a relative error above one half (`poorly_determined`) or a correlation near ±1
(`correlated`) says that the tests do not tell the parameter, or the pair, and which
test to add (the [steel tutorial](tutorial_steel.md), section 4).
`morphogen.behaviours.calibration.plot(fit)` draws the measures and the responses.

## The search of the bricks

`discover` searches the assembly itself. From an elasticity (its modulus read on the
first points), each round adds the bricks of `moves` to the assemblies kept, calibrates
each candidate and keeps those that lower the information criterion (Schwarz's `bic`,
or the corrected Akaike `aicc`) and the gap by a share `min_gain`; the `beam` best go on
to the next round, until no brick pays:

| Move | Brick added |
|---|---|
| `plasticity` | a plastic mechanism (a yield stress) |
| `linear` | a linear isotropic hardening |
| `voce` | an isotropic hardening of Voce |
| `armstrong_frederick` | a kinematic hardening of Armstrong and Frederick |
| `prager` | a linear kinematic hardening (Prager's) |
| `norton` | a viscous flow of Norton for the plastic mechanism |
| `creep` | a creep mechanism of Norton (no yield stress) |
| `dashpot` | a linear dashpot in series (Maxwell's flow) |
| `kelvin` | a Kelvin unit (a delayed elasticity) |

The viscous moves (`norton`, `creep`, `dashpot`, `kelvin`) are tried only on tests that
tell a time (a creep, a relaxation, a hold, or rates at least twice apart): without
them a viscosity cannot be told from a hardening. The units of `dashpot` and `kelvin`
take the Poisson's ratio of the elasticity, as in the formulas, so that a network found
is written back as its formula.

```python
from morphogen.behaviours import discover
from morphogen.behaviours.calibration import structure

found = discover([measured], moves=["plasticity", "voce", "armstrong_frederick"], max_rounds=2)
print(found.table())  # every candidate: round, parameters, gap, criterion; * the path kept
print(structure(found.law), found.best.error)
```

Here the one tension of the viscoplastic `chaboche` does not tell much: at a single rate
no viscosity can be told (the viscous moves are left out, and the behaviour found is
rate-independent), and a Voce hardening beside a backstress draws the same curve as a
second backstress (their gaps tie, the order of the search decides): only a reversed
loading tells an isotropic hardening from a kinematic one. The search is greedy (a beam
of a few assemblies, not all of them) and each candidate is calibrated from starting
values read on the tests: give it the bricks that the material may have (`moves`),
several tests that load it differently (cycles, several rates, a creep or a
relaxation), and check the standard errors of what it finds.

## In the solvers

A behaviour of bricks is a material: `Material(bricks=chaboche)`, or
`{"bricks": {...}}` in a configuration. Its points follow the loading paths of a
material point (`simulate_point`) and of a microstructure (`homogenize` with `paths`,
the solvers of voxels and of finite elements), in small strains or in finite strains
(`kinematics="finite"`, the bricks then in the logarithmic strains of Hencky):

```python
from morphogen.homogenization import LoadingPath, Material, simulate_point

steel = Material(bricks=chaboche)
path = LoadingPath.parse("t=0,10,30 n=20,40 E11=0,0.01,-0.01")
point = simulate_point(steel, path)
print(point.stress[-1, 0], point.plastic[-1])
```

The tab **Mechanics** of the interface takes a behaviour of bricks of the workspace in
*Material point* and *Loading path of a morphology* (the behaviour of a phase).

## Z-set, the command line and the interface

The material files of Z-mat whose `gen_evp` behaviour the bricks cover (an elasticity,
potentials of a criterion, a flow and hardening terms) are read as behaviours of bricks,
and every behaviour of bricks of one chain is written as one; the `linear_viscoelastic`
behaviours (Prony series) are the generalized Maxwell models of springs and dashpots, and
the networks of springs and dashpots are written as them ([Z-mat material files](zmat.md)):

```python
from morphogen.homogenization import zmat

zmat.write_zmat(steel, "chaboche.mat", title="a viscoplastic steel")
law, reason = zmat.zmat_bricks(zmat.read_zmat("chaboche.mat")[0])
print(law.parameters() == chaboche.parameters(), reason)
```

The tests go to Z-set's simulator (`zmat.zset_simulation`: a `****simulate` input) and
an identification to its optimizer: the material file with a variable `?R0`... in place
of each free parameter, the tests, the measures and `optimize.inp`, for `Zrun -o
optimize`:

```python
written = zmat.zset_identification(start, [measured], "zset", free=["R0", "Q1", "b1"])
print(written["template"].read_text())
```

`morphogen behaviour` does the same from the command line, on a configuration, a
material file of Z-mat or a formula:

```bash
morphogen behaviour show "spring(200e3) - (slider(250) | spring(2e3))"
morphogen behaviour run law.yaml --test tension:strain=0.05,rate=1e-3 --test creep:stress=300,duration=1e4 -o out
morphogen behaviour fit law.yaml tension.csv cycles.csv --free R0,Q1,b1 -o fit --zset fit/zset
morphogen behaviour fit law.yaml creep.csv --method evolution -o global
morphogen behaviour discover tension.csv cycles.csv --moves plasticity,voce,armstrong_frederick -o found
morphogen behaviour export found/law.yaml -o law.mat
```

`export` writes a configuration (`.yaml`, `.json`), the drawing of the network
(`.svg`), a material file of Z-mat (`.mat`) or the source of an MFront behaviour
(`.mfront`). In the interface, the tab **Behaviours** of the section *Materials &
behaviours* has the *Catalogue of the bricks*, *A behaviour of bricks* (from a classic
behaviour, a formula, bricks, a material file of Z-mat or a behaviour of the workspace,
with its network and its responses to tests) and *Identification on curves* (the
parameters, by one of the three optimizers, or the bricks, on data files, columns pasted
or demonstrations; and a project for Z-set's optimizer); the behaviours they make stay in
the workspace for the other tools.
