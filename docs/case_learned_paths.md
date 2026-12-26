# Case study: a learned law on the loading paths of others

A learned law replaces a computation on a volume element, and is judged by what it does on
paths that it has not seen. The laws of `morphogen.learning` have so far been trained and
judged on morphoGen's own computations. This page takes the data of others: 9,957 random
loading paths of a fibre composite with an elasto-plastic matrix, computed by finite
elements in finite strains by Wu, Nguyen, Kilingar and Noels (2020), and published with the
recurrent network that they trained on them (Zenodo, CC BY 4.0).

It asks how near morphoGen's laws come to that network, with how many paths and how much
training, and what happens on paths of another kind.

The snippets follow each other in one session. The trainings take about forty minutes of one
processor, the rest five, and the data 298 MB.

## 1. The paths

Each path is a walk of the strain in the plane: increments of about 0.005 in random
directions, until a principal stretch is 0.1 away from the start, some 350 points later. Its
stresses are those of a periodic cell with 40 % of stiff circular fibres. Three smaller sets
were kept out of the training of the paper to test its network: more walks, cycles that go
back and forth along one direction, and monotonic paths.

```python
import time
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from morphogen.learning import (
    Domain,
    Recurrent,
    Standard,
    break_even,
    conformal_band,
    load_model,
    train,
)
from morphogen.validation import composite_paths as cp

archive = cp.fetch_composite_paths("composite_paths")  # 298 MB, downloaded once
walks = cp.read_paths(archive)
tests = {name: cp.read_paths(archive, f"test {name}") for name in ("random", "cyclic", "monotonic")}
for name, paths in {"walks": walks, **{f"test, {k}": v for k, v in tests.items()}}.items():
    n = paths.lengths
    print(
        f"{name:16s} {len(paths):5d} paths of {n.min()} to {n.max()} points, median {np.median(n):.0f}"
    )
print(f"{np.mean(walks.lengths <= 200):.0%} of the walks have 200 points or fewer")
# walks             9957 paths of 58 to 2578 points, median 350
# test, random         6 paths of 120 to 796 points, median 438
# test, cyclic        20 paths of 82 to 167 points, median 117
# test, monotonic     20 paths of 35 to 57 points, median 40
# 18% of the walks have 200 points or fewer
```

## 2. The measure, checked on the network of the paper

The paper measures an error by the mean square of the gaps of the four stresses, each over the
half range of its values. The paths are first brought to one length, 200 or 1000 points: the
long ones are cut, the short ones are preceded by their natural state and followed by their
last point, repeated. The archive holds the trained network, whose parameters morphoGen reads
as plain numbers. If the reading and the measure are right, the network must give the errors
of the paper.

Three numbers are printed beside that error: the same on the points of the paths alone, the
repeated ones left out, then the mean and the largest over the paths of the relative error, the
root mean square of the gaps over that of the stresses.

```python
SIZES = (300, 1000, 3000)  # paths of the training
sets = {n: cp.split(len(walks), training=n, validation=100, calibration=200) for n in SIZES}
held = walks.subset(sets[SIZES[-1]]["test"][-1000:])  # trained no law of this page


def score(model, paths, points=None):
    """The error of the paper on the padded paths, that on the points of the paths alone, and
    the mean and the largest of the relative errors of the paths."""
    points = int(paths.lengths.max()) + 1 if points is None else points
    data = paths.dataset(points, padding="centre")
    error = cp.mean_squared_error(model.predict(data.strain, data.times), data.stress)
    # the paths as the training of the law padded them
    padding = "centre" if isinstance(model, cp.PublishedNetwork) else "end"
    data, mask = paths.dataset(points, padding=padding), paths.mask(points, padding=padding)
    predicted = model.predict(data.strain, data.times)
    relative = cp.relative_errors(predicted, data.stress, mask)
    own = cp.mean_squared_error(predicted, data.stress, mask)
    return error, own, relative.mean(), relative.max()


def table(model):
    """The scores of a law on the walks held out, at the two lengths, and on the test paths."""
    rows = {f"walks, {points} points": score(model, held, points) for points in (200, 1000)}
    rows.update({f"test, {name}": score(model, paths) for name, paths in tests.items()})
    return rows


def show(name):
    for paths, (error, own, mean, most) in results[name].items():
        print(f"{name:18s} {paths:18s} {error:.1e}  on the points of the paths {own:.1e}, "
              f"relative {mean:.1%}, at most {most:.1%}")  # fmt: skip


results = {"published": table(cp.published_network(archive))}
show("published")
# published          walks, 200 points  5.2e-06  on the points of the paths 5.3e-06, relative 0.7%, at most 2.2%
# published          walks, 1000 points 1.4e-05  on the points of the paths 1.2e-05, relative 0.7%, at most 2.1%
# published          test, random       9.4e-06  on the points of the paths 9.1e-06, relative 0.6%, at most 1.0%
# published          test, cyclic       4.2e-05  on the points of the paths 3.7e-05, relative 1.5%, at most 6.2%
# published          test, monotonic    5.8e-06  on the points of the paths 5.7e-06, relative 0.7%, at most 2.4%
```

The paper gives $4.3\cdot10^{-6}$ at 200 points and $1.5\cdot10^{-5}$ at 1000: the measure is
theirs. The archive does not say which walks trained the network, 30 % of them, so some of the
thousand held out here did.

## 3. Training the laws of morphoGen

Two laws of morphoGen are trained. `Recurrent` is of the family of the paper's network, a
gated recurrent unit, here with 64 hidden variables and a fifth of its parameters, whose state
corrects an elastic stress. `Standard` is a
generalized standard material: a convex free energy and a dissipation potential are learned,
the internal variables follow from them, and no training can make it create energy.

The recurrent law is trained on 300, 1000 and 3000 walks, cut at 200 points, with the same
number of updates, so that the number of paths alone changes. The last one then goes on with
walks of 1000 points.

```python
def trained(name, model, n, points=200, **options):
    """``model`` trained on the first ``n`` paths of the draw, and kept in a file."""
    file = Path(f"{name}.npz")
    if not file.is_file():
        data, validation = (
            walks.subset(sets[n][part]).dataset(points) for part in ("training", "validation")
        )
        start = time.process_time()
        train(model, data, validation, batch=8, **options)
        model.metadata["cpu_s"] = time.process_time() - start
        model.save(file)
    return load_model(file)


UPDATES = 37500  # of 8 paths each, whatever the number of paths
laws = {}
for n in SIZES:
    laws[f"recurrent, {n}"] = trained(
        f"recurrent_{n}", Recurrent(hidden=64), n, epochs=UPDATES * 8 // n
    )
laws["recurrent, longer"] = trained(
    "recurrent_longer",
    load_model(f"recurrent_{SIZES[-1]}.npz"),  # goes on from there
    SIZES[-1],
    points=1000,
    epochs=10,
    learning_rate=0.002,
)
laws["standard"] = trained(
    "standard", Standard(hidden=32, internal=8, smoothing=0.001), SIZES[1], epochs=30
)
for name, law in laws.items():
    results[name] = table(law)
    size = sum(p.size for p in law.params.values())
    print(f"{name}: {size} parameters, {law.metadata['cpu_s'] / 60:.1f} min of processor")
    show(name)
```

The mean relative errors on the points of the paths, and the time of the training on one
processor (the paper's, three days, on another machine):

| Law | Parameters | Training | Walks, 200 points | Walks, 1000 points | Cyclic | Monotonic |
| --- | --- | --- | --- | --- | --- | --- |
| network of the paper | 69,444 | 72 h | 0.7 % | 0.7 % | 1.5 % | 0.7 % |
| recurrent, 300 walks | 15,274 | 10 min | 1.4 % | 1.8 % | 12.1 % | 2.1 % |
| recurrent, 1000 walks | 15,274 | 8 min | 1.1 % | 1.2 % | 9.2 % | 2.5 % |
| recurrent, 3000 walks | 15,274 | 9 min | 1.0 % | 1.1 % | 8.8 % | 2.2 % |
| the same, longer | 15,274 | 5 min more | 1.1 % | 1.0 % | 7.8 % | 3.3 % |
| standard, 1000 walks | 1,348 | 6 min | 1.6 % | 2.3 % | 5.0 % | 1.6 % |

On the walks, a quarter of an hour of training gives a law that errs by 1 %, against 0.7 % for
three days. The standard law does with a fiftieth of the parameters of the paper's network what
the recurrent ones do with a fifth, a little less well.

**A wait is a path too.** By the error of the paper, which counts the repeated points, the
recurrent law of 1000 walks is far worse at 1000 points, $1.4\cdot10^{-3}$ for
$6.7\cdot10^{-5}$ on the points of the paths. The padding of the paper puts up to 470 points of
rest before a path, and this law, whose training paths all start at once, has never waited: its
state drifts before the loading begins. The longer training, with more repeated points, brings
the two measures together ($5.8\cdot10^{-5}$ and $4.3\cdot10^{-5}$). A law that will meet rests,
in a structure where some points wait for others, must be trained with rests.

## 4. More paths or more training

The errors on the points of the walks against the number of paths, with those of the network of
the paper (lines without marks):

```python
INK, MUTED = "#191919", "#666666"
COLOURS = {"published": "#257de0", "recurrent": "#f47230", "standard": "#00b894"}

fig = Figure(figsize=(6.4, 4.2), layout="constrained")
ax = fig.subplots()
for points, dash in ((200, "-"), (1000, "--")):
    row = f"walks, {points} points"
    label = (lambda name: name) if points == 200 else (lambda name: None)
    face = (lambda colour: colour) if points == 200 else (lambda colour: "white")
    errors = [results[f"recurrent, {n}"][row][1] for n in SIZES]
    ax.plot(SIZES, errors, "o", ls=dash, color=COLOURS["recurrent"], lw=2, ms=8,
            mfc=face(COLOURS["recurrent"]), label=label("recurrent"))  # fmt: skip
    for name, x, marker in (
        ("recurrent, longer", 1.15 * SIZES[-1], "D"),
        ("standard", SIZES[1], "s"),
    ):
        colour = COLOURS[name.split(",")[0]]
        ax.plot(x, results[name][row][1], marker, color=colour, ms=8, mfc=face(colour),
                label=label(name))  # fmt: skip
    ax.axhline(results["published"][row][1], color=COLOURS["published"], ls=dash, lw=1.5,
               label=label("network of the paper"))  # fmt: skip
    ax.annotate(f"{points} points", (SIZES[0], errors[0]), xytext=(0, 9),
                textcoords="offset points", color=MUTED)  # fmt: skip
ax.set(xscale="log", yscale="log", ylim=(4e-6, 6e-4), xlabel="paths of the training",
       ylabel="error on the points of the paths")  # fmt: skip
ax.set_xticks(SIZES, [str(n) for n in SIZES])
ax.minorticks_off()
ax.legend(frameon=False, fontsize=8, loc="upper right")
fig.savefig("learned_paths_curve.png", dpi=110)
```

```{image} _static/cases/learned_paths_curve.png
:alt: the error of the learned laws on walks held out, against the number of paths of their training, and that of the published network
```

Ten times more paths divide the error by two to three at the same training. From 1000 to 3000
walks the gain is small, while the network of the paper, trained some three hundred times
longer, keeps an error four times smaller, that is gaps half as large. Beyond a thousand paths,
what is short is the training or the network, not the data.

## 5. Paths of another kind

The walks turn back at every other step. A structure is loaded otherwise, along one direction for
long, then back. The cyclic test paths do this, and stay within the strains of the training:

```python
names = ("published", "recurrent, longer", "standard")
models = {"published": cp.published_network(archive), **{k: laws[k] for k in names[1:]}}
cyclic = tests["cyclic"]
data, mask = cyclic.dataset(), cyclic.mask()
stresses = {name: model.predict(data.strain, data.times) for name, model in models.items()}
errors = {name: cp.relative_errors(s, data.stress, mask) for name, s in stresses.items()}
rank = np.argsort(errors["recurrent, longer"])
for k in (rank[len(rank) // 2], rank[-1]):
    level = np.sqrt(np.mean(np.sum(cyclic.stress[k] ** 2, axis=-1)))
    print(f"cyclic path {cyclic.ids[k]}: stresses of {level:.0f} MPa, errors "
          + ", ".join(f"{name} {errors[name][k]:.1%}" for name in names))  # fmt: skip


def turns(paths):
    """The share of the steps of each path that go back on the one before."""
    steps = [np.diff(e, axis=0) for e in paths.strain]
    return np.mean([np.mean(np.sum(d[1:] * d[:-1], axis=1) < 0.0) for d in steps])


print(f"steps that turn back: {turns(held):.0%} on the walks, {turns(cyclic):.0%} on the cyclic")

fig = Figure(figsize=(9.0, 3.9), layout="constrained")
axes = fig.subplots(1, 2)
for ax, k in zip(axes, (rank[len(rank) // 2], rank[-1]), strict=True):
    n = cyclic.lengths[k]
    ax.plot(cyclic.stress[k][:, 0], color=INK, lw=3.5, alpha=0.35, label="finite elements")
    for name in names:
        ax.plot(stresses[name][k, :n, 0], color=COLOURS[name.split(",")[0]], lw=1.6,
                label={"published": "network of the paper"}.get(name, name))  # fmt: skip
    ax.set(title=f"cyclic path {cyclic.ids[k]}", xlabel="point of the path")
axes[0].set_ylabel("S11 (MPa)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=4, frameon=False)
fig.savefig("learned_paths_cyclic.png", dpi=110)
# cyclic path 11: stresses of 404 MPa, errors published 1.0%, recurrent, longer 5.8%, standard 4.1%
# cyclic path 16: stresses of 109 MPa, errors published 6.3%, recurrent, longer 37.4%, standard 15.1%
# steps that turn back: 50% on the walks, 3% on the cyclic
```

```{image} _static/cases/learned_paths_cyclic.png
:alt: the stress 11 along a middling and the worst cyclic path, by finite elements, by the network of the paper and by two laws of morphoGen
```

The recurrent laws, at 1 % on the walks, err by 8 % on the cycles and by 37 % on the worst. More
paths and more training on walks hardly help, and the error on the walks says nothing of it. The
standard law errs less, 5 %, with a tenth of the parameters: what the thermodynamics imposes
does not depend on the paths of the training. The network of the paper does best, 1.5 %.

Its training had one thing more, twelve cyclic paths, by which its authors meant to cover what the
walks do not. They are not the explanation: given ten times each to the longer training, they
bring the recurrent law of morphoGen from 7.8 to 7.4 % only (a run apart from this page). What
remains is the size of the network and the length of its training; this page does not tell the
two apart.

## 6. A strain that is held

The materials have no viscosity: a strain that is held must hold its stress. The walks of 200
points or fewer are followed by 500 points of rest:

```python
short = held.subset(held.lengths <= 200)
last, row = short.lengths - 1, np.arange(len(short))
rest = short.dataset(701)
size = np.sqrt(np.mean(np.sum(rest.stress[row, last] ** 2, axis=-1)))
for name, model in models.items():
    s = model.predict(rest.strain, rest.times)
    moved = [np.sqrt(np.mean(np.sum((s[row, last + n] - s[row, last]) ** 2, axis=-1))) / size
             for n in (1, 10, 100, 500)]  # fmt: skip
    print(f"{name:18s} after 1, 10, 100, 500 points: " + ", ".join(f"{m:.1%}" for m in moved))
# published          after 1, 10, 100, 500 points: 0.3%, 0.4%, 0.4%, 0.5%
# recurrent, longer  after 1, 10, 100, 500 points: 0.4%, 0.5%, 0.5%, 0.5%
# standard           after 1, 10, 100, 500 points: 0.2%, 1.0%, 3.5%, 7.0%
```

The recurrent networks have learned it from the repeated points. The standard law creeps: its
dissipation is smoothed about zero so that it can be trained (`smoothing`), and each point of rest
lets its internal variables yield a little. In a computation of a few hundred steps this
costs nothing; under thousands of small steps it would.

## 7. What the guards of the learned laws say

A learned law of morphoGen comes with guards ([theory, §223](theory.md#223-trusting-a-learned-law-held-out-paths-its-domain-conformal-bands-and-its-break-even-count-learningtrust)): the
domain of the strains of its training, outside of which it warns, and a conformal band, which
holds a whole new path with a probability given, here 90 %:

```python
law = laws["recurrent, longer"]
chosen = sets[SIZES[-1]]
domain = Domain.from_data(walks.subset(chosen["training"]).dataset(1000))
band = conformal_band(law, walks.subset(chosen["calibration"]).dataset(1000), level=0.9)
print("half widths of the band (MPa):", np.round(band.halfwidths[list(cp.STRESSES)], 1))
for name, paths in {"walks": held, **tests}.items():
    data = paths.dataset(1000)
    outside = np.mean(domain.excess(data.strain).max(axis=1) > 0.0)
    print(f"{name:10s} {band.covers(law, data):.1%} of the paths within the band, "
          f"{outside:.1%} leave the domain")  # fmt: skip

data = held.dataset(1000)
start = time.perf_counter()
law.predict(data.strain, data.times)
infer = (time.perf_counter() - start) / len(held)
training = laws[f"recurrent, {SIZES[-1]}"].metadata["cpu_s"] + law.metadata["cpu_s"]
solve = 3600.0 * cp.PAPER["path_hours"]
count = break_even(samples=SIZES[-1], solve=solve, train=training, infer=infer)
print(f"{1e3 * infer:.2g} ms a path of 1000 points; pays off after {count:.0f} paths")
# half widths of the band (MPa): [53.8 54.1 33.2  7.1]
# walks      89.5% of the paths within the band, 0.1% leave the domain
# random     100.0% of the paths within the band, 0.0% leave the domain
# cyclic     5.0% of the paths within the band, 0.0% leave the domain
# monotonic  30.0% of the paths within the band, 0.0% leave the domain
# 2.9 ms a path of 1000 points; pays off after 3000 paths
```

On the walks the band keeps its promise, 89.5 % for 90. On the cycles it holds one path in twenty,
and no guard says so: every strain of these paths lies in the domain. This is what the two
guards are, not a fault of theirs. The domain knows the strains and not their order, and the band's
promise is for paths drawn as those that calibrated it. A path of another kind has to be
recognized by the user.

At two hours of processor a path, the paper's figure, the training and the use of the law
cost nothing beside its 3000 training paths: the law pays off when it replaces more paths than
it was taught.

## 8. What to take from it

- **A thousand paths and ten minutes give a law at 1 %.** On paths like those of its training, a
  small recurrent network of morphoGen comes near one trained for three days.
- **An error is that of a kind of path.** The same law errs by 1 % on walks and by 8 % on cycles.
  Before a learned law goes into a structure, test it on paths taken from that structure, or
  computed to look like them; calibrate its band on them too.
- **The guards do not see the order of the strains.** Inside the domain and with a band at 90 %, a
  law can still be wrong by a third on a cycle.
- **Thermodynamics helps where the data are silent.** The standard law, the smallest, is the best
  of morphoGen's on the cycles and the monotonic paths. It sees each path seven times more slowly
  in its training, and its creep under rest is the price of its smoothing.
- **Teach the rests.** Paths padded with repeated points are cheap, and a recurrent law that has
  not seen them drifts.

## What is checked

The network of the paper, read from its file, gives on this page the errors that the paper prints,
5.2 for 4.3 and 1.4 for 1.5. The tests of morphoGen compute it again on the test paths, and
train the laws on a few walks. The trainings were run once, from one random start: differences
of a tenth of an error between two laws mean nothing here. The times are those of a cloud
processor.

## References

- L. Wu, V. D. Nguyen, N. G. Kilingar, L. Noels (2020), A recurrent neural network-accelerated
  multi-scale model for elasto-plastic heterogeneous materials subjected to random cyclic and
  non-proportional loading paths, *Computer Methods in Applied Mechanics and Engineering* 369,
  113234, [doi:10.1016/j.cma.2020.113234](https://doi.org/10.1016/j.cma.2020.113234); its data:
  Zenodo, [doi:10.5281/zenodo.3902663](https://doi.org/10.5281/zenodo.3902663), CC BY 4.0.
