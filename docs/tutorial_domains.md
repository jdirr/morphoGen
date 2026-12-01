# Tutorial: magnetic domains

A ferromagnet is not uniformly magnetized: below the scale of its grains it splits into
domains, separated by walls, which lower the energy of the field that its magnetization
makes around it — and which move, turn and nucleate when a field is applied, which
makes its hysteresis. This tutorial computes the domains of three microstructures by
micromagnetics on voxels ([theory notes](theory.md), §138): the flux-closure domains of
a platelet of permalloy, the hysteresis of a nanocrystalline magnet whose grains are
coupled or not by their exchange, the reversal in time of a small particle of cobalt,
particles that the heat turns, the strains of the domains of nickel under stress, and the
first-order reversal curves of the magnet.

The snippets follow each other in one session and take about two minutes and a half in
all.

## 1. The domains of a soft platelet

A square of permalloy, 160 nm wide and 12 nm thick, in a periodic cell padded with
vacuum: without anisotropy, its domains are set by the exchange and by the field of its
own magnetization. Relaxed from a vortex, the magnetization closes its flux in four
triangular domains around a core that points out of the plane (Landau's state); relaxed
from a uniform state along x, it keeps a large moment, its ends curling (an S state) —
a state of higher energy, which the field of its poles costs.

```python
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from morphogen.image import VoxelImage
from morphogen.homogenization.micromagnetics import (
    Ferromagnet,
    Micromagnet,
    domain_colours,
    hysteresis,
    loop_fields,
)

permalloy = Ferromagnet(saturation=8.6e5, exchange=1.3e-11)  # A/m, J/m: soft
n, side, thick = 64, 40, 3  # voxels of 4 nm, below its exchange length of 5.3 nm
phases = np.zeros((n, n, thick + 3), dtype=np.uint8)
lo = (n - side) // 2
phases[lo : lo + side, lo : lo + side, 1 : 1 + thick] = 1
platelet = Micromagnet(VoxelImage(phases, 4e-9, periodic=True), {1: permalloy})
x = np.arange(n) - n / 2 + 0.5
X, Y = np.meshgrid(x, x, indexing="ij")
r = np.hypot(X, Y)
vortex = np.stack([-Y / r, X / r, np.full_like(r, 0.2)], axis=-1)[:, :, None, :]
states = {}
for name, first in (("Landau", vortex), ("S", (1.0, 0.1, 0.0))):
    m = platelet.initial(np.broadcast_to(first, (*phases.shape, 3)))
    states[name], _ = platelet.relax(m, (0.0, 0.0, 0.0), tol=1e-4)
    energy = platelet.energies(states[name], (0.0, 0.0, 0.0))
    moment = platelet.mean(states[name]) / permalloy.saturation / np.mean(phases == 1)
    print(f"{name}: energy {energy['total']:.3e} J, moment {np.round(moment, 2)}")

fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.0), layout="constrained")
for ax, (name, m) in zip(axes, states.items()):
    rgb = domain_colours(m[:, :, 2], phases[:, :, 2] == 1)
    ax.imshow(np.transpose(rgb, (1, 0, 2)), origin="lower", interpolation="nearest")
    ax.set_title(f"{name} state", fontsize=10)
    ax.set_axis_off()
fig.savefig("domains_platelet.png", dpi=110)
```

```{image} _static/tutorial/domains_platelet.png
:alt: the Landau flux-closure state and the S state of a permalloy platelet
:class: tutorial-figure
```

The hue is the direction of the magnetization in the plane, the lightness its component
out of it (white up): the Landau state has the lower energy, its walls the price of a
flux closed inside the platelet.

## 2. A nanocrystalline magnet

Thirty grains of Nd₂Fe₁₄B, ten nanometres across, their easy axes at random: a hard
magnet, its anisotropy field `H_K` near 7 T. Decoupled — a nonmagnetic phase at their
boundaries (`coupling=0`) — the grains reverse one by one as the particles of Stoner and
Wohlfarth: a remanence of half the saturation. Coupled by their exchange, they turn
together near the remanence, which rises (Kneller and Hawig's remanence enhancement),
and reverse at a lower field, nucleated at their boundaries.

```python
import morphogen as mg

ndfeb = Ferromagnet(saturation=1.28e6, exchange=7.7e-12, anisotropy=4.3e6)
grains = mg.models.Voronoi(n_cells=30, crystal_orientations=True).generate(
    mg.Domain.cube(32e-9, periodic=True), seed=5
)
magnet, labels = grains.voxelize(shape=16), grains.labels(shape=16).data
fields = loop_fields(6e6, 12)  # from 6 MA/m to -6 MA/m along z, and back
loops = {}
for coupling in (0.0, 1.0):
    loops[coupling] = hysteresis(magnet, {1: ndfeb}, fields, grains=labels,
                                 orientations=grains.orientations, coupling=coupling)  # fmt: skip
    loop = loops[coupling]
    print(f"coupling {coupling}: remanence {loop.remanence:.2f},",
          f"coercive field {loop.coercivity / ndfeb.anisotropy_field:.2f} H_K")  # fmt: skip

fig, ax = plt.subplots(figsize=(5.0, 3.8), layout="constrained")
mu0 = 4e-7 * np.pi
for coupling, style in ((0.0, "s--"), (1.0, "o-")):
    loop = loops[coupling]
    label = "grains coupled" if coupling else "grains decoupled"
    ax.plot(mu0 * loop.along, loop.magnetization, style, ms=3, label=label)
ax.set_xlabel("applied field μ0H (T)")
ax.set_ylabel("M / Ms along the field")
ax.grid(True, lw=0.4, alpha=0.5)
ax.legend(frameon=False)
fig.savefig("domains_loops.png", dpi=110)
```

```{image} _static/tutorial/domains_loops.png
:alt: the hysteresis loops of a nanocrystalline magnet, its grains coupled or not
:class: tutorial-figure
```

## 3. A reversal in time

A cube of cobalt 16 nm wide, magnetized along its easy axis z, under a field of 1 T
pointing the other way — beyond its switching field, the anisotropy field of 0.64 T: the Landau-Lifshitz-Gilbert equation
follows its magnetization as it precesses away from the axis and reverses, damped by `α
= 0.1`, in a fraction of a nanosecond.

```python
cobalt = Ferromagnet(saturation=1.4e6, exchange=3.0e-11, anisotropy=4.5e5)
cube = Micromagnet(VoxelImage(np.ones((8, 8, 8), dtype=np.uint8), 2e-9, periodic=True),
                   {1: cobalt})  # fmt: skip
tilted = cube.initial((0.05, 0.0, 1.0))  # a little off the axis
field = (0.0, 0.0, -1.0 / mu0)  # A/m
run = cube.llg(tilted, field, 1.0e-9, damping=0.1, tol=1e-5)
mz = run.means[:, 2] / cobalt.saturation
half = run.times[np.argmax(mz < 0.0)]
print(f"m_z crosses zero after {half * 1e12:.0f} ps, ends at {mz[-1]:.3f}")

fig, ax = plt.subplots(figsize=(5.0, 3.4), layout="constrained")
ax.plot(run.times * 1e9, run.means / cobalt.saturation, lw=1.0)
ax.legend(["m_x", "m_y", "m_z"], frameon=False)
ax.set_xlabel("time (ns)")
ax.set_ylabel("mean magnetization / Ms")
ax.grid(True, lw=0.4, alpha=0.5)
fig.savefig("domains_reversal.png", dpi=110)
```

```{image} _static/tutorial/domains_reversal.png
:alt: the precession and the reversal of the magnetization of a cobalt cube in time
:class: tutorial-figure
```

## 4. At a temperature

A grain small enough is a single domain whose magnetization the heat turns:
`temperature=` adds to the field of each voxel the thermal field of Brown, which the
damping dissipates, and its equilibrium is Boltzmann's. A cube of ferrite 5 nm wide,
whose anisotropy keeps its magnetization along z behind a barrier of two `k_B T` at
300 K, flips from one direction to the other at random (Néel and Brown's relaxation),
and 512 such cubes without anisotropy, side by side and independent (`dipolar=False`),
take in a field the mean magnetization of Langevin, `coth ξ − 1/ξ` with `ξ = μ0 Ms V H /
k_B T`: superparamagnetism.

```python
from morphogen.homogenization.micromagnetics import BOLTZMANN, GAMMA0

side, kt = 5e-9, BOLTZMANN * 300.0
ferrite = Ferromagnet(saturation=4.8e5, exchange=0.0, anisotropy=2.0 * kt / side**3)
one = Micromagnet(VoxelImage(np.ones((1, 1, 1), dtype=np.uint8), side, periodic=True),
                  {1: ferrite}, dipolar=False)  # fmt: skip
flips = one.llg(one.initial((0.0, 0.0, 1.0)), (0.0, 0.0, 0.0), 8e-9, damping=0.1,
                temperature=300.0, seed=3, max_steps=10**6)  # fmt: skip
soft = Ferromagnet(saturation=4.8e5, exchange=0.0)
cubes = Micromagnet(VoxelImage(np.ones((8, 8, 8), dtype=np.uint8), side, periodic=True),
                    {1: soft}, dipolar=False)  # fmt: skip
thermal = kt / (mu0 * soft.saturation * side**3)  # the field of ξ = 1 (A/m)
ratios, means = [1.0, 2.0, 4.0, 8.0], []
for xi in ratios:
    relax = 2.0 / (GAMMA0 * xi * thermal)  # (the damping time at α = 1)
    run = cubes.llg(cubes.initial((0.0, 0.0, 1.0)), (0.0, 0.0, xi * thermal), 20 * relax,
                    damping=1.0, temperature=300.0, seed=int(xi))  # fmt: skip
    means.append(run.means[run.times > 5 * relax, 2].mean() / soft.saturation)
print("mean m_z:", np.round(means, 3))

fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.4), layout="constrained")
left.plot(flips.times * 1e9, flips.means[:, 2] / ferrite.saturation, lw=0.5)
left.set_xlabel("time (ns)")
left.set_ylabel("m_z of one cube")
xi = np.linspace(0.05, 9.0, 200)
right.plot(xi, 1.0 / np.tanh(xi) - 1.0 / xi, "-", label="Langevin")
right.plot(ratios, means, "o", label="512 cubes at 300 K")
right.set_xlabel("μ0 Ms V H / k_B T")
right.set_ylabel("mean m_z")
right.legend(frameon=False)
for ax in (left, right):
    ax.grid(True, lw=0.4, alpha=0.5)
fig.savefig("domains_thermal.png", dpi=110)
```

```{image} _static/tutorial/domains_thermal.png
:alt: a cube of ferrite flipping at random at 300 K, and the mean magnetization of 512 cubes against Langevin's
:class: tutorial-figure
```

The fluctuations take small steps — a turn of 0.05 at most —: the averages of the steps
of Heun converge to Boltzmann's as their length, within half a percent by default
([theory notes](theory.md), §138).

## 5. Magnetostriction

A magnetized crystal strains: iron stretches along its cube axes and contracts along
their diagonals, nickel contracts along both (`magnetostriction=(λ100, λ111)`, the free
strains of Becker and Döring). The domains of a polycrystal strain with their
magnetization, and along a loop the strain along the field draws a butterfly. A stress
turns the domains in return (the Villari effect): its energy `−σ : ε*(m)` is an
anisotropy, easy along a stress `σ` for which `λσ > 0`.

```python
nickel = Ferromagnet(saturation=4.9e5, exchange=9.0e-12, anisotropy=-5.7e3, law="cubic",
                     magnetostriction=(-45.9e-6, -24.3e-6))  # fmt: skip
polycrystal = mg.models.Voronoi(n_cells=30, crystal_orientations=True).generate(
    mg.Domain.cube(64e-9, periodic=True), seed=5
)
sample, crystals = polycrystal.voxelize(shape=16), polycrystal.labels(shape=16).data
fields = loop_fields(0.02 / mu0, 10)  # from 20 mT to -20 mT along z, and back
stressed = {}
for sigma in (0.0, -50e6, 50e6):  # along the field (Pa): none, a compression, a tension
    stressed[sigma] = hysteresis(sample, {1: nickel}, fields, grains=crystals,
                                 orientations=polycrystal.orientations,
                                 stress=np.diag([0.0, 0.0, sigma]))  # fmt: skip
    loop = stressed[sigma]
    print(f"σ = {sigma / 1e6:+.0f} MPa: remanence {loop.remanence:.2f}, strain along the",
          f"field {1e6 * loop.magnetostriction[0]:.1f} ppm at saturation,",
          f"{1e6 * loop.magnetostriction_remanence:.1f} ppm at remanence")  # fmt: skip
print(f"random grains at saturation: {1e6 * nickel.polycrystal_magnetostriction:.1f} ppm")

fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.6), layout="constrained")
for sigma, style in ((0.0, "o-"), (-50e6, "s--"), (50e6, "^:")):
    loop, label = stressed[sigma], f"σ = {sigma / 1e6:+.0f} MPa"
    left.plot(1e3 * mu0 * loop.along, loop.magnetization, style, ms=3, label=label)
    right.plot(1e3 * mu0 * loop.along, 1e6 * loop.magnetostriction, style, ms=3, label=label)
left.set_ylabel("M / Ms along the field")
right.set_ylabel("strain along the field (ppm)")
for ax in (left, right):
    ax.set_xlabel("applied field μ0H (mT)")
    ax.grid(True, lw=0.4, alpha=0.5)
    ax.legend(frameon=False, fontsize=8)
fig.savefig("domains_magnetostriction.png", dpi=110)
```

```{image} _static/tutorial/domains_magnetostriction.png
:alt: the loops of a polycrystal of nickel and its strain along the field, under no stress, a compression and a tension along the field
:class: tutorial-figure
```

At saturation the polycrystal contracts by 34 ppm along the field (random grains, `(2
λ100 + 3 λ111) / 5`: 33 ppm), and at remanence, its domains back along the easy axes
nearest to the field, by 14 ppm: the butterfly. Compressed along the field, nickel keeps
its domains along it — a remanence near one, its strain unchanged —; stretched, it turns
them across the field at remanence, its magnetization along the field gone and its
strain of the other sign, 17 ppm: half the saturation magnetostriction the other way, as
for domains normal to the field. The strain of a state is the mean of the free strains of
its voxels (exact for a cell of uniform elasticity); `elasticity=(young, poisson)` adds the
stresses of their incompatibility, by which the domains interact (a homogeneous
elasticity, solved by FFT: [theory notes](theory.md), §138).

## 6. First-order reversal curves

A loop shows how a magnet switches on the whole; first-order reversal curves show how its
parts do (Mayergoyz 1986; Pike, Roberts and Verosub 1999). From each field `H_r` of the
descending branch, the domains go back up to the saturation, and the FORC distribution
`ρ = −½ ∂²M/∂H_a ∂H_r` maps the irreversible switching in coercive fields `H_c = (H_a −
H_r) / 2` and interaction fields `H_u = (H_a + H_r) / 2`: independent particles of square
loops put their volume at their switching field on `H_u = 0`. The grains of Nd₂Fe₁₄B of
section 2, decoupled and coupled:

```python
from matplotlib.colors import TwoSlopeNorm
from morphogen.homogenization.micromagnetics import reversal_curves

diagrams = {}
for coupling in (0.0, 1.0):
    curves = reversal_curves(magnet, {1: ndfeb}, 6e6, 16, grains=labels,
                             orientations=grains.orientations, coupling=coupling)  # fmt: skip
    hc, hu, rho = diagrams[coupling] = curves.distribution()
    peak = np.nanargmax(rho)
    print(f"coupling {coupling}: most grains switch at {hc.flat[peak] / ndfeb.anisotropy_field:.2f}",
          f"H_K, the irreversible share {np.nansum(rho) * curves.step**2:.2f}")  # fmt: skip

fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.0), layout="constrained", sharey=True)
scale = ndfeb.anisotropy_field
for ax, (coupling, (hc, hu, rho)) in zip(axes, diagrams.items()):
    ok = np.isfinite(rho)
    top = np.abs(rho[ok]).max() * scale**2
    ax.tricontourf(hc[ok] / scale, hu[ok] / scale, rho[ok] * scale**2, levels=16, cmap="RdBu_r",
                   norm=TwoSlopeNorm(0.0, -top, top))  # fmt: skip
    ax.set_title("grains coupled" if coupling else "grains decoupled", fontsize=10)
    ax.set_xlabel("coercive field H_c / H_K")
    ax.set(xlim=(0.0, 1.0), ylim=(-0.5, 0.5), aspect="equal")
axes[0].set_ylabel("interaction field H_u / H_K")
fig.savefig("domains_forc.png", dpi=110)
```

```{image} _static/tutorial/domains_forc.png
:alt: the FORC diagrams of grains of Nd2Fe14B decoupled and coupled by their exchange
:class: tutorial-figure
```

Decoupled, the grains switch one by one near half their anisotropy field, as the
particles of Stoner and Wohlfarth of random axes (0.48 `H_K`), on `H_u = 0`: they do not
act on each other. Coupled, they switch together, at a fifth of it — the nucleation at
their boundaries spreads through the exchange — and a larger share of the magnetization
switches irreversibly. The grid of the curves sets the resolution of the diagram (its
cells, `2 × 6 MA/m / 16` wide here); `ReversalCurves.rows` gives the curves themselves.

## Where next

* The tool *Magnetic domains* of the interface (tab Physics) draws the loop of a
  polycrystal, of particles or of a morphology of the workspace, and the domains along it
  (the butterfly of a magnetostrictive magnet, under a stress, its domains interacting by
  their strains), their reversal in time after the field is reversed (at a temperature
  too), or their first-order reversal curves and their FORC diagram.
* `demagnetizing=` gives a specimen its shape (a sphere, a thin film), `Micromagnet.llg`
  a field that changes in time (a function of time) and, with a `temperature`, the
  thermal fluctuations of the domains (superparamagnetism, thermally activated
  reversal), and `cubic` anisotropy the easy axes of iron and nickel.
* In a configuration, the property `hysteresis` gives the magnetostriction of a
  magnetostrictive phase along its loop (`hysteresis.magnetostriction`...), under the
  `stress` of `homogenization.micromagnetics` (and, with `elastic`, the interaction of
  its domains), and the property `reversal_curves` the curves, their FORC distribution
  and its peak.
* [Theory notes](theory.md) §138: the energy, the demagnetizing field by FFT, the
  relaxation and the dynamics, the thermal fluctuations, the magnetostriction and the
  microelasticity of the domains, the first-order reversal curves, and their exact
  checks.
