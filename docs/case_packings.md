# Case study: the permeability of random packings of spheres

Fluids seep through packed beds of grains in filters, catalytic reactors,
chromatography columns, soils and sintered metals. For equal spheres the question is
old: how does the permeability k of a random packing depend on the fraction φ of the
volume that the spheres fill? Carman (1937) answered with a bundle of tortuous tubes,
k = d²(1 − φ)³ / (180 φ²) for spheres of diameter d. Seventy years later, flows solved
in the pores of many random packings gave the answer to a few per cent: van der Hoef,
Beetstra and Kuipers (2005) with the lattice Boltzmann method, Tenneti, Garg and
Subramaniam (2011) with an immersed boundary method, each fitting the drag of the
spheres on φ.

This case study does it again with morphoGen: packings of equal spheres generated at
fractions from 0.1 to 0.6 — random sequential addition up to 0.3, grown into dense
packings by the Lubachevsky–Stillinger algorithm beyond —, their pores on voxels, the
Stokes flow through them by the lattice Boltzmann method, and the drag of the spheres set
against the fits, with its uncertainties: the resolution of the spheres and the scatter
of the realizations.

The snippets follow each other in one session and take about ten minutes.

## 1. The packings

A periodic box five diameters wide holds a few tens of spheres at the lowest fraction
and well over a hundred at the highest. Random sequential addition drops the spheres one
by one where they do not overlap; it jams near 0.38. The Lubachevsky–Stillinger
algorithm grows the spheres of a hard-sphere fluid, which can fill up to 0.64 at random:

```python
import numpy as np
from matplotlib.figure import Figure

import morphogen as mg
from morphogen.homogenization import Material
from morphogen.homogenization.flow import permeability_tensor

BOX = 5.0  # the edge of the periodic box, in diameters of the spheres
PER_DIAMETER = 12  # voxels across a sphere
FLUID, SPHERES = Material(void=True), Material(young=1.0, poisson=0.3)


def packing(fraction, seed, per_diameter=PER_DIAMETER):
    """A random packing of spheres of diameter 1 in a periodic box, on voxels: 1 the spheres."""
    method = "rsa" if fraction <= 0.3 else "lubachevsky_stillinger"
    model = mg.models.HardcoreSpheres(radius=0.5, volume_fraction=fraction, method=method)
    micro = model.generate(mg.Domain.cube(BOX, periodic=True), seed=seed)
    return micro.voxelize(shape=int(BOX * per_diameter))


image = packing(0.4, seed=0)
print(image.shape, round(float(np.mean(image.data == 1)), 3))  # (60, 60, 60) 0.4
fig = Figure(figsize=(4.0, 4.0), layout="constrained")
ax = fig.subplots()
ax.imshow(image.data[:, :, image.shape[2] // 2].T, origin="lower", cmap="Greys",
          extent=(0, BOX, 0, BOX))  # fmt: skip
ax.set(title="a section of a packing at 40 %", xlabel="x / d", ylabel="y / d")
fig.savefig("packings_section.png", dpi=150)
```

![a section through a random packing of spheres filling 40 % of the volume](_static/cases/packings_section.png)

## 2. The flow and the drag

The lattice Boltzmann method marches a creeping flow through the pores to its steady
state, under a mean pressure gradient along an axis; Darcy's law, U = −(k / μ) ∇p for
the superficial velocity U, gives the permeability (in units of the diameter squared,
those of the box). The packings are statistically isotropic, so that one axis
suffices for each. The fits are written for the drag: the force of the fluid on a sphere
over the Stokes drag of a lone sphere at the superficial velocity, K = d² / (18 φ k) —
the whole pressure gradient is held by the spheres. That of van der Hoef et al. leaves
out the share of the mean pressure gradient, a factor 1 − φ:

```python
def drag_of(fraction, permeability):
    """The drag K of the spheres over that of a lone sphere at the superficial velocity."""
    return 1.0 / (18.0 * fraction * permeability)


def carman(phi):
    return 10.0 * phi / (1.0 - phi) ** 3


def van_der_hoef(phi):  # their F, without the mean pressure gradient: over 1 - phi
    return (10.0 * phi / (1.0 - phi) ** 2 + (1.0 - phi) ** 2 * (1.0 + 1.5 * phi**0.5)) / (1.0 - phi)


def tenneti(phi):  # their fit in the limit of a vanishing Reynolds number
    return (1.0 + 5.81 * phi) / (1.0 - phi) ** 3 + 0.48 * phi ** (1.0 / 3.0) / (1.0 - phi) ** 4


def flow(image):
    """The permeability of a packing along x, in units of the diameter squared (those of
    the box)."""
    out = permeability_tensor(image, {0: FLUID, 1: SPHERES}, axes=(0,))
    return out["tensor"][0, 0]


k = flow(image)
print(f"k / d² {k:.5f}   K {drag_of(0.4, k):.1f}   van der Hoef {van_der_hoef(0.4):.1f}"
      f"   Tenneti {tenneti(0.4):.1f}   Carman {carman(0.4):.1f}")  # fmt: skip
# k / d² 0.00697   K 19.9   van der Hoef 19.7   Tenneti 18.1   Carman 18.5
```

## 3. The resolution

A flow in the pores is only as good as the walls are resolved: at 40 %, the throats
between the spheres are a fraction of their diameter. The same packing at 8, 12 and 16
voxels per diameter shows how fast the permeability settles:

```python
for per_diameter in (8, 12, 16):
    k = flow(packing(0.4, seed=0, per_diameter=per_diameter))
    print(f"{per_diameter:2d} voxels per diameter:  K {drag_of(0.4, k):.2f}")
#  8 voxels per diameter:  K 19.30
# 12 voxels per diameter:  K 19.93
# 16 voxels per diameter:  K 20.15
```

The drag changes by 3 % from 8 to 12 voxels per diameter, by 1 % from 12 to 16: twelve
suffice here.

## 4. From dilute to dense

Three realizations at each fraction give the mean and the scatter of the drag:

```python
FRACTIONS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
SEEDS = (0, 1, 2)
drags = {}
for phi in FRACTIONS:
    drags[phi] = np.array([drag_of(phi, flow(packing(phi, seed))) for seed in SEEDS])
    mean, spread = drags[phi].mean(), drags[phi].std(ddof=1)
    print(f"phi {phi:.1f}  K {mean:6.2f} ± {spread:4.2f}   van der Hoef {van_der_hoef(phi):6.2f}"
          f"   Tenneti {tenneti(phi):6.2f}   Carman {carman(phi):6.2f}")  # fmt: skip
# phi 0.1  K   2.97 ± 0.42   van der Hoef   2.70   Tenneti   2.51   Carman   1.37
# phi 0.2  K   5.57 ± 0.32   van der Hoef   5.24   Tenneti   4.91   Carman   3.91
# phi 0.3  K  10.65 ± 0.03   van der Hoef  10.02   Tenneti   9.34   Carman   8.75
# phi 0.4  K  20.08 ± 0.15   van der Hoef  19.69   Tenneti  18.12   Carman  18.52
# phi 0.5  K  40.85 ± 1.00   van der Hoef  41.03   Tenneti  37.34   Carman  40.00
# phi 0.6  K  94.77 ± 4.14   van der Hoef  94.61   Tenneti  85.91   Carman  93.75

fig = Figure(figsize=(6.4, 4.4), layout="constrained")
ax = fig.subplots()
phi = np.linspace(0.05, 0.62, 100)
ax.semilogy(phi, van_der_hoef(phi), color="C0", label="van der Hoef et al. (2005)")
ax.semilogy(phi, tenneti(phi), "--", color="C2", label="Tenneti et al. (2011)")
ax.semilogy(phi, carman(phi), ":", color="0.3", label="Carman (1937)")
ax.errorbar(FRACTIONS, [drags[p].mean() for p in FRACTIONS],
            yerr=[2 * drags[p].std(ddof=1) for p in FRACTIONS], fmt="o", color="C3",
            capsize=3, label="morphoGen, three packings each")  # fmt: skip
ax.set(xlabel="volume fraction of the spheres φ", ylabel="drag K = d² / (18 φ k)",
       title="the drag of random packings of spheres")  # fmt: skip
ax.legend(fontsize=8)
fig.savefig("packings_drag.png", dpi=150)
```

![the drag of random packings of equal spheres against their volume fraction, with the fits of the literature](_static/cases/packings_drag.png)

The drag grows thirtyfold from 10 % to 60 %, and the packings of morphoGen follow the fit
of van der Hoef et al. over the whole range: within 2 % from 40 % on, 6 % to 10 % above
it in the dilute packings, where a box of five diameters holds a few tens of spheres and
the realizations scatter by as much. Their simulations themselves (their Table 1: at
each fraction, the mean of 10 to 30 flows through packings of 54 spheres, which the fit
follows within 3 %) lie closer: the packings of morphoGen come within 2 % of them from 40 % on (+1 %, +2 %
and −2 % at 40, 50 and 60 %), 3 % above at 30 % (2 % for the grown packings of section 5,
the hard-sphere fluid of their own packings), 5 % and 10 % above at 20 and 10 %, within
the scatter of three realizations there. The fit of Tenneti et al., from another method,
lies 5 % to 10 % below that of van der Hoef et al.: the spread of the literature itself.
Carman's law, the tubes of a dense bed, holds where it was made, in the dense packings,
and fails in the dilute ones, where the spheres no longer make tubes but stand in the
flow one by one.

## 5. Does the arrangement matter?

At 30 %, both algorithms make packings: random sequential addition, and the growth of
the Lubachevsky–Stillinger algorithm, which lets the spheres move as they grow — the
equilibrium hard-sphere fluid. Their spheres sit differently, their contacts and gaps
too; the drag does not care much:

```python
grown = []
for seed in SEEDS:
    model = mg.models.HardcoreSpheres(
        radius=0.5, volume_fraction=0.3, method="lubachevsky_stillinger"
    )
    micro = model.generate(mg.Domain.cube(BOX, periodic=True), seed=seed)
    grown.append(drag_of(0.3, flow(micro.voxelize(shape=int(BOX * PER_DIAMETER)))))
print(f"phi 0.3  addition {drags[0.3].mean():.2f} ± {drags[0.3].std(ddof=1):.2f}"
      f"   growth {np.mean(grown):.2f} ± {np.std(grown, ddof=1):.2f}")  # fmt: skip
# phi 0.3  addition 10.65 ± 0.03   growth 10.48 ± 0.30
```

The two arrangements differ by 2 %, within the scatter of the grown packings.

## 6. What the case shows

Equal spheres at random hold a fluid with a drag that their fraction alone fixes, to
within the scatter of small boxes; that is why one formula can serve a whole field. The
fits of the literature came from hundreds of particle-resolved flows; here three packings
per fraction, solved in minutes, find them within their scatter. The same snippets take
any other packing that morphoGen generates — spheres of several sizes, overlapping
grains, fibres, sintered necks — for which no fit exists: that is where they are useful.

## References

* P. C. Carman, Fluid flow through granular beds, *Transactions of the Institution of
  Chemical Engineers* 15 (1937) 150–166.
* M. A. van der Hoef, R. Beetstra, J. A. M. Kuipers, Lattice-Boltzmann simulations of
  low-Reynolds-number flow past mono- and bidisperse arrays of spheres: results for the
  permeability and drag force, *Journal of Fluid Mechanics* 528 (2005) 233–254.
* S. Tenneti, R. Garg, S. Subramaniam, Drag law for monodisperse gas–solid systems using
  particle-resolved direct numerical simulation of flow past fixed assemblies of
  spheres, *International Journal of Multiphase Flow* 37 (2011) 1072–1092.
* B. D. Lubachevsky, F. H. Stillinger, Geometric properties of random disk packings,
  *Journal of Statistical Physics* 60 (1990) 561–583.
* S. Torquato, *Random Heterogeneous Materials: Microstructure and Macroscopic
  Properties*, Springer (2002).
