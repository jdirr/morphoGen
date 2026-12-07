# Tutorial: a battery electrode, from its particles to its tortuosity

In a lithium-ion cell, the ions cross each electrode through the electrolyte that fills
its pores, between the particles of active material. The pores wind: the effective
conductivity of the electrolyte in them is κ₀ ε / τ, its own conductivity κ₀ times the
porosity ε over a tortuosity τ. The models of porous electrodes take τ = ε^−1/2, the
relation of Bruggeman (1935) for insulating spheres; measurements on real electrodes found
them more tortuous, often much more (Thorat et al. 2009), and anisotropic when their
particles are flakes laid flat by the calendering (Ebner et al. 2014). This tutorial
computes the tortuosity of electrodes from their microstructure: packings of spheres set
against Bruggeman's relation, flakes of graphite flat or standing, the carbon and binder
that bridge the particles, and what each does to the resistance of an electrode to its
ions.

The snippets follow each other in one session and take about seven minutes in all.

## 1. Spheres: Bruggeman's relation

The active particles are packed densely in a periodic box of five diameters, by
hard-particle Monte Carlo, at fractions from 30 % to 55 %. The electrolyte in the pores
conducts, the particles are insulating; the conduction tensor of the pores gives the
tortuosity along each axis, ε κ₀ / κ, the MacMullin number N_M = κ₀ / κ = τ / ε:

```python
import numpy as np
from matplotlib.figure import Figure

import morphogen as mg
from morphogen.analysis import closing
from morphogen.homogenization import VOID, Material, homogenize

BOX = 5.0  # the edge of the periodic box, in diameters of the particles
VOXELS = 80  # along the edge: 16 voxels across a particle
ELECTROLYTE = Material(conductivity=1.0)  # its conductivity κ₀ the unit


def electrode(fraction, shape="sphere", aspect_ratio=None, orientation="random", seed=0):
    """Particles packed densely at a volume fraction, on voxels: 1 the particles."""
    model = mg.models.Granular(shape=shape, aspect_ratio=aspect_ratio, orientation=orientation,
                               diameter=1.0, packing="dense", volume_fraction=fraction)  # fmt: skip
    return model.generate(mg.Domain.cube(BOX, periodic=True), seed=seed).voxelize(shape=VOXELS)


def tortuosity(image, phases=None):
    """The porosity and the tortuosities along x, y and z: ε κ₀ / κ_ii."""
    phases = phases or {0: ELECTROLYTE, 1: VOID}
    out = homogenize(image, phases, properties=["conductivity_tensor"])
    tensor = np.asarray(out["conductivity_tensor.periodic"]["tensor"])
    porosity = float(np.mean(np.asarray(image.data) == 0))
    return porosity, porosity / np.diag(tensor)


spheres = []
for fraction in (0.3, 0.4, 0.5, 0.55):
    porosity, tau = tortuosity(electrode(fraction))
    spheres.append((porosity, tau.mean()))
    print(f"porosity {porosity:.2f}  tortuosity {tau.mean():.2f}  (x {tau[0]:.2f} y {tau[1]:.2f}"
          f" z {tau[2]:.2f})  Bruggeman {porosity**-0.5:.2f}")  # fmt: skip
eps, tau = np.array(spheres).T
alpha = -np.sum(np.log(tau) * np.log(eps)) / np.sum(np.log(eps) ** 2)
print(f"the packings of spheres: tau = eps^-{alpha:.2f}")
# porosity 0.70  tortuosity 1.18  (x 1.18 y 1.18 z 1.17)  Bruggeman 1.20
# porosity 0.60  tortuosity 1.24  (x 1.23 y 1.26 z 1.24)  Bruggeman 1.29
# porosity 0.50  tortuosity 1.34  (x 1.35 y 1.34 z 1.33)  Bruggeman 1.41
# porosity 0.45  tortuosity 1.41  (x 1.40 y 1.41 z 1.41)  Bruggeman 1.49
# the packings of spheres: tau = eps^-0.43
```

The packings of spheres are isotropic, to the scatter of a box of a hundred particles,
and close to Bruggeman's relation, a little below it: the exponent comes out at 0.43
against 1/2, the tortuosity within 6 % of the relation down to a porosity of 45 %. That
is the case for which the relation was made — insulating spheres in a conducting
matrix —, and the reason the models of electrodes adopt it. Bruggeman added the spheres
a few at a time to a matrix that already held smaller ones, spheres of every size; a
packing of one size is a little less tortuous.

## 2. Flakes: flat or standing

The particles of graphite in a negative electrode are flakes, which the calendering of the
electrode lays flat. Spheroids of an aspect ratio (their thickness over their diameter)
from 1 to 1/4, aligned with their short axis along the thickness z of the electrode,
packed at 45 %, show what the shape does; the flakes of an aspect ratio of 1/4 turned at
random show what the alignment does:

```python
FRACTION = 0.45
flakes = {}
for ratio in (1.0, 0.5, 0.25):
    porosity, tau = tortuosity(electrode(FRACTION, "spheroid", ratio, "aligned"))
    flakes[ratio] = (porosity, 0.5 * (tau[0] + tau[1]), tau[2])
    print(f"aspect ratio {ratio:.2f}  tortuosity in the plane {flakes[ratio][1]:.2f}"
          f"  through the thickness {flakes[ratio][2]:.2f}")  # fmt: skip
porosity, tau = tortuosity(electrode(FRACTION, "spheroid", 0.25, "random"))
turned = (porosity, tau.mean())
print(f"turned at random      tortuosity {turned[1]:.2f}   Bruggeman {porosity**-0.5:.2f}")
# aspect ratio 1.00  tortuosity in the plane 1.29  through the thickness 1.28
# aspect ratio 0.50  tortuosity in the plane 1.20  through the thickness 1.63
# aspect ratio 0.25  tortuosity in the plane 1.15  through the thickness 2.53
# turned at random      tortuosity 1.51   Bruggeman 1.35
```

The thinner the flakes, the longer the way across them: through the thickness, the
tortuosity of the flakes of 1/4 is twice that of the spheres, and twice their own along
the plane, where the flakes hardly stand in the way. Turned at random, the same flakes
make an isotropic electrode, between the two, and more tortuous than Bruggeman's
relation has it, by an eighth — as the measurements of Thorat et al. found for
particles that are not spheres. The tortuosity through the thickness is the one that counts, since the ions cross the electrode from the
separator to the current collector — and it is that of flat flakes that the calendering
makes. Standing flakes turn the anisotropy to advantage: their tortuosity through the
thickness is that of the flat ones along their plane, the reason why Billaud et al.
(2016) stood flakes of graphite on end with a magnetic field:

```python
fig = Figure(figsize=(9.6, 3.4), layout="constrained")
axes = fig.subplots(1, 3)
cases = (("spheres", electrode(FRACTION)),
         ("flakes laid flat", electrode(FRACTION, "spheroid", 0.25, "aligned")))  # fmt: skip
for ax, (title, image) in zip(axes[:2], cases, strict=True):
    ax.imshow(np.asarray(image.data)[:, VOXELS // 2, :].T, origin="lower", cmap="Greys",
              extent=(0, BOX, 0, BOX))  # fmt: skip
    ax.set(title=title, xlabel="x / d", ylabel="z / d, through the thickness")
ratios = np.array(list(flakes))
ax = axes[2]
ax.plot(ratios, [flakes[r][2] for r in ratios], "o-", color="C3", label="through the thickness")
ax.plot(ratios, [flakes[r][1] for r in ratios], "s-", color="C0", label="along the plane")
ax.plot([0.25], [turned[1]], "D", color="C2", label="turned at random")
ax.axhline(flakes[1.0][0] ** -0.5, color="0.4", ls=":", lw=1, label="Bruggeman")
ax.set(xlabel="aspect ratio of the particles", ylabel="tortuosity τ", xlim=(1.05, 0.2),
       title=f"particles at {FRACTION:.0%}")  # fmt: skip
ax.legend(fontsize=7)
fig.savefig("battery_flakes.png", dpi=150)
```

![sections of a packing of spheres and of flakes laid flat, and the tortuosity of flakes against their aspect ratio](_static/tutorial/battery_flakes.png)

## 3. The carbon and the binder

The particles of active material of a positive electrode conduct the electrons poorly; a
domain of carbon black and polymeric binder, a few per cent of the volume, bridges them
and carries the electrons to the current collector. It gathers where the particles meet,
held there by capillarity when the electrode dries: the closing of the particles by a
ball, less the particles, is such a domain, its volume growing with the radius of the
ball. It is porous itself and conducts the ions too, less than the electrolyte: here at a
third of κ₀. The electrons go through the particles, a thousandth as conducting as the
carbon, and through the carbon:

```python
packing = electrode(0.55)
solid = np.asarray(packing.data) == 1
binder_fractions, ionic, electronic = [], [], []
for radius in (0.0, 0.1, 0.15, 0.2):  # in diameters of the particles
    binder = closing(packing, "ball", radius) & ~solid if radius else np.zeros_like(solid)
    image = packing.with_data(np.where(solid, 1, np.where(binder, 2, 0)))
    ions = {0: ELECTROLYTE, 1: VOID, 2: Material(conductivity=0.35)}
    electrons = {0: VOID, 1: Material(conductivity=1e-3), 2: Material(conductivity=1.0)}
    kappa = homogenize(image, ions, properties=["conductivity"])["conductivity.periodic"].value
    sigma = homogenize(image, electrons, properties=["conductivity"])["conductivity.periodic"].value
    binder_fractions.append(binder.mean())
    ionic.append(kappa)
    electronic.append(sigma)
    print(f"carbon and binder {binder.mean():.3f} of the volume:  ions {kappa:.3f} κ₀"
          f"   electrons {sigma:.2e} σ_carbon")  # fmt: skip
# carbon and binder 0.000 of the volume:  ions 0.322 κ₀   electrons 1.57e-04 σ_carbon
# carbon and binder 0.047 of the volume:  ions 0.276 κ₀   electrons 1.00e-03 σ_carbon
# carbon and binder 0.117 of the volume:  ions 0.222 κ₀   electrons 2.26e-02 σ_carbon
# carbon and binder 0.208 of the volume:  ions 0.178 κ₀   electrons 8.25e-02 σ_carbon
```

Five per cent of carbon and binder, in bridges between neighbours, raise the conductivity
of the electrode to the electrons sixfold; twelve per cent, which join the bridges into a
network through the electrode, more than a hundredfold, and a fifth of the volume five
hundredfold. They cost the ions a third of their conductivity at twelve per cent, almost
half at a fifth, filling the narrow throats of the pores where the ions pass too. The
amount is a trade, which the voxels price.

## 4. The resistance of an electrode to its ions

An electrode 80 µm thick in an electrolyte of 1 S/m opposes the ions crossing it with
the resistance L N_M / κ₀ per unit area, N_M = τ / ε through its thickness. The designs
of section 2, at the same porosity, side by side:

```python
L, KAPPA0 = 80e-6, 1.0  # m, S/m
designs = {
    "spheres": (flakes[1.0][0], flakes[1.0][2]),
    "flakes laid flat": (flakes[0.25][0], flakes[0.25][2]),
    "flakes turned at random": turned,
    "flakes standing": (flakes[0.25][0], flakes[0.25][1]),
}
for name, (porosity, t) in designs.items():
    resistance = L * t / porosity / KAPPA0  # Ω m²
    print(f"{name:24s}  N_M {t / porosity:4.2f}   {1e4 * resistance:5.2f} Ω cm²")
flat, standing = flakes[0.25][2], flakes[0.25][1]
print(f"standing flakes: an electrode {flat / standing:.1f} times thicker for the same resistance")
# spheres                   N_M 2.31    1.85 Ω cm²
# flakes laid flat          N_M 4.59    3.67 Ω cm²
# flakes turned at random   N_M 2.74    2.19 Ω cm²
# flakes standing           N_M 2.09    1.67 Ω cm²
# standing flakes: an electrode 2.2 times thicker for the same resistance
```

Laid flat, the flakes double the resistance of an electrode of spheres; turned at random,
they add a fifth to it; standing, they bring it a tenth below that of the spheres. At the same resistance to the ions, the electrode of
standing flakes can be twice as thick as that of flat ones, and store twice the charge
per unit area: the gain that Billaud et al. measured at high rates.

## 5. What the tutorial leaves out

Real electrodes pack tighter than hard particles can — they are calendered to 30 % to
40 % of porosity, their particles of many sizes, deformed and broken —, which the
packings here do not reach; a tomography, read as an image (`morphogen.io`), gives their
pores as they are. The carbon and the binder are a domain of their own shape, which a
closing only imitates, and of their own nanoporous tortuosity, here a guess. Last, the
tortuosity is a property of the pores alone: how an electrode charges, its reactions and
the concentration of its electrolyte, is the matter of the porous-electrode models
(Doyle, Fuller and Newman 1993), which take it as an input.

## References

* D. A. G. Bruggeman, Berechnung verschiedener physikalischer Konstanten von heterogenen
  Substanzen, *Annalen der Physik* 416 (1935) 636–664.
* E. A. MacMullin, G. A. Muccini, Characteristics of porous beds and structures,
  *AIChE Journal* 2 (1956) 393–403.
* M. Doyle, T. F. Fuller, J. Newman, Modeling of galvanostatic charge and discharge of
  the lithium/polymer/insertion cell, *Journal of the Electrochemical Society* 140 (1993)
  1526–1533.
* I. V. Thorat, D. E. Stephenson, N. A. Zacharias, K. Zaghib, J. N. Harb, D. R. Wheeler,
  Quantifying tortuosity in porous Li-ion battery materials, *Journal of Power Sources*
  188 (2009) 592–600.
* M. Ebner, D.-W. Chung, R. E. García, V. Wood, Tortuosity anisotropy in lithium-ion
  battery electrodes, *Advanced Energy Materials* 4 (2014) 1301278.
* J. Billaud, F. Bouville, T. Magrini, C. Villevieille, A. R. Studart, Magnetically
  aligned graphite electrodes for high-rate performance Li-ion batteries, *Nature Energy*
  1 (2016) 16097.
