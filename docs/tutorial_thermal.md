# Tutorial: a thermal interface material, from its fillers to its conductivity

Between a processor and its heat sink, a thermal interface material fills the gaps that
the roughness of both leaves: a silicone of 0.2 W/(m K), loaded with particles that
conduct heat — alumina of 30 W/(m K), or flakes of hexagonal boron nitride, some
300 W/(m K) along their planes and a hundred times less across them. The heat crosses the
joint: what counts is the conductivity through its thickness, which the fraction, the
shape and the alignment of the fillers set. This tutorial computes it from the
microstructure: spheres of alumina against Maxwell's formula and the bounds of Hashin and
Shtrikman, what the contacts between particles do to a model on voxels, flakes of boron
nitride laid flat, turned at random or standing, and the temperature that a joint costs.

The snippets follow each other in one session and take about five minutes in all.

## 1. Spheres of alumina, apart

The spheres are placed at random in a periodic box of five diameters, at least 8 % of
their diameter apart: a film of silicone between any two, which the voxels just resolve.
Dilute, each sphere draws the heat alone, as Maxwell's formula has it — the lower bound
of Hashin and Shtrikman, the silicone around every sphere; the upper bound puts the
alumina around the silicone:

```python
import numpy as np
from matplotlib.figure import Figure

import morphogen as mg
from morphogen.homogenization import Material, homogenize
from morphogen.homogenization.bounds import hashin_shtrikman_conductivity

BOX = 5.0  # the edge of the periodic box, in diameters of the fillers
VOXELS = 80  # along the edge: 16 voxels across a sphere
KM, KP = 0.2, 30.0  # W/(m K): the silicone, the alumina
SILICONE, ALUMINA = Material(conductivity=KM), Material(conductivity=KP)


def apart(fraction, gap=0.08, seed=0, **shape):
    """Fillers placed at random, at least ``gap`` apart (in diameters)."""
    model = mg.models.Precipitates(diameter=1.0, volume_fraction=fraction, gap=gap, **shape)
    return model.generate(mg.Domain.cube(BOX, periodic=True), seed=seed)


def conductivity(image, fillers=ALUMINA, **grains):
    """The conductivity of the composite along x, W/(m K)."""
    out = homogenize(image, {0: SILICONE, 1: fillers}, properties=["conductivity"], **grains)
    return out["conductivity.periodic"].value


spheres = []
for fraction in (0.05, 0.1, 0.15, 0.2, 0.25):
    image = apart(fraction, shape="sphere").voxelize(shape=VOXELS)
    phi = float(np.mean(np.asarray(image.data) == 1))
    maxwell, upper = hashin_shtrikman_conductivity([1 - phi, phi], [KM, KP])
    spheres.append((phi, conductivity(image), maxwell, upper))
    print(f"alumina {phi:.2f}:  {spheres[-1][1]:.3f} W/(m K)   Maxwell {maxwell:.3f}"
          f"   upper bound {upper:.2f}")  # fmt: skip
# alumina 0.05:  0.234 W/(m K)   Maxwell 0.231   upper bound 1.22
# alumina 0.10:  0.273 W/(m K)   Maxwell 0.266   upper bound 2.27
# alumina 0.15:  0.324 W/(m K)   Maxwell 0.304   upper bound 3.36
# alumina 0.20:  0.381 W/(m K)   Maxwell 0.347   upper bound 4.50
# alumina 0.25:  0.448 W/(m K)   Maxwell 0.396   upper bound 5.66
```

The spheres follow Maxwell's formula while they are far apart, and rise above it as they
come near one another, each in the field of its neighbours: by 1 % at 5 %, by an eighth
at a quarter of the volume. Part of that eighth is the voxels': the films of silicone
between the nearest spheres, 8 % of a diameter, are little more than a voxel thick, and
twenty-four voxels across a sphere give 0.433 W/(m K) at a quarter, 9 % above Maxwell.
The upper bound is twelve times higher: a composite of separate particles is far from
it, the silicone between them holding the heat back. A quarter of alumina only doubles
the conductivity of the silicone.

## 2. At contact: what the voxels make of it

Packed densely, the spheres touch, or nearly. The heat then crosses from one to the
next through their contacts, and a model on voxels closes every gap narrower than a voxel
into a neck of alumina. The same dense packing, at 45 %, on finer and finer voxels:

```python
packed = mg.models.Granular(shape="sphere", diameter=1.0, packing="dense", volume_fraction=0.45)
packing = packed.generate(mg.Domain.cube(BOX, periodic=True), seed=0)
for per_diameter in (8, 12, 16):
    k = conductivity(packing.voxelize(shape=int(BOX * per_diameter)))
    print(f"{per_diameter:2d} voxels per diameter:  {k:.2f} W/(m K)")
#  8 voxels per diameter:  3.48 W/(m K)
# 12 voxels per diameter:  2.39 W/(m K)
# 16 voxels per diameter:  1.91 W/(m K)
```

The conductivity falls as the voxels refine — the necks narrow — from five times
Maxwell's 0.67 W/(m K) to three times, and has not settled at sixteen voxels per
diameter, where it still falls by a fifth: at contact, the voxels decide, not the
material. Batchelor and O'Brien (1977) solved the conduction through the narrow gap
between two spheres: what it carries depends on the width of the gap and on the
contrast of the conductivities, and real fillers are coated by the resin that wets
them. A study of a dense filler on voxels keeps its particles a known gap apart,
resolved by the voxels, as in the first section — or gives its contacts a conductance
of their own.

## 3. Flakes of boron nitride

Boron nitride conducts along its planes and hardly across them: a crystal of
conductivities (300, 300, 3) W/(m K) in the axes of each flake, its normal the third.
Flakes of an aspect ratio of 1/5, at 20 %, laid flat in the plane of the joint — as the
pressing of a paste lays them — or turned at random; the conductivity tensor of the
composite turns the crystal of each flake by its orientation:

```python
BN = Material(conductivities=np.diag([300.0, 300.0, 3.0]))
flakes = {}
for orientation in ("aligned", "random"):
    micro = apart(0.2, gap=0.05, shape="spheroid", aspect_ratio=0.2, orientation=orientation)
    image = micro.voxelize(shape=VOXELS)
    labels = micro.labels(grid=image.grid())
    out = homogenize(image, {0: SILICONE, 1: BN}, properties=["conductivity_tensor"],
                     grains=labels, orientations=micro.orientations)  # fmt: skip
    flakes[orientation] = np.diag(np.asarray(out["conductivity_tensor.periodic"]["tensor"]))
    print(f"{orientation:8s} k_x {flakes[orientation][0]:.2f}  k_y {flakes[orientation][1]:.2f}"
          f"  k_z {flakes[orientation][2]:.2f} W/(m K)")  # fmt: skip
# aligned  k_x 0.87  k_y 0.81  k_z 0.28 W/(m K)
# random   k_x 0.66  k_y 0.62  k_z 0.67 W/(m K)
```

Laid flat, the flakes conduct along the joint, where the heat does not need to go,
three times better than across it; across it, they add two fifths to the silicone, less
than a quarter of alumina does: the silicone between the flakes and their own low
conductivity across their planes hold the heat back. Turned at random, they conduct
alike in every direction, 0.65 W/(m K), more than twice as well across the joint as
laid flat, and better than a quarter of alumina with a fifth of boron nitride. Standing
on end — a field or a flow can stand them — their conductivity through the joint is that
of flat flakes along it, 0.84 W/(m K).

## 4. The joint

A joint of 50 µm under a flux of 50 W/cm², the heat of a processor: the temperature that
it costs, its thermal resistance per unit area times the flux, for each filler:

```python
LINE, FLUX = 50e-6, 50e4  # m, W/m²
joints = {
    "silicone alone": KM,
    "alumina, 25 %": spheres[-1][1],
    "boron nitride, laid flat": flakes["aligned"][2],
    "boron nitride, turned at random": flakes["random"].mean(),
    "boron nitride, standing": 0.5 * (flakes["aligned"][0] + flakes["aligned"][1]),
}
for name, k in joints.items():
    resistance = LINE / k  # m² K/W
    print(f"{name:32s} {k:5.2f} W/(m K)   {1e6 * resistance:5.1f} mm² K/W"
          f"   {FLUX * resistance:5.1f} K")  # fmt: skip
# silicone alone                    0.20 W/(m K)   250.0 mm² K/W   125.0 K
# alumina, 25 %                     0.45 W/(m K)   111.6 mm² K/W    55.8 K
# boron nitride, laid flat          0.28 W/(m K)   181.8 mm² K/W    90.9 K
# boron nitride, turned at random   0.65 W/(m K)    76.7 mm² K/W    38.4 K
# boron nitride, standing           0.84 W/(m K)    59.3 mm² K/W    29.6 K

fig = Figure(figsize=(9.6, 3.6), layout="constrained")
left, right = fig.subplots(1, 2)
phi, k, lower, upper = np.array(spheres).T
grid = np.linspace(0.0, 0.3, 50)
bounds = np.array([hashin_shtrikman_conductivity([1 - g, g], [KM, KP]) for g in grid])
left.plot(grid, bounds[:, 0], color="0.4", ls="--", label="Maxwell (lower bound)")
left.plot(phi, k, "o", color="C3", label="spheres apart, voxels")
left.set(xlabel="volume fraction of alumina", ylabel="conductivity, W/(m K)",
         ylim=(0, 0.6), title="spheres of alumina in silicone")  # fmt: skip
left.legend(fontsize=8)
right.barh(list(joints), [FLUX * LINE / k for k in joints.values()], color="C0")
right.set(xlabel="temperature across the joint (K)", title="a joint of 50 µm at 50 W/cm²")
right.invert_yaxis()
fig.savefig("thermal_joints.png", dpi=150)
```

![the conductivity of alumina spheres in silicone against their fraction, and the temperature across joints of five fillers](_static/tutorial/thermal_joints.png)

The silicone alone would cost the processor 125 degrees; a quarter of alumina brings it
down to 56. A fifth of boron nitride laid flat does worse than the alumina, 91 degrees; turned
at random, it does better, 38; standing on end, better still, 30 — a quarter of what the
silicone costs. The direction of the flakes matters as much as their amount. Real
pastes go further: their fillers, of many sizes, fill more than half of their volume
and conduct several W/(m K), and a joint of 50 µm then costs less than ten degrees.

## 5. What the tutorial leaves out

The fillers of real pastes are many sizes, which pack them denser, and many shapes; their
interfaces with the resin resist the heat too (a resistance of Kapitza, which matters for
fillers below a micrometre; Hasselman and Johnson (1987) extended Maxwell's formula to
it); the joint meets the processor and the sink through contact resistances, often as
large as that of the joint itself. The voxels price the microstructure; the contacts
with the faces need a model of their own. Electrons, which tunnel through the gaps between
particles that hardly touch, have theirs
([how to](howto.md#-get-the-conductivity-of-a-polymer-filled-with-graphene-nanotubes-or-carbon-black)).

## References

* J. C. Maxwell, *A Treatise on Electricity and Magnetism*, Clarendon Press, Oxford
  (1873).
* Z. Hashin, S. Shtrikman, A variational approach to the theory of the effective
  magnetic permeability of multiphase materials, *Journal of Applied Physics* 33 (1962)
  3125–3131.
* G. K. Batchelor, R. W. O'Brien, Thermal or electrical conduction through a granular
  material, *Proceedings of the Royal Society of London A* 355 (1977) 313–333.
* D. P. H. Hasselman, L. F. Johnson, Effective thermal conductivity of composites with
  interfacial thermal barrier resistance, *Journal of Composite Materials* 21 (1987)
  508–515.
