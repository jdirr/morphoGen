# Case study: sizing the porous part of a titanium implant

The porous parts of orthopaedic implants — the shells of hip cups, the cages that fuse
two vertebrae, the stems of prostheses — are now printed in Ti6Al4V by laser powder bed
fusion as lattices of struts. Their designer chooses a unit cell and a density so that
the lattice is about as stiff as the bone around it, the stiffer the implant, the more
of the load it takes from the bone, which then thins (stress shielding), while it stays
strong enough, with pores that bone can grow into and struts that the machine can
print. This case study makes that choice with morphoGen, from measurements published on
specimens of two cells of four densities each:

* the specimens of Ahmadi et al. (2015): cylinders of cubic and diamond cells of
  1.5 mm, melted from Ti6Al4V ELI powder, weighed, scanned by micro-CT and crushed;
  their quasi-elastic gradients and 0.2 % offset yield stresses as Amin Yavari et al.
  (2015) list them, the bulk alloy of the same machine measured at 122.3 GPa and 980 MPa
  (Ahmadi 2018);
* the periodic unit cells of the two lattices at the densities of the specimens, their
  stiffness tensors and their compression in plasticity, solved on voxels by the FFT
  solver;
* the gap between both, a knock-down factor for each cell and property, calibrated on
  the specimens and carried to the design;
* the design: the density of each cell whose modulus is 3 GPa along the axis of the
  implant, its strength, its modulus in every direction, its pores, its struts and its
  permeability.

The snippets follow each other in one session and take about forty minutes at the sizes
of the page (64³ voxels per cell), most of it in the eight compressions in plasticity;
the tests of morphoGen run them on coarser cells.

## 1. The specimens

The specimens were weighed dry, which gives their relative density, and crushed between
platens. The quasi-elastic gradient is the slope of the stress–strain curve between 20
and 70 MPa, the strain from the displacement of the platens, which ISO 13314 does not
call a Young's modulus; the yield stress is the stress where the curve crosses its
elastic line shifted by 0.2 % of strain:

```python
import numpy as np
from matplotlib.figure import Figure

import morphogen as mg
from morphogen.homogenization import LoadingPath, Material, homogenize

ES, NU, SY = 122.3e3, 0.342, 980.0  # MPa: the bulk Ti6Al4V of the specimens
CELL = 1.5  # mm: the edge of a unit cell
VOID = Material(void=True)
TI64 = Material(young=ES, poisson=NU)
TI64_PLASTIC = Material(young=ES, poisson=NU, plasticity={"yield": SY})  # perfectly plastic

# each specimen: relative density, quasi-elastic gradient / ES, 0.2 % offset yield (MPa)
SPECIMENS = {
    "cubic": [(0.11, 0.017, 29.9), (0.21, 0.024, 63.3), (0.26, 0.036, 65.6), (0.34, 0.042, 112.6)],
    "diamond": [(0.11, 0.004, 6.8), (0.20, 0.013, 28.9), (0.26, 0.017, 31.7), (0.34, 0.033, 70.6)],
}
```

The cubic cell has its struts along the edges of the cube, three per cell: under a load
along an edge, the struts along it are compressed and the others idle — a lattice that
works by stretching along its axes and by bending in every other direction. The diamond
cell has four struts at each node, along the diagonals of the cube, as the bonds of the
diamond crystal: whatever the load, they bend.

## 2. The cells and their compression

A lattice of struts is a model of morphoGen whose struts are cylinders and whose nodes
are spheres, its radius solved for the relative density asked. On a periodic cell of
64³ voxels, a strut of the sparsest specimens is about fourteen voxels across. The FFT
solver gives the stiffness tensor of the cell (six problems), then follows a compression
along an edge to 4 % of strain, the other mean stresses zero as on a free specimen, with
the alloy perfectly plastic at its yield stress:

```python
VOXELS = 64  # voxels along the edge of a cell


def cell(kind, density):
    """The model of a lattice of struts whose unit cell (of edge 1) has a relative density."""
    return mg.models.StrutLattice(cell=kind, volume_fraction=density)


def voxels(model):
    """Its periodic unit cell on voxels: 0 the pores, 1 the struts."""
    return model.generate(mg.Domain.cube(1.0, periodic=True), seed=0).voxelize(shape=VOXELS)


def offset_yield(strain, stress, modulus, offset=0.002):
    """The stress where a curve crosses its elastic line shifted by 0.2 % (ISO 13314)."""
    e, s = np.abs(strain), np.abs(stress)
    gap = s - modulus * (e - offset)  # positive before the crossing
    k = int(np.argmax(gap < 0))
    return s[k - 1] + gap[k - 1] / (gap[k - 1] - gap[k]) * (s[k] - s[k - 1])


def stiffness(image):
    """The stiffness tensor of a cell (6 x 6, MPa)."""
    out = homogenize(image, {0: VOID, 1: TI64}, properties=["stiffness"])
    return np.asarray(out["stiffness.periodic"]["tensor"])


def compression(image, increments=32):
    """Its stiffness tensor, its Young's modulus along x and its 0.2 % offset yield stress
    in a compression along x (the other mean stresses zero), with the curve."""
    tensor = stiffness(image)
    modulus = 1.0 / np.linalg.inv(tensor)[0, 0]
    path = LoadingPath.parse(f"t=0,1 n={increments} E11=0,-0.04")
    out = homogenize(image, {0: VOID, 1: TI64_PLASTIC}, properties=[], paths={"c": path})
    curve = out["c.periodic"]
    strain, stress = -curve.strain[:, 0], -curve.stress[:, 0]
    return tensor, modulus, offset_yield(strain, stress, modulus), (strain, stress)
```

Every specimen, then:

```python
computed = {}
for kind, specimens in SPECIMENS.items():
    for density, gradient, measured in specimens:
        computed[kind, density] = compression(voxels(cell(kind, density)))
        _, modulus, strength, _ = computed[kind, density]
        print(f"{kind:8s} {density:.2f}  E/Es {modulus / ES:.4f} (measured {gradient:.3f})"
              f"  yield {strength:5.1f} MPa (measured {measured:5.1f})")  # fmt: skip
# cubic    0.11  E/Es 0.0450 (measured 0.017)  yield  41.2 MPa (measured  29.9)
# cubic    0.21  E/Es 0.0974 (measured 0.024)  yield  86.3 MPa (measured  63.3)
# cubic    0.26  E/Es 0.1259 (measured 0.036)  yield 110.5 MPa (measured  65.6)
# cubic    0.34  E/Es 0.1764 (measured 0.042)  yield 152.7 MPa (measured 112.6)
# diamond  0.11  E/Es 0.0063 (measured 0.004)  yield  12.4 MPa (measured   6.8)
# diamond  0.20  E/Es 0.0234 (measured 0.013)  yield  41.1 MPa (measured  28.9)
# diamond  0.26  E/Es 0.0420 (measured 0.017)  yield  71.7 MPa (measured  31.7)
# diamond  0.34  E/Es 0.0729 (measured 0.033)  yield 118.5 MPa (measured  70.6)
```

## 3. The model against the specimens

```python
fig = Figure(figsize=(9.6, 4.0), layout="constrained")
left, right = fig.subplots(1, 2)
for kind, colour in (("cubic", "C0"), ("diamond", "C3")):
    rho = np.array([d for d, _, _ in SPECIMENS[kind]])
    model_e = [computed[kind, d][1] / ES for d in rho]
    model_y = [computed[kind, d][2] / SY for d in rho]
    left.loglog(rho, model_e, "o-", color=colour, label=f"{kind}, perfect cell")
    left.loglog(rho, [g for _, g, _ in SPECIMENS[kind]], "s", mfc="none", color=colour,
                label=f"{kind}, specimens")  # fmt: skip
    right.loglog(rho, model_y, "o-", color=colour, label=f"{kind}, perfect cell")
    right.loglog(rho, [y / SY for _, _, y in SPECIMENS[kind]], "s", mfc="none", color=colour,
                 label=f"{kind}, specimens")  # fmt: skip
left.set(xlabel="relative density", ylabel="E / Es", title="modulus along an edge")
right.set(xlabel="relative density", ylabel="σy / σys", title="0.2 % offset yield stress")
left.legend(fontsize=8)
fig.savefig("implant_specimens.png", dpi=150)
```

![the modulus and the yield stress of the cells against their density, computed and measured](_static/cases/implant_specimens.png)

The slopes are those of the two families: the modulus and the strength of the cubic
cell along its edges grow almost as the density, those of the diamond cell nearly as its
square, the struts bending. The levels are not: the perfect cells are stiffer and
stronger than the specimens, and not by the same factor.

## 4. Knock-down factors

The ratio of the measured to the computed value is the knock-down factor of each
specimen. It gathers what the perfect cell does not hold: powder stuck on the struts,
which weighs and does not carry; struts thinner or thicker than designed, wavy, notched
by the layers; and, for the modulus, the platens, whose displacement measures the
settling of the specimen and the first local yielding as well as its elasticity. Each
cell gets its own pair of factors, the means over its four specimens, and the spread of
the four is the uncertainty of the design that uses them:

```python
knockdown = {}
for kind, specimens in SPECIMENS.items():
    e = np.array([g * ES / computed[kind, d][1] for d, g, _ in specimens])
    y = np.array([m / computed[kind, d][2] for d, _, m in specimens])
    knockdown[kind] = e.mean(), y.mean()
    print(f"{kind:8s} modulus {e.mean():.2f} ± {e.std(ddof=1):.2f}"
          f"   yield {y.mean():.2f} ± {y.std(ddof=1):.2f}")  # fmt: skip
# cubic    modulus 0.29 ± 0.06   yield 0.70 ± 0.07
# diamond  modulus 0.51 ± 0.10   yield 0.57 ± 0.11
```

The perfect cubic cell is three to four times stiffer than its specimens and 1.4 times
stronger; the diamond twice as stiff and 1.8 times stronger. The factors differ between
the cells, and between the modulus and the strength: a factor taken from one cell for
another would be wrong by nearly half. The cubic cell loses most in modulus: its struts along
the load work in compression, where a strut that is wavy or misaligned, or a platen that
seats, costs the most; the diamond's bend anyway.

## 5. The design at 3 GPa

The implant asks for a quasi-elastic gradient of 3 GPa along its axis — a value of
trabecular bone at some sites, which vary much (Morgan et al. 2003) — measured as the
specimens were. A power law through the four computed cells of each family gives its
modulus and its yield stress at any density between them; the knock-down factors bring
them to the as-built lattice, and the density follows:

```python
TARGET = 3000.0  # MPa: the gradient asked along the axis of the implant


def power_law(x, y):
    """The coefficient and the exponent of y = c x^n through points (least squares in logs)."""
    n, log_c = np.polyfit(np.log(x), np.log(y), 1)
    return np.exp(log_c), n


design = {}
for kind, specimens in SPECIMENS.items():
    rho = np.array([d for d, _, _ in specimens])
    c_e, n_e = power_law(rho, [computed[kind, d][1] / ES for d in rho])
    c_y, n_y = power_law(rho, [computed[kind, d][2] / SY for d in rho])
    k_e, k_y = knockdown[kind]
    density = (TARGET / (k_e * c_e * ES)) ** (1.0 / n_e)
    strength = k_y * c_y * density**n_y * SY
    design[kind] = {"density": density, "strength": strength, "exponents": (n_e, n_y)}
    print(f"{kind:8s} E ~ rho^{n_e:.2f}, yield ~ rho^{n_y:.2f}:"
          f" density {density:.3f}, yield stress {strength:.0f} MPa")  # fmt: skip
# cubic    E ~ rho^1.21, yield ~ rho^1.16: density 0.188, yield stress 53 MPa
# diamond  E ~ rho^2.18, yield ~ rho^2.01: density 0.279, yield stress 46 MPa
```

The exponents are those of the two families, near 1 for the cubic cell along its edges,
near 2 for the diamond (the [lattices case study](case_lattices.md) shows why). At the
same gradient along the axis, the cubic cell is the lighter — 19 % of solid against
28 % — and the stronger, 53 MPa against 46: its struts along the axis carry the load by
their compression, the diamond's by their bending. Along the axis.

## 6. Its modulus in every direction

The cells of the design are generated at their densities; their stiffness tensors give
the Young's modulus along every direction — the as-built one, scaled by the factor of
the modulus, which is a guess off the axis where the specimens were not tested:

```python
from morphogen.homogenization.directional import ElasticTensor

fig = Figure(figsize=(8.0, 4.2), layout="constrained")
axes = fig.subplots(1, 2, subplot_kw={"projection": "polar"})
plane = ([0.0, 0.0, 1.0], [1.0, 1.0, 0.0])  # the axis [001], [110] and [111] between them
for ax, kind in zip(axes, design, strict=True):
    image = voxels(cell(kind, design[kind]["density"]))
    tensor = ElasticTensor(stiffness(image) * knockdown[kind][0])
    design[kind].update(image=image, tensor=tensor)
    young = tensor.young(np.array([[0, 0, 1], [1, 1, 0], [1, 1, 1]], dtype=float))
    print(f"{kind:8s} E [001] {young[0]:5.0f}  [110] {young[1]:5.0f}  [111] {young[2]:5.0f} MPa")
    section = tensor.section("young", plane)
    ax.plot(section.angles, section.values / 1e3, color="C0" if kind == "cubic" else "C3")
    ax.plot(section.angles, np.full(section.angles.shape, TARGET / 1e3), "--", color="0.5", lw=0.8)
    ax.set_ylim(0, 6.5)
    ax.set_title(f"{kind}: E (GPa), [001] at 0°, [110] at 90°", fontsize=9)
fig.savefig("implant_anisotropy.png", dpi=150)
# cubic    E [001]  2977  [110]   588  [111]   464 MPa
# diamond  E [001]  2879  [110]  4750  [111]  6063 MPa
```

![the Young's modulus of the two designs along the directions of the plane of the axis and of a face diagonal](_static/cases/implant_anisotropy.png)

The designs are 3 GPa along the axis, as asked (the dashed circle), to within the fit of
the power laws. Off the axis they part. The cubic cell is five to six times softer along
the diagonals of its faces and of its cube, where its struts bend: a load fifteen
degrees off its axis already finds it half as stiff. The diamond is anisotropic the other
way: its softest direction is the edge of its cube, the axis along which it was sized,
and it is twice as stiff along a diagonal of the cube, where one strut in four lies along
the load.

## 7. Its pores and its struts

Bone grows into pores wider than about 0.3 mm (Karageorgiou & Kaplan 2005), and the
machine prints struts down to about 0.2 mm. The local thickness of a phase is the
diameter of the largest ball inside it that holds each point, the measure of the
thickness of trabeculae and of the size of pores in micro-CT; morphoGen's granulometry
gives it on the voxels of the cells. Fluids seep through the pores, carrying the cells
and the nutrients; the lattice Boltzmann method gives the permeability of each design,
the same along its three axes by its cubic symmetry:

```python
from morphogen.analysis import granulometry
from morphogen.homogenization.flow import permeability_tensor

for kind, values in design.items():
    image = values["image"]
    strut = 2 * granulometry(image, 1).mean_radius * CELL
    pore = 2 * granulometry(image, 0).mean_radius * CELL
    flow = permeability_tensor(image, {0: VOID, 1: TI64}, axes=(0,))
    permeability = flow["tensor"][0, 0] * CELL**2  # mm²
    values.update(strut=strut, pore=pore, permeability=permeability)
    print(f"{kind:8s} struts {strut:.2f} mm, pores {pore:.2f} mm,"
          f" permeability {permeability * 1e3:.1f} x 10^-9 m²")  # fmt: skip
# cubic    struts 0.45 mm, pores 1.53 mm, permeability 36.1 x 10^-9 m²
# diamond  struts 0.38 mm, pores 0.80 mm, permeability 9.6 x 10^-9 m²
```

Both designs print, and bone can grow into both: struts of 0.4 to 0.45 mm, pores (the
mean local thickness of the pore space, larger than the windows between the struts) of
0.8 to 1.5 mm. The open cubic cell lets a fluid through four times more easily.

## 8. The choice

```python
fig = Figure(figsize=(9.6, 3.2), layout="constrained")
axes = fig.subplots(1, 4)
names = list(design)
colours = ["C0", "C3"]
for ax, (key, label) in zip(axes, [
    ("density", "relative density"), ("strength", "yield stress (MPa)"),
    ("pore", "pores (mm)"), ("permeability", "permeability (mm²)"),
], strict=True):  # fmt: skip
    ax.bar(names, [design[k][key] for k in names], color=colours)
    ax.set_title(label, fontsize=9)
fig.suptitle("two designs of 3 GPa along the axis", fontsize=10)
fig.savefig("implant_design.png", dpi=150)
```

![the density, the yield stress, the pores and the permeability of the two designs](_static/cases/implant_design.png)

Which design depends on the loads, which the requirement on a single axis did not say:

* for a load along a known axis — the cage between two vertebrae, pressed along the
  spine — the cubic cell, its edges along the load: lighter, stronger, more open, and
  as the [fatigue case study](case_fatigue.md) shows, the one that lasts;
* for loads from every direction — the shell of a hip cup — the diamond: never softer
  than along its axis, at the price of a denser,
  weaker and less permeable lattice, and up to twice as stiff as asked along the
  diagonals.

Neither is isotropic. A cell that would be — the struts of both in one cell, or a graded
lattice — is a next design that the same snippets evaluate, once its specimens give its
knock-down factors.

## 9. What the case leaves out

The knock-down factors come from one build of one machine and from one test: a design
printed elsewhere, or with struts much thinner than those of the specimens, needs its
own specimens. Off the axis, the factors are a guess. The strength is a static one; the
loads of an implant are cycles, and lattices of the same static strength last very
differently — the [fatigue case study](case_fatigue.md) takes the same cells there. The
geometry of the as-built struts can replace the factors: a micro-CT image of a specimen
is a voxel image that morphoGen reads and solves as it solved the perfect cells
([input and output](interop.md)).

## References

* S. M. Ahmadi, S. Amin Yavari, R. Wauthle, B. Pouran, J. Schrooten, H. Weinans,
  A. A. Zadpoor, Additively manufactured open-cell porous biomaterials made from six
  different space-filling unit cells: the mechanical and morphological properties,
  *Materials* 8 (2015) 1871–1896, doi:10.3390/ma8041871 (open access).
* S. Amin Yavari, S. M. Ahmadi, R. Wauthle, B. Pouran, J. Schrooten, H. Weinans,
  A. A. Zadpoor, Relationship between unit cell type and porosity and the fatigue
  behavior of selective laser melted meta-biomaterials, *Journal of the Mechanical
  Behavior of Biomedical Materials* 43 (2015) 91–100, doi:10.1016/j.jmbbm.2014.12.015.
* S. M. Ahmadi, *Mechanics of bone-substituting meta-biomaterials*, PhD thesis, Delft
  University of Technology (2018),
  doi:10.4233/uuid:aa2fdba6-34a3-43e7-b8fa-8ae9b1777506.
* E. F. Morgan, H. H. Bayraktar, T. M. Keaveny, Trabecular bone modulus–density
  relationships depend on anatomic site, *Journal of Biomechanics* 36 (2003) 897–904.
* V. Karageorgiou, D. Kaplan, Porosity of 3D biomaterial scaffolds and osteogenesis,
  *Biomaterials* 26 (2005) 5474–5491.
* ISO 13314:2011, Mechanical testing of metals — Ductility testing — Compression test for
  porous and cellular metals.
