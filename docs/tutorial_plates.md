# Tutorial: periodic plates

A plate whose structure repeats in its plane — a laminate, a bimetallic strip, a sandwich
panel over a honeycomb core — is solved on the cell of one period through its whole
thickness, periodic along its plane, its faces free. Its finite elements give its stiffness
of Kirchhoff and Love: the membrane forces and the bending moments of its membrane strains
and curvatures, the matrices $A$, $B$ and $D$, and the strains and curvatures of the free
plate under a change of temperature or of moisture, and its conductance
([theory](theory.md) §122), and its transverse shear (§123). This tutorial builds plies
from their fibres, stacks them into laminates, bends and bows a bimetal, bends and shears a
sandwich panel, curls a printed hygromorph, conducts heat through a board, passes a fluid
through a sieve, absorbs sound with a micro-perforated panel, guides waves along a plate of
pillars, buckles a sandwich, and meets at each step what is known in advance: the classical theory of
laminates, exact for layers, Timoshenko's bimetallic strip, the symmetry of a hexagonal core
and Kelsey's shear modulus of its walls, the mean swelling of stripes of one stiffness, the
parallel of rods across a plate, Sampson's hole, Maa's panel, the band gap of Bilal and
Hussein's pillars and Allen's sandwich.

The snippets follow each other in one session and take about two minutes in all. Lengths
are in millimetres, moduli in GPa: $A$ in GPa mm, $D$ in GPa mm³.

## 1. A ply from its fibres

The plies are tows of carbon fibres in epoxy: Hashin's composite cylinders give their
stiffness and expansions from those of their fibres and matrix, a transversely isotropic
material whose fibres run along its third axis:

```python
import numpy as np

import morphogen as mg
from morphogen.homogenization import Material, plate_cell, plate_stiffness
from morphogen.homogenization.unidirectional import composite_cylinders
from morphogen.mesh.triangles import rectangle_mesh

fibre = Material(young=230.0, poisson=0.2, expansion=-0.5e-6)  # carbon (GPa, 1/K)
epoxy = Material(young=3.5, poisson=0.35, expansion=60e-6)
tow = composite_cylinders(fibre, epoxy, 0.6)  # 60 % of fibres
c = tow.constants()
print(round(c["young_axial"], 1), round(c["young_transverse"], 2), round(c["shear_axial"], 2))
# 139.4 14.08 4.94
ply = tow.material()  # its fibres along its third axis
```

## 2. A cross-ply laminate

A laminate has no structure in its plane: its cell is a square of the plane, two triangles
by two, stacked into its plies, each turned by its orientation — Bunge's angles
$(90°, 90°, 0)$ put the fibres along $x$, $(180°, 90°, 0)$ along $y$. The cross-ply
$[0/90]_s$ of plies of 0.125 mm:

```python
plane = rectangle_mesh(shape=(2, 2), order=2)  # a square of the plane, its sides matching
along, across = (90.0, 90.0, 0.0), (180.0, 90.0, 0.0)  # the fibres along x, along y
cross = plate_cell(plane, [0.0, 0.125, 0.375, 0.5], orientations=[along, across, along])
out = plate_stiffness(cross, {0: ply})
print(np.round(out["A"], 2))  # A11 = A22 = 38.62, A12 = 1.78, A66 = 2.47 (GPa mm)
print(np.abs(out["B"]).max() < 1e-12)  # True: symmetric, stretching and bending apart
membrane, bending = out["membrane"], out["bending"]
print(round(membrane["E1"], 2), round(bending["E1"], 1), round(bending["E2"], 1))
# 77.08 124.1 29.8
```

The classical theory of laminates is the exact solution of a plate of layers: in each ply
the plane stress of its reduced stiffness $Q$, $A = \sum_k Q_k h_k$. Half of the thickness
has its fibres along $x$, half along $y$:

```python
el, et, nu = c["young_axial"], c["young_transverse"], c["poisson_axial"]
q11, q22 = el / (1 - nu**2 * et / el), et / (1 - nu**2 * et / el)  # the reduced stiffness
print(round(0.25 * (q11 + q22), 4), round(out["A"][0, 0], 4))  # 38.6221 38.6221
```

Its membrane moduli are the same along $x$ and $y$; its bending modulus is four times
stiffer along $x$, the direction of the fibres of its outer plies.

## 3. An unsymmetric laminate warps as it cools

The laminate $[0/90]$ is not symmetric about its middle: $B$ couples its stretching and its
bending. Cured at 180 °C and cooled to 30 °C, its plies, which shrink differently along and
across their fibres, curve it:

```python
unsym = plate_cell(plane, [0.0, 0.125, 0.25], orientations=[along, across])
warp = plate_stiffness(unsym, {0: ply})
print(np.round(warp["B"], 3))  # B11 = -B22 = -0.986 GPa mm^2
print(np.round(-150.0 * warp["thermal_curvatures"], 4) + 0.0)  # [-0.0161  0.0161  0.]: a saddle
```

The linear theory gives a saddle of radii 62 mm; the large deflections of so thin a plate
make it a cylinder (Hyer 1981), beyond the small strains of the plates of Kirchhoff and
Love. As the upper ply turns from the lower one, the saddle grows and the plate twists, most
near 37°:

```python
from matplotlib.figure import Figure

angles = np.arange(0.0, 91.0, 7.5)
bends = []
for angle in angles:  # the upper ply turned by angle from the lower one
    pair = plate_cell(plane, [0.0, 0.125, 0.25], orientations=[along, (90.0 + angle, 90.0, 0.0)])
    bends.append(-150.0 * plate_stiffness(pair, {0: ply})["thermal_curvatures"])
bends = np.array(bends)
fig = Figure(figsize=(5.6, 3.2), layout="constrained")
ax = fig.subplots()
names = (r"$\kappa_{11}$", r"$\kappa_{22}$", r"$2\kappa_{12}$")
for k, (colour, mark) in enumerate(zip(("#257de0", "#f47230", "#00b894"), "os^", strict=True)):
    ax.plot(angles, bends[:, k], color=colour, marker=mark, ms=5, lw=1.5, label=names[k])
for k, x, dy in ((0, 91.5, 0.0), (1, 91.5, 0.0), (2, 37.5, 0.0016)):  # labels by the curves
    y = np.interp(x if x < 90 else 90.0, angles, bends[:, k]) + dy
    ax.text(x, y, names[k], ha="left" if x > 90 else "center", va="center", color="#191919")
ax.axhline(0.0, color="#b0b0b0", lw=0.8)
ax.grid(color="#e6e6e6", lw=0.6)
ax.spines[["top", "right"]].set_visible(False)
ax.set(
    xlim=(0, 100),
    xlabel="angle of the upper ply (°)",
    ylabel="curvature (1/mm)",
    title="Two plies [0/θ] cooled by 150 K",
)
ax.legend(loc="lower left", frameon=False)
fig.savefig("plates_warping.png", dpi=110)
```

```{image} _static/tutorial/plates_warping.png
:alt: the curvatures of two plies [0/θ] cooled by 150 K against the angle of the upper ply
:class: tutorial-figure
```

The plies, of one material, shrink alike on average: the plate never curves as a dome, but
as a saddle ($\kappa_{22} = -\kappa_{11}$), twisted between 0° and 90°.

## 4. A bimetallic strip

Two layers of 0.5 mm, steel under brass, both of Poisson's ratio 0.3: heated, the free strip
curves as Timoshenko's bimetal has it (1925), $6\,\Delta\alpha\,(1+m)^2 / \big(h\,(3(1+m)^2 +
(1+mn)(m^2 + 1/(mn)))\big)$, $m$ the ratio of the thicknesses and $n$ that of the moduli:

```python
steel = Material(young=200.0, poisson=0.3, expansion=12e-6, conductivity=50.0)
brass = Material(young=100.0, poisson=0.3, expansion=19e-6, conductivity=110.0)
strip = plate_cell(plane, [0.0, 0.5, 1.0], phases=[0, 1])  # one phase in each layer
bimetal = plate_stiffness(strip, {0: steel, 1: brass})
m, n, h = 1.0, 2.0, 1.0
shape = 3 * (1 + m) ** 2 + (1 + m * n) * (m**2 + 1 / (m * n))
timoshenko = 6 * 7e-6 * (1 + m) ** 2 / (h * shape)
print(f"{bimetal['thermal_curvatures'][0]:.10e} {timoshenko:.10e}")  # the same, per K and mm
```

A temperature that differs between the faces bows the strip too (`plate_bowing`): its
upper face a kelvin warmer than its lower one, their mean unchanged, the conduction across
the strip (steel 50 W/m/K, brass 110) gives the temperature of each point, which expands
it:

```python
from morphogen.homogenization.plates import plate_bowing

bow = plate_bowing(strip, {0: steel, 1: brass})
alone = plate_bowing(strip, {0: steel, 1: steel})  # a strip of steel: alpha / h
print(f"{bow['curvatures'][0]:.4e} {alone['curvatures'][0]:.4e}")  # 1.6307e-05 1.2000e-05
```

A strip of steel alone curves by $\alpha/h$; the bimetal 1.36 times as much, the brass, on
the warm side, expanding more. Turned over, it curves the same way by as much: the brass,
then on the cold side, contracts more.

## 5. A sandwich panel

Skins of aluminium 0.05 mm thick over a hexagonal honeycomb core of aluminium 1 mm high
(walls of 0.1 mm in cells of 1 mm): the cell of the panel is the period of the core through
its thickness, the exact walls and empty cells of the core meshed in its plane
([tutorial of honeycombs](tutorial_honeycombs.md)), and the layers stacked over them — the
skins whole, the core with the phases of the plane:

```python
from morphogen.models.base import model_from_config
from morphogen.models.honeycomb import Honeycomb

box = mg.Domain(size=(2.0, 2 * np.sqrt(3), 1.0), periodic=True)  # two by two periods
core = Honeycomb(cell_size=1.0, wall_thickness=0.1, arrangement="hexagonal")
section = mg.mesh.plane_mesh(core.generate(box, seed=1), size=0.2, order=2)
panel = plate_cell(section, [0.0, 0.05, 0.55, 1.05, 1.1], phases=[1, None, None, 1])
aluminium = Material(young=70.0, poisson=0.33, expansion=23e-6, density=2700.0)  # kg/m^3
sandwich = plate_stiffness(panel, {0: Material(void=True), 1: aluminium}, shear=True)
a, d = sandwich["A"], sandwich["D"]
print(round(a[2, 2] / ((a[0, 0] - a[0, 1]) / 2), 3), round(a[1, 1] / a[0, 0], 3))  # 1.0 1.0
```

The hexagonal symmetry of the core makes the panel isotropic in its plane:
$A_{66} = (A_{11} - A_{12})/2$ and $A_{22} = A_{11}$, as for a homogeneous plate. Its skins
alone, at a distance $d = 1.05$ mm from each other, would give $A_{11} = 2 t Q_{11}$ and
$D_{11} = Q_{11}(t d^2/2 + 2 t^3/12)$:

```python
q = 70.0 / (1 - 0.33**2)
skins = q * (0.05 * 1.05**2 / 2 + 2 * 0.05**3 / 12)
print(round(a[0, 0] / (0.1 * q), 2), round(d[0, 0] / skins, 2))  # 1.6 1.23
free = sandwich["thermal_strains"] / 23e-6
flat = np.abs(sandwich["thermal_curvatures"]).max() < 1e-12
print(np.round(free, 6) + 0.0, flat)  # [1. 1. 0.] True
```

The panel is 1.6 times stiffer in its plane and 1.2 times in bending than its skins alone:
the skins hold the walls of the core, which stretch with them instead of bending. Of one
material with empty cells, it expands freely by the expansion of aluminium and does not
curve.

A thick panel also shears across its core. With `shear=True` the cell balances, besides,
the stresses of moments that vary along the plate (the bending gradient of Lebée and Sab,
[theory](theory.md) §123): six more solutions of the same matrix give the shear stiffness
of Reissner and Mindlin, $Q = F\gamma$. The walls of a regular hexagonal core, $t$ thick
and $s$ apart, shear as a material of modulus $G_c = (t/s)\,G$ (Kelsey's two bounds meet
for it), and the core sheared alone between rigid skins gives the panel $F = G_c d^2/c$
(Allen), $c$ its height:

```python
shear = sandwich["shear_stiffness"]
allen = 0.1 * 70.0 / 2.66 * 1.05**2 / 1.0  # (t / s) G d^2 / c
print(np.round(shear / allen, 2) + 0.0, round(sandwich["warping"], 3))
# [[0.89 0.  ] [0.   0.89]] 0.006
```

Isotropic in shear as in its plane, the panel is 11 % softer than its core sheared between
rigid skins: its skins, half as thick as the walls, follow the walls instead of holding
them. Skins of 0.2 mm, twice as thick as the walls, give $G_c d^2/c$ within 0.2 %, and
skins of 0.5 mm 7 % more, sheared themselves (Lebée and Sab find the shear stiffness of
sandwich panels the closer to the upper bound of Kelsey the thicker their skins). The
warping, the part of the compliance that the shear forces leave out, is 0.6 %: the panel
is a plate of Reissner and Mindlin.

The same panel holds sound back. With the density of aluminium, the plate has its mass
per unit area and its rotary inertia, and `panel_transmission` lets a sound field hit the
panel from all directions (a diffuse field, up to 78° from the normal), Mindlin's plate of
its bending, its shear and its inertia between two half-spaces of air ([theory](theory.md)
§124); `transmission_parameters` gives its parameters in SI units:

```python
from morphogen.homogenization.acoustics import panel_transmission
from morphogen.homogenization.plates import transmission_parameters

si = transmission_parameters(sandwich, unit=1e-3, stress_unit=1e9)  # mm, GPa: N m
band = np.array([100.0, 1000.0, 5000.0, 10000.0])
sound = panel_transmission(band, **si, loss=0.01, incidence="diffuse", limit=np.radians(78))
print(round(si["mass"], 3), np.round(sound["critical"], -2), np.round(sound["loss"], 1))
# 0.783 [10200. 10200.] [ 0.7 11.  23.1 20.2]
```

The panel weighs 0.78 kg/m²: light, it lets low sounds through, then gains 6 dB per
doubling of the frequency (the mass law) until its waves of bending, faster at higher
frequencies, catch up with the trace of the sound along it: above its critical frequency,
10.2 kHz, they coincide and let more through.

## 6. A printed hygromorph

A hygromorph curls as it takes up moisture: here a passive layer of PLA 0.2 mm thick under
an active layer printed in stripes 0.5 mm wide, every other one of a polymer five times
softer that swells by 1 % per unit content (`swelling=0.01`). The stripes are the layers of
a laminate model stacked along $x$, meshed in the plane; the cell stacks the passive layer
whole and the active one with the stripes. With a material that swells, the free plate's
strains and curvatures per unit content come with its stiffness:

```python
stripes = model_from_config(
    {"type": "random_laminate", "axis": 0, "thickness": 0.5, "spacing": 0.5}
)  # regular stripes along y
pattern = stripes.generate(mg.Domain(size=(1.0, 1.0, 0.4), periodic=True), seed=1)
printed = mg.mesh.plane_mesh(pattern, size=0.1, order=2)
bilayer = plate_cell(printed, [0.0, 0.2, 0.3, 0.4], phases=[0, None, None])
pla = Material(young=3.5, poisson=0.35)
active = Material(young=0.7, poisson=0.4, swelling=0.01)
hygromorph = plate_stiffness(bilayer, {0: pla, 1: active})
kappa = hygromorph["swelling_curvatures"]
print(np.round(kappa, 4) + 0.0, round(kappa[0] / kappa[1], 2))  # [0.0231 0.0063 0.] 3.66
```

It curls across its stripes, 3.7 times more than along them, without twisting: across, the
soft stripes swell in series with the stiff ones; along them, the stiff stripes hold the soft
ones back. Of the same stiffness, the stripes would curve it alike in all directions, as
their mean swelling does (Levin's relation).

## 7. Thermal vias

A circuit board conducts heat badly across: copper vias through it carry the heat of its
components. The conductance of a plate comes from the same cell (`plate_conductance`): along
its plane, its faces insulated, and across it, its faces at given temperatures. Vias of
0.3 mm at random through a board of FR-4 1.6 mm thick (lengths in mm, conductivities in
W/m/K):

```python
from morphogen.homogenization.plates import plate_conductance

rods = model_from_config(
    {"type": "long_fibers", "radius": 0.15, "volume_fraction": 0.1, "min_gap": 0.2}
)  # the vias, along z
holes = rods.generate(mg.Domain(size=(2.0, 2.0, 2.0), periodic=True), seed=2)
vias = mg.mesh.plane_mesh(holes, size=0.1, order=2)
board = plate_cell(vias, [0.0, 1.6])
fr4 = Material(young=20.0, poisson=0.15, conductivity=0.3)
copper = Material(young=120.0, poisson=0.34, conductivity=400.0)
heat = plate_conductance(board, {0: fr4, 1: copper})
f = vias.phase_fractions()[1]
print(round(heat["conductivity_across"], 2), round(f * 400 + (1 - f) * 0.3, 2))  # 42.68 42.68
print(np.round(np.diag(heat["in_plane"]), 3))  # [0.373 0.371]
```

Across the board the vias conduct side by side: its conductivity across is the mean of the
conductivities over its area, exactly (the vias do not vary across it, and its faces are
isothermal); 10.6 % of copper make it 140 times that of FR-4. Along it, they stand apart,
and raise it by a quarter only.

## 8. A sieve

A plate with holes through it passes a fluid across it: its permeance, the flux through a
unit area for a unit drop of pressure across it, comes from the creeping flow through the
plate stacked between two layers of fluid (`plate_permeance`, on the cell of the plate). A
steel screen 0.3 mm thick, pierced by holes 0.3 mm across every millimetre (7 % open), for
a unit viscosity:

```python
from morphogen.homogenization.plates import plate_permeance
from morphogen.models.union import PrimitiveUnion
from morphogen.primitives import Segments

cell = mg.Domain(size=(1.0, 1.0, 1.0), periodic=True)
rod = PrimitiveUnion(
    cell,
    segments=Segments(np.array([[0.5, 0.5, -0.2]]), np.array([[0.5, 0.5, 1.2]]), np.array([0.15])),
)
screen = mg.mesh.plane_mesh(rod, size=0.15, order=2)  # the hole, its circle exact
steel = {0: Material(young=200.0, poisson=0.3), 1: Material(void=True)}
sieve = plate_permeance(plate_cell(screen, [0.0, 0.3]), steel)  # its cell, as for its stiffness
r, t = 0.15, 0.3
dagan = 1 / (3 / r**3 + 8 * t / (np.pi * r**4))  # Sampson's hole, then its tube
print(f"{sieve['permeance']:.3e} {dagan:.3e}")  # 4.257e-04 4.170e-04
```

A hole through a thin plate passes $Q = \Delta p\, r^3 / (3\mu)$ (Sampson); through a
thicker one, its tube adds the resistance of Poiseuille in series, a sum close to the exact
flow (Dagan, Weinbaum and Pfeffer). The screen passes 2 % more than that sum: the exact flow
through one hole passes 0.6 % more, the rest is the flow at the sharp edges of the hole,
singular, where the layers of elements are the thinnest; a plane refined at the edges of
the holes brings it closer ([theory](theory.md) §122).

## 9. A micro-perforated panel

Holes far smaller than the wavelength, a percent of the area, over a cavity of air: a
micro-perforated panel absorbs sound without fibres, the viscous friction in its holes
matched to the impedance of the air at the resonance of the panel with its cavity. Its
holes are seen by two static flows through the cell: the creeping flow of its permeance,
the resistance at low frequencies, and the potential flow of its inertance
(`plate_inertance`), the mass of the fluid it moves at high ones. `panel_parameters` makes of
them a layer of an equivalent fluid (Atalla and Sgard), whose absorption over the cavity
comes from `perforated_panel`. Holes of 0.4 mm through a panel 0.4 mm thick, 1 % open, over
50 mm of air (the cell in mm, the panel in metres: `unit`):

```python
from morphogen.homogenization.acoustics import maa_panel, perforated_panel
from morphogen.homogenization.plates import panel_parameters, plate_inertance
from morphogen.mesh.triangles import disc_mesh

side = float(np.sqrt(np.pi * 0.2**2 / 0.01))  # 1 % open
box = mg.Domain(size=(side, side, 1.0), periodic=True)
hole = PrimitiveUnion(
    box,
    segments=Segments(
        np.array([[side / 2, side / 2, -0.2]]),
        np.array([[side / 2, side / 2, 1.2]]),
        np.array([0.2]),
    ),
)
mpp_cell = plate_cell(disc_mesh(hole, size=1.0, order=2), [0.0, 0.4])
flows = plate_permeance(mpp_cell, steel), plate_inertance(mpp_cell, steel)
print(round(flows[1]["end_correction"] / 0.2, 2))  # 0.7: each end of a hole, in radii
hz = np.array([250.0, 500.0, 800.0, 1250.0, 2000.0])
mpp = perforated_panel(hz, cavity=0.05, **panel_parameters(*flows, unit=1e-3))
maa = maa_panel(hz, thickness=0.4e-3, diameter=0.4e-3, porosity=0.01, cavity=0.05)
print(np.round(mpp["absorption"], 2))  # [0.13 0.57 0.93 0.54 0.22]
print(np.round(maa["absorption"], 2))  # [0.09 0.48 0.87 0.47 0.18]
```

Across the band, from the same flows:

```python
from matplotlib.figure import Figure

band = np.geomspace(100.0, 3000.0, 80)  # the resonance of the panel with its cavity
curves = {
    "from the flows through its cell": perforated_panel(
        band, cavity=0.05, **panel_parameters(*flows, unit=1e-3)
    ),
    "Maa (1998)": maa_panel(band, thickness=0.4e-3, diameter=0.4e-3, porosity=0.01, cavity=0.05),
}
fig = Figure(figsize=(5.6, 3.2), layout="constrained")
ax = fig.subplots()
for (name, curve), colour, mark in zip(curves.items(), ("#257de0", "#f47230"), "os", strict=True):
    alpha = curve["absorption"]
    ax.plot(
        band,
        alpha,
        color=colour,
        marker=mark,
        ms=5,
        markevery=6,
        lw=1.5,
        label=f"{name}: {alpha.max():.2f} at its peak",
    )
ax.set_xscale("log")
ax.set_xticks(
    [100, 200, 500, 1000, 2000, 3000], labels=["100", "200", "500", "1000", "2000", "3000"]
)
ax.minorticks_off()
ax.grid(color="#e6e6e6", lw=0.6)
ax.spines[["top", "right"]].set_visible(False)
ax.set(
    xlim=(100, 3000),
    ylim=(0, 1.2),
    yticks=np.linspace(0.0, 1.0, 6),
    xlabel="frequency (Hz)",
    ylabel="absorption",
    title="Holes of 0.4 mm, 1 % open, over 50 mm of air",
)
ax.legend(loc="upper left", frameon=False)
fig.savefig("plates_panel.png", dpi=110)
```

```{image} _static/tutorial/plates_panel.png
:alt: the absorption of a micro-perforated panel against the frequency, from the flows through its cell and by Maa's model
:class: tutorial-figure
```

The two agree on the mass of the holes, within 2 % across the band: ends of 0.70 radius each,
where Maa takes 0.85 (that of a long flanged pipe, 0.82, less the pull of the neighbouring
holes and of the other end). They differ on the resistance: at rest the flow converges into
the holes and spreads out of them (Sampson's resistance, 38 % of the whole here), which
Maa's oscillating tube lacks below a few hundred hertz; the panel of the cell absorbs more,
0.93 at its resonance against 0.87.

## 10. The waves of a plate

The cell of a plate carries its waves too: the Bloch waves of the cell, periodic along its
plane and free on its faces, are the waves that run along the plate ([theory](theory.md)
§127). Pillars standing on a plate resonate, and open a band gap far below the gaps of
Bragg's scattering: here the plate of silicon of Bilal and Hussein (2013), a fifth of its
period $a$ thick, its pillars $5a/8$ wide and $3a/5$ high. The disc of a pillar is meshed
exactly in the plane, and the cell stacks the plate whole and the pillar its disc:

```python
from morphogen.homogenization.bloch import plate_band_structure
from morphogen.homogenization.plates import plate_waves
from morphogen.mesh.triangles import disc_mesh
from morphogen.models.union import PrimitiveUnion
from morphogen.primitives import Segments

square = mg.Domain(size=(1.0, 1.0, 1.0), periodic=True)
ends = np.array([[0.5, 0.5, -0.2]]), np.array([[0.5, 0.5, 1.2]])  # a rod along z
rod = PrimitiveUnion(square, segments=Segments(*ends, np.array([5 / 16])))
disc = disc_mesh(rod, size=0.25, order=2)  # a disc 5/8 wide in a square of 1 mm
pillared = plate_cell(disc, [0.0, 0.2, 0.4, 0.6, 0.8], phases=[1, None, None, None])
silicon = {0: Material(void=True), 1: Material(young=185.0, poisson=0.27, density=2330.0)}
points = 6
bands = plate_band_structure(pillared, silicon, ("G", "X", "M", "G"), bands=8, points=points)
wave = np.sqrt(185.0 / 2330.0)  # c / a, c = sqrt(E / rho), in the units of the cell
along = bands.frequencies[: points + 1] / wave  # omega a / c from Γ to X
low, high = along[:, 2].max(), along[:, 3].min()
print(round(low, 2), round(high, 2), round(2 * (high - low) / (high + low), 2))  # 0.63 0.77 0.2
```

Between $\omega a/c = 0.63$ and 0.77 ($c = \sqrt{E/\rho}$), no wave runs along $x$: a gap of
0.20 of its middle, where Bilal and Hussein find 0.19 (finer meshes move it to 0.60 and
0.74, the same 0.20). At long wavelengths the waves of the cell are those of its homogenized
plate, its stiffness, its shear and its mass, the pillars' included:

```python
plate = plate_stiffness(pillared, silicon, shear=True)
k = np.array([[0.1 * np.pi, 0.0, 0.0]])  # a wavelength of twenty periods
long = plate_band_structure(pillared, silicon, k, bands=3).frequencies[0]
print(np.round(long / plate_waves(plate, k)[0, :3] - 1, 4))  # [ 0.0008 -0.0065 -0.0209]
```

Twenty periods long, the flexural wave of the cell is that of the plate within 0.1 %, its
shear and longitudinal waves within 0.7 % and 2 %: the pillars already sway, and slow the
waves of the plane down. Folded into the zone of the cell, the waves of the homogenized
plate (dotted) follow the bands near Γ and leave them as the pillars resonate — the
frequencies at which the panel of §5 would no longer be a plate:

```python
homogenized = plate_waves(plate, bands.wavevectors, periods=(1.0, 1.0), bands=8) / wave
fig = Figure(figsize=(5.6, 3.6), layout="constrained")
ax = fig.subplots()
gap = bands.distance[: points + 1]  # from Γ to X
ax.fill_between(gap, low, high, color="#e8e8e8", lw=0, label="no wave along x")
bands.plot(ax, scale=1 / wave, ylabel="ωa / c")
ax.plot(bands.distance, homogenized, color="#f47230", lw=1.0, ls=":")
ax.set(ylim=(0.0, 2.0), title="Pillars on a plate of silicon; dotted: its homogenized plate")
ax.legend(loc="upper left", frameon=False)
fig.savefig("plates_waves.png", dpi=110)
```

```{image} _static/tutorial/plates_waves.png
:alt: the bands of a plate of silicon with pillars along Γ–X–M–Γ, with the waves of its homogenized plate dotted and the gap along x shaded
:class: tutorial-figure
```

## 11. The buckling of a sandwich

Compressed in its plane, a sandwich panel buckles as a whole, its bending and the shear of
its core in series (Allen's sandwich), or its faces wrinkle on the core over a wavelength
of their own ([theory](theory.md) §128). Faces of aluminium 0.5 mm thick over a foam core
20 mm thick: the homogenized plate gives the global buckling of a panel of span $\ell$
(near the wave vector $\pi/\ell$), and the laminate of its layers the wrinkling of its
faces, the lowest load over the wavelengths:

```python
from scipy.optimize import minimize_scalar

from morphogen.homogenization.plate_buckling import homogenized_buckling, laminate_buckling
from morphogen.mesh.triangles import rectangle_mesh

skin, foam = Material(young=70.0, poisson=0.33), Material(young=0.08, poisson=0.3)  # GPa
square = rectangle_mesh((0.0, 0.0), (5.0, 5.0), shape=(1, 1), order=2)
foamed = plate_cell(square, [0.0, 0.5, 10.5, 20.5, 21.0], phases=[1, 0, 0, 1])
panel = plate_stiffness(foamed, {0: foam, 1: skin}, shear=True)
squeeze = [-1.0, 0.0, 0.0]  # a compression N11 of 1 GPa mm = 1 MN/m
spans = np.array([200.0, 300.0, 500.0])  # mm
overall = homogenized_buckling(panel, squeeze, np.column_stack([np.pi / spans, 0 * spans]))
layers = [(0.5, skin), (20.0, foam), (0.5, skin)]


def wrinkling(k):
    return laminate_buckling(layers, squeeze, [[k, 0.0]])[0, 0]


wrinkle = minimize_scalar(wrinkling, bracket=(0.1, 0.3, 1.0))
print(np.round(overall, 3), round(wrinkle.fun, 2), round(2 * np.pi / wrinkle.x, 1))
# [0.492 0.378 0.218] 0.48 21.4
```

Panels of 300 mm and more buckle as a whole first, under 0.38 MN/m and less; shorter
ones wrinkle, their faces folding over 21 mm under 0.48 MN/m. The shear of the foam
weighs: without it (Kirchhoff and Love's plate, `shear=False`) the panel of 200 mm would
hold 2.05 MN/m, four times as much, and no panel holds more than the shear stiffness of
its core, 0.65 MN/m (shear crimping). A core of cells has local modes of its own, the
faces dimpling over its cells: `plate_buckling` finds them on the cell of the panel, at
the corners of the zone of its plane.

Does the panel buckle before it yields? With the yield stresses of the aluminium
(0.276 GPa) and of the foam (2 MPa), `plate_strength` takes the stresses of the cell for
each resultant (its shear forces by the bending gradient) and gives the elastic limit of
each alone ([theory](theory.md) §129):

```python
from morphogen.homogenization.plate_strength import plate_strength

yields = plate_strength(foamed, {0: foam, 1: skin}, strengths={0: 0.002, 1: 0.276})
limits = yields.limits()
print(round(limits["N11"], 3), round(limits["Q1"], 4))  # 0.282 0.0235
```

Its faces yield under 0.28 MN/m: the panel of 500 mm buckles first, those of 300 mm and
shorter yield before they buckle or wrinkle. In shear its foam yields first, at the
middle of the core, under 23.5 kN/m.

Past its first yield the panel carries a little more. `plate_collapse` drives each
resultant of the cell, its phases perfectly plastic at the same strengths, until it no
longer rises ([theory](theory.md) §133):

```python
from morphogen.homogenization.plate_collapse import plate_collapse

collapse = plate_collapse(
    foamed, {0: foam, 1: skin}, strengths={0: 0.002, 1: 0.276}, resultants=("N11", "M11")
)
ultimate, reserve = collapse.limits, collapse.reserve  # (limits: the elastic ones above)
print([round(v, 3) for v in ultimate.values()], [round(v, 2) for v in reserve.values()])
# [0.316, 3.029] [1.12, 1.09]
```

Its faces and its foam fully plastic, the panel carries 0.316 MN/m (0.276 by its faces,
0.04 by its foam) and 3.03 kN m/m in bending, the moment of its faces about their middles
and that of its foam, $\sigma t(c + t) + \sigma_c c^2/4$: 12 % and 9 % above its first yield.
Thin faces leave little in reserve; a homogeneous plate would hold half as much again in
bending (the plastic moment of its section, 1.5 times its elastic limit).

Under a pressure the panel collapses by hinging along yield lines, its rigid segments
rotating about its edges. With `lines`, `plate_collapse` drives the curvature of the cell
across a line of each of so many directions, the curvatures along it held at zero, to the
plastic moment of the line; `panel_collapse` takes the least pressure of Johansen's
mechanisms of a panel over those moments ([theory](theory.md) §134):

```python
from morphogen.homogenization.panels import panel_collapse

hinged = plate_collapse(
    foamed, {0: foam, 1: skin}, strengths={0: 0.002, 1: 0.276}, resultants=(), lines=2
)
moments = hinged.yield_lines  # m(θ), θ the angle of the normal of the line to x
pressures = [panel_collapse(moments, (500.0, 500.0), edges).pressure for edges in ("SSSS", "CCCC")]
print(round(moments(0.0), 3), [round(1e3 * p, 3) for p in pressures])  # 3.498 [0.336, 0.606]
```

Its lines carry 3.50 kN m/m, $2/\sqrt3$ times the plastic moment of its section: hinged
along a line the plate is in plane strain along it, each face at $2\sigma/\sqrt3$. A
square panel of 500 mm collapses under 0.34 MPa simply supported (24 $m/a^2$, its segments
the faces of a pyramid) and 0.61 MPa clamped (43.3 $m/a^2$: hinged along its edges, its
lines fan out at its corners, which stay put within arcs of lines in hogging; 48 $m/a^2$
by Johansen's roof alone, `corners="roof"`). Upper bounds of its limit loads: the exact
collapse of a clamped square is 1.1 % lower (Fox's 42.85 $m/a^2$).

Held between edges that do not move and heated, the panel takes membrane forces of its
own, its expansions held back: with faces of aluminium (23 × 10⁻⁶ per kelvin) over a foam
of 40 × 10⁻⁶, a compression of 2.5 kN/m along both axes per kelvin. `temperature=` and
`held="plane"` give the critical changes of temperature ([theory](theory.md) §130): those
of square panels simply supported, which buckle first at (π/ℓ, π/ℓ), and of the wrinkling
of the faces:

```python
import dataclasses

hot = {0: dataclasses.replace(foam, expansion=40e-6), 1: dataclasses.replace(skin, expansion=23e-6)}
heated = plate_stiffness(foamed, hot, shear=True)  # (its thermal_resultants per kelvin)
squares = np.column_stack([np.pi / spans, np.pi / spans])
hold = {"temperature": 1.0, "held": "plane"}  # 1 K: the factors are the critical changes
warming = homogenized_buckling(heated, [0.0, 0.0, 0.0], squares, **hold)
hot_layers = [(0.5, hot[1]), (20.0, hot[0]), (0.5, hot[1])]


def ripples(k):
    return laminate_buckling(hot_layers, [0.0, 0.0, 0.0], [[k, 0.0]], **hold)[0, 0]


ripple = minimize_scalar(ripples, bracket=(0.1, 0.3, 1.0))
print(np.round(warming, 1), round(ripple.fun, 1))  # [223.9 191.3 130.6] 194.5
```

Square panels of 300 mm and more buckle as a whole first, heated by 191 K and less;
smaller ones wrinkle first, at 195 K, over the same 21 mm as under a compression. Without
the shear of the foam (Kirchhoff and Love's plate) the panel of 200 mm would hold 1,645 K:
as under a compression, the shear of the core governs. A swelling does the same:
`content=` with the `swelling` of the materials (moisture, a solvent).

Held on all their edges, panels hold more than the wide plates above. The panels of the
homogenized plate (`panel_buckling`, [theory](theory.md) §132: rectangles whose edges are
simply supported, clamped or free) give squares of these spans, simply supported or
clamped, compressed and heated:

```python
from morphogen.homogenization.panels import panel_buckling

for edges in ("SSSS", "CCCC"):  # squares, simply supported or clamped
    pressed = [panel_buckling(panel, (s, s), edges, squeeze).values[0] for s in spans]
    warmed = [panel_buckling(heated, (s, s), edges, **hold).values[0] for s in spans]
    print(edges, np.round(pressed, 2), np.round(warmed, 1))
# SSSS [0.65 0.65 0.58] [223.9 191.3 130.6]
# CCCC [0.65 0.65 0.61] [243.7 226.7 185.9]
```

Compressed, the shear of the foam caps the squares of 200 and 300 mm near its shear
stiffness, 0.65 MN/m, whatever their supports: their faces wrinkle first, under 0.48 MN/m.
Heated, the square of 300 mm buckles as a whole at 191 K simply supported; clamped, it would
hold 227 K, and its faces wrinkle first, at 195 K.

## 12. Runs

The template `sandwich_plate` runs the panel: `mesh.plate` stacks the layers of its cell
over the mesh of the plane, and the row of its results names the stiffness as laminates do
(`plate_stiffness.periodic.A11` ... `D66`, `membrane_E1`, `bending_E1`, `kappa1` ...) and its
transverse shear (`plate_shear.periodic.F11`, `F12`, `F22`, `G13`, `G23`, `warping`); with
`outputs.shell_section: true` it writes the panel as the section of the shells of a
structure in Abaqus (`sandwich_0000_section.inp`: `*SHELL GENERAL SECTION` and
`*TRANSVERSE SHEAR STIFFNESS`). With the properties `plate_strength`, `plate_collapse` and
`plate_buckling`, the row adds the elastic limits of the panel (`plate_strength.periodic.N11`
... `Q2`, under the criterion and the strengths of `homogenization.strength`), its limit
loads and their reserves (`plate_collapse.periodic.N11` ... `M12`, `reserve_N11` ...,
under the strengths of `homogenization.collapse`) and its local buckling under
the membrane forces of `homogenization.buckling` (`plate_buckling.periodic.G`, `X`, `M`,
the lowest load factors at the corners of the zone, and `local`, the lowest local minimum
of the lowest band: the wrinkling or the dimpling of its faces). The
template `hygromorph_bilayer` runs the printed hygromorph (`swelling_kappa1` ...), and the
template `perforated_panel` the micro-perforated panel: its stiffness, the permeance of its
holes (`plate_permeance.periodic.permeance`, `resistance`) and their inertance
(`plate_inertance.periodic.length`, `tortuosity`, `end_correction`), whose values
`panel_parameters` takes as the dictionaries of the flows:

```bash
morphogen template sandwich_plate -o sandwich.yaml
morphogen run sandwich.yaml
morphogen template hygromorph_bilayer -o hygromorph.yaml
morphogen run hygromorph.yaml
morphogen template perforated_panel -o panel.yaml
morphogen run panel.yaml
```
