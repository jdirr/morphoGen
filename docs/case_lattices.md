# Case study: stretching or bending — the scaling laws of lattices

Why is a lattice of struts sometimes ten times stiffer than a foam of the same weight?
Deshpande, Ashby and Fleck (2001) answered with Maxwell's rule of 1864: a lattice whose
nodes join enough struts carries a load by stretching them, and its modulus and its
strength grow as its relative density ρ; one whose nodes join too few lets them bend,
and they grow as ρ² and ρ^1.5, as in the open-cell foams of Gibson and Ashby. Deshpande,
Fleck and Ashby (2001) then worked out the octet truss, the lattice of twelve struts per
node: its modulus ρEs/9 and its strength ρσys/3 along an edge of its cube, and the
buckling of its struts, which comes first in light lattices.

This case study finds these laws again with morphoGen, by two independent routes —
periodic frames of beams, which are the theory's own model, and the voxels of the solid
cells, which are what is printed — and then looks where the two part: at the densities
of practice, where the nodes are no longer points.

The snippets follow each other in one session and take about a quarter of an hour.

## 1. Maxwell's rule: the struts at each node

A pin-jointed frame in space is rigid when its bars at least balance the degrees of
freedom of its joints: in a periodic lattice whose nodes are alike, twelve bars per node
(Deshpande, Ashby and Fleck 2001). Below that, the frame folds unless its joints resist
rotation, and the struts then carry the load by bending:

```python
import numpy as np
from matplotlib.figure import Figure

import morphogen as mg
from morphogen.homogenization import LoadingPath, Material, homogenize
from morphogen.homogenization.directional import ElasticTensor
from morphogen.homogenization.frames import SpaceFrame

KINDS = ("octet", "cubic", "kelvin", "diamond")
for kind in KINDS:
    frame = SpaceFrame.lattice_of(kind, radius=0.01, elements=1)
    struts = np.bincount(frame.beams.ravel(), minlength=len(frame.nodes))
    print(
        f"{kind:8s} nodes {len(frame.nodes):2d}  struts {len(frame.beams):2d}  per node {struts.min()}"
    )
# octet    nodes  4  struts 24  per node 12
# cubic    nodes  1  struts  3  per node 6
# kelvin   nodes 12  struts 24  per node 4
# diamond  nodes  8  struts 16  per node 4
```

The octet truss meets the rule; the Kelvin cell — the truncated octahedra of the foams —
and the diamond fall far short. The cubic lattice is a case of its own: its struts
along a load stretch, but nothing resists a shear but their bending.

## 2. The frames: slopes 1 and 2

Each cell becomes a periodic frame of beams (Timoshenko's, of circular section, four
per strut) of a unit Young's modulus; its stiffness tensor gives the Young's modulus
along an edge [100] and along a diagonal [111] of the cube, at radii from thin to stout:

```python
radii = np.geomspace(0.004, 0.12, 10)  # in units of the edge of the cube
frames = {}
for kind in KINDS:
    rows = []
    for radius in radii:
        frame = SpaceFrame.lattice_of(kind, radius=radius, elements=4, shear_coefficient="cowper")
        tensor = ElasticTensor(frame.macroscopic_stiffness())
        rows.append([frame.relative_density(), *tensor.young(np.array([[1.0, 0, 0], [1, 1, 1]]))])
    frames[kind] = np.array(rows)  # density, E100 / Es, E111 / Es
    low = frames[kind][:3]
    slope = [np.polyfit(np.log(low[:, 0]), np.log(low[:, c]), 1)[0] for c in (1, 2)]
    n = round(slope[0])  # E100 = C rho^n Es in the light lattices
    print(f"{kind:8s} slopes [100] {slope[0]:.2f}  [111] {slope[1]:.2f};"
          f"  E100 = {low[0, 1] / low[0, 0] ** n:.3f} rho^{n} Es")  # fmt: skip
# octet    slopes [100] 1.00  [111] 1.00;  E100 = 0.111 rho^1 Es
# cubic    slopes [100] 1.00  [111] 2.00;  E100 = 0.333 rho^1 Es
# kelvin   slopes [100] 2.00  [111] 2.00;  E100 = 0.599 rho^2 Es
# diamond  slopes [100] 2.00  [111] 2.00;  E100 = 0.367 rho^2 Es
```

The octet truss stretches along every direction, at the slope 1, and its modulus along
an edge is ρEs/9 to three digits: the result of Deshpande, Fleck and Ashby. The cubic
lattice stretches along its edges (ρEs/3, its struts along the load) but bends along its
diagonal; the Kelvin cell and the diamond bend along every direction, at the slope 2 —
the diamond three times stiffer along its diagonal than along an edge:

```python
fig = Figure(figsize=(6.4, 4.6), layout="constrained")
ax = fig.subplots()
styles = {"octet": "C0", "cubic": "C2", "kelvin": "C1", "diamond": "C3"}
for kind, rows in frames.items():
    ax.loglog(rows[:, 0], rows[:, 1], "-", color=styles[kind], label=f"{kind} [100]")
    ax.loglog(rows[:, 0], rows[:, 2], "--", color=styles[kind], label=f"{kind} [111]")
guide = np.geomspace(1e-3, 0.4, 20)
ax.loglog(guide, guide / 9, ":", color="0.3", lw=1)
ax.loglog(guide, guide**2, ":", color="0.3", lw=1)
ax.text(0.0015, 0.0015 / 9 / 3.5, "ρ/9", fontsize=8)
ax.text(0.25, 0.25**2 * 1.6, "ρ²", fontsize=8)
ax.set(xlabel="relative density ρ", ylabel="E / Es", title="frames of beams")
ax.legend(fontsize=7, ncol=2)
fig.savefig("lattices_frames.png", dpi=150)
```

![the Young's moduli of the frames of four lattices along an edge and a diagonal against their density](_static/cases/lattices_frames.png)

## 3. The solid cells: where the nodes count

The beams of a frame meet at points and overlap there; the struts of a printed cell
merge into nodes of solid metal that do not bend. The cells of morphoGen are such solids:
their periodic unit cells on 64³ voxels, solved by the FFT solver, give the moduli of
the octet truss and of the Kelvin cell at the densities of practice, set beside their
frames at the same density:

```python
VOXELS = 64
VOID, SOLID = Material(void=True), Material(young=1.0, poisson=0.3)


def voxels(kind, density, shape=VOXELS):
    """The periodic unit cell (edge 1) of a lattice of struts of a relative density."""
    model = mg.models.StrutLattice(cell=kind, volume_fraction=density)
    return model.generate(mg.Domain.cube(1.0, periodic=True), seed=0).voxelize(shape=shape)


DENSITIES = (0.1, 0.2, 0.3)
solid = {}
for kind in ("octet", "kelvin"):
    for density in DENSITIES:
        out = homogenize(voxels(kind, density), {0: VOID, 1: SOLID}, properties=["stiffness"])
        e100 = ElasticTensor(out["stiffness.periodic"]["tensor"]).young(np.array([1.0, 0, 0]))
        frame = np.exp(
            np.interp(np.log(density), np.log(frames[kind][:, 0]), np.log(frames[kind][:, 1]))
        )
        solid[kind, density] = e100
        print(f"{kind:8s} {density:.1f}  E100 / Es  solid {e100:.4f}  frame {frame:.4f}"
              f"  ratio {e100 / frame:.2f}")  # fmt: skip
# octet    0.1  E100 / Es  solid 0.0167  frame 0.0115  ratio 1.46
# octet    0.2  E100 / Es  solid 0.0384  frame 0.0235  ratio 1.63
# octet    0.3  E100 / Es  solid 0.0735  frame 0.0361  ratio 2.03
# kelvin   0.1  E100 / Es  solid 0.0093  frame 0.0044  ratio 2.12
# kelvin   0.2  E100 / Es  solid 0.0467  frame 0.0139  ratio 3.35
# kelvin   0.3  E100 / Es  solid 0.1083  frame 0.0258  ratio 4.20
```

The solid cells are stiffer than their frames at every density here: by half again to
twice for the octet truss, by two to four times for the Kelvin cell, and the more so the
denser. A frame counts the overlaps of its beams at the nodes in its density, so that at
the same density its struts are thinner than those of the solid, and it lets the whole
length of each beam stretch or bend; the solid merges them into nodes that barely deform
and shorten the struts. The Kelvin cell gains most: the bending of a strut goes as the
fourth power of its thickness over its length, and at 30 % its struts are less than
twice as long as they are thick. Between 10 % and 30 %, the solid octet truss grows as
ρ^1.35 and not as ρ, the solid Kelvin cell as ρ^2.2. Portela, Greer and Kochmann (2018)
traced such departures to the nodes, and extended the scaling laws with terms of higher
order in the slenderness of the struts.

## 4. Strength: yielding or buckling

The frame of the octet truss under a compression along an edge carries it by the axial
forces of its struts: the most loaded yields when the mean stress reaches ρσys/3. The
same frame buckles under a stress that grows as ρ², its struts held at their ends by
their neighbours — between pinned and clamped:

```python
def uniaxial_strain(stiffness):
    """The strain tensor (3 x 3) of a unit compression along x, the other stresses zero."""
    e = np.linalg.solve(np.asarray(stiffness), [-1.0, 0, 0, 0, 0, 0])
    return np.array([[e[0], e[5] / 2, e[4] / 2], [e[5] / 2, e[1], e[3] / 2],
                     [e[4] / 2, e[3] / 2, e[2]]])  # fmt: skip


for radius in (0.01, 0.03):
    frame = SpaceFrame.lattice_of("octet", radius=radius, elements=4)
    rho = frame.relative_density()
    strain = uniaxial_strain(frame.macroscopic_stiffness())
    forces, _ = frame.axial_forces(strain)
    first_yield = np.pi * radius**2 / np.abs(forces).max()  # the mean stress / σys
    buckling = frame.buckling(strain, modes=1)[0][0]  # the mean stress / Es
    print(f"octet, density {rho:.4f}:  yield {first_yield / rho:.3f} rho σys,"
          f"  buckling {buckling / rho**2:.4f} rho² Es")  # fmt: skip
# octet, density 0.0053:  yield 0.334 rho σys,  buckling 0.0598 rho² Es
# octet, density 0.0480:  yield 0.337 rho σys,  buckling 0.0603 rho² Es
```

The lighter the lattice, the sooner it buckles: the two stresses meet at the density
ρ* = (1/3) / 0.060 × σys / Es. For Ti6Al4V (Es / σys ≈ 125) that is about 4.5 %; for a
polymer printed by laser sintering (Es / σys ≈ 35) about 16 %: a polymer octet truss
lighter than that fails by buckling, whatever its strength.

The bending lattices yield where their struts bend, which the frames of axial forces do
not tell. The solid cells in perfect plasticity do (on 48³ voxels, the stress at 8 % of
strain, the plateau of the curve):

```python
VOXELS_PLASTIC = 48
PLASTIC = Material(young=1.0, poisson=0.3, plasticity={"yield": 0.01})  # Es / σys = 100
strength = {}
for kind in ("octet", "kelvin"):
    for density in DENSITIES:
        image = voxels(kind, density, VOXELS_PLASTIC)
        path = LoadingPath.parse("t=0,1 n=24 E11=0,-0.08")
        curve = homogenize(image, {0: VOID, 1: PLASTIC}, properties=[], paths={"c": path})
        strength[kind, density] = -curve["c.periodic"].stress[-1, 0] / 0.01
        print(f"{kind:8s} {density:.1f}  plateau / σys {strength[kind, density]:.4f}"
              f"  over rho / 3: {3 * strength[kind, density] / density:.2f}"
              f"  over 0.3 rho^1.5: {strength[kind, density] / (0.3 * density**1.5):.2f}")  # fmt: skip
# octet    0.1  plateau / σys 0.0353  over rho / 3: 1.06  over 0.3 rho^1.5: 3.72
# octet    0.2  plateau / σys 0.0727  over rho / 3: 1.09  over 0.3 rho^1.5: 2.71
# octet    0.3  plateau / σys 0.1124  over rho / 3: 1.12  over 0.3 rho^1.5: 2.28
# kelvin   0.1  plateau / σys 0.0194  over rho / 3: 0.58  over 0.3 rho^1.5: 2.04
# kelvin   0.2  plateau / σys 0.0686  over rho / 3: 1.03  over 0.3 rho^1.5: 2.55
# kelvin   0.3  plateau / σys 0.1244  over rho / 3: 1.24  over 0.3 rho^1.5: 2.52
```

```python
fig = Figure(figsize=(6.4, 4.6), layout="constrained")
ax = fig.subplots()
guide = np.geomspace(0.01, 0.4, 40)
ax.loglog(guide, guide / 3, color="C0", label="octet, frame: yield ρσys/3")
for ratio, style in ((125, "--"), (35, ":")):
    ax.loglog(guide, 0.060 * guide**2 * ratio, style, color="C0",
              label=f"octet, frame: buckling, Es/σys = {ratio}")  # fmt: skip
ax.loglog(guide, 0.3 * guide**1.5, color="C1", label="open-cell foams: 0.3 ρ^1.5 σys")
for kind, colour in (("octet", "C0"), ("kelvin", "C1")):
    ax.loglog(DENSITIES, [strength[kind, d] for d in DENSITIES], "o", color=colour,
              label=f"{kind}, solid cells in plasticity")  # fmt: skip
ax.set(xlabel="relative density ρ", ylabel="compressive strength / σys",
       ylim=(1e-4, 0.3), title="yielding or buckling")  # fmt: skip
ax.legend(fontsize=7)
fig.savefig("lattices_strength.png", dpi=150)
```

![the strength of the octet truss and of the Kelvin cell against their density, yielding and buckling](_static/cases/lattices_strength.png)

The solid octet truss reaches the first yield of its frame, ρσys/3, to within a tenth at
every density: its struts yield in compression, as the frame has it, the nodes adding a
little. The Kelvin cell holds two to two and a half times the 0.3 ρ^1.5 σys of the
open-cell foams, whose struts are slender: at these densities its struts are short and
stout, and from 20 % on it is as strong as the octet truss. The cells are solved in small
strains, and do not buckle: in a polymer, the octet truss of 10 % would buckle before
the stress of its point, under the dotted line.

## 5. What the case shows

The connectivity of the nodes sets the exponents: stretching gives the slope 1 to the
modulus and to the strength, bending the slopes 2 and 1.5. At a density of 1 %, that is
a factor of twenty in modulus between the frames of the octet truss and of the Kelvin
cell — Deshpande, Ashby and Fleck's argument for lattices over foams; at 10 %, under
three. The frames are the theory; the solid cells are what is printed, nodes included,
and at the densities of practice they are stiffer than the frames by half again to four
times — the difference between a scaling law and a design. In strength, the octet truss
keeps to its law, and the Kelvin cell outgrows the law of the foams until it matches the
octet truss. Buckling bounds the light stretching lattices, all the more in a soft
material.

## References

* J. C. Maxwell, On the calculation of the equilibrium and stiffness of frames,
  *Philosophical Magazine* 27 (1864) 294–299.
* V. S. Deshpande, M. F. Ashby, N. A. Fleck, Foam topology: bending versus stretching
  dominated architectures, *Acta Materialia* 49 (2001) 1035–1040.
* V. S. Deshpande, N. A. Fleck, M. F. Ashby, Effective properties of the octet-truss
  lattice material, *Journal of the Mechanics and Physics of Solids* 49 (2001)
  1747–1769.
* L. J. Gibson, M. F. Ashby, *Cellular Solids: Structure and Properties*, 2nd edition,
  Cambridge University Press (1997).
* M. F. Ashby, The properties of foams and lattices, *Philosophical Transactions of the
  Royal Society A* 364 (2006) 15–30.
* C. M. Portela, J. R. Greer, D. M. Kochmann, Impact of node geometry on the effective
  stiffness of non-slender three-dimensional truss lattice architectures, *Extreme
  Mechanics Letters* 22 (2018) 138–148.
