# Fracture, contact and fatigue

Microstructures break along loading paths, up to fracture. Cracks nucleate and merge in
voxel images (the phase field, in small or finite strains), or grow in meshes (stress
intensity factors, cohesive zones), through polycrystals and any morphology. Without any
loading path, the toughness of a composite follows from those of its phases (the least energy
of a crack, the front of a crack held in a plane), and the load of its first crack from its
strength and its toughness. Surfaces
touch and rub (contact, self-contact and Coulomb's friction): the walls of the pores of a
cell that densifies, a sample between platens or under an indenter. The interfaces of
the phases of a cell debond along a path (cohesive zones on its torus). The stresses of
a cycle are judged by criteria of multiaxial fatigue (Crossland, Sines, Dang Van,
Findley, Matake): where a cell would start to crack, and its factor of safety. The
[tutorial on fracture](tutorial_fracture.md) and the
[tutorial on contact and damage](tutorial_contact.md) follow these steps on small
problems; the damage of the phases themselves (crack bands, Lemaitre, Mazars) and the
micromorphic damage are behaviours ([Behaviours along loading paths](behaviours.md)).

## Phase field of fracture

The phase field of brittle fracture runs on voxel images (`homogenize(...,
fracture=...)`: AT1 and AT2, a toughness per phase; in finite strains with
`nonlinear: {kinematics: finite}`, for hyperelastic phases), beside the cracks, cohesive
zones and ductile damage of `morphogen.fracture`. In a configuration,
`homogenization.fracture` (`{toughness: ..., length: ...}`) makes the loading paths
break the voxels by the phase-field method; the
[tutorial on a rubber](tutorial_rubber.md) tears a cracked strip at the stretch of Rivlin
and Thomas, and the [guide to the physics](physics.md#7-fracture) compares the routes.

The sections in bending of `morphogen.fracture.bending` (`BendingSpecimen`: a pixel image
in three- or four-point bending) break by the phase-field cohesive zone model of Wu
(2017), whose peak force does not depend on the width of the field. Their `softening` is
linear, exponential or that of Cornelissen et al. (1986) for concrete (Wu and Nguyen
2018); a `gauge` reads their deflection as a yoke does, at a height of the section and
relative to the supports, without the indentation under the nose; and
`rilem_fracture_energy` gives the fracture energy of a notched beam from its curve, as
RILEM (1985) defines it. The [case study of six mortar beams](case_mortar.md) compares
them with beams that were broken, and that of [printed concrete](case_printed_concrete.md)
shows how a uniform beam, without a notch or a weaker layer, damages several sections at once
and is then too strong.

The same model breaks any section whose nodes are driven by prescribed displacements:
`SectionSpecimen` of `morphogen.fracture.section` takes sets of nodes (an edge of the
pixel image, or a mask of nodes) and, for each, a motion along the path, a function of the
step and of the coordinates of the nodes, or an array of values (`affine_motion`: a
translation, a stretch and a rotation along an edge, as an edge measured by digital image
correlation reduces to). Each step gives the force and the moment that each set carries
(the sums of the reactions of its nodes, the moment about a pivot), the damage, and its
field at the steps asked; the pixels near the driven nodes do not break (`guard`), as the
benchmarks with measured edges recommend. The
[case study of the mixed-mode tests](case_mixed_mode.md) drives a notched section by the
edges measured in five tests of mortar under tension, shear and rotation.

## Effective crack energy

Without a loading path, `morphogen.fracture.crack_energy` gives the toughness of a composite
as the least energy of a crack through its periodic cell, for each normal: the surface that
avoids the tough phases when the detour costs less, and seeks the weak ones, the pores and the
weak interfaces. It needs the toughness of the phases only. It comes between two bounds, to the
tolerance asked ([theory notes](theory.md), §397):

```python
import numpy as np
from morphogen.fracture import CrackEnergyProblem

x = (np.arange(48) + 0.5) / 48 - 0.5
fibre = (x[:, None] ** 2 + x[None] ** 2 < 0.3**2).astype(int)[:, :, None]  # a section
problem = CrackEnergyProblem(fibre, {0: 1.0, 1: 10.0}, interfaces=0.4)
crack = problem.solve("x")  # a crack normal to x
print(crack.energy, crack.lower, crack.upper)  # round the fibre, along its interface
print(crack.area, crack.phases["interfaces"])  # its length, its share along the interface
rose = [c.energy for c in problem.rose(range(0, 180, 30))]  # the normals in the plane xy
crack.crack  # the crack in the voxels, an image
```

A toughness is a number (0 for a pore), three numbers for a crystal with cleavage planes (the
cracks normal to its axes 1, 2 and 3), turned by the `orientations` of its `grains`, or a symmetric
tensor. A phase that does not break takes a large value, some fifty times those around it. In a
configuration, the property `crack_energy` and its options (`homogenization.crack_energy`:
[Configuration](configuration.md)) give the energies of each realization and their
representative volume (`rve.properties: [crack_energy.energy]`); the template
`homogenization_crack_energy` is a ply seen across its fibres. `graph_cut_energy` finds the least
crack by another method, a minimal cut on a graph, as a check on small cells.

This is the energy of a crack once it is through. The front below gives what a load must supply to
drive it there when it stays in a plane; the phase field above, the path under a loading, the
strength, and the peaks that obstacles add on the way.

## A crack front held by tough places

A crack that stays in a plane, that of a joint, of an interface, of a layer or of a section, meets
tough places that stop its front. The front bows out between them and passes once it is driven hard
enough. `morphogen.fracture.front` follows it point by point, by the elasticity of a front in a
uniform solid ([theory notes](theory.md), §436): the toughness that it gives lies above the mean of
the plane, which is all that the crack spends.

```python
import numpy as np
from morphogen.fracture import CrackFrontProblem

x = np.arange(64) - 31.5
disc = x[:, None] ** 2 + x[None] ** 2 < 20**2
plane = np.where(disc, 2.0, 1.0)  # its toughness, periodic; the crack grows down it
crack = CrackFrontProblem(plane).solve()
print(crack.mean, crack.toughness)  # what the crack spends, what a dead load supplies
grown = crack.growth(stiffness=0.02)  # a specimen whose G falls by 0.02 per pixel
print(grown.toughness, grown.loss, grown.largest())  # measured, lost, longest jump
position, resistance = crack.resistance()  # what the front needs on its way
shapes = crack.fronts(20)  # the front at twenty stages
```

`CrackFrontProblem.from_image` takes the layer of a voxel image normal to an axis, with the
toughness of its phases and of their interfaces as the crack energy takes them, and
`front_toughness` several planes and directions of growth at once. `growth="-x"` turns the crack
back: a plane of triangles is not as tough both ways. `kernel=plate_kernel(arm)` is the front of a
specimen split in two arms of a given height, stiffer than in a thick body: 1.6 times for arms as
high as the spacing of the obstacles, by a fifth still at three times this height. `drive` is its
growth in time at a load rate, smooth or by jumps.

**How large must the specimens be?** The narrower a specimen, the further apart what a dead load
measures (the largest resistance on the way) and what stiff grips measure (its mean).
`toughness_size` cuts planes into strips of several widths and gives their common limit, their
bias and their scatter ([theory notes](theory.md), §437):

```python
from morphogen.fracture import specimen_stiffness, toughness_size

planes = [CrackFrontProblem(p) for p in maps]  # a few planes, or the sections of a cell
size = toughness_size(planes, [1, 2, 4, 8], stiffness=(0.0, 1.0))  # strips cut in each
print(size.limit, size.limit_error)  # the toughness of a wide specimen
print(size.size(0.05, stiffness=1.0, specimens=3))  # the width of three, for 5 %
print(size.unbiased())  # the relative stiffness of specimens without a size effect
beam = specimen_stiffness(lambda a: a**3, a=80.0)  # a double cantilever beam: 4 / a
```

The relative stiffness is the fall of the energy release rate over a growth of the width of the
specimen, divided by the toughness: 0 under a dead load, `4 W / a` for a double cantilever beam of
arms `a` long. Near 0.7 the width does not matter; under a dead load, specimens have to be ten to
twenty times as wide as with a value of 1.

In a configuration, the property `crack_front` and its options (`homogenization.crack_front`:
[Configuration](configuration.md)) do both on the planes of each realization, for the representative
volume too (`rve.properties: [crack_front.toughness]`); the template `homogenization_crack_front` is
a solid with tough balls. A crack free to go round them spends less: the crack energy above is the
lower bound, the front held in its plane the upper estimate.

**Tough places that the front leaves behind.** The front above breaks everything that it meets. Up
to six times the toughness of the rest, this is what fronts of any shape do too, within some 3 % (up
to 6 % for places a dozen pixels wide). From some eight times on (energies, not `K`), a real front
goes round the tough places of its plane and leaves them behind, still whole: bridges, which hold
the crack closed behind its front until they break in their turn. The toughness of the front above
is then a rough estimate, and a warning tells.
`morphogen.fracture.front_bridges` follows a front of any shape, with its bridges ([theory
notes](theory.md), §444):

```python
from morphogen.fracture import BridgedFrontProblem

disc = x[:, None] ** 2 + x[None] ** 2 < 8**2
plane = np.where(disc, 30.0, 1.0)  # discs 30 times as tough, four diameters apart
front = BridgedFrontProblem(plane).solve()  # a second or two
print(CrackFrontProblem(plane).solve().toughness)  # if it had to break them all
print(front.toughness, front.steady)  # the largest load; whether it has stopped rising
grown, load = front.resistance()  # its rise while the crack grows
print(front.zone, front.share)  # the zone that the bridges hold, and their share of it
picture = front.state()  # the plane at the largest load: 0 broken, 1 ahead, 2 a bridge
```

The load rises with the growth until as many bridges break behind the front as it leaves: a specimen
shows the whole toughness only if it is large against `zone`, and so does an image that does not
repeat, which the front crosses once (`steady` tells). Sparse places gain nothing from 8 to 16 times
the toughness of the rest, since the front goes round them all the same; beyond, their bridges hold
longer, and the plane comes to about twice its mean toughness. A tough part that is connected across
the path cannot be gone round, and holds all that it can. On rows of polymer rods and spheres in a
brittle epoxy (Mower & Argon 1995), the largest `K` computed is 4 % above to 14 % below the one
measured, nothing fitted; part of the difference is due to the arms of the specimens, which hold the
front more when they are not high against the spacing of the tough places. In a configuration,
`crack_front: {bridges: true}`; the template `homogenization_bridged_front` is a solid with balls
thirty times as tough as their matrix. The computation is some hundred times longer: seconds for
planes of 64 × 64 pixels, minutes for 256 × 256.

## The onset of a crack at a notch, a hole or a pore

At a sharp corner the stress is infinite, and a short crack releases no energy: neither the strength
nor the toughness alone tells at which load a body cracks. Together they do (Leguillon 2002): a
crack appears over a length of its own, once the stress over it was the strength and its appearance
releases what its surface costs ([theory notes](theory.md), §439). `morphogen.fracture.onset` gives
the load and the length of that crack, without any other parameter:

```python
from morphogen.fracture import hole_path, notch_onset

young, poisson, strength, toughness = 2300.0, 0.36, 124.0, 0.394  # MPa and N/mm: a PMMA
notch = notch_onset(90.0, strength, toughness, young / (1 - poisson**2))  # 90 degrees
print(notch.load, notch.length)  # its intensity k (MPa mm^(1 - lambda)), the crack (mm)
hole = hole_path(1.0, young)  # two cracks at a hole of radius 1, in a wide plate
for radius in (0.1, 1.0, 10.0):  # mm: the smaller, the less it weakens the plate
    print(radius, hole.scaled(radius).onset(strength, toughness, stress="mean").load)
```

`body_path` finds the same by finite elements in any body meshed in its plane, a specimen with its
forces and supports or a periodic cell, for cracks of every length along a line from one solution.
Mesh the root of a notch as round as it is: a radius as large as the crack is long, some 10 to 20 µm
in a PMMA, raises the load by 6 to 17 %. And measure the toughness on the material itself, by cracks
that start as they will in the part: the load of a notch or of a small hole follows it.
`CrackOnsetProblem` looks for the first crack of a cell. It starts at the edge of a pore (a cell
without any is refused), where the tension peaks, at a sharp corner or at the end of an interface,
and goes through as many pores as the weakest line meets:

```python
import morphogen as mg
from morphogen.fracture import CrackOnsetProblem
from morphogen.homogenization import Material
from morphogen.mesh import plane_mesh

pores = mg.get_model("long_fibers")(radius=1.0, volume_fraction=0.2, min_gap=0.2)
micro = pores.generate(mg.Domain((10.0, 10.0, 4.0), periodic=True), seed=6)
mesh = plane_mesh(micro, size=0.6, order=2)
glass = {0: Material(young=70e3, poisson=0.22), 1: Material(void=True)}  # MPa and um
cell = CrackOnsetProblem(mesh, glass, stress=(0.0, 1.0, 0.0))  # a tension along y
radii = (1.0, 10.0, 100.0)  # the same cell, larger and larger
for radius, crack in zip(radii, cell.size_effect(radii, 100.0, 8.0)):  # 100 MPa, 8 J/m2
    print(radius, crack.load, crack.onset.length, crack.onset.arrest, crack.angle)
```

The strength of the porous glass falls as its pores grow, from that of the section that they leave
to the peak of the stress at their edge. Its load is infinite where nothing pulls on the pores, and
zero in a cell that they already cut in two. The condition on the stress is written on its mean over
the crack in cells (`stress="mean"`), at every point by default for one path (`"point"`): the two
are within some 15 % of each other at a notch or a hole. Each phase may have its strength and its
toughness, and each interface too (`{0: 100.0, 2: 90.0, (0, 2): 20.0}`): the straight ones that end
at a pore are followed, and the search warns if none does. In a configuration, the property
`crack_onset` (`homogenization.crack_onset`), on the meshes of the plane; the template
`homogenization_crack_onset` is this glass.

## Cohesive zones and cracks

`morphogen.fracture` opens the interfaces of a tetrahedral mesh (between phases, or
along chosen faces) and gives them cohesive zone elements, in small or finite strains:

```python
from morphogen.fracture import Bilinear, CohesiveProblem, insert_interfaces

opened, interfaces = insert_interfaces(mesh, "phases")  # debonding of the particles
law = Bilinear(
    stiffness=1e5,
    normal_strength=30.0,
    shear_strength=40.0,
    mode_I=0.3,
    mode_II=0.6,
    eta=2.0,  # Benzeggagh-Kenane mixity
)
problem = CohesiveProblem(opened, interfaces, materials, law, kinematics="finite")
result = problem.run(
    [(bottom, [0, 1, 2], 0.0), (top, 2, 1.0)], load=0.05, steps=50, viscosity=1e-4, fields=True
)
problem.write("debonding", result)  # the bulk and the interfaces (damage), VTU
```

A brittle interface on a compliant body snaps back: past its peak the displacements turn
back, and steps of the displacements find no equilibrium (the `viscosity` passes there,
at the price of a higher peak). The energy that each step dissipates grows along the path
whatever the load does: under its control the load factor becomes an unknown, and the
path follows the snap-back (Gutiérrez 2004; [theory notes](theory.md) §329):

```python
from morphogen.fracture import DissipationControl

control = DissipationControl(switch=1e-6, max_step=0.5 * 0.3 * 1.0)  # ≤ α G_c ℓ a step
result = problem.run(
    [(bottom, [0, 1, 2], 0.0), (top, 2, 1.0)], load=0.05, steps=50, control=control
)
result.control  # 0: a step of the displacements, 1: of the dissipation
result.dissipated  # the energy of each step; they add up to G_c times the cracked area
```

`DissipationControl(measure="nonlinear")` measures the dissipation as Verhoosel, Remmers &
Gutiérrez (2009), by the forces of the damaging points alone, so that large rotations of
an elastic part dissipate nothing (the system gives them: `dissipative_forces`; the
laminates of `laminates.delamination` do, [theory notes](theory.md) §333).

An arch, a dome or a block of rubber that snaps dissipates nothing. Its path is followed by its arc
length instead, in contact or not ([theory notes](theory.md) §426):

```python
from morphogen.fracture import ArcLengthControl

result = problem.run(
    [(base, [0, 1, 2], 0.0), (crown, 2, -1.0)], load=10.0, control=ArcLengthControl(step=0.1)
)
result.loads  # the load factor, which goes back and forth
```

`step` is the first change of the load factor, `longest` the largest step over the first. Ordinary
steps of the load would jump over the snap. For sheets loaded in their plane, see
[Soft sheets that snap](snapping.md).

The sections broken in bending take the control by the dissipation, by the energy of their cracks
(`BendingSpecimen.run(..., control=DissipationControl(switch=1e-5, max_step=1e-3,
iterations=20))`): the deflection comes back after the peak of a brittle beam instead of
the force falling at once.

Laws: bilinear mixed-mode, the exponential law of Ortiz & Pandolfi, the law of Xu &
Needleman (`XuNeedleman`, with the modification of van den Bosch et al.,
`variant="modified"`) and the trapezoid of Tvergaard & Hutchinson (`Trapezoidal`), the
plateau of an adhesive layer ([theory notes](theory.md) §330), the two unrelated
trapezoids of Yang & Thouless whose works of separation fail the point together
(`YangThouless`: modes of different toughness) and the initially rigid law of Camacho &
Ortiz, the tractions of its onset kept as they fall (`CamachoOrtiz`; §336); helpers: the
length of the cohesive zone, the strength of coarse meshes (Turon et al.), the double
cantilever beam (`dcb_specimen`) and its corrected beam theory (`dcb_beam_theory`).

Cracks (`morphogen.fracture.lefm`): planar cracks by level sets, their energy release
rate on conforming meshes remeshed at each step (MMG) or by XFEM (jump and
branch enrichments of linear tetrahedra), and their growth by Paris' law or Griffith:

```python
from morphogen.fracture import Crack, propagate, xfem_work

crack = Crack("penny", centre, normal=(0, 0, 1), size=2.0)
growth = propagate(
    xfem_work(mesh, material, forces, supports),
    crack,
    young=E,
    poisson=nu,
    increment=0.5,
    steps=10,
    paris=(C, m),
)
```

Mixed modes, in small or finite strains (`morphogen.fracture.mixed`): the energy release
rate along the front by the G-θ method (exact for the neo-Hookean body of finite strains),
the factors of modes I, II and III by interaction integrals, the frictionless contact of
the lips, and kinked cracks remeshed by MMG at each step, growing in the direction of
Erdogan & Sih:

```python
from morphogen.fracture import KinkedCrack, crack_mesh, propagate_kinked, solve_crack

solution = solve_crack(
    mesh, crack, material, supports, forces=loads, kinematics="finite", contact=True
)
modes = solution.modes(stations=5)  # K_I, K_II, K_III, G, G_I, G_II, G_III along the front
crack = KinkedCrack(((0.0, 16.0, 0.0), (4.5, 16.0, 0.0)))  # mouth to front, front along z
growth = propagate_kinked(
    lambda c: crack_mesh(lower, upper, c, size=0.5),
    crack,
    material,
    supports,
    forces=loads,
    increment=1.5,
    steps=10,
    paris=(C, m),
)
```

Cracks of any surface and front (`morphogen.fracture.surface`): the surface swept by the
successive positions of a front, closed (a crack inside the body) or open (through, edge
and surface cracks), each point of which advances by its own amount and kinks by its own
angle; the mesh is refined around the front alone:

```python
from morphogen.fracture import SurfaceCrack, crack_mesh, propagate_front

crack = SurfaceCrack.ellipse(centre, normal=(0.5, 0, 0.87), a=1.0, b=0.6)  # inclined
mesh_of = lambda c: crack_mesh(lower, upper, c, size=0.6, front_size=0.08)
growth = propagate_front(
    mesh_of,
    crack,
    material,
    supports,
    forces=loads,
    increment=0.3,
    steps=5,
    stations=12,
    paris=(C, m),
)
growth.rows()  # per step: area, K_I, K_II, K_III along the front, kink angles, cycles
growth.cracks[-1].points  # rows x stations x 3: the surface, its last row the front
```

Inelastic solids (`morphogen.fracture.bulk`): the crack solvers take the behaviours of
morphoGen's points as their bulk (von Mises elasto-viscoplasticity, with Hencky's
logarithmic strains in finite strains; crystal plasticity with the orientations of the
grains; MFront laws) and give the driving forces of dissipative solids:

```python
steel = Material(
    young=210e3,
    poisson=0.3,
    plasticity={"yield": 300.0, "hardening": 1e3, "norton": {"K": 50.0, "n": 5.0}},
)
solution = solve_crack(mesh, crack, steel, grips, kinematics="finite", steps=20)
solution.release_rate(energy="work")  # the J of the deformation theory (Begley-Landes)
solution.release_rate(energy="tip")  # the driving force at the tip (configurational forces)
# the grain boundaries
opened, boundaries = insert_interfaces(
    polycrystal, faces=lambda c: c[:, 0] > -1e9, sides=polycrystal.cell
)
problem = CohesiveProblem(opened, boundaries, {0: crystal}, law, kinematics="finite")
result = problem.run(grips, 0.02, steps=40, duration=1.0)  # result.work: loads, bulk, interfaces
```

Ductile growth on meshes rebuilt at each advance (`morphogen.fracture.ductile`): the state
of the points (internal variables, dissipated energy, stresses) and the displacement move
from mesh to mesh, the lips apart, the body is brought back to equilibrium, and the crack
advances when its driving force at the tip reaches a toughness, or the porosity of its GTN
points a critical value; the far J at each advance draws the resistance curve:

```python
from morphogen.fracture import KinkedCrack, crack_mesh, propagate_ductile, solve_crack

growth = propagate_ductile(
    lambda c: crack_mesh(lower, upper, c, size=1.0),
    crack,
    steel,
    grips,
    load_step=0.25,
    increment=1.5,
    steps=5,
    toughness=30.0,
    kinematics="finite",
    transfer="nearest",
)
advance, resistance = growth.resistance()  # the R-curve (far J against the advance)
moved = solve_crack(new_mesh, longer_crack, steel, grips, 1.2, initial=solution)  # one transfer
```

A polycrystal grows its crack through its grains: the crack meshes carry the grains of a
tessellation and their orientations, and the state of each grain moves within the grain
from one mesh to the next:

```python
mesh_of = lambda c: crack_mesh(lower, upper, c, size=0.4, grains=tessellation)
growth = propagate_ductile(
    mesh_of,
    KinkedCrack(((0, 4, 0), (2.5, 4, 0))),
    crystal,
    grips,
    load_step=1e-3,
    increment=1.0,
    steps=3,
    toughness=0.6,
)
```

Any morphology can be cracked: the crack meshes carry its phases (the materials, in
`mesh.phase`) and the sides of the crack apart (`mesh.side`), as staircases or conforming
to the level set of a two-phase morphology (MMG cuts the grid along it once, then each
crack cuts that mesh and remeshes it), its void phases left out. Stiff inclusions deflect
the crack, soft ones and pores attract it, and a front reaching a pore runs through it;
the state of inelastic points moves material by material:

```python
from morphogen.fracture import phase_mesh

phases = phase_mesh(micro, lower, upper, 0.5)  # cut along its level set, once
mesh_of = lambda c: crack_mesh(lower, upper, c, size=0.5, morphology=phases, voids=[1])
growth = propagate_kinked(
    mesh_of,
    crack,
    {0: matrix, 1: Material(void=True)},
    held,
    forces=tension,
    increment=0.75,
    steps=4,
)
```

The phases and their interfaces have toughnesses of their own: each advance is the
candidate of the largest `G(θ)/Γ(θ)`, the kink of the bulk or a path along an interface
met within an increment (the first-order kinked factors of Cotterell & Rice), so that a
crack turns along interfaces weaker than about a quarter of the phases (He & Hutchinson),
climbs a staircase through the weak boundaries of a brick-and-mortar structure, and
needs a higher load to enter a tough phase:

```python
from morphogen.fracture import Toughness

growth = propagate_kinked(
    mesh_of,
    crack,
    {0: mortar, 1: tablets},
    held,
    forces=tension,
    increment=0.5,
    steps=6,
    toughness=Toughness({0: 1.0, 1: 4.0}, interfaces=0.2),
)
growth.rows()  # each advance: path (bulk or interface), G / toughness, critical load
```

## Interfaces that debond

The interfaces of the phases of a periodic cell (or the boundaries of its grains) open,
break, close again and rub along a loading path ([theory notes](theory.md) §84):
cohesive interface elements inserted on the torus of the cell, so that an interface that
crosses a face goes on in the next cell.

```python
from morphogen.fracture import Bilinear, CohesiveCell

law = Bilinear(
    stiffness=1e7,
    normal_strength=30.0,
    shear_strength=30.0,
    mode_I=0.05,
    mode_II=0.05,
    friction=0.3,
)
cell = CohesiveCell(mesh, materials, law, viscosity=0.02)  # faces="phases", "grains", pairs
res = cell.run({"times": [0, 1, 2], "increments": [24, 8], "strain": {"11": [0, 0.03, 0]}})
res.stress, res.series["debonded_area"], res.series["interface_opening"]
```

In a configuration, `homogenization: {nonlinear: {interfaces: {normal_strength: 30,
mode_I: 0.05, friction: 0.3, viscosity: 0.02}}}` (the template
`homogenization_debonding`: glass beads that debond from their matrix, soft in tension
and nearly whole again in compression); on the command line, `morphogen homogenize ...
--interfaces normal_strength:30,mode_I:0.05,friction:0.3,viscosity:0.02`. A bead lets go
at once: the `viscosity` (a time of the path) slows the damage and lets the steps
through. Each pair of phases may have its law (`{(0, 1): law, (0, 2): other}`; `laws: {0-1:
{...}}`), and `faces: grains` makes the grain boundaries of a polycrystal cohesive (the
template `homogenization_intergranular`: a crack crosses the cell from boundary to
boundary, and the work that broke it is the fracture energy times the area of the
crack). The fields of the path map the damage and the opening of the interfaces. In the
graphical interface, the box *Interfaces* of the tool *Loading path of a morphology*.

## Contact, self-contact and friction

`morphogen.contact` keeps the surfaces of a mesh out of each other, out of themselves and
out of rigid obstacles, with Coulomb's friction, in small or finite strains
([theory notes](theory.md) §82): the integration points of the faces against the
nearest point of the surface that they face, a penalty or the augmented Lagrangian;
with `points="nodes"`, the nodes of the faces instead, for bodies that meet by their
corners and edges.

```python
from morphogen.contact import ContactProblem, Obstacle, Pair, Surface

skin = Surface.of(mesh)  # the free faces of the mesh
walls = Pair(skin, friction=0.3)  # a surface against itself
punch = Obstacle.sphere(skin, centre, radius, motion=(0, 0, -0.1))
problem = ContactProblem(mesh, materials, [walls], [punch])
result = problem.run(prescribed, steps=20)  # forces, areas, pressures, works
```

The walls of the pores of a periodic cell close on themselves, and on their images
through the faces of the cell, along a loading path (`ContactCell`; in a configuration,
`homogenization: {nonlinear: {contact: {friction: 0.3}}}`; the template
`homogenization_contact`). Two tests come ready-made: a sample between two platens, and
under an indenter, whose force reads its modulus:

```python
from morphogen.contact import compression, indentation

crush = compression(mesh, materials, -0.2, friction=0.1)  # stress against strain
crush.modulus, crush.tangent(), crush.self_area  # stiffer as the walls close
dent = indentation(mesh, materials, 0.05, indenter="sphere", radius=10.0, unload=True)
dent.modulus, dent.layer_modulus(poisson=0.3), dent.hardness  # Hertz; with the base
```

```bash
morphogen compress foam.json --size 0.2 --material 0=void 1=young:1000,poisson:0.3 \
    --strain -0.3 --friction 0.1 --fields crushed
morphogen indent block.vtu --material 0=young:1000,poisson:0.3 --depth 0.05 --radius 10 \
    --unload --poisson 0.3
```

## High-cycle fatigue

In the high-cycle regime a cell stays elastic, and whether a point lasts is read from
the cycle of its stress ([theory notes](theory.md) §85): the amplitude of its
deviator (the radius of the smallest hypersphere that holds its path) and a normal or
hydrostatic stress, in a criterion calibrated on two fatigue limits of the phase.

```python
from morphogen.homogenization import DangVan, homogenize, path_fatigue

cycle = {"times": [0, 1, 2, 3], "increments": [1, 2, 2], "stress": {"11": [0, 40, -40, 40]}}
out = homogenize(mesh, materials, properties=[], paths={"cycle": cycle}, fields="steps")
alloy = DangVan.from_limits(bending=110.0, torsion=80.0)  # or Crossland, Sines, Findley, Matake
res = path_fatigue(out["cycle.periodic"], {0: alloy}, cycle=(1, 3))  # a criterion per phase
res.utilization  # of each point: its equivalent stress over its limit
res.largest, res.safety, res.fraction()  # of the cell; the share of its volume beyond the limit
```

In a configuration, `homogenization: {fatigue: {criterion: dang_van, bending: 110,
torsion: 80, cycle: [1, 3]}}` writes the map of the utilization beside the curve of the
path and adds `fatigue_utilization`, `fatigue_safety` and `fatigue_beyond` to the
results (the template `homogenization_fatigue`: pores in a cast alloy; a spherical pore
doubles the stress at its equator, where the utilization is the largest). In the
graphical interface, the box *Fatigue* of the tool *Loading path of a morphology*.

**Finite lives** (§313, §314). The two limits become the S–N curves of their tests,
fitted to the tests with their run-outs kept (a run-out says that the life exceeds its
count), and each point gets the life at which its utilization reaches 1:

```python
from morphogen.homogenization import FiniteLife
from morphogen.homogenization.sn_curves import fit_sn

tension = fit_sn(amplitudes, lives, runouts)  # Bayesian, the run-outs censored
tension.median, tension.characteristic  # 50 %; 95 % survival with 75 % confidence
torsion = fit_sn(shear_amplitudes, shear_lives, shear_runouts)
law = FiniteLife("findley", bending=tension.median, torsion=torsion.median)
res = path_fatigue(out["cycle.periodic"], {0: law}, cycle=(1, 3))
res.life, res.shortest  # the life of each point, of the cell
```

In a configuration, curves in place of the limits: `bending: {strength: 400, slope: 10}`,
`torsion: {strength: 260, slope: 11}`, with the design life `cycles`; the run adds
`fatigue_life`. The criteria are set against open multiaxial tests in
`morphogen.validation.multiaxial_fatigue` (§315): at the fatigue limit, Crossland and Dang
Van lose about a tenth on the unsafe side out of phase while Findley stays on the safe
side; in finite life, out of phase, Findley's median life is within 3 % of the tests', the
criteria of the invariants' three to four times too long. On tubes of a maraging steel
built by laser powder bed fusion (§319), Findley's median ratio is 0.72 out of phase and
1.06 under a mean stress, while the criteria of the invariants, blind to a mean shear,
let a torsion from zero last 4.4 times its life.

**Low-cycle fatigue** (§316, §317). Where the cycle yields, the life is read from the
strains: Coffin, Manson and Basquin's curve, fitted to strain-controlled tests, and three
criteria of a critical plane on the strains and stresses of the points (the cell's own
plasticity, or one that follows the cyclic curve):

```python
from morphogen.homogenization import Material
from morphogen.homogenization.strain_life import FatemiSocie, StrainLife, cyclic_plasticity

steel = StrainLife(
    modulus=208.6e3,
    strength=1001.0,
    exponent=-0.09,
    ductility=0.608,
    ductility_exponent=-0.616,
    poisson=0.29,
)
phase = Material(young=208.6e3, poisson=0.29, plasticity=cyclic_plasticity(steel))
law = FatemiSocie(steel, yield_stress=380.0, k=1.0)  # or SmithWatsonTopper, BrownMiller
res = path_fatigue(out["cycle.periodic"], {0: law}, cycle=(1, 3))  # strains and stresses
res.life, res.shortest
```

Against the tension–torsion tests of Chen et al. (2024), each material calibrated on its
own uniaxial and torsion tests, Smith, Watson and Topper holds for proportional cycles
and misses shear; Fatemi and Socie and Brown and Miller predict about half of the
non-proportional lives within a factor 2.

**Critical distances** (§320, §321). Where the stress peaks over a volume small beside the
grains and defects, at the nodes of a lattice or the root of a notch, the criteria read it
over a length of the material, El Haddad's `L = (ΔK_th / Δσ_0)² / π`: the fields of the cell
averaged over balls of radius `1.54 L` of the solid before they are judged (the volume
method), or a hot spot read at `L/2` or over `2L` along a direction (the point and the line):

```python
from morphogen.homogenization.critical_distance import CriticalDistance, critical_length

length = 1e3 * critical_length(threshold=9.1, endurance=2 * 390.0)  # mm: 0.0433
res = path_fatigue(
    out["cycle.periodic"], law, cycle=(1, 3), distance=CriticalDistance(length, "volume")
)
```

On the notched bars of a ductile cast iron, the length and the intrinsic strength found
from a sharp and a blunt notch predict its tests of tension and torsion in phase at median
ratios of 1.0 to 1.3, where the stress at the root predicts lives 4 to 17 times too short;
in in one steel the length of torsion is nearly ten times that of tension, in another one
length serves both.

**Pores of a scan** (§352). A pore acts in fatigue as a crack of its projected area. From a
labelled scan, the pores are ranked by their severity, and the S–N curve of the porous alloy
follows from that of the sound one:

```python
from morphogen.homogenization.pore_fatigue import MurakamiLimit, Pores, PorousCurve

# labels: the numbered pores (0 the metal); depth: the distances to the surface (µm)
pores = Pores.from_labels(labels, spacing=5.5, axis=2, depth=depth)
pores.labels[pores.order()[:5]]  # the five most severe
law = MurakamiLimit.from_plain(929.0)  # the sound alloy's fatigue limit at 1e7 cycles (MPa)
curve = PorousCurve(sound.median, law, tensile=1090.0)  # sound = fit_sn(...), as above
curve.stress(1e6, pores.equivalent(law).max())  # the amplitude that lasts 1e6 cycles
```

On the benchmark AMB2025-03 of NIST (`morphogen.validation.ambench_fatigue`), the pore that
broke each of four scanned bars of printed Ti-6Al-4V ranks 1st, 1st, 1st and 10th among
thousands, and their stresses at their lives are predicted within 10 %.

**Which grains slip most** (§388). In a polycrystal of crystal plasticity, the *fatigue
indicator parameters* of PRISMS-Fatigue rank the grains where a crack may form, and polycrystals
against each other; they are driving forces, not lives. `SlipHistory` keeps the slips and the
stresses normal to the slip planes at the peak and the valley of a cycle, `SlipBands` averages
the indicator over the slip bands of the grains, and the highest grains follow a law of extremes:

```python
from morphogen.homogenization import NonlinearFFTProblem
from morphogen.homogenization.fatigue_indicators import (
    SlipBands,
    SlipHistory,
    cycle_indicators,
    fit_extremes,
    highest,
)

problem = NonlinearFFTProblem(image, materials, grains=grains, orientations=angles)
history = SlipHistory(problem, times=(3.0, 5.0))  # the last peak and the last valley
problem.run(path, monitor=history)
fips = cycle_indicators(history[3.0], history[5.0], yield_stress=517.0)  # voxels x systems
normals = materials[1].crystal_plasticity.systems()[0]
sub_bands = SlipBands(grains, angles, normals).sub_band_maxima(fips)  # a value per grain
fit = fit_extremes(highest(sub_bands, 50), "gumbel", "largest")
fit.largest(volume=10.0)  # the median highest grain of ten times the volume
```

From the slips published with PRISMS-Fatigue (aluminium 7075-T6), the highest grains of
22 269 come out on its figures; cycled by morphoGen, the grains of four of its volumes have the
published indicators within a few per cent (rank correlation 0.998), except the highest of two
of them, 14 and 22 % low, probably because the crystal plasticity has no backstress that
saturates like the published one.
