# A guide to the physics

This page is for researchers in the mechanics and physics of materials who want to know
*what morphoGen computes, with which solver, and how to ask for it*, before reading the
[theory notes](theory.md) or the [API reference](api.md). It goes through every physical
problem of the homogenization module: linear properties (elastic, thermal, electrical,
dielectric, magnetic, diffusive), their weak and strong couplings, harmonic regimes and
waves (viscoelastic, electromagnetic, optical, acoustic), nonlinear behaviours along
loading paths (plasticity, viscoelasticity, hyperelasticity, damage), fracture, the flow
of a fluid through the pores and the acoustics of porous media, and the statistics of the
size of the representative volume element, which apply to all of them.

The scripts `examples/multiphysics.py` and `examples/acoustic_foam.py` are two complete
studies to run and change. The Python snippets below follow each other in one session and
run in seconds to a minute on a laptop (the first run of each solver compiles its kernels, once); they are run by the
tests of the project, so that they stay correct. The [tutorial](tutorial.md) follows one
study from end to end; the [user guide](guide.md) goes through each step, and the
[configuration reference](configuration.md) lists every option.

## 1. The chain of a computation

Every study follows the same four steps.

1. **A model** generates a microstructure: an explicit description (centres, radii, axes,
   germs) that can be saved and regenerated exactly (the [gallery](gallery.md) shows the
   models).
2. **A sample** discretizes it. There are four kinds, each with its solver:

   | Sample | Made by | Solver | Boundary conditions |
   |---|---|---|---|
   | voxel image (`VoxelImage`) | `micro.voxelize(shape=...)` | FFT-preconditioned conjugate gradients on trilinear voxels (CPU or GPU) | periodic |
   | conforming mesh (`TetMesh`) | `mg.mesh.conforming_mesh(micro, ...)` | finite elements: 4-node tetrahedra, or 10-node ones (`order=2`) with curved edges on the interfaces | kinematic uniform (`kubc`), static uniform (`subc`), `mixed`, `periodic`; `antipodal` on a ball (`mg.mesh.ball_mesh`) or a box ([spherical volume elements](rve.md#spherical-volume-elements)) |
   | level set on a grid (`LevelSetSample`) | `LevelSetSample.of(micro, shape)` | extended finite elements: a regular grid cut by the interfaces | periodic |
   | mesh of the plane (`TriMesh`) | `mg.mesh.plane_mesh(micro, ...)`: the columnar grains of seeds of the plane, the section of any structure | finite elements of the plane: 3- or 6-node triangles, generalized plane strain or plane strain; loading paths on its layer in space | `kubc`, `subc`, `periodic` (paths: `periodic`) |

3. **A problem** applies macroscopic loadings to the sample for one physics and gives an
   *apparent property*: `homogenize(sample, materials, properties=[...])`.
4. **Statistics** over realizations and sizes tell how far the apparent property of a
   finite volume is from the effective one, and the size of the representative volume
   element (RVE) for a wanted precision (§9).

Voxels are the fastest and need no mesh, but they draw interfaces as stairs; conforming
meshes follow the interfaces and take every boundary condition; the extended finite
elements follow the interfaces without a mesher (§8 compares them).

## 2. Conventions

* **Units**: none are imposed; use one consistent system. The examples of this page are in
  SI units (Pa, W/(m K), S/m, F/m, m²/s). The [library of materials](library.md) gives its
  materials in the units of a study (`library.material("epoxy", "GPa")`).
* **Tensors**: stresses and strains use the Voigt order `11 22 33 23 31 12`, the strains
  with engineering shears (`gamma_23 = 2 eps_23`); a stiffness is a 6 x 6 matrix in that
  order. Second-order tensors (conductivities, expansions) are 3 x 3.
* **Fluxes** follow the constitutive law of their physics: `q = -k grad T`,
  `j = -sigma grad V` (i.e. `j = sigma E`), `D = eps E`, `B = mu H`, `j = -D grad c`.
* **Phases** are the integers of the image; `materials` maps each phase to a `Material`.
  `VOID` (or `"void"` in a configuration) is a pore for every physics; a zero coefficient
  makes a phase inert for one physics only (an electrical insulator that still conducts
  heat).
* **Results** are named `"<property>.<boundary condition>"`, e.g.
  `"bulk_modulus.periodic"`, in Python and in the tables of results.

## 3. A sample

A Boolean model of spheres in a periodic cube, voxelized; the same realization serves
every section below.

```python
import numpy as np

import morphogen as mg
from morphogen.homogenization import VOID, Material, homogenize

model = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.2)
micro = model.generate(mg.Domain.cube(6.0, periodic=True), seed=1)
image = micro.voxelize(shape=16)  # 16³ voxels: phase 0 (matrix), phase 1 (spheres)
```

## 4. Linear properties

### Elasticity

The scalar properties are objects with a `value`; the tensors are mappings.

```python
matrix = Material(young=70e9, poisson=0.33)  # aluminium
sphere = Material(young=410e9, poisson=0.19)  # silicon carbide
out = homogenize(image, {0: matrix, 1: sphere}, properties=["bulk_modulus", "stiffness"])
bulk = out["bulk_modulus.periodic"].value  # Pa
stiffness = out["stiffness.periodic"]
print(stiffness["tensor"].shape, stiffness["E1"], stiffness["nu12"])  # (6, 6) and constants
```

Crystals take a stiffness matrix (`Material.cubic`, `Material.hexagonal`,
`Material.anisotropic`) that each grain of a polycrystal turns by its orientation.

### Transport of a scalar potential

Heat conduction, electrical conduction, dielectrics, magnetostatics and diffusion are the
same mathematical problem, `div(a grad u) = 0`; each has its coefficient in `Material`
and its properties:

| Physics | Potential, flux | Coefficient of `Material` | Properties |
|---|---|---|---|
| thermal | temperature, heat flux | `conductivity` | `conductivity`, `conductivity_tensor` |
| electrical | electric potential, current density | `electrical_conductivity` | `electrical_conductivity`, `electrical_conductivity_tensor` |
| dielectric | electric potential, electric displacement | `permittivity` | `permittivity`, `permittivity_tensor` |
| magnetic | magnetic potential, magnetic induction | `permeability` | `permeability`, `permeability_tensor` |
| diffusion | concentration, flux of matter | `diffusivity` | `diffusivity`, `diffusivity_tensor` |

A coefficient is one value or, in the axes of a crystal, three principal values or a
3 x 3 tensor.

```python
phases = {
    0: Material(
        conductivity=0.2, electrical_conductivity=1e-12, permittivity=3.0, diffusivity=1e-12
    ),
    1: Material(
        conductivity=30.0, electrical_conductivity=1e4, permittivity=10.0, diffusivity=0.0
    ),  # the spheres are impermeable
}
out = homogenize(
    image,
    phases,
    properties=["conductivity", "electrical_conductivity", "permittivity_tensor", "diffusivity"],
)
k = out["conductivity.periodic"].value
eps = out["permittivity_tensor.periodic"]["tensor"]  # 3 x 3
tortuosity = 1e-12 * (1 - image.data.mean()) / out["diffusivity.periodic"].value
```

The Wiener and Hashin–Shtrikman bounds of each property come with the results
(`morphogen.homogenization.bounds`).

Particles that conduct far better than what lies between them, in a matrix that hardly does —
graphene, nanotubes or carbon black in a polymer —, are another problem: each is at one
potential, and the conductivity is that of the network of their contacts and of the gaps that
the electrons tunnel through, far thinner than a voxel
(`morphogen.homogenization.particle_networks`; [theory notes](theory.md) §491).

#### Guaranteed bounds

The apparent conductivity of the voxels (`k` above) is the energy of the best trilinear
temperature: an upper bound of the effective conductivity of the voxel medium, as tight as
the grid and the convergence of the solver allow. `guaranteed_conductivity` pairs it with a
lower bound, the complementary energy of the best flux free of divergence (the curl of an
edge field of Nédélec, a flux of Raviart and Thomas in each voxel); both are integrated
exactly, so that `lower <= K* <= upper` in the order of Loewner on any grid and after any
number of iterations (`morphogen.homogenization.guaranteed`). With `factor=s` the bounds
are computed on voxels `s` times coarser, which take the smallest (the inner medium) and
the largest (the outer medium) conductivity of the phases present in them (`inner_outer`):
they then bound the finer medium, and for a model sampled at `s³` points per voxel its true
geometry, up to the features that slip between the points. `conductivity_bounds` takes an
array of conductivities, scalars or tensors.

```python
from morphogen.homogenization import guaranteed_conductivity

voxels = guaranteed_conductivity(image, phases)  # 0.33 <= K*_xx <= 0.42 = k: the voxels
geometry = guaranteed_conductivity(micro, phases, shape=32, factor=2)  # 64³ points: 0.29, 0.46
print(voxels.lower, voxels.upper, voxels.gap, geometry.gap)  # gap: (upper - lower) / upper
```

### Weak couplings: a field that strains the phases

A uniform field that strains each phase differently is an eigenstrain problem of the
elastic solvers: a change of temperature (`expansion`), the content of an absorbed
species such as moisture (`swelling`), the pressure of a fluid in the pores (the
poroelasticity of Biot).

```python
filled = {
    0: Material(young=3e9, poisson=0.35, expansion=60e-6, swelling=0.4),
    1: Material(young=70e9, poisson=0.22, expansion=5e-6),
}  # the glass stays dry
out = homogenize(image, filled, properties=["thermal_expansion", "swelling"])
alpha = out["thermal_expansion.periodic"]["tensor"]  # 3 x 3, per kelvin
beta = out["swelling.periodic"]["mean"]  # strain per unit moisture content

rock = {0: Material(young=20e9, poisson=0.2), 1: VOID}
porous = homogenize(image, rock, properties=["poroelastic"], fluid_bulk_modulus=2.2e9)[
    "poroelastic.periodic"
]
print(porous["biot_coefficient"], porous["biot_modulus"], porous["skempton_coefficient"])
```

`poroelastic` gives the drained stiffness `C_d`, the tensor `b` and the modulus `N` of
Biot (`Sigma = C_d : E - b p`, change of porosity `b : E + p / N`) for any solid, even
heterogeneous or crystalline, and with the bulk modulus of the fluid the undrained
stiffness and the tensor of Skempton. The transient diffusion of a species, oxidation and
ageing are in `morphogen.coupling`: `transient_diffusion` and `oxidation_field` run in the
voxels of an image (moisture or oxygen entering by its exposed faces, around the phases
that bar their way; the oxidation products of a polymer matrix between its fibres), and
`graded_materials` turns the field of an ageing tracer into graded phases for the
solvers above.

### Strong couplings: fields solved together

Where the constitutive law itself couples two physics, their fields are solved together
(voxel images): piezoelectric, piezomagnetic, magneto-electro-elastic, rigid
magnetoelectric and thermoelectric composites. The coupling coefficients of a phase are
its `coupling`; the property named after the coupling gives the tensors of the effective
law and the constants derived from them.

```python
import dataclasses

ceramic = dataclasses.replace(  # barium titanate poled along x3
    Material.hexagonal(166e9, 77e9, 78e9, 162e9, 43e9),
    permittivity=(11.2e-9, 11.2e-9, 12.6e-9),
    coupling={"piezoelectric": {"e31": -4.4, "e33": 18.6, "e15": 11.6}},
)
polymer = Material(young=4e9, poisson=0.35, permittivity=3.7e-11)
law = homogenize(image, {0: polymer, 1: ceramic}, properties=["piezoelectric"])[
    "piezoelectric.periodic"
]
print(law["piezoelectric"].shape, law["d33"], law["k_t"])  # e (3 x 6), C/N, coupling factor
```

A composite of a piezoelectric and a piezomagnetic phase is magnetoelectric although
neither phase is (`magnetoelectroelastic`: a product property); `thermoelectric` gives
the effective Seebeck coefficient, conductivities and figure of merit.

### Saturating magnetization and magnetoelasticity at finite strains

Soft magnetic phases (iron, carbonyl iron powders, ferrites) magnetize along the field
and saturate. The `magnetization` of a phase gives its law (`langevin`, `tanh`, `arctan`
or `frohlich`: reversible and isotropic, without hysteresis), its initial susceptibility
and its saturation magnetization (A/m); a phase with a `permeability` alone is linear,
and one with neither is not magnetic (the permeability of vacuum). On the tetrahedral
mesh of a periodic cell, `magnetization_curve` solves the nonlinear magnetostatics of the
cell at each applied mean field (theory notes §135): the mean induction, the
magnetization of the composite, its initial susceptibility, and its approach to the
volume mean of the saturations of its phases.

```python
from morphogen.homogenization.magnetics import magnetization_curve

silicone = Material(young=8.94e5, poisson=0.49, hyperelasticity={"model": "neo_hookean"})
iron = Material(
    young=2e11,
    poisson=0.29,
    magnetization={"susceptibility": 50.0, "saturation": 1.6e6, "law": "langevin"},
)
cell = mg.Domain.cube(3.0, periodic=True)  # one sphere of radius 1: 15.5 % of iron
one = mg.models.SphereChains(radius=1.0, chains=1, gap=1.0, min_gap=0.0).generate(cell, seed=1)
cell_mesh = mg.mesh.conforming_mesh(
    one, size=3.0, min_size=0.6, hausdorff=0.2, order=2, periodic=True
)
curve = magnetization_curve(cell_mesh, {0: silicone, 1: iron}, [[0, 0, 1e5], [0, 0, 1e6]])
print(curve.susceptibility(), curve.magnetizations[:, 2])  # chi0, M along z (A/m)
```

In a soft matrix the magnetized particles pull on each other and deform the cell at
finite strains: `morphogen.homogenization.magnetoelastic` solves the displacement and the
magnetic potential together, the energy of a point that of its strains less the
coenergy of its field where it has gone (theory notes §136). The cell takes a mean
deformation gradient and a mean Lagrangian field, each of their components prescribed or
left free (NaN: its stress or its induction prescribed instead, zero by default), and
`magnetoelastic_response` gives at each step the mean nominal stress and induction and
the derivatives of the effective energy: the stiffness at a fixed field, the
magnetoelastic coupling and the permeability. Two specimens make a response a property
of the material, the field outside them taken into account: the strains of a free long
rod along the field, or of a thin film across it (`magnetostriction`), and the shear
modulus of the film bonded between the plates of a rheometer, the field across them,
whose relative change in the field is the magnetorheological effect
(`field_stiffening`; `test="tension"` for the rod stretched along the field).

```python
from morphogen.homogenization.magnetoelastic import (
    field_stiffening,
    magnetoelastic_response,
    magnetostriction,
)

magnetic = {0: silicone, 1: iron}
rod = magnetostriction(cell_mesh, magnetic, [2e5, 4e5])  # applied fields along z (A/m)
print(rod.stretches[:, 2] - 1.0)  # the free rod shortens along the field
shear = field_stiffening(cell_mesh, magnetic, [4e5])  # a rheometer, the field across it
print(shear.natural, shear.relative)  # G without a field (Pa), its relative change
held = magnetoelastic_response(
    cell_mesh, magnetic, [[0.0, 0.0, np.nan, 0.0, 0.0, 0.0]], [[0.0, 0.0, 4e5]]
)  # held across the field, free along it (its nominal stress P33 zero), the field prescribed
print(held.stretches[0], held.cauchy[0])  # and the stresses that hold it (Pa)
print(held.stiffness[0].shape, held.coupling[0].shape, held.permeability[0].shape)
```

The phases are isotropic: elastic (the neo-Hookean energy of their moduli), hyperelastic,
or viscoelastic, relaxed (the field applied slowly); a pore is meshed as a very soft
phase. A rod of the silicone alone does not deform: the stresses of the field are then
those of Maxwell, balanced by the field outside. The tangent of the cell is factorized at
each Newton iteration, so that the cost grows quickly with the mesh
([performance](performance.md)); the elements must resolve the gaps between particles
that nearly touch, where the forces concentrate. The [tutorial on magnetorheological
elastomers](tutorial_mre.md) compares chains of iron spheres with a cubic lattice and
adds a viscoelastic silicone.

### Magnetic domains: micromagnetics

Below the scale of its grains, a ferromagnet is not uniformly magnetized: domains of
different directions, separated by walls, lower the energy of its demagnetizing field,
and they move, turn and nucleate as the applied field changes — its hysteresis. On the
voxels of a periodic cell, `morphogen.homogenization.micromagnetics` minimizes the
micromagnetic energy of each `Ferromagnet` phase (its saturation magnetization, exchange
stiffness and uniaxial or cubic anisotropy, along the orientation of each grain): the
exchange between neighbouring voxels (a share of it between two grains), the anisotropy,
the applied field and the demagnetizing field of the magnetization by FFT, its mean that
of the shape of the specimen (theory notes §138). `hysteresis` relaxes the domains at
each field of a loop from those of the field before: the loop, its coercive field, its
remanence and the domains along it; `Micromagnet.llg` follows their precession and their
damping in time (the Landau-Lifshitz-Gilbert equation), and at a `temperature` their
thermal fluctuations (Brown's stochastic equation: superparamagnetism, the thermally
activated reversal of small particles).

```python
from morphogen.homogenization.micromagnetics import Ferromagnet, hysteresis, loop_fields

ndfeb = Ferromagnet(saturation=1.28e6, exchange=7.7e-12, anisotropy=4.3e6)  # SI units
grains = mg.models.Voronoi(n_cells=30, crystal_orientations=True).generate(
    mg.Domain.cube(32e-9, periodic=True), seed=5
)  # thirty grains of 10 nm, their easy axes at random
magnet, labels = grains.voxelize(shape=16), grains.labels(shape=16).data  # voxels of 2 nm
loops = {}
for coupling in (0.0, 1.0):  # the grains decoupled (a nonmagnetic boundary), then coupled
    loops[coupling] = hysteresis(
        magnet,
        {1: ndfeb},
        loop_fields(6e6, 12),  # from 6 MA/m to -6 MA/m along z, and back
        grains=labels,
        orientations=grains.orientations,
        coupling=coupling,
    )
    loop = loops[coupling]
    print(coupling, loop.coercivity / ndfeb.anisotropy_field, loop.remanence)
```

Decoupled, the grains reverse one by one as the particles of Stoner and Wohlfarth: a
remanence of half the saturation (0.52) and a coercive field of 0.41 `H_K` (0.48 for
infinitely many independent grains). Coupled by their exchange, they turn together near
the remanence, which rises to 0.67, and reverse at a tenth of `H_K`, nucleated at their
boundaries: the remanence enhancement of nanocrystalline magnets (Kneller & Hawig 1991).
The voxels must be finer than the exchange length `sqrt(2A / μ0 Ms²)` and the width of
the walls `sqrt(A / K1)`: cells of tens of nanometres, a few grains of a hard magnet or
the particles of a soft one. The tool *Magnetic domains* of the interface (tab Physics)
draws the loop and the domains along it; the [tutorial on magnetic
domains](tutorial_domains.md) draws the flux-closure domains of a soft platelet, these
two loops and a reversal in time.

In a configuration, the property `hysteresis` computes the loop of every realization on
its voxels (`method: fft`): the phases whose material has a `ferromagnet` (`{saturation,
exchange, anisotropy, law}`, SI units) along the crystal axes of the grains, the options
of the loop in `homogenization.micromagnetics` (its `amplitude` and `steps`, or its
`fields`; the `coupling` of the grains, the `demagnetizing` shape of the specimen, and
`length_unit`, the metres of a unit of length of the domain). The run records the
coercive field and the remanence, writes the loop (`.csv`) and, with `fields: true`, the
domains at each step (`.vti`); an RVE study takes `hysteresis.coercivity` and
`hysteresis.remanence` as any other result. The coercive field, set by the weakest place
where the reversal nucleates, scatters from one realization to another much more than
the remanence: thirty grains in the same cell give 0.11 and 0.26 `H_K` in two
realizations, a remanence of 0.67 in both. The template `homogenization_magnet` is this
magnet.

### Couplings in time: heat, a species and the strains they cause

Where the stimulus takes time to reach the phases, the fields are followed in the volume
of the sample, three-dimensional fields at each output time:
`morphogen.coupling.thermochemoelastic` solves together the temperature (Fourier's law, a
volumetric heat capacity, the heat that a reaction releases), the activity of a species
(its diffusion, its solubility in each phase, a first-order consumption, its drift by
the gradient of the hydrostatic stress when it has a partial molar volume) and the
displacement, in quasi-static equilibrium under the thermal and chemical expansions.
The diffusivity and the rate of the reaction follow Arrhenius' law; fields coupled both
ways (a reaction that heats, a species that the stress draws and that swells) are solved
to a fixed point at each step. It runs on voxel images (finite volumes and trilinear
hexahedra; the periodic axes free to expand, or held) and on meshes of linear
tetrahedra, by implicit Euler or TR-BDF2 steps.

```python
from morphogen.coupling import ThermoChemoMaterial, thermochemoelastic

# moisture enters the cell by its faces x- and x+ (lengths in mm, times in s, stresses in Pa)
humid = {
    0: ThermoChemoMaterial(young=3e9, poisson=0.35, diffusivity=1e-6, swelling=3e-3),
    1: ThermoChemoMaterial(young=70e9, poisson=0.22),  # the glass stays dry
}
wet = thermochemoelastic(image, humid, [1e5, 1e6, 1e7], activity={"x-": 1.0, "x+": 1.0})
print(wet.history["uptake"], wet.mean_strain[:, 1])  # the uptake; the cell swells along y
print(wet.von_mises[-1].max())  # the stresses where the resin swells around the glass
wet.write_xdmf("wet.xdmf")  # the fields at each time, for ParaView
```

The faces are held at a temperature or an activity (`temperature=`, `activity=`: a value
or a function of time) or left insulated; `supports` clamp faces or make them planes of
symmetry (`{"x-": "clamped"}`), the rigid motions that remain being removed without
reaction; `points` follows displacements in the history, and `curvature` gives that of a
strip. The coefficients of a phase are those of its `ThermoChemoMaterial` (or of a
`Material`, with `ThermoChemoMaterial.from_material`). Where the expansion of the phases
should give a structure a shape, at equilibrium or along time, their layout is designed
by the inverse problem of [](design.md) (`morphogen.optimization.MorphingOptimization`).

## 5. Dynamics, flow and sound

### Harmonic regimes

Under a harmonic excitation, dissipative phases have complex laws, and the composite a
complex effective tensor at each frequency, as long as the wavelengths are much longer
than the microstructure: storage and loss moduli of viscoelastic phases
(`dynamic_stiffness`), conductivity and permittivity of leaky dielectrics
(`complex_conductivity`: the interfacial polarization of Maxwell and Wagner), and the
effective refractive index of optical media (`refractive_index`).

```python
resin = Material(
    young=3e9,
    poisson=0.35,
    viscoelasticity={
        "shear": [[0.5, 1e-2], [0.3, 1.0]],  # Prony series: (relative modulus, time)
        "bulk": [[0.2, 0.1]],
    },
)
glass = Material(young=70e9, poisson=0.22)
dma = homogenize(
    image, {0: resin, 1: glass}, properties=["dynamic_stiffness"], frequencies=[0.1, 10.0, 1000.0]
)["dynamic_stiffness.periodic"]
print(dma["shear_storage_2"], dma["shear_loss_2"], dma["shear_tan_delta_2"])  # at 10 rad/s

optics = {0: Material(refractive_index=1.5), 1: Material(refractive_index=(2.4, 0.05))}
index = homogenize(image, optics, properties=["refractive_index"], wavelengths=[0.6])[
    "refractive_index.periodic"
]
print(index["index_1"], index["extinction_1"])  # n and k of the composite
```

The complex moduli at frequencies that span the relaxation of the phases (two or three
per decade) give the composite its relaxation in time: `effective_viscoelasticity`
fits Prony series to the bulk and shear moduli of the isotropic part of its complex
stiffness (nonnegative weights: a relaxation spectrum, thermodynamically admissible) and
returns the viscoelastic `Material` of the composite, for the loading paths of the
structures made of it; `prony_series` fits any one component, of an anisotropic
composite or of measured moduli (theory notes §62).

```python
from morphogen.homogenization.harmonic import dynamic_stiffness, effective_viscoelasticity

spectrum = dynamic_stiffness(image, {0: resin, 1: glass}, np.logspace(-3, 3, 13))
composite = effective_viscoelasticity(spectrum)  # its instantaneous moduli, its relaxation
print(composite.viscoelasticity, composite.fit["shear"].error)  # the terms, the misfit
```

### Attenuation of waves

The complex stiffness of a cell and its mean density make a homogeneous viscoelastic
medium, whose plane waves along a direction come from the Christoffel tensor of the
complex stiffness: their phase velocity, their attenuation `α` (nepers per unit length:
the amplitude decays as `exp(-α x)`), their inverse quality factor `1/Q` and their loss
per wavelength (about `π/Q`). `wave_attenuation` computes them on a voxel image or on the
mesh of a periodic cell (the materials need a density), along the axes or any
directions, with the P and S waves of the isotropic part of the stiffness; in a
configuration, `properties: [wave_attenuation]` with its `frequencies` gives their
entries (`wave_attenuation.p_attenuation_1`, `.s_inverse_quality_2` ...) to the tables
and to the statistics of RVE studies.

The homogenized medium does not scatter: its attenuation is that of the dissipation
alone, for wavelengths much longer than the cell. `bloch_attenuation` computes the damped
Bloch waves of the mesh of a periodic cell along an axis by wave finite elements: the
complex wavenumbers of the waves that decay along it, the dissipation and the scattering
together. They tend to the homogenized waves at long wavelengths and part from them as
`(kL)²`; in the band gap of an elastic laminate they attenuate without dissipating.
`laminate_bloch` gives the exact waves across a laminate (Rytov's transfer matrices).

```python
from morphogen.homogenization import bloch_attenuation, wave_attenuation
from morphogen.homogenization.bloch import voxel_tet_mesh

relaxation = {"shear": [[0.3, 1e-7], [0.3, 1e-6], [0.2, 1e-5]], "bulk": [[0.2, 1e-6]]}
resin = Material(young=3e9, poisson=0.35, density=1200.0, viscoelasticity=relaxation)
glass = Material(young=70e9, poisson=0.22, density=2500.0)
omega = np.logspace(4, 8, 9)  # rad/s
waves = wave_attenuation(image, {0: resin, 1: glass}, omega)  # along x, y, z
print(waves.phase_velocity[:, 0], waves.attenuation[:, 0])  # P, S1, S2 along x
print(waves.inverse_quality[:, 0], waves.loss_per_wavelength[:, 0])

cell = voxel_tet_mesh(image)  # a mesh whose opposite faces match
bloch = bloch_attenuation(cell, {0: resin, 1: glass}, omega[:3], axis=0)
print(bloch.of("P")["attenuation"], bloch.of("S")["velocity"])  # scattering included
```

### Waves in periodic media

When the wavelength is comparable to the period, the waves are those of Bloch:
`band_structure` gives the dispersion and the band gaps of the elastic waves of a
periodic cell, and of the waves named by `waves`: `"acoustic"` (the pressure of a
fluid), `"electromagnetic"` (light in a three-dimensional crystal: the vector waves of
Maxwell's equations, by plane waves on the voxels of an image) and, in the plane of a
medium invariant along an axis (a cell one voxel thick), `"shear"` (antiplane shear) and
the two polarizations `"tm"` and `"te"` of light (photonic crystals of rods or holes).

```python
from morphogen.homogenization import band_structure

n = 12
x = (np.arange(n) + 0.5) / n - 0.5
rods = (x[:, None] ** 2 + x[None, :] ** 2 < 0.2**2).astype(np.uint8)[:, :, None]
crystal = mg.VoxelImage(rods, 1.0 / n, periodic=True)  # one voxel thick: a planar cell
air, alumina = Material(permittivity=1.0), Material(permittivity=8.9)
bands = band_structure(
    crystal, {0: air, 1: alumina}, ("G", "X", "M", "G"), bands=3, points=4, waves="tm"
)
gaps = [(low / (2 * np.pi), high / (2 * np.pi)) for _, low, high in bands.gaps()]
print(gaps)  # about (0.32, 0.44) in units of c / a: the gap of Joannopoulos et al.
```

`long_wavelength_speeds` gives the speeds of the homogenized medium (Wood's law for the
sound of mixtures); `scalar_band_structure` takes the coefficients of
`div(a grad u) + omega² b u = 0` directly, for fluids and rigid scatterers.

A plate periodic in its plane, its faces free, guides its waves along its plane only:
`plate_band_structure` gives the Bloch waves of its cell through its whole thickness,
periodic along x and y (the band gaps of phononic plates: holes, inclusions, the resonances
of pillars), `laminate_waves` the exact guided waves of a laminate, and
`plates.plate_waves` the waves of the homogenized plate, their limit at long wavelengths
(the [tutorial of plates](tutorial_plates.md), §10).

A sample has a few cells, and a wave that decays in a band gap still crosses them in part.
`row_scattering` gives the shares of the power of a wave that a row of cells between two uniform
media reflects, transmits and dissipates; `row_transmissibility` the motion of the end of a row
shaken at its base, in decibels ([theory notes](theory.md), §399). The cells may differ, their
number costs nothing, and `free="yz"` makes the row a beam:

```python
from morphogen.homogenization import row_scattering, row_transmissibility

laminate = mg.VoxelImage(np.repeat([0, 0, 1, 1, 1, 1, 0, 0], 1)[:, None, None].astype(np.uint8),
                         1.0 / 8, periodic=True)  # fmt: skip
polymer = Material(young=3.0, poisson=0.35, density=1.2)
steel = Material(young=200.0, poisson=0.3, density=7.8)
omega = np.linspace(0.5, 4.0, 8)
wave = row_scattering(laminate, {0: polymer, 1: steel}, omega, count=6, loss_factors={0: 0.02})
print(wave.reflected, wave.transmitted, wave.dissipated.sum(axis=1))  # they sum to 1
base = row_transmissibility(laminate, {0: polymer, 1: steel}, omega, count=6)
print(base.decibels, base.attenuated(20))  # where the end moves 20 dB less than the base
```

Heavy cores in a soft coat, held in a stiff matrix, open a gap at wavelengths much longer than the
cell: they resonate, and above the resonance the density of the homogenized medium is negative.
`dynamic_density` gives this density, the resonances and the gaps from the inclusions alone, in a
small part of the time of the Bloch bands ([theory notes](theory.md), §400):

```python
from morphogen.homogenization import dynamic_density

r = np.hypot(x[:, None], x[None, :])
coated = np.select([r < 0.26, r < 0.39], [2, 1], 0).astype(np.uint8)[:, :, None]
epoxy = Material(young=4.35e9, poisson=0.368, density=1180.0)
silicone = Material(young=1.18e5, poisson=0.469, density=1300.0)
lead = Material(young=4.08e10, poisson=0.37, density=11600.0)
cell = mg.VoxelImage(coated, 0.0155 / n, periodic=True)  # a period of 15.5 mm
heavy = dynamic_density(cell, {0: epoxy, 1: silicone, 2: lead}, matrix=0, order=2)
resonant = [(low / (2 * np.pi), high / (2 * np.pi)) for low, high in heavy.gaps("P")]
print(resonant)  # Hz: from the resonance to the zero of the density
```

Piezoelectric patches wired to a circuit take power out of a wave. `patched_beam` meshes a beam with
patches and gives its `Electrodes`, which tell the sides of the ceramics that are live and grounded
(on a cell of your own, write them: `Electrodes(live=[(1, "+z")], ground=[(1, "-z")])`). `Shunt` is
the circuit, and the share of the load resistances is `harvested` ([theory notes](theory.md), §401).
Tune the inductance with the capacitance of the patch between held ends: held still, it has a smaller
one.

```python
from morphogen.homogenization import (
    Shunt,
    patch_capacitance,
    patched_beam,
    piezoelectric_ceramic,
    tuned_inductance,
)

# metres: cells of 60 mm, 2 mm thick, patches of 25 x 0.3 mm on one face
beam, patch = patched_beam(0.06, 2e-3, 0.025, 0.3e-3, width=5e-3, both=False)
metal = Material(young=70e9, poisson=0.33, density=2700.0)
phases = {0: metal, 1: piezoelectric_ceramic("PZT-5H")}
omega = 2 * np.pi * np.linspace(2000.0, 4000.0, 9)
farads = patch_capacitance(beam, phases, patch, free="yz", held="ends")[0]
shunt = Shunt(resistance=2e4, inductance=tuned_inductance(farads, 2 * np.pi * 3000.0))
row = row_scattering(
    beam,
    phases,
    omega,
    count=6,
    incident=(0, 0, 1),
    free="yz",
    electrodes=patch,
    shunts=shunt,
)
print(row.harvested.sum(axis=1), np.abs(row.balance - 1).max())
```

A load moves the band gaps of a soft cell, and may buckle it. `loaded_band_structure` gives the
waves about the states of a loading path in finite strains, their stiffness the consistent tangent
of each state ([theory notes](theory.md), §398): `gaps()` the band gaps at each state,
`instability()` the first time and wave vector at which a wave loses its frequency, `plot()` the
gaps against the load. `waves="plane"` keeps the waves polarized in the plane of a planar cell.
Here a sheet of rubber with a square array of holes, compressed along y:

```python
from morphogen.homogenization import VOID, loaded_band_structure

rubber = Material(young=2.8, poisson=0.4, density=1.0, hyperelasticity={"model": "neo_hookean"})
holes = (x[:, None] ** 2 + x[None, :] ** 2 > 0.4**2).astype(np.uint8)[:, :, None]
sheet = mg.VoxelImage(holes, 1.0 / n, periodic=True)
loading = "t=0,1 n=8 E22=0,-0.08 E33=0 E12=0 E23=0 E31=0"  # free of stress along x
pressed = loaded_band_structure(
    sheet, {0: VOID, 1: rubber}, loading, ("G", "X", "M", "G"), waves="plane", points=3, bands=6
)
buckling = pressed.instability()
print(buckling)  # the wave vector (pi, pi): the pattern doubles the period along x and y
print(pressed.stable)  # the last state lies beyond the buckling: its gaps are not observed
print([(g["time"], g["low"], g["high"]) for g in pressed.gaps()])
```

`loaded_cell` gives the cell at such a state to `row_transmissibility` and `bloch_attenuation`, for a
finite number of cells under load ([theory notes](theory.md), §414):

```python
from morphogen.homogenization import loaded_cell

before, after = loaded_cell(
    sheet, {0: VOID, 1: rubber}, "t=0,1 n=4 E22=0,-0.04 E33=0 E12=0 E23=0 E31=0", at=[0, 1]
)
omega = np.linspace(0.5, 5.0, 10)
for state in (before, after):  # the materials are those of the state
    shaken = row_transmissibility(state, None, omega, count=6, loss_factors={1: 0.02})
    print(state.time, shaken.decibels.round(1))
```

In three dimensions light is a vector wave. Dielectric spheres on the diamond lattice
open a complete band gap, the first photonic crystal with one (Ho, Chan and Soukoulis):

```python
grid = (np.arange(48) + 0.5) / 48
position = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1)
sites = [(0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)]  # face-centred cubic
spheres = np.zeros((48, 48, 48), bool)
for site in sites:
    for shift in (0.125, -0.125):  # the two atoms of the diamond lattice
        d = position - (np.array(site) + shift)
        d -= np.rint(d)
        spheres |= (d**2).sum(axis=-1) < 0.25**2
diamond = mg.VoxelImage(spheres.astype(np.uint8), 1.0 / 48, periodic=True)
silicon = Material(permittivity=11.56)
light = band_structure(
    diamond, {0: air, 1: silicon}, bands=10, points=2, waves="electromagnetic", coarsen=4
)
print([(n, low / (2 * np.pi), high / (2 * np.pi)) for n, low, high in light.gaps()])
# one gap, above the band 8 of the cubic cell: about 0.40 to 0.44 c / a
```

The plane waves are those of a grid `coarsen` times coarser than the voxels (here 12³
for 48³ voxels), whose cells cut by an interface take an averaged permittivity tensor:
voxelize three or four times finer than the plane waves you can afford. The phases may
be anisotropic (a permittivity tensor) or magnetic (a permeability), and the same waves
are found in a crystal of rods for wave vectors that leave its plane.

### Flow through the pores, and the sound absorbed by a porous layer

A fluid that creeps through the pores obeys Darcy's law, `<v> = -(k / eta) grad p`:
`hydraulic_permeability` solves the Stokes flow in the pores (the void phases) by the
lattice Boltzmann method and gives the permeability tensor `k`, a squared length that
does not depend on the fluid; a structure that does not vary along `z`, meshed in its plane
(`mesh.plane: true`, the pores meshed with the solid), has it by the finite elements of
Taylor and Hood on its triangles, curved along its walls (`homogenization.plane_flow`), and
any structure meshed in space by the same elements on its tetrahedra (`method: fe`,
`homogenization.mesh_flow`). `acoustic` adds the other parameters of the equivalent
fluid of a rigid porous frame (tortuosity, viscous and thermal characteristic lengths,
thermal permeability), from which the model of Johnson, Champoux, Allard and Lafarge
gives the sound absorption of a layer. Here a bed of fibres, sound across them:

```python
from morphogen.homogenization import absorption
from morphogen.homogenization.acoustics import along_axis

n = 24
x = (np.arange(n) + 0.5) / n - 0.5
fibres = (x[:, None] ** 2 + x[None, :] ** 2 < 0.05 / np.pi).astype(np.uint8)[:, :, None]
mat = mg.VoxelImage(fibres, 4e-6, periodic=True)  # voxels of 4 µm: fibres of 24 µm, 5 %
sound = homogenize(mat, {0: VOID, 1: glass}, properties=["acoustic"])["acoustic.periodic"]
print(sound["permeability1"], sound["tortuosity1"], sound["viscous_length1"])  # m², -, m
layer = absorption([500.0, 1000.0, 2000.0, 4000.0], 0.04, **along_axis(sound, 0))
print(layer["absorption"])  # of 4 cm of the mat on a rigid wall, at normal incidence
room = absorption(
    [500.0, 1000.0, 2000.0, 4000.0],
    0.04,
    incidence="diffuse",  # every angle (or an angle in radians); the wave is refracted
    transverse=along_axis(sound, 2),  # the frame along the layer: that of the fibres
    **along_axis(sound, 0),
)
print(room["absorption"])  # in a diffuse field
```

The lengths are in the unit of the voxels: an image in metres gives SI values, as here.

These flows creep. Faster, inertia adds a drag and the apparent permeability falls: the
weak inertia, then Forchheimer's law `grad p = (eta / k) U + rho beta U^2`, which
`morphogen openfoam forchheimer` gives by the periodic flows of OpenFOAM at finite
Reynolds numbers ([Other codes](interop.md#openfoam), [theory notes](theory.md) §139).

### In time: loading paths

A loading path prescribes macroscopic strains or stresses in time; the components that
are not given are free (zero stress). The result holds the curves.

```python
path = {
    "times": [0.0, 0.01, 1.0],
    "increments": [4, 8],
    "strain": {"11": [0.0, 0.01, 0.01]},
}  # stretch along x, then hold
relax = homogenize(image, {0: resin, 1: glass}, properties=[], paths={"relax": path})[
    "relax.periodic"
]
print(relax.times, relax.stress[:, 0])  # the stress relaxes while the strain is held
```

## 6. Nonlinear behaviours

A behaviour is a field of `Material`; a material that has one follows it along loading
paths, with the elastic constants of the material as its (initial) elasticity.

| Field of `Material` | Behaviour |
|---|---|
| `plasticity` | von Mises or Hill elasto-(visco)plasticity, isotropic and kinematic hardening |
| `crystal_plasticity` | slip on the systems of a cubic or hexagonal lattice (polycrystals); `twins` that shear in one sense until the crystal has twinned, and back when the stress is reversed (at a share of their resistance); lattices that become those of their twins (`twin_reorientation`: point by point, or grain by grain); `cleavage` planes that open and soften (a crack band of one element, or a damage band of a given width: `regularization`, their microdamage), close under pressure and rub, and that the slip weakens (`coupling`) |
| `porous_plasticity` | Gurson–Tvergaard–Needleman, Rousselier: ductile damage by void growth |
| `viscoelasticity` | generalized Maxwell model (Prony series), WLF or Arrhenius shifts |
| `hyperelasticity` | neo-Hookean, Mooney–Rivlin and the polynomial of Rivlin, Yeoh, Arruda–Boyce and the eight chains, Gent, van der Waals, Fung, Ogden, the fibres of Holzapfel–Gasser–Ogden, the compressible foams of Blatz–Ko and Ogden–Hill, the softening of Mullins (finite strains); fitted to tests by `fit_hyperelasticity` |
| `damage` | isotropic damage of quasi-brittle solids, with a fracture energy and the stiffness of cracks that close (`split: spectral`); Mazars' damage of concrete (`law: mazars`); beside a `plasticity`, the damage of its effective stress: Lemaitre's ductile damage (`law: lemaitre`) or the creep damage of Kachanov and Rabotnov (`law: kachanov`) |
| `mfront`, `learned` | an MFront behaviour, a law learned from data |

All of them run at a material point (`simulate_point`), by finite elements, on voxels
(CPU and GPU), on level sets and in the bulk of the crack solvers; the
small- or finite-strain kinematics is an option of the path
(`nonlinear={"kinematics": "finite"}`).

```python
brittle = Material(
    young=30e9,
    poisson=0.2,
    damage={
        "strength": 3e6,  # tensile strength (Pa)
        "fracture_energy": 100.0,  # J/m², dissipated by a band one voxel wide
        "length": 6.0 / 16,  # the size of the voxels
        "viscosity": 0.2,  # delays the damage: keeps the softening problem well posed
    },
)
pull = {"times": [0.0, 1.0], "increments": 8, "strain": {"11": [0.0, 2.4e-4]}}
curve = homogenize(image, {0: brittle, 1: glass}, properties=[], paths={"pull": pull})[
    "pull.periodic"
]
print(curve.strength(), curve.work(), curve.plastic[-1])  # peak stress, work, mean damage
```

`strength()` is the largest stress of the loading and `work()` the work done per unit
volume: the two quantities of a softening response that the RVE statistics take (§9).

### Finite strains

With `nonlinear={"kinematics": "finite"}` (`kinematics="finite"` at a material point) a
path prescribes components of the displacement gradient and gives the nominal stress
(the first Piola–Kirchhoff stress); the result also holds the true stress (`cauchy`) and
the logarithmic strain (`log_strain`). The hyperelastic energies are written for these
kinematics; the elastic phases then follow the energy of Hencky, and plasticity runs in
the space of the logarithmic strain ([theory notes](theory.md), §33). A rubber alone,
then filled with the spheres of the sample, stretched by half its length:

```python
from morphogen.homogenization import simulate_point

rubber = Material(
    hyperelasticity={"model": "yeoh", "c10": 0.25e6, "c20": -0.02e6, "c30": 0.01e6, "bulk": 5e6}
)  # Pa: a shear modulus of 0.5 MPa at small strains
filler = Material(young=100e6, poisson=0.3)
stretch = {"times": [0.0, 1.0], "increments": 5, "strain": {"11": [0.0, 0.5]}}
alone = simulate_point(rubber, stretch, kinematics="finite")
print(alone.stress[-1, 0], alone.cauchy[-1, 0], alone.log_strain[-1, 0])  # nominal, true, ln 1.5
reinforced = homogenize(
    micro.voxelize(shape=12),
    {0: rubber, 1: filler},
    properties=[],
    paths={"stretch": stretch},
    nonlinear={"kinematics": "finite"},
)["stretch.periodic"]
print(reinforced.stress[-1, 0] / alone.stress[-1, 0])  # about 2: the spheres stiffen the rubber
```

On a mesh, a nearly incompressible rubber (a Poisson's ratio of 0.49 or more) takes
`integration="bbar"`: the volume change of each 10-node tetrahedron as its mean (`F`-bar),
without which the elements lock ([theory notes](theory.md), §77); the voxels do so by
default. Give a rubber that fills closed pores its own bulk modulus, 1 to 2 GPa: its pressure
follows from it (§433). The rubber above has 5 MPa, for a short example, and the run warns of it.

`fit_hyperelasticity` fits the energies to tension, compression and shear tests; the
tutorial [a rubber, from its tests to its tearing](tutorial_rubber.md) goes from such
tests to the softening of Mullins and to a filled rubber.

## 7. Fracture

| Method | Module | Use |
|---|---|---|
| stress intensity factors, crack growth (conforming meshes and XFEM cracks) | `morphogen.fracture` (`lefm`, `mixed`, `bulk`) | a crack in a structure or a cell, linear or inelastic bulk |
| cracks of any surface and front | `morphogen.fracture.surface` | elliptical, inclined, surface cracks: `K_I`, `K_II`, `K_III` along a curved front, each point of which advances and kinks on its own |
| cohesive zones | `morphogen.fracture.cohesive` | interfaces and prescribed crack paths |
| high-cycle fatigue | `morphogen.homogenization.fatigue` (`path_fatigue`; `homogenization.fatigue`) | where an elastic cell would start to crack under a cyclic loading, and its factor of safety: Crossland, Sines, Dang Van, Findley, Matake on the stresses of a cycle |
| interfaces that debond along loading paths | `morphogen.fracture.periodic` (`CohesiveCell`; `nonlinear: {interfaces: ...}`) | particles, fibres or grains that come apart in a periodic cell: the composite softens in tension and its lips carry compression again, with friction |
| ductile fracture | `Material(porous_plasticity=...)` | void growth and coalescence along loading paths |
| damage with a fracture energy | `Material(damage=...)` | diffuse cracking of quasi-brittle phases; concrete in tension and compression (`law: mazars`) |
| damage coupled to plasticity | `Material(plasticity=..., damage={"law": "lemaitre", ...})` | ductile damage and low-cycle fatigue of metals by the plastic strain; creep to rupture (`law: kachanov`) |
| contact, self-contact and friction | `morphogen.contact` | lips, pores and struts that close and rub; a sample between platens or under an indenter (`compression`, `indentation`); the walls of the pores of a periodic cell (`nonlinear={"contact": ...}`) |
| phase field | `homogenize(..., fracture=...)` | cracks that nucleate, branch and merge in a microstructure; with `nonlinear={"kinematics": "finite"}`, in rubbers and soft solids that stretch much before they break |
| effective crack energy | `morphogen.fracture.crack_energy` (`CrackEnergyProblem`; the property `crack_energy`) | the toughness of a composite in each direction, from those of its phases and interfaces: the least energy of a crack through a periodic cell, with bounds ([Fracture](fracture.md#effective-crack-energy)) |
| crack front in a plane | `morphogen.fracture.front`, `front_size`, `front_bridges` (`CrackFrontProblem`, `toughness_size`, `BridgedFrontProblem`; the property `crack_front`) | what a load must supply to drive a crack through a joint, an interface or a layer whose tough places hold its front, or stay behind it as bridges; its jumps; the size of the specimens that measure it ([Fracture](fracture.md#a-crack-front-held-by-tough-places)) |
| onset of a crack | `morphogen.fracture.onset`, `onset_body`, `onset_search` (`notch_onset`, `hole_path`, `body_path`, `CrackOnsetProblem`; the property `crack_onset`) | the load at which a brittle body cracks from a notch, a hole or a pore, by its strength and its toughness together, and its size effect ([Fracture](fracture.md#the-onset-of-a-crack-at-a-notch-a-hole-or-a-pore)) |

The cohesive zones and the cracks of conforming meshes take 10-node tetrahedra too:
`insert_interfaces` opens such a mesh with interface elements of six nodes a side (on
its curved faces, if its nodes lie on the interfaces of the phases), and
`conforming_work(..., order=2)` puts the mid-edge nodes of the crack front at the quarter
of their edges, where the fields vary as the square root of the distance to it (three
times fewer elements across a bending arm, a quarter of the error on the energy release
rate: [theory notes](theory.md), §46 and §47).

The phase-field method needs only the toughness `G_c` of the phases that break and a
length `l`, resolved by at least two voxels. It runs on the volume of an image as on a
section; here a planar section of the sample (thirty times fewer voxels than its
volume) is pulled until it breaks:

```python
section = micro.voxelize(shape=24).layer(axis=2)  # the middle layer normal to z
fracture = {"toughness": {0: 100.0}, "length": 0.5, "model": "AT1"}  # the spheres do not break
pull = {"times": [0.0, 1.0], "increments": 12, "strain": {"11": [0.0, 1.2e-4]}}
broken = homogenize(
    section,
    {0: Material(young=30e9, poisson=0.2), 1: glass},
    properties=[],
    paths={"pull": pull},
    fracture=fracture,
)["pull.periodic"]
print(broken.strength(), broken.fracture_energy[-1])  # Pa, J/m³ spent in the cracks
```

In a configuration, `voxels: {shape: 24, section: z}` studies the same section. In
finite strains the energy that breaks is that of the behaviour at the stretches reached
(`split: volumetric` spares the hydrostatic compression). `phase_field_fracture`, the
function behind `fracture=`, also takes a crack to start from. A notched strip of the
rubber of §6, stretched across its crack with its length held (the pure shear test),
tears when the energy of the strip far from the crack, times its height, reaches the
toughness (Rivlin and Thomas 1953): at a stretch of 1.5 here.

```python
from morphogen.fracture import phase_field_fracture

h = 1.0 / 8  # a strip of height 1 and length 2, in voxels of size h
sheet = mg.VoxelImage(np.zeros((16, 8, 1), dtype=np.uint8), h, periodic=True)
notch = np.zeros(sheet.shape, dtype=bool)
notch[:8, 4, 0] = True  # broken from the start, over half the length
tear = {"toughness": 1.3e5, "length": 2 * h, "model": "AT1", "split": "volumetric"}  # J/m²
held = {"11": [0.0, 0.0], "23": [0.0, 0.0], "13": [0.0, 0.0], "12": [0.0, 0.0]}
across = {
    "times": [0.0, 1.0],
    "increments": 8,
    "strain": {"22": [0.0, 0.64], **held},
    "stress": {"33": [0.0, 0.0]},
}
torn = phase_field_fracture(sheet, {0: rubber}, tear, across, initial=notch, kinematics="finite")
print(1.0 + torn.strain[:, 1])  # the stretch of each step
print(torn.stress[:, 1])  # the nominal stress: it falls to nothing between 1.48 and 1.56
```

The [tutorial on a rubber](tutorial_rubber.md) refines this test, and the templates
`fracture_composite` and `fracture_rubber` of the [gallery](gallery.md#fracture) break
cells of spheres and of holes from a configuration.

## 8. Dependence on the mesh, and how to control it

Two different things are called mesh dependence.

**Discretization error of smooth problems.** Voxels draw interfaces as stairs, which
costs a first-order error on the apparent properties; refine the image until the property
settles, or use a discretization that follows the interfaces: a conforming mesh, or the
extended finite elements, which cut a regular grid by the level set of the morphology
(plane interfaces are then exact, curved ones second order):

```python
from morphogen.homogenization import LevelSetSample

sample = LevelSetSample.of(micro, 12)  # a grid of 12³ cells cut by the spheres
cut = homogenize(sample, {0: matrix, 1: sphere}, properties=["bulk_modulus"])
print(cut["bulk_modulus.periodic"].value, bulk)  # against the 16³ voxels of §4
```

A cut grid holds two materials, inside phase 1 and outside it: a structure with other phases
than 0 and 1 is refused, and its voxels or its conforming mesh are solved instead.

**Pathological dependence of softening problems.** A local softening law dissipates less
and less as the elements shrink. morphoGen offers four remedies: the *crack band*
(`damage.fracture_energy` with `damage.length`: a band of one element dissipates the
fracture energy, whatever its size), a *viscous regularization* (`damage.viscosity`), a
*length of the model itself* (the phase field of §7; the micromorphic damage of
`morphogen.micromorphic`) and *discrete cracks* (cohesive zones and XFEM cracks of
`morphogen.fracture`). The dissipated energy is then independent of the discretization;
check it by running two resolutions.

## 9. The size of the representative volume element

Every result above is the apparent property of one finite realization. The statistical
method of Kanit et al. (2003) runs realizations at several sizes, fits the decay of the
variance of each property with the volume (its integral range) and gives the number of
realizations, or the size, for a wanted relative error. It applies to *every* quantity:
name them in `rve.properties`. The tutorial [how large is a representative
volume?](tutorial_rve.md) goes through the method on spheres and on fibres, whose
correlations of long range change the answer.

```yaml
model: {type: boolean_spheres, radius: 1.0, volume_fraction: 0.2}
domain: {periodic: true}
seed: 1
voxels: {voxel_size: 0.5}
homogenization:
  method: fft
  materials:
    0: {young: 3.0e+9, poisson: 0.35, conductivity: 0.2, swelling: 0.4,
        viscoelasticity: {shear: [[0.5, 0.01], [0.3, 1.0]]}}
    1: {young: 70.0e+9, poisson: 0.22, conductivity: 30.0}
  properties: [bulk_modulus, conductivity, swelling, dynamic_stiffness]
  frequencies: [10.0]
  paths:
    pull: {times: [0, 1], increments: 4, strain: {"11": [0, 0.01]}}
rve:
  sizes: [4.0, 6.0, 8.0]
  realizations: [16, 8, 4]
  properties:
    - volume_fraction
    - bulk_modulus                      # a scalar property
    - conductivity
    - swelling.mean                     # a named result of a tensor
    - dynamic_stiffness.shear_loss_1    # ... of a harmonic property
    - pull.S11                          # the stress at the end of a path
    - pull.strength                     # its largest stress, pull.work: its work
outputs: {directory: out/rve, name: spheres}
```

```bash
morphogen run rve.yaml          # out/rve: results.csv, rve_report.md/.json/.tex, plots
```

The names follow one rule: a measure of the morphology; a scalar property (all its
boundary conditions, or `<property>.<bc>`); `stiffness` and the tensors of the transport
phenomena (their mean tensor per size); `<property>.<result>` for the named results of
the couplings, of the harmonic properties, of the poroelastic law, of the flow and of
the tensors of expansion (`piezoelectric.e33`, `poroelastic.biot_coefficient`,
`hydraulic_permeability.mean`, `acoustic.tortuosity`, `thermal_expansion.A11`); `<path>.<quantity>[@<time>]` for a column of the curves of a
loading path, its `strength` or its `work` (and `fracture_energy`, `crack_surface` with a
phase field).

## 10. From the command line

```bash
morphogen homogenize image.vti --materials materials.yaml --property stiffness conductivity
morphogen homogenize image.vti --materials materials.yaml --property piezoelectric
morphogen homogenize image.vti --materials materials.yaml --property dynamic_stiffness --frequencies 0.1 10 1000
morphogen homogenize image.vti --materials materials.yaml --property poroelastic --fluid-bulk-modulus 2.2e9
morphogen homogenize image.vti --materials materials.yaml --property hydraulic_permeability acoustic
morphogen bands cell.vti --material 0=permittivity:1 1=permittivity:8.9 --waves tm --path G X M G --figure bands.png
morphogen bands crystal.vti --material 0=permittivity:1 1=permittivity:11.56 --waves electromagnetic --coarsen 4 --figure light.png
morphogen row laminate.vti --materials materials.yaml --count 6 --range 0.5 4 50 --loss 0=0.02 --figure shares.png
morphogen dynamic-density resonators.vti --materials materials.yaml --matrix 0 --figure density.png
morphogen row beam.vti --materials piezo.yaml --phases 0 1 --count 6 --free z --wave 0 0 1 --range 1e4 3e4 40 --live 1:+z --ground 1:-z --shunt R=2e4 L=0.2 --figure harvested.png
morphogen bands sheet.vti --materials materials.yaml --waves plane --load "t=0,1 n=8 E22=0,-0.08 E33=0" --figure gaps.png
```

`materials.yaml` maps the phases to the same keys as `Material`
(`{0: {young: 3.0e+9, poisson: 0.35}, 1: void}`). In a configuration file,
`homogenization.method` is `fft`, `fe` or `xfem`. Nine templates are complete
configurations to start from (`morphogen template NAME -o NAME.yaml`, then
`morphogen run NAME.yaml`; the [gallery](gallery.md) shows them):
`homogenization_transport`, `homogenization_piezoelectric`,
`homogenization_viscoelastic`, `homogenization_poroelastic`, `homogenization_xfem`,
`homogenization_acoustic_foam`, `magnetorheological_elastomer`, `homogenization_magnet`
(the magnetic domains of a nanocrystalline magnet along its hysteresis loop) and
`rve_multiphysics`.

In the graphical interface (`morphogen gui`), the tab **Physics** of the menu *Simulate*
runs four of these on a morphology of the workspace: its transport properties, the flow
through its pores with the sound absorption of a layer (at normal or oblique incidence,
or in a diffuse field), the dynamic moduli of a viscoelastic composite, and the band
structure of light or of sound in a periodic morphology.

## 11. What runs where

| Problem | Voxels (FFT) | Meshes (FE) | Level sets (XFEM) |
|---|:-:|:-:|:-:|
| elasticity, transport, thermal expansion, swelling, poroelasticity | yes | yes | yes |
| strong couplings | yes | – | – |
| harmonic regimes | yes | yes (periodic cells) | – |
| flow through the pores | yes | yes (the pores meshed) | – |
| acoustic parameters of the pores | yes | – | – |
| magnetization curve, magnetoelasticity at finite strains | – | yes (periodic cells) | – |
| magnetic domains, hysteresis loops (micromagnetics) | yes | – | – |
| effective crack energy | yes | – | – |
| Bloch waves: elastic, acoustic, planar light | cut into tetrahedra | yes | – |
| Bloch waves of light in three dimensions | yes (plane waves) | – | – |
| loading paths with the behaviours of §6, in small or finite strains | yes (CPU, GPU) | yes | yes |
| phase field of fracture, in small or finite strains | yes | – | – |
| cracks (planar, kinked, of any surface and front), cohesive zones | – | yes | – |
| RVE statistics | yes | yes | yes |

Limits to keep in mind: the homogenized properties assume a separation of scales (the
harmonic properties are quasi-static: wavelengths much longer than the microstructure;
use the Bloch waves otherwise); the electromagnetic waves of three-dimensional crystals
are solved on voxel images, with lossless phases;
the strong couplings, the harmonic regimes, the flow through the pores and the phase
field are periodic problems of voxel images (cubic voxels for the flow, whose curved
walls are stairs: refine until the permeability settles); the extended finite elements use linear tetrahedra, which lock in
isochoric plastic flow (prefer voxels or quadratic meshes for plasticity).

## 12. Adding a physics or a behaviour

* **A transport phenomenon** is one entry of the table `TRANSPORT` of
  `morphogen/homogenization/materials.py` (the name of the physics and of its coefficient)
  and one field of `Material`: the solvers, the properties, the bounds and the RVE
  studies follow.
* **A strong coupling** is one entry of `COUPLINGS` of
  `morphogen/homogenization/coupled.py` (the fields of its layout) with the assembly of
  its law in `coupled_law` and its constants in `split_law`; the solver takes any
  symmetric law whose diagonal blocks are definite.
* **A behaviour in closed form** is a class of `morphogen/homogenization/laws.py` with one
  method `step(strain, strain_before, state_before, dt) -> (stress, tangent, state)` for
  all the points of a phase at once, returned by `analytic_model`; material points,
  finite elements, voxels and cracks then integrate it without another change. A
  behaviour written in MFront needs no code at all (`Material(mfront=...)`).

Each contribution comes with tests against exact solutions (laminates, uniform fields,
closed forms) and a section of the [theory notes](theory.md): see
[Development](development.md).
