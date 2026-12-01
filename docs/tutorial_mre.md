# Tutorial: magnetorheological elastomers

A magnetorheological elastomer is a rubber filled with soft magnetic particles —
carbonyl iron spheres a few micrometres across, at 10 to 30 % of its volume. In a field
the particles magnetize and pull on each other: the elastomer deforms (its
magnetostriction) and stiffens (its magnetorheological effect), more so when the
particles were aligned in chains by a field while the rubber cured. This tutorial
computes both, at finite strains, on the periodic cells of a cubic lattice of spheres and
of chains along the field ([theory notes](theory.md), §135 and §136); it ends with a
viscoelastic silicone and the configuration of a random elastomer.

The snippets follow each other in one session and take about four minutes in all: the
cells are meshed with curved 10-node elements, the displacement and the magnetic
potential solved together by Newton's method at each field (the first run of a solver
compiles its kernels, once).

## 1. The materials

The silicone is soft and nearly incompressible: a neo-Hookean energy of shear modulus
0.3 MPa. The iron, nearly a million times stiffer, saturates: Langevin's law of an initial
susceptibility of 50 and a saturation of 1.6 MA/m. A phase that is given neither a
permeability nor a magnetization is not magnetic (the permeability of vacuum).

```python
import numpy as np
import morphogen as mg
from morphogen.homogenization import Material

silicone = Material(young=2 * 3e5 * 1.49, poisson=0.49, hyperelasticity={"model": "neo_hookean"})
iron = Material(
    young=2e11,
    poisson=0.29,
    magnetization={"susceptibility": 50.0, "saturation": 1.6e6, "law": "langevin"},
)
materials = {0: silicone, 1: iron}
fields = np.array([1e5, 2e5, 3e5, 4e5])  # A/m, along z
```

## 2. A cubic lattice and chains

A periodic cell of one sphere of radius 1 holds 15 % of iron in a cube (a cubic lattice,
the elastomer cured without a field) or in a square prism along z whose height is the
pitch of a chain, the spheres a quarter of their radius apart (cured in a field: the
model `sphere_chains` with one chain in the cell). The conforming meshes follow the
spheres within a tenth of their radius, their 10-node elements curved on them.

```python
from morphogen.mesh.conforming import conforming_mesh
from morphogen.models import SphereChains

volume = 4 / 3 * np.pi
pitch = 2.0 + 0.25
cells = {
    "cubic": mg.Domain(size=((volume / 0.15) ** (1 / 3),) * 3, periodic=True),
    "chains": mg.Domain(size=(np.sqrt(volume / (0.15 * pitch)),) * 2 + (pitch,), periodic=True),
}
meshes = {}
for name, domain in cells.items():
    micro = SphereChains(radius=1.0, chains=1, gap=0.25, min_gap=0.0).generate(domain, seed=1)
    meshes[name] = conforming_mesh(
        micro, size=2.0, min_size=0.4, hausdorff=0.1, order=2, periodic=True
    )
    iron_share = np.abs(meshes[name].volumes())[meshes[name].phase == 1].sum() / domain.volume
    print(name, meshes[name].n_nodes, "nodes", f"{iron_share:.3f} of iron")
```

## 3. Magnetization

The magnetization curve of each cell along z (`magnetization_curve`, the mechanics left
out): the chains magnetize more easily along the field, their particles closer along it
(an initial susceptibility of 0.72 against 0.49, that of Maxwell Garnett's law for the
cubic lattice), and both approach 15 % of the saturation of iron, 240 kA/m.

```python
from morphogen.homogenization.magnetics import magnetization_curve

curves = {
    name: magnetization_curve(mesh, materials, np.outer(fields, [0.0, 0.0, 1.0]))
    for name, mesh in meshes.items()
}
for name, curve in curves.items():
    print(
        name,
        f"initial susceptibility {curve.susceptibility():.3f}",
        np.round(curve.magnetizations[:, 2] / 1e3, 1),
        "kA/m",
    )
```

## 4. Magnetostriction

The magnetostriction of a material is that of a specimen, which the field outside loads.
A long rod along the field has the applied field inside, Maxwell's stress of the field
outside pressing its sides; the flux of its magnetization comes back outside through its
sections and pulls them (`magnetostriction(..., specimen="rod")`; a thin film across the
field is `specimen="film"`). Without particles a rubber does not deform; here the
spheres pull each other along the field and the rod shortens, by about 2 % at 400 kA/m on
the cubic lattice and twice as much in chains, their gaps closing, the rod widening as
the nearly incompressible silicone keeps its volume.

```python
from morphogen.homogenization.magnetoelastic import magnetostriction

rods = {
    name: magnetostriction(mesh, materials, fields, specimen="rod") for name, mesh in meshes.items()
}
for name, rod in rods.items():
    print(
        name,
        "along",
        np.round(1e3 * (rod.stretches[:, 2] - 1.0), 3),
        "‰,",
        "across",
        np.round(1e3 * (rod.stretches[:, 0] - 1.0), 3),
        "‰",
    )
```

## 5. The magnetorheological effect

A rheometer shears a disc of the elastomer bonded between its plates, the field across
them: the film's induction is that of the field between the plates, its shear modulus
`dσ13/dγ` (`field_stiffening`). Without a field it is that of the linear elasticity of the
cell; in a field the spheres of a chain resist being sheared apart and the modulus rises,
by about 17 % at 400 kA/m against 3 % on the cubic lattice, the plates pulled together.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from morphogen.homogenization.magnetoelastic import field_stiffening

shears = {name: field_stiffening(mesh, materials, fields) for name, mesh in meshes.items()}
for name, shear in shears.items():
    print(
        name,
        f"G0 = {shear.natural / 1e3:.0f} kPa,",
        "relative change",
        np.round(100 * shear.relative, 2),
        "%",
    )

fig, (left, middle, right) = plt.subplots(1, 3, figsize=(12.0, 3.4), layout="constrained")
h = np.concatenate([[0.0], fields]) / 1e3
for name, style in (("chains", "o-"), ("cubic", "s--")):
    left.plot(
        h, np.concatenate([[0.0], curves[name].magnetizations[:, 2]]) / 1e3, style, label=name
    )
    middle.plot(
        h, 1e3 * np.concatenate([[0.0], rods[name].stretches[:, 2] - 1.0]), style, label=name
    )
    right.plot(h, 100 * np.concatenate([[0.0], shears[name].relative]), style, label=name)
for ax, label in (
    (left, "magnetization (kA/m)"),
    (middle, "strain of the rod along z (‰)"),
    (right, "change of the shear modulus (%)"),
):
    ax.set_xlabel("applied field (kA/m)")
    ax.set_ylabel(label)
    ax.grid(True, lw=0.4, alpha=0.5)
    ax.legend(frameon=False)
fig.savefig("mre_field.png", dpi=110)
```

```{image} _static/tutorial/mre_field.png
:alt: the magnetization, the magnetostriction of a free rod and the change of the shear
  modulus in a rheometer of a cubic lattice and of chains of iron spheres in a silicone
```

## 6. A viscoelastic silicone

A silicone relaxes: a Prony series of its shear modulus, here 0.3 MPa at once and 40 %
of it in the long run. Without a field its composite has the storage and loss moduli of
the harmonic regime of the same cell (`dynamic_stiffness`, theory notes §62): the
component 13 of its complex stiffness, that of the rheometer, whose storage modulus at
high frequencies is the shear modulus of the elastic cell without a field. The magnetic
forces are elastic: where the strains of the field stay small, the stiffening adds to the
storage modulus at every frequency (the absolute magnetorheological effect, nearly
independent of the frequency, as rheometers measure it). The coupled solver takes the
relaxed moduli of a viscoelastic phase.

```python
from morphogen.homogenization.harmonic import dynamic_stiffness

viscous = Material(
    young=2 * 3e5 * 1.49, poisson=0.49, viscoelasticity={"shear": [[0.4, 0.01], [0.2, 1.0]]}
)
omega = np.logspace(-3, 3, 4)
dynamic = dynamic_stiffness(meshes["chains"], {0: viscous, 1: iron}, omega)
added = shears["chains"].modulus[-1] - shears["chains"].natural  # (at 400 kA/m)
for w, g in zip(omega, dynamic.tensors[:, 4, 4]):
    print(
        f"ω = {w:8.3f} rad/s: G' = {g.real / 1e3:6.1f} kPa, G'' = {g.imag / 1e3:5.1f} kPa,",
        f"G' at 400 kA/m = {(g.real + added) / 1e3:6.1f} kPa",
    )
print("without a field, elastic:", round(shears["chains"].natural / 1e3, 1), "kPa")
```

## 7. A random elastomer in a configuration

The template `magnetorheological_elastomer` generates chains of iron spheres at random
in a silicone (`sphere_chains` at a volume fraction; `hardcore_spheres` for particles
cured without a field), meshes the cell and computes the three properties at the
applied fields along z: `magnetization_curve`, `magnetostriction` (the strains of a rod,
`strain_along_k`, `strain_across_k`) and `field_stiffening` (`shear_modulus_k`,
`relative_k`, `normal_stress_k`). Its cell of eight spheres in four chains, meshed within
a ninth of their radius, takes about half an hour: the factorizations of the tangent of
48,000 unknowns set its cost.

```bash
morphogen template magnetorheological_elastomer -o mre.yaml
morphogen run mre.yaml
```

## Where next

* The tool *Magnetorheological elastomer* of the interface (tab Physics) computes the
  same responses of a cubic lattice and of chains for the materials and the fields of
  your choice.
* `magnetoelastic_response` gives the cell at any mean gradient and field, prescribed or
  free, and the derivatives of its effective energy: its stiffness at a fixed field, its
  magnetoelastic coupling and its permeability.
* [Theory notes](theory.md) §136: the energy of the points, the conditions of the free
  specimens and the checks of the solver against exact layers.
