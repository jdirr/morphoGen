# morphoGen

[![PyPI](https://img.shields.io/pypi/v/morphogen.svg)](https://pypi.org/project/morphogen/)
[![Python](https://img.shields.io/pypi/pyversions/morphogen.svg)](https://pypi.org/project/morphogen/)
[![CI](https://github.com/jdirr/morphoGen/actions/workflows/ci.yml/badge.svg)](https://github.com/jdirr/morphoGen/actions/workflows/ci.yml)
[![Documentation](https://img.shields.io/badge/docs-jdirr.github.io%2FmorphoGen-1f4e79.svg)](https://jdirr.github.io/morphoGen/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24340315.svg)](https://doi.org/10.5281/zenodo.24340315)
[![Licence: GPL v3 or later](https://img.shields.io/badge/licence-GPL--3.0--or--later-blue.svg)](https://github.com/jdirr/morphoGen/blob/main/LICENSE)

**Virtual microstructures for the mechanics and physics of materials.**

morphoGen builds random and architected microstructures, measures them, computes their
properties up to fracture, and tells how large a sample must be to represent the
material. It is a Python package, with a command line and a graphical interface.

<p align="center">
  <img src="https://raw.githubusercontent.com/jdirr/morphoGen/main/docs/_static/gallery/boolean_spheres.png" width="16%" alt="a Boolean model of spheres">
  <img src="https://raw.githubusercontent.com/jdirr/morphoGen/main/docs/_static/gallery/voronoi.png" width="16%" alt="a Voronoi polycrystal">
  <img src="https://raw.githubusercontent.com/jdirr/morphoGen/main/docs/_static/gallery/random_walk_fibers.png" width="16%" alt="fibres packed without overlap">
  <img src="https://raw.githubusercontent.com/jdirr/morphoGen/main/docs/_static/gallery/tpms.png" width="16%" alt="a gyroid">
  <img src="https://raw.githubusercontent.com/jdirr/morphoGen/main/docs/_static/gallery/trabecular_bone.png" width="16%" alt="trabecular bone">
  <img src="https://raw.githubusercontent.com/jdirr/morphoGen/main/docs/_static/gallery/reaction_diffusion.png" width="16%" alt="a pattern of reaction and diffusion">
</p>

## What it does

| Step | What morphoGen does |
|---|---|
| **Generate** | 146 models of random and architected media, periodic or not, combined, nested or graded |
| **Describe** | An exact description of each realization, from which images, surfaces and meshes are cut at any resolution |
| **Measure** | Fractions, covariance, chords, specific surface, percolation and more, compared with the theory of the model; synthetic images of any structure for digital volume correlation, with their ground truth |
| **Compute** | Elastic, thermal, electrical, magnetic, flow and acoustic properties, by finite elements or FFT, on CPU or GPU |
| **Load** | Plasticity, crystal plasticity, viscoelasticity, hyperelasticity and damage along loading paths, in small or finite strains |
| **Break** | Cracks, cohesive zones, phase-field fracture, ductile growth, contact, friction and fatigue |
| **Size the RVE** | The statistical method of Kanit et al. (2003): the volume and number of realizations for a given precision |
| **Design** | Topology optimization of periodic cells, and of solid parts for their stiffness, their strength, their frequencies or the conduction of heat, solid or made of oriented walls; inverse design of active structures, assemblies of building blocks |
| **Print** | The limits of ten additive manufacturing processes, the printability of parts and their fixes, toolpaths and 3MF packages |
| **Apply** | Parts from CAD files computed with homogenized architectures; lattice structures of struts as frames of beams with stiffened joints, solved cell by cell, their radii optimized; laser-architectured sheets; kirigami sheets written in one line, checked, meshed and buckled as plates and shells; soft sheets with holes that snap, their edges in contact; panels of graded architectures and steered plies, and layered shells in three dimensions, buckled and followed through finite rotations; drop tests of a striker on a specimen; explicit dynamics with OpenRadioss |

Meshes, images, material laws and input files go to Abaqus, CalculiX, Code_Aster, FEniCSx,
OpenFOAM, AMITEX_FFTP, DAMASK, MFront, Z-set, Gmsh, Neper and ParaView. Particles go to
LMGC90, LAMMPS and YADE, and shapes to Blender, Rhino, Grasshopper, Autodesk Fusion and 3D
printers ([all the programs](https://jdirr.github.io/morphoGen/interop.html)).

## Installation

```bash
python -m pip install "morphogen[all]"
```

morphoGen needs Python 3.12 or newer on Windows, macOS or Linux, and no compiler. The
[installation guide](https://jdirr.github.io/morphoGen/installation.html) covers
environments, GPUs and optional programs. Without Python, use the *morphoGen JupyterLab*
installers of the [releases](https://github.com/jdirr/morphoGen/releases) (Windows, macOS).

## A first study

Generate a realization, check it against theory, and compute three properties:

```python
import morphogen as mg
from morphogen.homogenization import Material, homogenize

model = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3)
micro = model.generate(mg.Domain.cube(8.0, periodic=True), seed=1)  # centres and radii
image = micro.voxelize(shape=32)  # 32³ voxels: phase 0 (matrix), phase 1 (spheres)
theory = model.theory()
print(mg.analysis.volume_fraction(image), theory["volume_fraction"])  # 0.29 for 0.3

phases = {
    0: Material(young=3.0, poisson=0.35, conductivity=0.2),  # a polymer: GPa, W/(m K)
    1: Material(young=70.0, poisson=0.22, conductivity=1.0),  # glass
}
properties = ["bulk_modulus", "shear_modulus", "conductivity"]
out = homogenize(image, phases, properties=properties)
print({name: result.value for name, result in out.items()})  # 5.89, 2.59 (GPa), 0.33
```

The same study from a configuration file, or from the forms of the interface:

```bash
morphogen template homogenization_spheres -o study.yaml  # an example to start from
morphogen run study.yaml                                 # realizations and properties
morphogen gui                                            # the interface, in the browser
```

## Documentation

* [For newcomers](https://jdirr.github.io/morphoGen/introduction.html): what morphoGen computes, with no prior knowledge.
* [Tutorials](https://jdirr.github.io/morphoGen/tutorials.html): whole studies, step by step, and
  applications to batteries, acoustics and thermal management.
* [Case studies](https://jdirr.github.io/morphoGen/cases.html): published work computed again, from
  a titanium implant to the permeability of packed beds.
* [Benchmarks](https://jdirr.github.io/morphoGen/benchmarks.html): cases open to every code, with
  their references, to compare yours with morphoGen and others, and images to compare descriptors
  of microstructures.
* [Recipes](https://jdirr.github.io/morphoGen/howto.html): short answers to common questions.
* [User guide](https://jdirr.github.io/morphoGen/guide.html): one page for each step of a study.
* [Gallery](https://jdirr.github.io/morphoGen/gallery.html): an example for each template.
* [API reference](https://jdirr.github.io/morphoGen/api.html): the public functions and classes.
* [Theory notes](https://jdirr.github.io/morphoGen/theory.html): the formulas and how they are checked.

## Citing

Please cite the DOI of all versions, [10.5281/zenodo.24340315](https://doi.org/10.5281/zenodo.24340315),
with the papers of the methods you use. [CITATION.cff](https://github.com/jdirr/morphoGen/blob/main/CITATION.cff)
and [Citing morphoGen](https://jdirr.github.io/morphoGen/citing.html) give the full reference.

## Contributing

Questions, bug reports and proposals are welcome as [issues](https://github.com/jdirr/morphoGen/issues).
Changes go through pull requests ([CONTRIBUTING.md](https://github.com/jdirr/morphoGen/blob/main/CONTRIBUTING.md)).

## Licence

Copyright © 2026 Justin Dirrenberger. morphoGen is free software: you can redistribute
it and/or modify it under the terms of the GNU General Public License as published by the
Free Software Foundation, either version 3 of the License, or (at your option) any later
version. See [LICENSE](https://github.com/jdirr/morphoGen/blob/main/LICENSE).
