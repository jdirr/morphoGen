# Other codes and file formats

What morphoGen generates and computes goes to the codes of the field, and comes back:
images and meshes for ParaView, Abaqus, CalculiX, Gmsh, FEniCSx, DAMASK and Neper, runs of
AMITEX_FFTP, CalculiX and Code_Aster prepared and read back, the structure genomes of
OpenSG written, run and read back, the results of CalculiX drawn
by ParaView, cases of OpenFOAM (the flow
through the pores, the diffusion through a phase) and their results, behaviours written
as MFront sources and Z-set material files, and Z-set files run as they are; the particles of a phase go to the
codes of discrete elements (LMGC90, LAMMPS, LIGGGHTS, YADE), microstructures to the arrays
of JAX, PyTorch and CuPy, to Microgen and to Blender. `morphogen.export(obj, path)` picks the
writer from the object and the suffix of the file.

## File formats

* Volumes: VTK (`.vti`, legacy `.vtk` for FFT codes), XDMF, MetaImage, NumPy, TIFF.
* Voxel and tetrahedral meshes for LS-DYNA (`.k`: nodes and solid elements in the fixed
  fields of the keyword format, a part per phase with its section and its elastic
  material, the node sets of the faces) and for ANSYS Mechanical APDL (`.ans`, read by
  `/INPUT`: SOLID185, SOLID285 or SOLID187 elements, the materials, the components of the
  faces), `morphogen.io.structural`, [theory notes](theory.md) §146; ANSYS Workbench reads
  the Abaqus inputs below as external models too.
* Conforming tetrahedral meshes and hexahedral voxel meshes, with phase, grain and
  face sets: Abaqus/CalculiX `.inp` (with orientations, sections and the materials of
  the phases: elastic, the nonlinear ones as MFront laws), Gmsh `.msh`,
  `.vtu`, Medit `.mesh`, FEniCSx XDMF with tags, and more through meshio; periodic
  node pairs and periodic constraint equations (`*EQUATION`), for the cells of oblique
  lattices too, with one reference node per period ([theory notes](theory.md) §207).
* CalculiX's results files (`.frd`: every element, field, increment and mode) and printed
  tables (`.dat`) read, and written for ParaView (`.vtu` per output and their `.pvd`
  collection) with the script of ParaView that draws them (`morphogen calculix`;
  [CalculiX and ParaView](#calculix-and-paraview)).
* Code_Aster's meshes (`.mail`, its native format, with the groups of the phases, of
  the grains, of the faces of the box and of their nodes; MED with h5py) and its studies
  of the apparent stiffness and conductivity of a conforming mesh, read back
  (`morphogen code-aster export|read`, `outputs.code_aster`;
  [Code_Aster](#code_aster)).
* OpenSG's structure genomes (YAML, `msg: solid`) of meshes of tetrahedra and of triangles
  of the plane with their materials and frames, as the SGs of solids, plates and beams,
  read back as morphoGen's meshes and materials, with its results (`.out`)
  (`morphogen opensg export|run|read`; [OpenSG](#opensg)).
* OpenFOAM's meshes (`constant/polyMesh` of the voxels of some phases or of the
  tetrahedra of a conforming mesh, with the patches of the faces of the box, cyclic
  pairs and the walls) and its cases of the flow through the pores and of the diffusion
  through a phase, read back (`morphogen openfoam export|read`, `outputs.openfoam`;
  [OpenFOAM](#openfoam)).
* The sections of homogenized plates for the codes of structures: the stiffness of a
  periodic plate (A, B, D; [Periodic plates](properties.md#periodic-plates)) as Abaqus'
  `*SHELL GENERAL SECTION` given by its 21 terms, and its transverse shear (the bending
  gradient) as `*TRANSVERSE SHEAR STIFFNESS`, a file to include in an input
  (`io.write_abaqus_section`, read back by `io.read_abaqus_section`;
  `outputs.shell_section`).
* Polycrystals for other codes: DAMASK grids and material files, Neper seeds,
  weights and orientations.
* Runs of AMITEX_FFTP (the FFT solver of the CEA, MPI-parallel): material and zone
  fields, material file (isotropic phases, voids and crystals with the orientation of
  each grain; the nonlinear materials as MFront laws), loading files (the six unit
  strains of the stiffness, mixed loadings, loading paths, in small or finite
  strains), algorithm file and the MPI script; their results read back (averages of the
  cell, materials and zones, apparent stiffness and moduli) for RVE studies
  (`morphogen amitex export|read`, `outputs.amitex`).
* MFront sources of the nonlinear materials (von Mises or Hill plasticity, porous
  plasticity, crystal plasticity and the learned laws, in small and finite strains,
  with their thermal expansion from 293.15 K,
  where the Abaqus inputs then start their nodes), for AMITEX_FFTP, Cast3M, Abaqus or
  Code_Aster (`morphogen mfront`), checked against morphoGen's own kernels; the user's
  own MFront laws go to AMITEX and Abaqus inputs too, in small or finite strains
  (every phase an MFront law then, Hencky's elasticity for the elastic ones).
* Watertight surfaces for additive manufacturing and CAD (`outputs.surface`,
  `morphogen.io.printing`, [theory notes](theory.md) §145): STL; the bodies of several
  phases, which share their interfaces and tile the box (`phases: all`), as one 3MF
  package with a material per body for multi-material printing; and STEP files (AP214) of
  solids, each connected piece a manifold solid of planar faces bounded by shared edges,
  read as solids by OpenCascade (FreeCAD) at the volumes of their surfaces; and Rhino
  files (3DM, [Rhino, Grasshopper and Autodesk Fusion](#rhino-grasshopper-and-autodesk-fusion)):
  the bodies on a layer each, the axes of the members as curves with their radii.
* Particles for the discrete element method (`morphogen.io.dem`, `export(...,
  particles=k)`, `morphogen export --particles k`): one phase without its matrix, a
  closed surface per particle (STL solids or files, OBJ objects, VTU), whole across
  the faces of periodic boxes, cut by those of windows; Gmsh files (`.msh`) of their
  triangles or of their tetrahedra (`elements="tetrahedra"`, `--tetrahedra`: gmsh's
  mesher fills each surface), a particle per entity and physical group, as LMGC90 reads
  them (`readMesh`, `separateMeshes`, `surfacicMeshToRigid3D` or
  `volumicMeshToRigid3D`); the surfaces remeshed by MMG at a triangle size (`size`,
  `--element-size`: fewer, regular faces for the contacts of polyhedra); the exact
  spheres of the models of spheres and fibres (a fibre a clump of spheres along its
  axis, a capsule among the surfaces) for LAMMPS and LIGGGHTS (`.data`, the clumps as
  molecules) and YADE (`ymport.text`, `textClumps`); tables of the particles (volume,
  area, centroid, equivalent radius).
* CAD files as the envelope of a part (`morphogen.io.cad`, [Parts from CAD
  files](structures.md)): STEP, IGES and BREP read by the OpenCascade kernel of gmsh (the
  extra `cad`), in the unit they declare or in another, the names of their solids and
  their faces numbered for the boundary conditions; the files of CATIA V5 and SolidWorks
  exported as STEP by the programs themselves on Windows; the tetrahedral meshes of the
  solids; the analysis of a part written for Abaqus, CalculiX and Code_Aster with its
  homogenized anisotropic material, and solved by CalculiX.
* Gmsh OpenCASCADE scripts.
* Raw data and figures: tables as `.csv`, `.txt` and `.xlsx` (no dependency),
  figures as `.png`, `.tif`, `.svg`, `.pdf` and TikZ (pgfplots code for LaTeX).

The meshes of a polycrystal keep their grains and orientations for Abaqus, FEniCSx and
DAMASK ([Polycrystals](properties.md#polycrystals)); the [recipes](howto.md) show the
usual exchanges in a few lines.

## Libraries and programs

morphoGen hands its microstructures to other libraries and programs, and takes theirs
back ([optional](installation.md#optional-components); morphoGen never requires them):

* **Arrays of other libraries** (`morphogen.interop.arrays`). Voxel images handed over by
  the DLPack protocol without copies: JAX (on buffers aligned on 64 bytes, which XLA
  shares), PyTorch, CuPy; the diffuse interface of a phase of a realization, the profile
  of the plane interface at equilibrium of Allen–Cahn's and Cahn–Hilliard's equations,
  with the grid and the state that spectral solvers take (Exponax's steppers), and
  ensembles of realizations for `jax.vmap` rollouts: microstructures as initial
  conditions of phase-field coarsening and of differentiable pipelines, their fields
  back as images to measure and homogenize.
* **Microgen** ([3MAH/microgen](https://github.com/3MAH/microgen), developed by the 3MAH
  team; GPL-3.0, installed apart; `morphogen.interop.microgen`, the model `microgen`).
  morphoGen calls Microgen and copies none of it. The shapes of Microgen that have a field
  — TPMS sheets and skeletons of its many surfaces (Schoen's I-WP, lidinoid, Fischer–Koch
  S...), spinodoids, spheres, boxes, cylinders, capsules, ellipsoids — taken by morphoGen
  through its model `microgen`, described in a configuration and saved; the phases of any realization of
  morphoGen as shapes of Microgen (its field the implicit function of the phase), for its
  surface and volume meshes, infills and smooth booleans; the tetrahedral meshes of both
  through PyVista. Cite Microgen
  ([10.5281/zenodo.6793573](https://doi.org/10.5281/zenodo.6793573)) when you use them
  ([Citing](citing.md)).
* **Alloys** (`morphogen.interop.alloys`, `morphogen alloy`). The phases of an alloy as
  a tool of alloy design gives them (CALPHAD equilibria and Scheil solidification, the
  KWN kinetics of the precipitates, the grain size, the moduli it predicts: Leil-Mat,
  Thermo-Calc, pycalphad), in a description of JSON or YAML: its matrix, its other
  grains, its precipitates and particles, their fractions, radii and elastic constants
  (isotropic, or the cubic constants of crystals turned at random); its scales as
  configurations of morphoGen — the precipitates in a box of the matrix, the grains with
  their particles on the matrix homogenized —, their effective elasticity by FFT within
  the Hashin–Shtrikman bounds of their phases, and its departure from the modulus
  predicted. Leil-Mat gives its programming interface on request: the description is
  filled from its canvas meanwhile (`examples/alloy_design.py`).
* **Blender** (`morphogen.interop.blender`). A microstructure as a scene of Blender: the
  closed surface of each phase from its conforming mesh (STL, for OpenFOAM's
  snappyHexMesh too), and the fluid of Mantaflow around them (its domain, the phases as
  obstacles, an inflow and an outflow along an axis) to bake in Blender, the flow read
  back as voxel images (`write_blender_scene`, `read_blender_flow`; the box *Blender
  (CFD)* of the tab Export). The particles of a phase as the rigid bodies
  of Blender's physics (Bullet): its exact spheres and spherocylinders (Bullet's own
  shapes) or the convex hulls of its particles, dropped under gravity in an open box;
  the scene and its script written for Blender (`blender --background`, or a Python with
  the module `bpy`), run, and the packing read back as a microstructure (the spheres and
  segments moved, or the particles of their surfaces, `MeshParticles`, voxelized by the
  parity of the crossings of their columns) to measure and homogenize; the `.blend` scene
  to look at, render or go on with in Blender.

## Rhino, Grasshopper and Autodesk Fusion

The architectures of morphoGen in the CAD programs of designers: Rhino files, components
of Grasshopper, and a command of Rhino and of Fusion that fills a body of the program
(`pip install "morphogen[rhino]"` for Rhino and Grasshopper: McNeel's `rhino3dm` and
`ghhops-server`).

* **Rhino files** (`morphogen.io.rhino`, `outputs.surface: {formats: [3dm]}`). The bodies
  of the phases of a realization, which tile its box, as closed meshes on a layer each
  (named and coloured as the phase), and the axes of its members on a sub-layer: the
  struts of strut lattices and the axes of fibres as lines, the wires of strands and ropes
  as polylines, the radius of each in its user text, spheres as exact spheres; the model,
  the domain and morphoGen's version in the document's user text; in millimetres or
  another unit (`micro_3dm`, `write_3dm`). From the axes, Rhino and Grasshopper rebuild
  exact pipes and spheres (`Pipe`). `read_3dm` reads the meshes of a file back (the render
  meshes that Rhino saves with polysurfaces too), in a unit of length: a body drawn in
  Rhino is filled by the model `part` (`shape: mesh`, `mesh: body.3dm`).
* **Grasshopper** (`morphogen hops`, `morphogen.interop.grasshopper`). Hops, McNeel's
  component that calls a server over HTTP (Rhino 7 and 8), becomes a component of
  morphoGen when given its address, `http://localhost:5000/morphogen/<name>`: `model` (any
  model, its configuration in JSON or YAML text, in a box given by a point and a vector:
  the bodies of its phases, their names, the axes of its members and their radii, the
  centres and radii of its spheres), `tpms` (a TPMS by surface, solid, cell size and
  fraction: its body), `lattice` (a strut lattice: its struts, their radii and its body),
  `infill` (a closed mesh filled inside a shell: the part, its volume fraction in the body
  and its printability), `strand` (the layers of a strand: its wires as polylines, their
  radii and the bodies of its layers) and `printability` (the checks of a closed mesh).
  A component runs while Grasshopper waits: its option *Asynchronous* keeps the canvas
  responsive, and the timeout of Hops (in the preferences of Grasshopper) can be raised
  for fine resolutions.
* **Rhino** (`morphogen cad install rhino`). The script `morphogen_rhino.py`, run in Rhino 8
  (`_-RunPythonScript`, or the ScriptEditor), fills a closed polysurface or mesh of the
  document with a TPMS, a strut lattice or a spinodoid inside a shell and adds the part on
  the layer `morphoGen`.
* **Autodesk Fusion** (`morphogen cad install fusion`). The add-in `MorphoGen`, copied into
  the folder of the add-ins of Fusion (Windows, macOS) and started from *Utilities ›
  Add-Ins*, adds the command *morphoGen infill* to the *Create* panel of the *Solid* tab: a
  solid body of the design filled with an architecture (the TPMS of eight surfaces, eight
  strut cells, spinodoids; the solid of a TPMS; the cell size, the volume fraction, the
  shell, the resolution) and brought back as a mesh body (in a base feature of a parametric
  design) or a STEP solid, its printability reported.

The add-in of Fusion and the script of Rhino run in the program's own Python, which cannot
load morphoGen (Rhino 8 runs CPython 3.9): they export the body into a folder of its own
with a request (JSON) and start `python -m morphogen cad run request.json` in the Python
where morphoGen is installed, recorded by `morphogen cad install` (`settings.json`; the
bridge `morphogen_bridge.py` beside them). `morphogen.interop.cad.run_request` puts the
body back in the unit of the request by its box (whatever unit the program exported it
in), or by the unit of the document of a 3DM file, fills it (the model `part`, `shape:
mesh`) and writes the part (STL, 3MF, STEP, 3DM)
and `result.json` (the files, the volumes of the body and of the part and their ratio, its
printability, or the error). A STEP file of a fine part (hundreds of thousands of facets)
is slow to write and to import: the mesh body is the default of Fusion.

```bash
pip install "morphogen[rhino]"
morphogen hops                   # the components of Grasshopper, http://localhost:5000/morphogen/...
morphogen cad install fusion     # the add-in, in Fusion's folder of add-ins
morphogen cad install rhino      # the script, in Documents/morphoGen/rhino
```

```python
from morphogen.io.rhino import micro_3dm, read_3dm

micro_3dm("lattice.3dm", micro)  # the bodies on their layers, the struts with their radii
body = read_3dm("body.3dm")  # a body drawn in Rhino, as a surface (millimetres)
```

The add-in of Fusion and the script of Rhino could not be run in Fusion or Rhino in the
tests of morphoGen (they run on Windows and macOS): the tests check them as Python, their
manifest, and the bridge that they call, on bodies written in centimetres as Fusion may
write them.

## AMITEX_FFTP and MFront

```bash
# an image for AMITEX_FFTP: its inputs and the MPI script, then its results
morphogen amitex export composite.vti --materials alloy.yaml -o amitex/ \
    --path "tension: t=0,20 n=10 E11=0,0.02"   # the plastic phases as MFront laws
sh amitex/composite_run.sh            # where AMITEX_FFTP and MFront are installed (Linux)
morphogen amitex read amitex/ --json  # the curves of the runs
# the elasticity of the phases only: the apparent stiffness and moduli (a CSV row)
morphogen amitex export composite.vti --materials alloy.yaml --elastic-only -o elastic/
sh elastic/composite_run.sh && morphogen amitex read elastic/ -o stiffness.csv
# the MFront sources of the plastic phases, for another code (umat: Cast3M, abaqus...)
morphogen mfront --materials alloy.yaml -o laws/
cd laws && mfront --obuild --interface=abaqus alloyPhase0.mfront
```

Behaviours written in MFront also take the place of morphoGen's own along loading paths
([MFront behaviours](behaviours.md#mfront-behaviours)).

## CalculiX and ParaView

`morphogen.io.run_calculix` runs CalculiX (`ccx` on the PATH, or the program that
`MORPHOGEN_CCX` names; CalculiX 2.24 is on conda-forge, `calculix`, for Linux, macOS and
Windows) on an input deck, its output in `<job>.log`, and reads its results file
(`read_frd`: the nodes, the elements, the outputs of every step, increment and mode with
their fields) and the tables of its `*NODE PRINT` and `*EL PRINT` (`read_dat`); a run that
fails raises its errors. Compare a result on several `threads` with one on a single thread once:
on three threads, CalculiX 2.21 (the package of Ubuntu 24.04) gave stresses a hundred times too
large at some nodes of a part of 270,000 nodes, without a message, and the right ones on one.
`frd_to_vtu` writes the results for ParaView, a `.vtu` per output
(the quadratic elements as the quadratic cells of VTK, the stresses and strains as
tensors with their von Mises and principal values) and their `.pvd` collection, and
`write_paraview_script` the script of ParaView that draws the deformed part coloured by
a field in bands with their isolines and animates its deformation; `run_paraview` runs it
with `pvbatch` or `pvpython` (or `MORPHOGEN_PARAVIEW`), through `xvfb-run` on a server
without a display.

```bash
morphogen calculix job.inp --render         # ccx, the files of ParaView, the pictures
morphogen calculix job.frd --view=-z        # the results of a run done elsewhere
```

The analysis of a part read from its CAD file goes through the whole chain, Gmsh, CalculiX
and ParaView, with `structures.solve_with_calculix` or `outputs.run: [calculix]`, and is
checked against morphoGen's own on the same mesh ([Parts from CAD
files](structures.md#solved-by-calculix-drawn-by-paraview); [theory notes](theory.md)
§208).

## Code_Aster

`morphogen.io.write_code_aster` writes the study of Code_Aster (EDF's finite element
code, [code-aster.org](https://code-aster.org)) of the apparent properties of a
conforming mesh: the mesh in Code_Aster's own format (`.mail`, read by
`LIRE_MAILLAGE(FORMAT='ASTER')`; or MED), with the groups of elements of its phases
(`PHASE_<p>`), of the grains of its crystals (`GRAIN_<c>`) and of the triangles of the
faces of the box (`XMIN`... `ZMAX`), and the groups of nodes that the conditions need;
the command file (`.comm`): the materials of the phases (`ELAS` and `THER`; the crystals
`ELAS_ORTH` and `THER_ORTH` in the frames of their grains, `AFFE_CARA_ELEM` with their
Bunge angles), the six unit strains and three unit gradients of the apparent stiffness
and conductivity, solved by `MECA_STATIQUE` and `THER_LINEAIRE`, the integrals of the
stresses and fluxes over the volume (`POST_ELEM`, `INTEGRALE`) and their tables; the export
file of `run_aster`. The periodic conditions tie each node of an upper face to its image
on the lower faces (`LIAISON_GROUP`, the nodes grouped by the translation that brings
them there, a corner fixed): without a redundant equation at the edges and corners, they
are those of morphoGen's own finite elements on the same mesh; kinematic conditions
impose the affine displacement on the faces (functions of the coordinates). The
voids are left out of the mesh, the nonlinear materials written by their elasticity
([theory notes](theory.md), §111).

`morphogen.io.run_code_aster` (`morphogen code-aster run`) runs a study with Code_Aster,
`run_aster` on the PATH or the program that `MORPHOGEN_RUN_ASTER` names (Code_Aster 18 is
on conda-forge, `code-aster`), and reads its results; a job that fails raises its
diagnostic. Run by Code_Aster 18.1.11, the studies give the apparent stiffness and
conductivity of morphoGen's finite elements on the same meshes within $10^{-13}$, in
Code_Aster's format and in MED, of linear and quadratic tetrahedra, under both conditions,
crystals turned by their grains included (§111).

```bash
# a geometry meshed (or a .vtu mesh) with its materials: the study, run by Code_Aster
morphogen code-aster export composite.json --size 0.1 --materials composite.yaml -o aster/
morphogen code-aster run aster/               # run_aster, then the results
morphogen code-aster read aster/              # the apparent stiffness and conductivity
morphogen code-aster read aster/ -o properties.csv   # a row of a table of properties
```

In a configuration, `outputs.code_aster: true` (or its options `physics`,
`conditions`, `mesh_format`, `fields`) writes the study of the conforming mesh of each
realization (`<name>_<index>_aster/`; the `mesh` section and the materials of the
`homogenization` section); `outputs.conforming_mesh: [mail]` the mesh alone. The tab
Solvers & formats of the interface writes it too (*Code_Aster study*).

## OpenSG

OpenSG ([github.com/wenbinyugroup/OpenSG](https://github.com/wenbinyugroup/OpenSG),
Apache-2.0; W. Yu's group at Purdue University) computes the constitutive law of a beam
(Euler-Bernoulli or Timoshenko), a plate (Kirchhoff-Love or Reissner-Mindlin) or a solid
from a *structure genome* (SG), a mesh with its materials in one YAML file, by the
Mechanics of Structure Genome, and recovers the local fields.
`morphogen.io.write_opensg` writes the SG of a mesh of tetrahedra (4 or 10 nodes) or of
triangles of the plane (3 or 6 nodes) with the materials of its phases: the nodes and cells
(Gmsh's order), one material per phase (isotropic, or a crystal's stiffness in its axes;
density, expansion, conductivity), the frames of the elements when a material is oriented
(the axes of their crystals), the voids left out. A plate is normal to `z` (to `y` for a
mesh of the plane), its reference plane (the middle of the box by default) moved to the
origin; a beam lies along an axis of a mesh of tetrahedra (`axis`, written as OpenSG's third
column) or across the plane, its reference axis through the centre of the section.

`morphogen.io.read_opensg` reads an SG back (a `StructureGenome`): the meshes and the
materials in OpenSG's conventions (1-based elements, materials by element sets, the frames
by their components along `y2, y3, y1`, the angles of plies, the layups of 1-D SGs), and
`StructureGenome.to_morphogen()` gives morphoGen's sample and materials, one phase per
material and orientation: tetrahedra as a `TetMesh`, triangles as a `TriMesh` (a 2-D SG
in the plane `(x, y) = (y2, y3)`), the line elements of a 1-D SG as a strip of triangles,
the quadrilaterals and hexahedra of a regular grid as voxels; `plate_cell()` the cell of a
plate of a 2-D SG, `laminate()` the laminate of a 1-D SG. Their problems are those of
OpenSG on the same discrete equations ([theory notes](theory.md) §307).

`morphogen.io.run_opensg` (`morphogen opensg run`) runs OpenSG, `opensg` on the PATH or
the program that `MORPHOGEN_OPENSG` names, and reads its results
(`morphogen.io.read_opensg_output`: the law and its compliance, the engineering constants,
the expansion of a solid, the thermal resultants and strains of a beam or a plate, the
conductivity, the mass matrix and properties). OpenSG needs Python 3.11 or newer and brings
JAX, basix and mpi4py: install it in an environment of its own.

```bash
python3 -m venv ~/opensg && ~/opensg/bin/pip install opensg
export MORPHOGEN_OPENSG=~/opensg/bin/opensg
# a mesh (or a geometry meshed) with its materials, as the SG of a Reissner-Mindlin plate
morphogen opensg export cell.vtu --materials cell.yaml --periodic --model plate --refined -o sg/
morphogen opensg run sg/cell.yaml            # opensg, then its results
morphogen opensg read sg/cell.out --json     # the results of a run
```

The structure genomes of OpenSG's test suite and their reference values check morphoGen's
laminates, plates, beams and periodic finite elements, and OpenSG checks morphoGen on the
cells and sections that morphoGen writes (`morphogen.validation.opensg_cases`,
[benchmarks](benchmarks.md#public-datasets-to-check-morphogen-against)).

## OpenFOAM

`morphogen.io.write_openfoam` writes a case of OpenFOAM (the finite volume code of the
OpenFOAM Foundation, [openfoam.org](https://openfoam.org), and of OpenCFD,
[openfoam.com](https://www.openfoam.com)) of a voxel image or a conforming mesh: its
`constant/polyMesh` (a hexahedral cell per voxel of the phases chosen, or a cell per
tetrahedron; the internal faces in the order OpenFOAM requires, the patches of the six
faces of the box, cyclic in pairs along the periodic axes, and the walls of the phase,
a cell zone per phase), the dictionaries of `system/`, the properties of the fluid in
the files of both lines of OpenFOAM, the fields of `0/` and `Allrun`. The flow
(`kind="flow"`, `simpleFoam`; `foamRun` with the solver `incompressibleFluid` in the
versions of the Foundation that have it) runs through the pores from the face
`XMIN` to `XMAX` (along `axis`) under a pressure drop, without slip on the walls, the
other faces symmetry planes or cyclic pairs; the flow rate through the outlet gives
Darcy's permeability (`read_openfoam`). The diffusion (`kind="diffusion"`,
`laplacianFoam`) gives the effective diffusivity of a phase (the conductivity of a phase
in an insulating matrix, the inverse of its formation factor). The pores that join the
inlet to no outlet are left out (`connected`), where the pressure would be undetermined
([theory notes](theory.md), §111).

The flow through a tetrahedral mesh is solved on its polyhedral dual, which `Allrun`
makes first (`polyDualMesh`; `dual`, `--dual`): on tetrahedra themselves, the finite
volumes of OpenFOAM give a permeability that converges to a value about a fifth too low,
on their dual to the exact one. The dual of a mesh with slivers can be invalid
(`checkMesh`, which `Allrun` runs before the solver), and the conforming meshes of curved
interfaces hold slivers, the more so as they are refined: for the flow through such
interfaces the voxels are the robust case, and `write_openfoam` warns of a flow through a
conforming mesh (§111).
`morphogen.io.run_openfoam` (`morphogen openfoam run`) runs `Allrun` in the environment of
OpenFOAM (its solvers on the PATH, or the file that `MORPHOGEN_OPENFOAM` names, its
`etc/bashrc`, sourced first; that of the package of Debian and Ubuntu, whose solvers are
on the PATH without it, is sourced by itself) and reads the results with the verdict of
`checkMesh`. Run by
OpenFOAM v2412, the cases of voxels give the permeability and the diffusivity of finite
volumes written directly on the voxels within $10^{-10}$ (§111), except, with the build of
conda-forge, the flows along x between walls normal to z, which it solves wrongly (the
[installation guide](installation.md) says which build to use). Where the function
objects of OpenFOAM cannot be read (its issue 2481: v1912 of Ubuntu 24.04), `Allrun` runs
the flow again without them, and the flow rate of a periodic flow is read from the log of
its source, that of a flow driven by a pressure drop from the flux `phi` through the
outlet written with the last time (`OpenFoamRun.flow_rate_from` is then `"log"` or
`"phi"`); the diffusion needs the function objects.

```bash
# the pores of an image (phase 0) along x: the case, run by OpenFOAM, read back
morphogen openfoam export foam.vti --periodic --viscosity 1e-6 --pressure-drop 1e-3 -o foam/
morphogen openfoam run foam/     # ./Allrun in the environment of OpenFOAM, then the results
morphogen openfoam read foam/    # the flow rate, the mean velocity, the permeability
# the diffusion through the pores of a geometry voxelized
morphogen openfoam export spheres.json --voxels 96 --kind diffusion -o diffusion/
```

In a configuration, `outputs.openfoam: true` (or its options `kind`, `phases`, `axis`,
`lateral`, `viscosity`, `pressure_drop`, `diffusivity`, `difference`, `iterations`,
`connected`, `dual`, `velocity`, `convection`, and `sample: mesh` for the conforming mesh
rather than the image) writes the
case of each realization (`<name>_<index>_openfoam/`); the tab Solvers & formats of the
interface writes it too (*OpenFOAM case*). ParaView opens a case by its empty
`<case>.foam` file. morphoGen's own Stokes solver gives the permeability tensor of
periodic pores on the voxels ([Flow through the pores](physics.md#flow-through-the-pores-and-the-sound-absorbed-by-a-porous-layer)).

**Forchheimer's law.** As the Reynolds number grows, inertia adds a drag to that of
Darcy's law, and the apparent permeability of the pores falls. A case written with
`velocity` (`--velocity`) is periodic along its axis too, its faces `<axis>MIN` and
`<axis>MAX` a cyclic pair, and OpenFOAM's source `meanVelocityForce` drives it to that
filtration velocity (the flow rate over the area of the section) by the uniform pressure
gradient it needs: no inlet nor outlet, whose losses would add to the inertia of the
medium, but the flow of the periodic medium itself at any Reynolds number. `read` gives
its pressure gradient `G`, its apparent permeability `ν U / G` and whether it converged.
`morphogen.io.forchheimer` (`morphogen openfoam forchheimer`) runs a creeping flow,
Darcy's permeability `k`, then such flows at the Reynolds numbers `U √k / ν` asked for
(0.1, 0.3, 1, 3 and 10 by default), and fits Forchheimer's law
`G = ν U / k_F + β U²` from the Reynolds number `--fit-from` (with Ward's coefficient
`c_F = β √k`), the weak inertia `k / k_app − 1 = A Re²` below it, and the exponent of
`k / k_app − 1` from flow to flow (2 for the weak inertia, 1 for Forchheimer's law); a flow
that does not converge, an unsteady one, is reported and left out of the fits. The flows and
the laws go to `forchheimer.json` and `forchheimer.csv` ([theory notes](theory.md) §139).

```bash
# Forchheimer's law of the pores of a periodic image, in the environment of OpenFOAM
morphogen openfoam forchheimer pores.vti --periodic --reynolds 0.1 0.3 1 3 10 --fit-from 3 -o laws/
# one periodic flow at a filtration velocity, written to be run by hand
morphogen openfoam export pores.vti --periodic --velocity 0.01 --viscosity 1e-6 -o periodic/
```

## Z-set

The material files of Z-mat run as they are, and the behaviours of morphoGen, among them
those identified on the responses of a morphology, are written as such files
([Z-mat material files](behaviours.md#z-mat-material-files); what of Z-mat's library is
covered: [](zmat.md)).

## FEniCSx

`solver: fenicsx` assembles and solves the finite element problems of
tetrahedral meshes with FEniCSx (dolfinx, dolfinx_mpc, PETSc; Linux or WSL), with the
same results as morphoGen's own solver.

## The brackets of NASA's Text-to-Structure challenge

The [Text-to-Structure Design Challenge](https://github.com/nasa/T2S) of NASA Goddard publishes
problems of spacecraft brackets: bolts that fix them, components to carry, volumes to keep out of,
and limits of stress, frequency and mass. `morphogen text-to-structure` reads a problem, and
checks a design (a STEP file in the frame of the problem) against the requirements by the
conventions of the challenge ([theory notes](theory.md) §446):

```bash
morphogen text-to-structure cases/A65                          # its bolts, components and limits
morphogen text-to-structure cases/A65 design.step --geometry   # the volumes, the bores, the mass (1 s)
morphogen text-to-structure cases/A65 design.step -o checked   # the stresses and the frequencies too
morphogen text-to-structure cases/A65 design.step --buckling   # and the buckling factors
```

```python
from morphogen.interop.text_to_structure import check_design, read_problem

problem = read_problem("cases/A65")
check = check_design(problem, "design.step", size=2.0)
print(check.passed, check.mass, check.frequencies, check.stresses)
for name, r in check.requirements.items():
    print(name, r["passed"], r["text"])
check.write("checked", team="A University: A. Name", method="5-axis milling")
```

`checked/results.json` holds the numbers that a submission asks for, to be read over by its
author; nothing is sent. `fields.vtu` holds the displacements, the von Mises stresses and the
modes for ParaView. Whether the part can be made by the method named (M7) is not checked.
`--buckling` (`check_design(..., buckling=True)`) adds the factors by which the loads of each case can
grow before the design buckles. No requirement asks for them, but the rules give credit for 2 at least.

`design_part` makes the part to design of a problem, a box of voxels where the bosses of the bolts
are solid, and their bores, the ways of their heads and the obstacles void
([topology optimization of solid parts](design.md#topology-optimization-of-solid-parts)). It is
[`bolted_part`](design.md#parts-held-and-loaded-by-bolts) with the bolts of the problem:

```python
from morphogen.interop.text_to_structure import design_part
from morphogen.optimization import SolidPartOptimization
from morphogen.optimization.solid_parts.cad import write_design

part = design_part(problem, voxel=1.5, depth=17.5, loads=False)
floor = 1.02 * problem.min_frequency  # a margin over the limit
design = SolidPartOptimization(part, "mass", limits={"frequency": floor}).run()
write_design(design, "shape.step")
```

`limits={"frequency": floor, "stress": problem.allowed_stress}` designs it for its yield too, with
`loads=True`, and in a configuration `limits: {stress: allowed}`. The configuration leaves out the
stresses that the rules leave out, closer to a bore than 0.15 of its diameter; here `apart` gives this
distance, one voxel by default.

Nothing in the optimization asks for one piece. Where each screw sits beside a bore of the component, as
in A29, the material gathers in as many separate tabs, each a solid of the file, while the challenge
wants every bolt connected by one (M5, of which `check_design` tells the number of solids). `only`
designs such a tab, between a screw and the bore beside it, under the force and the moment that the
component puts on this bore: the four tabs of A29 are four small problems, each on finer voxels than the
whole bracket could have. Links then join them in the CAD body:

```python
designs = []
for screw, bore in (("CF1", "TL1"), ("CF2", "TL2"), ("CF3", "TL4"), ("CF4", "TL3")):
    tab = design_part(
        problem,
        voxel=0.5,
        margin=7,
        only=(screw, bore),
        thread_wall=1.0,
        fillet=0.7,
        depth={**{f"CF{k}": 1.0 for k in range(1, 5)}, **{f"TL{k}": 5.3 for k in range(1, 5)}},
    )
    coarse = SolidPartOptimization(tab, "mass", limits={"stress": problem.allowed_stress}).run()
    finer, start = coarse.optimization.finer(coarse, times=2)
    designs.append(finer.run(start=start))
write_design(designs, "a29.step", fillet=0.6, joined=links)  # boxes: {"type": "solid", "box": ...}
```

The body of `write_design` has the true bores, seats and mounting planes, which `check_design` finds.
`check_design` has the last word on the stresses: those of the smooth shape pass the ones of the
voxels at the corners of members one or two voxels wide.
`shape_design` ([design](design.md#the-final-shape)) corrects the body of a tab until its stresses
keep their limits, before the tabs are joined:

```python
from morphogen.optimization.solid_parts.shape import shape_design

tabs = [shape_design(d, f"tab_{k}.step", least=0.5) for k, d in enumerate(designs)]
write_design([t.body for t in tabs], "a29.step", fillet=0.6, least=0.5, iron=True, joined=links)
```

## VIMSEO: the credibility of the simulations

VIMSEO (IRT Saint Exupéry, LGPL-3.0) demonstrates the credibility of simulations with the
tools of GEMSEO: the verification of a code against reference values, the verification of
a solution against its discretization (Richardson's extrapolation, the observed order,
the grid convergence index), the validation against measurements with uncertain inputs
(the area metric), plans of experiments, sensitivities and calibration.
`morphogen.interop.vimseo` gives it the computations of morphoGen as its models
([theory notes](theory.md) §112): a configuration of `morphogen run` whose entries are the
inputs and whose results of a realization are the outputs, and the exact Minkowski
densities of the realizations of a model of spheres with the closed forms of the model as
their references. VIMSEO runs on Python 3.10 to 3.12: morphoGen and VIMSEO together on
Python 3.12 (`pip install "morphogen[all,vimseo]"`).

```python
import numpy as np
from morphogen.interop import vimseo as mv

config = {
    "model": {"type": "boolean_spheres", "radius": 1.0, "volume_fraction": 0.3},
    "domain": {"size": 6.0, "periodic": True},
    "seed": 1,
    "voxels": {"voxel_size": 0.25},
    "homogenization": {
        "method": "fft",
        "materials": {
            0: {"young": 1.0, "poisson": 0.3, "conductivity": 1.0},
            1: {"young": 10.0, "poisson": 0.3, "conductivity": 10.0},
        },
        "properties": ["conductivity"],
    },
}
simulation = mv.configuration(config, {"h": "voxels.voxel_size"}, ["conductivity.periodic"])
model = mv.model(simulation)  # a model of VIMSEO, its runs archived
tool = mv.solution_verification(model, "h", [0.4, 0.2, 0.1, 0.05], "conductivity.periodic")
print(tool.result.extrapolation["q_extrap"], tool.result.extrapolation["beta"])  # 2.278, 0.90

spheres = {"type": "boolean_spheres", "radius": 1.0, "volume_fraction": 0.3}
exact = mv.model(mv.exact_morphology(spheres, 12.0))  # the exact densities of realizations
points = {
    "model_volume_fraction": np.array([0.2, 0.3, 0.4]),
    "model_radius": np.ones(3),
    "seed": np.arange(3.0),
}
references = mv.dataset(points, mv.theory_of(spheres, points))  # Miles' formulae
tool = mv.code_verification(exact, references, output_names=["volume_fraction"])
```

