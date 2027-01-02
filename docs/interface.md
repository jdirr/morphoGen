# The graphical interface

The interface runs the functions of morphoGen from forms, in the web browser
(`morphogen gui`) or as a stand-alone application in a window of its own
(`morphogen desktop`, `morphogen-desktop`; a bundle that needs no Python from
`packaging/desktop`), with the dialogs of the system for its folders and files. The
[tour of the interface](tutorial_interface.md) follows a study in it, screen by screen.

## Starting it

`morphogen gui` starts a local web server (standard library only, address
`127.0.0.1`) and opens the interface in the browser; `morphogen desktop` (or the program
`morphogen-desktop`, `pip install ".[desktop]"`) opens the same interface as a
stand-alone application, in a window of its own whose server is private to it (a free
port of the local machine): its menu holds the workspace (Open…, Save…), the folder of
the session and the help; the folders of the workspaces and the paths that the forms
take (**Browse…**) are chosen in the dialogs of the system, the files of the results are
saved where one chooses or opened by their applications, the folder of a result is
shown in the file manager (**Show its folder**), and closing the window asks first when
the workspace holds items not saved.

## Sections, tabs and tools

The forms of every model open filled with its example configuration (its template: parameters and domain), so that
any model runs as it opens. Its menus follow the work in five sections — the stages of a
study of the map of the program (`morphogen map`, [Architecture](architecture.md)) —
each with its tabs: **Create** (Generate, Topology optimization, Inverse design, Tile
assemblies, Additive manufacturing),
**Characterize** (Statistics), **Materials & behaviours** (Materials, Behaviours,
Learning), **Simulate** (Linear homogenization, Mechanics, Fracture, Contact, Cables,
Lattices, Nonlocal damage, Stability, Physics, Couplings, Explicit dynamics) and **Export &
compare** (Export, Solvers & formats, Comparisons, Ashby charts). A tab lists its tools in a menu
on its left, under the headings of what they do: in Mechanics, *Loading paths* (of a
morphology, its macroscopic law, the NTFA), *Behaviours of materials* (material point,
identification), *Linear elasticity* (tensors, the periodic element, frames of beams) and
*Periodic plates*
(their stiffness, their waves, their buckling and strength); in Statistics,
*Morphology*, *Representative volume*, *Reconstruction*, *Orientation maps* and *Grains of
seeds*; in Fracture, *Cracks*, *Cohesive
zones* and *Phase field*; in Solvers & formats, *AMITEX_FFTP*, *Abaqus and meshes*,
*Code_Aster and OpenFOAM* and *Behaviours of materials*; in Behaviours, *Assemble* (the
catalogue of the bricks, a behaviour of bricks and its tests) and *Identify* (a behaviour
identified on curves). Generate lists its models by family, with a filter.

The **search** of the header (`/`) finds a tool, a model or an option of their forms (a
behaviour, a strain energy, a file format) and opens it with the option set: "arruda"
opens the loading path of a morphology with the energy of Arruda and Boyce chosen,
"finite strains" its kinematics, "stl" the surfaces of Export. The address of the page
names what is shown (`#mechanics/path`, `#generate/voronoi`): a link to keep or to
give. **?** opens the map of the interface (every tab and every tool, as links),
`Ctrl + Enter` runs the form shown (its button stays in sight under the long forms), and
the colours follow the system or are set light or dark.

## The workspace

Each morphology, simulation and optimized design is
kept in the **workspace** of the session (a strip of its items under the menus), from
which any tab takes its input, before or after another as needed: an item is sent on by
the buttons of its usual next steps or the menu of the other tools (by section), which
set the forms to take it (e.g. a morphology as the specimen of a crack), and the item
stays when another tool of the tab is chosen; a click on an item shows it, sends it on,
renames or removes it, and its cross (or a middle click) closes it at once, with an
**Undo** for a few seconds. Each run of a tool joins the workspace too (R), so that a run with other
parameters keeps the first: shown again, its form filled with its parameters, to change
them and run again. The long forms stand in boxes (specimen, material, loading, solver,
output; the details seldom changed folded until opened). A long computation is stopped
by **Stop** beside its progress, at its next step (an iteration of its solver, a
realization, a step it reports): a tool or a simulation then keeps nothing, an
optimization keeps the design of its last iteration. The behaviour of a material
defined at a material point (calibrated on the points of a test), identified, learned
from data or imported from a
Z-set file joins the workspace too (B), with its own elasticity: the loading paths of
morphologies, the NTFA, the bulk of a cracked plate or one phase of a cracked
morphology, the inputs of AMITEX_FFTP and Abaqus and the MFront sources take it, so
that it is given once. A tool runs on several items one after another (**Run on several
items** below its form: the same parameters for each morphology or behaviour checked),
and the curves of these runs are then compared in one click.

The workspace is saved to a folder and opened again in another session (**Save…** and
**Open…** beside it): the morphologies, simulations and results with their files.

## The tabs

* **Generate**: any model, chosen in a menu by family (random sets and particles, fibres
   and layers, tessellations and foams, lattices and TPMS, bio-inspired, growth and
   patterns, assemblies), with a form built from its parameters (each size monodisperse,
   or polydisperse by the law chosen beside it: uniform, log-normal, normal, discrete);
   sections of its
   level set (anti-aliased boundaries; of the implicit functions of its phases when it
   has several: coatings, inclusions, dead leaves, osteons, cells with phases), computed
   at up to 2048 pixels per edge without
   a voxel image of the volume, measures of its level set against theory; for the
   models grown by a process (automata, reaction–diffusion, nucleation and growth,
   aggregation), the animation of their formation with the share of the cells changed
   at each step; for the network models with `frame_stiffness`, the stiffness of their
   frame of beams in a table of its own and in the card of the morphology;
* **Additive manufacturing**: *Part for printing*, a part designed in one form: an
  architecture (a TPMS of the ten surfaces, a strut lattice of the nine cells, a spinodoid
  in its cones) at a volume fraction or graded along an axis, filling a box, a cylinder, a
  tube or a sphere with a shell, the skins of a sandwich and the supports of a beam; its
  morphology joins the workspace, its printability is checked (the verdict, the thinnest
  walls, the overhangs of the six build directions, the islands and the trapped voids,
  with the reasons) and its bodies are written as STL, 3MF (a material per body) and STEP
  solids, the void as a second body for two materials; *Printability*, the same checks
  of any morphology of the workspace along a build direction
  ([theory notes](theory.md) §147); *Printability by a process*, the checks of the limits
  of a process or of one's own (thin walls and struts, narrow pores, closed cavities,
  undrained voids, loose pieces, overhangs, the build volume) on a morphology, the table
  of the findings, the sections of the map of the faults through the middle of the part,
  the part made printable by the fixes chosen and its files for the machine (the report,
  the map, the surface or the struts as 3MF, the toolpath), with an archive of them all
  ([printing](printing.md), [theory notes](theory.md) §203);
* **Statistics**: the size of the representative volume element of the model of a
  morphology, by the ensemble or the window method (its windows also shifted around a
  periodic realization), for its volume fraction or apparent moduli (the variance fitted
  as `K V^-γ`, the integral range, the volumes for chosen errors and numbers of
  realizations, the tables and figures of the report); its morphological measures
  against the theory of its model; its correlation functions and
  distributions (covariance, lineal path, chords, granulometry, pore sizes, Choquet
  capacities) with the closed forms of its model; its stereology (Saltykov's unfolding);
  the RVE fit of a pasted table of results of any origin; a morphology reconstructed
  from its two-point function (Yeong & Torquato); the percolation threshold of its model
  against a parameter (the volume fraction), with the curve of the probabilities against
  the fraction, the threshold of its elastic moduli (its rigidity), and the critical
  exponent of the conductivity or of the elastic moduli at the threshold; the conduction
  through the contacts and the tunnelling gaps between its particles (*Conduction between
  particles*); on pasted tables of measures, whether two fillers together do better than each
  alone (*Synergy of two fillers*) and the resistance of the electrodes apart from that of the
  material (*Resistance of the electrodes*);
* **Simulate**: a morphology of the workspace, its conforming mesh of its level set
  (finite elements) or its voxels (FFT, on an NVIDIA GPU when there is one), the
  materials of its phases, the apparent shear or bulk modulus with its fields;
* **Materials**: the library of materials of morphoGen (the [library](library.md): metals
  and alloys, single crystals, ceramics and glasses, polymers and elastomers, fibres and
  fluids) — its materials side by side in the units chosen and on an Ashby chart of two of
  their values, a family per category (*Library of materials*); the values of one of them
  with what each is, the references they come from and its note, the stiffness of a
  crystal or of a fibre in its axes, and its block of a configuration (*A material of the
  library*). The editors of the materials of the phases, in every tab, give a phase a
  material of the library by its name (those of isotropic elasticity): its moduli in GPa —
  those typed for the other phases are then in GPa —, its density, conductivity,
  expansion and other values in SI units, which the tools take (*Linear tensors* the
  expansions and conductivities of the phases, *Plate stiffness* their densities,
  conductivities and expansions, when their fields leave them blank);
* **Mechanics**: loading paths of a morphology (elastic, von Mises elasto-viscoplastic,
  Méric–Cailletaud crystal plasticity, GTN, Rousselier and elliptic porous plasticity,
  viscoelasticity by Prony series, hyperelastic energies, isotropic damage with a
  fracture energy, Z-set files, MFront laws; small or finite strains; FFT, on the CPU or an NVIDIA GPU,
  or finite elements; strains, stresses or both over time) with their curves and their
  fields drawn in the page in 3D (any field on the deformed mesh or the voxels, any step
  of the path by a slider, played on one colour scale), the videos on demand (here or in
  Export, from the steps); the NTFA reduced
  model trained on paths and compared with the full field; a material point under a
  path, with the points of a test, its behaviour kept in the workspace for the other
  tools; the identification of a von Mises, Hill or porous behaviour (yield stress,
  hardenings, viscosity, elastic constants, Hill's coefficients; Gurson's q1, q2, the
  initial porosity...) on the curves of
  runs followed together (the macroscopic law of a morphology, a tension and a cycle in
  shear to tell its isotropic hardening from its kinematic one, the Gurson model of a
  porous morphology under several triaxialities) or on the points of a test, from the
  values of the form or a behaviour of the workspace, with the stiffness
  and compliance of the elasticity identified; the linear tensors (stiffness with its
  compliance, thermal expansion,
  conductivity) with their bounds, by FFT, by finite elements on a conforming mesh, by
  those of its section in its plane (the triangles of its exact contours, the structure
  along z in generalized plane strain, the mesh drawn; for misaligned fibres, the axial
  modulus, conductivity and expansion of the ply from the section turned along the
  segments of its fibres: Voigt, the layers and Reuss) or
  by extended finite elements (XFEM) on a grid cut by the level set; the periodic element
  of the mesh of one cell, its box or the whole grains of a periodic tessellation (a
  raspberry), in space or in its plane (plane strain, plane stress, generalized plane
  strain): its effective stiffness and thermal expansion, its response to a loading with
  some components in strain and the others in stress, the links of its nodes and their
  equations for Abaqus and CalculiX (*Periodic element*); a hierarchical
  structure homogenized level by level from the smallest, its levels one inside the
  other, the laws of the branches of a tree and, for a hierarchy of lattices of struts
  (tubes at its last level too), the compression at which each level buckles
  (*Hierarchy, level by level*); the stiffness of a
  plate periodic in its plane (Kirchhoff and Love: its matrices A, B and D, its membrane
  and bending moduli, the strains and curvatures of the free plate under a change of
  temperature), skins stacked over the section of the morphology (a sandwich over a
  honeycomb) or the morphology meshed in space as its cell, its conductance along and across
  it, the permeance and the inertance of its holes (a sieve, a perforated panel) and the
  absorption of the plate as a panel over a cavity of air (*Plate stiffness*); its Bloch
  waves along its plane, the band gaps of phononic plates, prestressed too, the flexural
  waves softening under compression (*Plate waves*); its local buckling (the wrinkling and
  the dimpling of the faces of sandwich panels, under membrane forces or held in its plane
  and heated or swollen), its elastic limits and its collapse (the limit loads of its
  phases perfectly plastic, their reserves over the first yield, the domain of the limit
  loads in the plane of N11 and M11), with those of its homogenized plate, and a
  rectangular panel of the homogenized plate, its edges simply supported, clamped or free
  (its buckling, its frequencies, its deflection and its collapse by Johansen's yield
  lines fanning out at its corners, from the plastic moments of the yield lines of the cell
  along every direction:
  *Plate buckling and strength*) — the
  three tools of the menu *Periodic plates*, the cell of the plate built alike; the
  stiffness of a fibre network, an open foam or a
  random lattice of the workspace as the frame of beams of its framework (Euler–Bernoulli
  or Timoshenko beams, rigid joints, the modulus and Poisson's ratio of the fibres): its
  stiffness and compliance, engineering constants and directional Young's modulus, the energy of
  uniaxial stresses split into stretching, bending, torsion and shear, its ratio to the
  affine estimate, the non-affinity, a drawing of its beams coloured by their axial
  forces (the force chains) or their stretching or bending energy under a uniaxial
  stress, and Ban et al.'s softening of non-identical beams, with replicas of the
  stiffness of the beams against it (their table and figure, in the background with
  their progress);
* **Learning**: a behaviour learned from data: the responses of a behaviour at a
  material point (those of Mechanics, a material of the configurations, a behaviour of
  the workspace) or the homogenized responses of a morphology (FFT on its voxels) along
  random strain paths, a perceptron, a learned convex potential, a recurrent network or
  a generalized standard material (its internal variables, a viscous dissipation; the
  strain that every model sees in finite strains) trained on them in the background (the losses of each epoch reported, **Stop**
  between two of them), with the fields of the paths, the model and the training of
  `morphogen learn`; its learning curves, its errors on the validation paths, its tangent at the
  natural state (stiffness and compliance) against the elasticity of the reference, and its law
  along a validation path against the reference (turned by an orientation for a crystal
  learned in its axes); the model saved (`learned.npz`, with its data and the
  configuration that learns it again) and the learned law kept in the workspace (B),
  which the loading paths of morphologies give to a phase;
* **Fracture**: the stress intensity factors of a crack (edge, through or penny; K_I,
  K_II, K_III by interaction integrals, G by G-θ, J) in a plate or a morphology, in small
  or finite strains; its growth in a plate or through a morphology of the workspace (E
  and ν or void for each phase, conforming interfaces; kinking, toughness, ductile by
  J_tip or the porosity of GTN points, the R-curve, the phase at each tip, the path over
  the phases, its frames (a video on demand); the toughness of each phase and of their
  interfaces, the
  deflections along weak interfaces marked); cohesive zones (a ligament, the interfaces of a
  double cantilever beam); the growth of a crack through a polycrystal; the phase-field
  fracture of a morphology, in small or finite strains, whose cracks start and merge in its phases along a loading
  path (the curve, the strength, the work of fracture, the damage field); the growth of a
  crack front in 3D (an elliptical crack inclined to the tension inside a block: K_I,
  K_II, K_III along its curved front against Irwin and Kassir & Sih, each point of the
  front advancing and kinking on its own); the fracture of a cell of the plane in twelve
  directions (*Fracture of a cell in every direction*: a canonical motif or a section of a
  morphology, the phase-field cohesive zone model of a disordered solid, the modulus, peak
  stress and work of each direction, their dependence on it D and their swing);
* **Stability**: the post-bifurcated patterns of a lattice frame (honeycomb,
  triangular, square, kagome; cubic, bcc, octet, Kelvin, diamond and pyrochlore space
  frames) or of a
  morphology (its mirrored conforming mesh when its cell is symmetric, else its voxels)
  under a macroscopic strain, with their irreps, critical loads, wave vectors and the
  Bloch-wave stability that tells the cell needed; the bifurcation along a nonlinear
  path in finite strains (the pattern transformation of a square array of holes) and the
  post-bifurcated branch; the Bloch-wave band structure of a morphology and its gaps, at rest
  and under a load in finite strains; a wave through a row of its cells, or the row shaken at its
  base; the dynamic density of a resonant cell and its gaps; *Piezoelectric patches on a circuit*,
  the power that a wave gives to a resistance through the ceramics (PZT-4, PZT-5A, PZT-5H or
  constants of one's own) of a row of cells, a beam with patches on its faces or a morphology, with
  an inductance tuned to a frequency, against the row without circuits
  ([theory notes](theory.md) §401);
* **Cables**: *Strand mechanics*, the cell of a strand of the workspace (or of layers
  given in the form; by default the strand of Utting & Jones), its wires beams whose
  sections deform in contact and Coulomb's friction (Durville): stretched by a tension
  that presses its wires, its tangent stiffness in tension, torsion and bending against
  the thin-rod theory and Papailiou's bounds, and, bent under that tension, the moment
  against the curvature, in a cycle: the wires stick, slide, and leave the hysteresis of
  their slips ([theory notes](theory.md) §149–151);
* **Lattices**: *Lattice structure*, a structure of struts built cell by cell (hybrid
  cells of several families, their radii graded) under three-point bending, compression,
  a cantilever or conditions of one's own, as a frame of Timoshenko beams whose joints
  are penalized, rigid or none, solved whole or cell by cell (the Schur complements of
  its cells, by a surrogate if asked), its radii optimized for its compliance under a
  relative density, the stiffness of its periodic cell, its struts for ParaView;
  *Rough struts*, the stiffness of the periodic cell of a family whose struts are rough
  (self-affine surfaces), seed by seed, against the smooth one; *Struts as built*, the
  struts of powder bed fusion by their angle from the build plate (stair steps, dross,
  stuck powder particles), their diameters as a scan measures them and the diameter
  they bear with; *Beams against solid*, the stiffness of a cell as beams against that
  of its solid (voxels, FFT), radius by radius ([lattice structures](lattices.md));
* **Nonlocal damage**: the microfoam model of metallic foams (Dillard, Forest & Ienny),
  micromorphic ductile damage with the stress triaxiality (Rice & Tracey, Johnson &
  Cook, Lemaitre) and micromorphic damage of quasi-brittle solids, on notched plates,
  bars or morphologies of the workspace: force–displacement curves, the bands and their
  width set by the internal length, the fields of the steps in 3D (their videos on
  demand);
* **Physics**: the other physics of a morphology of the workspace, on its voxels: its
  transport properties (thermal and electrical conductivities, permittivity, permeability,
  diffusivity) and their tensor between the bounds of Wiener and of Hashin and Shtrikman;
  the flow through its pores (Darcy's permeability), the acoustic parameters of the rigid
  frame and the absorption curve of a layer of it on a rigid wall; the storage and loss
  moduli and the loss factor of a composite with a viscoelastic phase over a range of
  frequencies; and a magnetorheological elastomer (*Magnetorheological elastomer*, menu
  Magnetism): iron spheres in chains along the field or on a cubic lattice, their
  magnetization curve, the magnetostriction of a free rod and the shear modulus of a film
  in a rheometer at each field, at finite strains on the curved mesh of a cell of one
  sphere; the magnetic domains of a ferromagnet along a hysteresis loop (*Magnetic
  domains*, menu Magnetism: grains of random easy axes coupled by a share of their
  exchange, particles in a nonmagnetic matrix, or a morphology of the workspace; its loop,
  coercive field and remanence, its domains at saturation, remanence and reversal, and
  their evolution along the loop; or their evolution in time, saturated and then under the
  opposite field applied at once — their precession, their damping and, at a temperature,
  their thermal fluctuations —, the magnetization against the time, the domains as they
  reverse and their video; or their first-order reversal curves and their FORC diagram;
  for a magnetostrictive magnet — iron, nickel —, the strain along the field along the
  loop, the butterfly, under a stress along the field, its domains interacting by their
  strains if asked);
* **Couplings**: transient diffusion into a morphology (uptake curve, the fields of the
  times in 3D, the effective diffusivity), the thermal oxidation of an epoxy plate (Ernault et al.) and
  of a morphology in its volume (the oxidized layer around impermeable phases), and
  hygromorph multilayers bending and twisting as moisture enters them, their layers
  homogenized from morphologies of the workspace;
* **Explicit dynamics**: the crushing, tension, shear or impact of a morphology, or the drop
  of a striker on it, run by OpenRadioss (its voxels or a conforming mesh; its phases elastic,
  viscoelastic, von Mises elastoplastic or Johnson–Cook, with failure; the self contact of its outer surface;
  engineering units: MPa, kg/m³, m/s, 1/s, ms), its nominal stress–strain curves at both
  faces, energies, peak and plateau stresses, densification strain and absorbed energy,
  its fields over time in 3D step by step (a video on demand); without OpenRadioss here,
  its inputs and the
  scripts to run them elsewhere; the results of a run made elsewhere read back; the
  installation found, or a release installed from GitHub. Its curves go to Comparisons
  with the loading paths (E33 and S33 for a compression along z). *Drop test at once*
  estimates the force that a specimen passes on under a striker from its stiffness and the
  relaxation of its solid, without OpenRadioss;
* **Export**: the files of an item of the workspace with an archive of them all: of a
   morphology, its geometry, sections, voxel images of its level set and phases (up to
   2048 voxels per edge, memory permitting), its surface (STL) and conforming mesh (for
   a morphology of several phases: the implicit function and the surface of each phase,
   `level_set_phase1.vti`, `surface_phase1.stl`..., and the mesh conforming to all their
   interfaces), the particles of one phase without its matrix for the discrete element
   method (surfaces, Gmsh meshes of triangles or tetrahedra for LMGC90, tables, spheres
   for LAMMPS, LIGGGHTS and YADE) and a
   video (sections of its level set sweeping it, orthoslices, a turntable); of a
   simulation or of the run of a tool, a view of its fields (field, colormap,
   magnification, cut, range) and a video (the field on the deformed mesh along the
   steps of a loading path or of a run, one frame per step on one colour range, or under
   a growing or oscillating load, the colours following the load — a pattern of a
   bifurcation oscillating; a turntable, a sweep; the frames that a tool kept instead of
   writing its video), its tables, fields (those of the steps with their ParaView
   collection, `steps.pvd`), mesh and configuration (to rerun it with `morphogen run`),
   drawn without solving again. No tool writes a video unless asked;
* **Design**: the rule of a cellular automaton whose structures match a morphology of
  the workspace (a genetic search over its birth and survival sets), the rigidity of
  strut lattices as their struts are removed (the mechanisms, states of self-stress and
  floppy strains of Maxwell and Calladine: stretching- or bending-dominated), and the
  fracture design of a cell of the plane (*Fracture design of a cell*: a solid of random
  strength and toughness, the conditional value at risk of its work in fixed or random
  directions, from a uniform grey or a canonical motif; the design, its history, its rose
  in twelve directions and its nearest motif);
* **Optimize**: topology optimization, drawn live, from a void ball, noise, or a
   morphology or simulation of the workspace (its densities, its solid material), for a
   maximal modulus or conductivity, a negative Poisson's ratio or target conductivities
   along the axes (anisotropic conductors; - leaves an axis free), with conductivities at
   most along others (*At most*: a conductor insulated across), by the *Method* of moving
   asymptotes, optimality criteria, BESO, the hybrid cellular automaton or TOBS (the
   voxels solid or void at every iteration, each step an integer linear program); the
   design joins the workspace as a morphology (its level set: the densities about 1/2),
   to simulate on a conforming mesh or to export. From a morphology of units (the
   particles of Boolean or Cox spheres and packings, fibres, the struts of lattices, the
   grains of tessellations), the *Design* may be its units, each kept or removed whole on
   a grid in space (by MMA, or by TOBS on presences 0 or 1): the design is then the units
   kept, seen in 3D; particles and fibres may move too (*the units move too*, by MMA),
   particles with a hard core, and fibres turn (*and turn*); grains move by their germs,
   their faces following, and their Laguerre weights
   vary (*the weights of the grains vary*), the volume of each within a *Size limit* if
   given (a polycrystal of one phase starts at random, told under the progress); from the
   realization of a model of units, the *Design* may be the intensity of the model (*the
   intensity of its model*): the probability of keeping a unit, a field of values at
   *Nodes* along each axis, trained on several *Realizations* of the model and *Checked*
   on others that it never saw, *Made for* their mean or their worst (the mean of the
   *Worst fraction* of them: their conditional value at risk), drawn afresh *Fresh every*
   so many iterations or the same throughout, the design a random model
   (`thinned`) kept with its first realization, which the tools that draw realizations of
   a model take (*RVE size*);
* **Solvers & formats**: the inputs of AMITEX_FFTP (and the reading of its results) and
  of Abaqus (materials, orientations, MFront laws, periodic equations, loading steps) of
  a morphology, the study of Code_Aster of its apparent properties and the case of
  OpenFOAM of the flow through its pores or the diffusion through a phase; its meshes and images in the formats of other codes (Gmsh, Medit,
  FEniCSx, Neper, DAMASK, TIFF, MetaImage; the level set as an image of floats, one per
  phase when it has several); the MFront sources of morphoGen's laws; the
  import of a Z-set material file, and the behaviours of the workspace written as such
  files (a behaviour identified on a morphology, for Z-set);
* **Comparisons**: the curves of several runs of the workspace on one figure (loading
  paths of morphologies, material points; a strain component or the time against a
  stress, the plastic strain or the porosity, true measures in finite strains), with the
  points of a test and the gap of each run to them, their final and extreme values;
* **Tile assemblies**: exact number of the compatible assemblies of a tile set in a box
  (combinatorial metamaterials), and one assembly drawn by wave function collapse;
* **Ashby chart**: the records of a database, filtered, as a normalized chart with a
  table view (light and dark themes).

## Views in 3D

Every item of the workspace is also drawn in 3D in the page (**View in 3D** in the menu
of its chip, and below the results of Generate and Linear homogenization), with WebGL
and no library, so that the page works offline: turned by dragging, moved by
shift-dragging, zoomed by the wheel, cut by a section plane along x, y or z, the box and
each phase shown or hidden. A morphology is drawn by the interfaces of its phases (the
marching cubes of its level set, the exact facets of polycrystals, the faces of the
voxels of cells and grains), a simulation by the faces of its mesh or voxels coloured by
a field (colour map and scale), on the mesh deformed by its magnified displacement; the
faces of the box and the section show the phases or the field inside, as the sections
do. The surfaces (`morphogen.viz.surfaces`, `GET /api/surface`) hold at most 300 000
triangles: coarser grids, or simplified meshes, keep them within.

## Tools of one's own

The tabs of tools are built from a registry (`morphogen.gui.tools`): each tool declares
its form (typed fields, fields shown on conditions, items of the workspace, the
materials of their phases) and runs as a job whose progress the page follows; its
values, tables, figures, videos and files come back with an archive, and the
morphologies it makes join the workspace. A module of tools added to the package
appears in the interface by itself.
