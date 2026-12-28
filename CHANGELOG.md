# Change log

What changed from one version of morphoGen to the next, newest first. The
changes since the last version are in `changes/`, one file each.

## 1.6.0 (2026-12-29)

### Added

* The tensile anisotropy of printed IN625, AMB2022-04-MaTTO of AM Bench 2022, with its
  orientation maps read from the NIST Public Data Repository
  (`morphogen.validation.ambench_anisotropy`). A negative result: the grains, two to three
  times as long along the build direction, raise the ratio of the yield across it to that along
  it from 1.035 (texture alone) to 1.041, for 1.142 measured. NIST's compression tests, where
  the two directions change order, point to internal stresses for more than half of it.
* The fatigue benchmark of AM Bench 2025, AMB2025-03, read from the NIST Public Data Repository
  (`morphogen.validation.ambench_fatigue`): the tests of Ti-6Al-4V printed by laser, and the
  pores of four bars measured on their segmented scans, about 100 MB read out of 24 GB of
  archives. The pore that broke each bar ranks 1st, 1st, 1st and 10th of 2,223 to 4,554; the
  stresses of the four bars at their lives are predicted within 10 %, the median curve of the
  porous bars 6 to 13 % below NIST's, without a test of a porous bar but with the answers known.
* The micro-tensile specimen of AM Bench 2022, AMB2022-04-MeTT
  (`morphogen.validation.ambench_microtensile`; [theory notes](docs/theory.md) §396): a
  specimen of IN625 a fifth of a millimetre wide, meshed from its tomography, each grain with
  the strength of its Taylor factor (`taylor_factors`, in
  `morphogen.homogenization.polycrystal_yield`), pulled past its neck in finite strains with
  the law of the large bars. Its shape alone would have it behave as a large bar (951 MPa at an
  elongation of 0.24); with ten random interiors under its measured face it carries 902 ± 3 MPa
  at 0.195 ± 0.012 and breaks at 0.250 ± 0.012, for 902 MPa, 0.189 and 0.242 measured, nothing
  being fitted on it but its answers being known. The place of its neck depends on grains that
  were not measured, and the width that it loses is underestimated. Broken by the nonlocal
  damage calibrated on the bars, along its arc length, it parts at 0.255, 0.242 and 0.233 on
  three meshes, not converged.
* The sintered polyamide 12 of AM Bench 2018 (`morphogen.validation.ambench_polyamide`; [theory
  notes](docs/theory.md) §356): Young's modulus from the flat pores of the scans, against the
  tests. A negative result: these pores overestimate the anisotropy, and the bars are 6 to 22 %
  stiffer than computed.
* The printed legs of AM Bench grain by grain (`morphogen.validation.ambench_volumes`): the FFT
  solver on the grains that NIST measured in three dimensions in IN625 and IN718. IN625 yields
  4 % more across the build direction than along it, IN718 4 % less. Young's modulus of IN718
  along it is 207 GPa from the crystal, for 124 GPa reported by AMB2025-02, whose curves bend
  from the first load.
* Loading paths followed by their arc length (`NonlinearFEProblem.run(path,
  control=ArcLength(...))`; [theory notes](docs/theory.md) §351): the load factor of a
  proportional path of strains is an unknown of each step, under Crisfield's constraint on
  the fluctuation (the affine part would hide a strut that snaps), through limit points and
  snap-backs; after a failure at a kink (a law that starts to soften), the step starts
  again from the tangent ahead, in the direction along which it dissipates (measured against
  the elastic unloading of the structure as it is, plastic and damaged); where the
  tangent is indefinite (past a snap) and multigrid fails, its iterations solve a shifted
  tangent, the equilibria unchanged (`LinearSolver.solve` takes a `maxiter`).
* Bayesian calibration (`morphogen.behaviours.posterior`; §378; a section of [the
  guide](docs/bricks.md)): `infer_behaviour` gives the distribution of the parameters of a
  behaviour of bricks given its tests, `infer` that of any model, by sequential Monte
  Carlo, with priors `Uniform`, `LogUniform`, `Normal` and `LogNormal`, a noise given or
  inferred, the evidence of the model and the agreement of independent runs.
* Three more tests of the CARPIUC benchmark (Poncelet 2019) in
  `morphogen.validation.mixed_mode_tests`: two notched blocks turned or pulled while
  sheared, one sheared then pulled. The case study of [mixed-mode
  cracks](docs/case_mixed_mode.md) compares them in the terms of V&V 20 and corrects its
  conclusion: the model does not over-predict the peak shear by a quarter, as the first two
  tests let think; the five errors are +25, +26, +14, −16 and −15 %, and scatter more than
  their uncertainties allow with one modulus for the batch ([theory notes](docs/theory.md)
  §224).
* A case study, [a learned law on the loading paths of
  others](docs/case_learned_paths.md) (§380): the laws of `morphogen.learning` trained on the
  9,957 published paths of a fibre composite of Wu et al. (2020), against the network of the
  paper. They err by 1 % on random walks and by 5 to 8 % on cycles, which neither the domain nor
  the conformal band signals. `morphogen.validation.composite_paths` fetches the paths and
  that network.
* A case study, [why small printed lattices are softer than they should
  be](docs/case_pa12_lattices.md): one cell of sintered polyamide 12 at five sizes, its
  struts and its lattices (Cobian et al. 2024; §379). `morphogen.validation.
  polyamide_lattices` ships what morphoGen measured on the 256 published curves, and
  fetches them. `morphogen.lattices.SINTERED_PA12` holds the settings of such struts as
  built.
* The load of a part that turns (`structures.centrifugal`, the condition `centrifugal`), written
  for Abaqus, CalculiX and Code_Aster too.
* The interfaces of a mixture that coarsens against published simulations
  (`morphogen.validation.coarsening`, [theory notes](docs/theory.md) §390): the length, the
  mean curvature, the genus and the autocorrelations of a composition
  (`interface_statistics`), and those that Andrews, Voorhees & Thornton (2020) published
  (`coarsened_mixture`).
* The effective crack energy of a microstructure (`fracture.CrackEnergyProblem`,
  `effective_crack_energy`; [theory notes](docs/theory.md) §397): the least energy of a crack
  through a periodic cell for each normal, from the toughness of the phases, of the cleavage planes
  of the grains and of the interfaces, by maximum flow with FFTs (Schneider 2020; Ernesti &
  Schneider 2021, 2022). It comes between two bounds, to a tolerance, with the crack itself.
  The property `crack_energy` of `homogenize` and of the configurations, which needs no elastic
  moduli; the template `homogenization_crack_energy`; `examples/crack_energy.py` against the
  published values; and `graph_cut_energy`, an independent check.
* The stiffness of laminates whose plies are cracked and delaminated
  (`morphogen.laminates.cracking`: `CrackedLaminate`, `opening_compliance`, `blocks`;
  [theory notes](docs/theory.md) §368; [the
  guide](docs/laminates.md#9-cracked-plies)): the membrane compliance, the moduli and the
  thermal strains from the density of the cracks of each block of a symmetric laminate and the
  share of its interfaces that is open, by the opening of the cracks solved on the section
  between two of them in the generalized plane strain of plies at any angle, and the energy that
  new cracks release.
* The growth of these cracks (`CrackGrowth`, `fit_growth`; §369): their density under a load that
  rises, at a toughness, and under cycles by a law of Paris on the energy released, the modulus
  along the fatigue life, and the constants of the law fitted to counts of cracks at several
  loads.
* Both against tests (`morphogen.validation.ply_cracking`): the 26 cross-ply coupons of Li,
  Benedictus & Zarouchas (2022, TU Delft, CC0), fetched at run time, and the coupon L1S19 of
  NASA's CFRP data set tabulated by Chiachío et al. (2014). Without delamination the modulus is
  found, nothing fitted, within 0.5 to 1.5 points while the cracks multiply; with it, 16 of 19
  coupons lie between the laminate with its cracks alone and the one delaminated throughout as on
  its edges. The law of growth fitted at two levels of stress predicts the others nearly within
  the scatter of the coupons for the thick 90° block, less well for the thin one, and does not
  carry over from one thickness to the other.
* The shape of a deposited wall measured on its scan (`morphogen.analysis.measure_wall`,
  `WallScan`; [theory notes](docs/theory.md) §367): the positions of its faces, its thickness,
  the flat plates as stiff in tension and in bending, the waves of the faces and the thickest
  flat plate inside. The twelve welded walls are 4.9 to 6.9 mm thick and hold a plate of 54 to
  68 % of that; their measures are shipped (`waam_walls.wall_shapes`).
* The heat of a part that grows bead by bead on a substrate, as in directed energy
  deposition of a wire or a powder (`morphogen.laser.GrowingPart`, `Bead`, `straight_wall`,
  `Fixture`, `MetalProperties`; [theory notes](docs/theory.md) §365): implicit finite
  volumes in enthalpy on the cells deposited so far, with properties that depend on the
  temperature (`CARBON_STEEL`, the laws of EN 1993-1-2), latent heat, radiation and a
  fixture. It gives the temperature histories of chosen points, the interpass
  temperatures, the peak temperatures and the balance of the energy; `follow` runs a model
  of metallurgy along the histories.
* The phases and the hardness of a low-alloy steel heated and cooled many times
  (`morphogen.laser.MulticycleSteel`, `morphogen.laser.multicycle`;
  [theory notes](docs/theory.md) §366): austenite at each heating and the growth of its
  grains, ferrite, pearlite and bainite by the kinetics of Li et al. (1998), martensite and
  its tempering, along any temperature history.
* Twelve steel walls welded bead by bead, their temperatures and their hardness
  (`morphogen.validation.waam_walls`, from the Wire-arc Additive Manufacturing Open
  Repository, Zenodo 17608626, CC BY 4.0), and their [case study](docs/case_waam_walls.md).
  Calibrated on one wall, the model of the heat predicts the temperatures between the layers
  of the nine other walls with a dwell within 4 to 15 K, and misses the two walls without
  one by 48 K. The hardness is not predicted: the published laws are 49 to 74 HV off, and
  with one grain size fitted the model is no closer to the other walls than a copy of the
  measured profile.
* Slip by dislocations in crystal plasticity (`crystal_plasticity: {dislocations: {...}}`,
  `morphogen.homogenization.Dislocations`; §393), after Bovet, Chiaruttini & Vattré (2026): the
  density of each slip system hardens the others, and a thermally activated velocity gives the
  rate and the dependence on the temperature, in the finite element and FFT solvers. The field
  `dislocation_density`; the template `homogenization_dislocations`.
* Orientation volumes of serial sectioning read from the files of DREAM.3D 6
  (`morphogen.io.dream3d`, with h5py; [theory notes](docs/theory.md) §354): the whole or a box,
  from a disk or a server, their grains, volumes and intercepts, and their polycrystal for every
  solver.
* The grain structures of printed parts computed by ExaCA, read as polycrystals
  (`morphogen.io.read_exaca`, `GrainVolume`; [measures](docs/measures.md), [theory
  notes](docs/theory.md) §92): its volumes (`.vtk`, or `.vti` as the workflow Myna writes
  them) with the table of their orientations. A volume gives its parts (`crop`, `trim`), its
  grains with their numbers, orientations, sizes and origins (nucleated in the liquid or
  not), their profile along the height, their pole figures, its horizontal sections as the
  grains of an EBSD map, and the polycrystal for the solvers. Checked on the six volumes of
  the dataset of Knapp, Coleman & Rolchigo (2025), of about 90 million voxels each.
* `NonlinearFFTProblem(preconditioner="factorized")`: loading paths on images that are nearly all
  pores, preconditioned by the factorized elastic stiffness of their solid instead of a homogeneous
  medium (§386): the same solution in 6 iterations instead of 73 on the elastic path of its test.
* Fatigue indicator parameters of crystal plasticity
  (`morphogen.homogenization.fatigue_indicators`; §388): the net slips and the stresses normal
  to the slip planes at the peak and the valley of a cycle, kept along the paths of the finite
  element and FFT solvers (`SlipHistory`); the crystallographic parameter of Fatemi and Socie
  (`fatemi_socie_indicator`, `cycle_indicators`); its means over the slip bands of the grains
  of a voxel image, their sub-bands and the grains (`SlipBands`), the highest grains of an
  ensemble; Gumbel's and Fréchet's laws of the extremes (`fit_extremes`, `ExtremeValueLaw`)
  by maximum likelihood, by the highest values of a sample and by the plotted line, and what
  they give over larger volumes. The steps given to a `monitor` carry the internal variables
  (`StepState.state`).
* The published volumes of PRISMS-Fatigue (`morphogen.validation.prisms_fatigue`; §388):
  aluminium 7075-T6 cycled at ±0.7 %, fetched at run time from Materials Commons. From their
  slips, the highest of 22 269 grains fall on the published figure; four of the volumes cycled
  by the FFT solver rank their grains as published (0.998) with median ratios of 0.997 to
  1.008, the highest grain 14 and 22 % low in two of them, probably for want of a backstress
  that saturates.
* Parts too large for one machine (`solver="feti"`, `morphogen.structures.Domains`; §394, [large
  parts and clusters](docs/structures.md#large-parts-and-clusters)): the mesh is cut into
  subdomains that keep each grain whole, and an adaptive multipreconditioned FETI method solves
  for the forces between them, on threads or on the ranks of MPI (`mpirun -n 32 morphogen
  structure part.yaml --mpi`). `morphogen submit` writes the MPI job of a part for the usual
  schedulers (`--launcher`). On one machine the multigrid solver stays the faster.
* The stress of each grain of a part whose grains are not meshed (`morphogen.homogenization.
  Polycrystal`, `morphogen.structures.part_grains`, `grain_stresses`; [theory
  notes](docs/theory.md) §391, [parts made of grains](docs/structures.md#parts-made-of-grains)).
  The part is analysed with the self-consistent behaviour of its polycrystal; the grains are
  drawn in it, of a size that may vary (`graded_size`), and the stress of each follows from the
  strain around it, its orientation and its neighbours, in closed form. Against full fields of a
  nickel alloy in elastic tension the von Mises stress of the grains is 4.2 % off (root mean
  square), 6.4 % without the neighbours and 17 % if each grain had the macroscopic stress.
  `largest_grain` gives the law of the largest over the parts that one can draw. In
  configurations, a `polycrystal` material and a section `grains`; the template
  `structure_polycrystal`.
* Grains inside a part, meshed and computed one by one (`morphogen.mesh.grains.grain_mesh`,
  `morphogen.structures.analyze_grains`; §392): the CAD kernel cuts the part along its grains,
  up to a few hundred of them, and each has its crystal. It is the one to use for a wall of a
  few grains.
* The grains of a printed layer grown from its melting history, as a simulation of the pool gives it
  (`LaserGrains.grow`; [theory notes](docs/theory.md) §403): where, when and how often each cell
  melts and how fast it cools, in place of a pool of given shape. `morphogen.io.read_melting_history`
  reads the files that ExaCA takes (`.csv`, zipped or in an archive, and `.catemp`), whole or in part,
  and `MeltingHistory.tracks` measures the width, depth, length, speed and cooling rate of the pool of
  each track. On the history of the calibration part of Rolchigo, Knapp & Coleman (2026), 64 million
  lines, with nothing fitted, the grains of ferrite are 265 µm² on average for 263.7 measured.
* Packings of non-convex particles given by implicit functions
  (`morphogen.models.implicit_particles`; [theory notes](docs/theory.md) §347): shapes from
  functions of their frames (spheres, tori, dumbbells, the distance to a closed triangle
  surface, or one's own), a certified test of their overlaps by an octree pruned by the
  slope of the functions (after Aebersold, Bräunlich and Fuge 2026), the smooth measure of
  their interpenetration with its derivatives with respect to their translations and
  rotations, packings by random sequential addition and by relaxation as they grow, and
  the realization `ImplicitParticleStructure` (its function at any point, voxels, exact
  meshes, files).
* Infill patterns of the toolpaths (`printing.toolpath(..., pattern=)`, `models.infills`;
  §374): `lines`, `grid`, `triangles`, `trihexagon`, `cubic`, `quarter_cubic`, `octet`,
  `gyroid` and `concentric` beside the zig-zag, which stays the default, all laying the
  density asked; and `overlap`, how far the infill enters the last perimeter (1, the
  default, as before).
* Fibres of kidney-shaped section (the model `kidney_fibers`; [theory notes](docs/theory.md)
  §384): long parallel fibres whose section is a circular arc thickened on both sides, the beans of
  the carbon fibres spun into a coagulating bath, a disc and a capsule among them. Their exact
  distances pack them at random up to 0.75, their directions free, and give their voxels, meshes and
  implicit functions; area, perimeter and specific surface in closed form.
* Laser toolpaths written as commands point by point (`.csv`, `.h5`: the position, the power
  and the triggers every 10 µs, the format of NIST's public records) by `Toolpath.write` and
  `morphogen.io.write_xypt`, and read back by `read_xypt` and `xypt_toolpath` (§372).
* The grains of a metal printed by laser, grown from its scan (the model `laser_grains` and its
  template; [theory notes](docs/theory.md) §355): each track melts again what lies under its pool,
  and the dendrites grow from the crystals at its border, computed event by event without a time
  step. Compared with the maps of IN625 of AM Bench 2022 (`morphogen.validation.ambench_grains`):
  the columns and the texture come out of the measured melt pool alone, the sizes only once a
  density of nuclei is fitted.
* Fillets at the nodes of strut lattices (`strut_lattice` `fillet`;
  [theory notes](docs/theory.md) §349): the smooth union of the struts by the polynomial
  smooth minimum of Quilez, of a width over their radius (`morphogen.models.fillets`:
  `FilletedUnion`, its function exact at any point, voxels, files), with lattices of a
  given density whose fillets are counted in; checked against the octet trusses of Latture
  et al. (2018), whose fillets of radius 2r hold the material of a width 2r.
* Tolerances of printed lattices (`morphogen.lattices.ToleranceStudy`;
  [theory notes](docs/theory.md) §346): the probability that a lattice structure whose
  struts are printed with random radii (a tolerance and a mean deviation per family, per
  strut or shared by the family) misses a limit of its compliance or of a displacement, by
  Monte Carlo with a smoothed indicator and its pathwise derivatives with respect to the
  tolerances, the deviations and the nominal radii (`failure`; after Aebersold, Bräunlich
  and Fuge 2026), beside the count of failures and the likelihood ratio, which is far
  noisier; by FORM (`form`); and the loosest tolerances for a target probability
  (`allocate`, by MMA or bisection).
* Four more cells of struts, everywhere a cell has a name (models, structures, frames, the
  interface and the links to CAD programs): `fluorite` (the rhombic dodecahedron moved by half
  an edge), `truncated_cube`, `isotruss` (Messner 2016) and `weaire_phelan` (cells of
  equal volumes, their faces flat). The isotruss is isotropic when its struts along the axes
  are thinner, by a structure of two families ([lattices](docs/lattices.md)).
* Strut lattices of three cell sizes (`StrutLattice(cell_size=(a, b, c))`; [theory
  notes](docs/theory.md) §411): the cell stretched along its axes, its struts still round, the
  radius of a volume fraction solved on the stretched cell. `design.Framework.lattice` takes
  three sizes too.
* Limit analysis of periodic cells: the domain of strength of cells of rigid and
  perfectly plastic phases (von Mises's or Drucker and Prager's criterion, pores) between
  a static and a kinematic bound, by second-order cone programs on the same mesh of
  simplices (`morphogen.homogenization.LimitAnalysis`, `LimitCell`, and
  `morphogen.homogenization.limit_analysis`; [theory notes](docs/theory.md) §338). The
  static bound is a stress field linear in each element, in equilibrium, its tractions
  continuous and periodic, and the criterion holding at its vertices. The kinematic bound is
  a periodic velocity quadratic in each element and the power it dissipates. They give
  the limit along a direction of macroscopic stress (`strength`, some components free if
  asked), the macroscopic dissipation of a strain rate (`support`) and the domain in a
  plane of two components (`domain`). Cells are images (pixels cut into four or two
  triangles, voxels into six tetrahedra, `refine`) or meshes of triangles or tetrahedra
  with matching faces, in plane strain, plane stress or 3D. The solver is Clarabel, the
  new optional dependency `conic` (in `all`; `morphogen doctor` reports it).
* The domain of strength of periodic plates in their resultants `N11` ... `M12`, by the
  same bounds on the cell of their whole thickness (the kind `"plate"`; §339).
* The limit analysis of periodic frames of struts (`FrameLimitAnalysis`, §340): the static
  program over the forces of the struts in equilibrium at their nodes is exact for the
  frame. Walls of rectangular section have their exact domain of axial force and moment.
  Circular struts have their domain (`disk_interaction`) bracketed by two polygons, with
  the torque joined to them.
* Published datasets of Materials Commons, the repository of the PRISMS Center, read file by
  file (`morphogen.validation.materials_commons`: `folder`, `fetch`, `content`, `licence`):
  the site offers a dataset as one archive, of 40 GB for a set of tomographies, its interface
  for programs each of its files alone, without an account. Each file is checked against the
  size and the MD5 sum that the dataset publishes.
* Melt pools of laser tracks, in conduction and with a keyhole, and the metal that
  overlapping tracks leave unmelted (`morphogen.laser.meltpool`; [theory
  notes](docs/theory.md) §370; [the page of laser
  treatment](docs/laser.md#melt-pools-keyholes-and-lack-of-fusion)): `melt_pool`,
  `fit_melt_pools`, `fusion_index`, `unmelted_fraction` and `track_stack`, for IN718, IN625,
  Ti-6Al-4V, 316L or an alloy of one's own; `moving_source` spreads its heat over a depth
  (`penetration`). Compared with the tracks of NIST's AM-Bench
  (`morphogen.validation.melt_pools`): widths and depths within 14 % on the IN718 tracks it
  was fitted on, up to 30 % off on IN625 without a new fit, and lengths too short by 14 to
  54 %. The lack of fusion, with the pools of Tang et al. (2017), gives 76 measured densities
  to 1.7 points (root mean square).
* Mixed boundary conditions along loading paths (`NonlinearFEProblem(mesh, materials,
  "mixed")`; [theory notes](docs/theory.md) §350): on each face of the box the normal
  displacement follows the macroscopic strain and the tangential one is free, so that a
  specimen meshed in a box wider than itself is compressed between frictionless platens;
  the rigid motions that its faces leave free are held at three nodes, each the one that
  holds most firmly. Every component of such a path is a strain, its shears zero.
* Four public records of NIST's Materials Data Repository measured again, each with its example:
    * the elastic strains of the 605 grains of a Ti-7Al specimen under load (Turner et al. 2016;
      `morphogen.validation.grain_strains`, `examples/ti7al_grains.py`, §382). The neighbours of a
      grain raise the rank correlation from 0.42 to 0.71 at 181 MPa where the shapes are known; at
      496 MPa slip gives the strains their spread, and hardly ranks the grains better;
    * a carbon-fibre ply from the constants of its fibre and resin (`morphogen.validation.carbon_ply`,
      `examples/carbon_ply.py`, §384), its bean-shaped sections measured on a micrograph: with the
      shear modulus of the resin by torsion every constant is within the spread of the tests; the
      beans raise the axial shear modulus by 3 %, and nothing else;
    * the pole figures of a 1008 steel sheet stretched along five paths (Creuziger et al. 2014;
      `morphogen.validation.steel_texture`, `examples/steel_texture.py`, §385), against crystal
      plasticity in the full field and the authors' self-consistent model;
    * an open-cell aluminium foam and two printed copies of it, crushed (Matheson et al. 2017;
      `morphogen.validation.foam_crush`, `examples/foam_crush.py`, §386): their scale, their likeness
      and the loads of their first collapse, 9 % above the test for the cast foam.
* Geometrically nonlinear frames of struts (`morphogen.lattices.NonlinearFrame`;
  [theory notes](docs/theory.md) §350): corotational Timoshenko beams on the frames of the
  buckling analysis, large rotations, rigid, stiffened or pinned joints, paths of prescribed
  displacements through buckling and beyond (a predictor, descent steps and a line search
  on the energy keep them on stable equilibria), imperfections of buckling modes, and the
  strains of the struts, rotations of the nodes and deflections that Latture et al. (2018)
  measured; their octet trusses in compression reproduced with their beam models, and
  compared, sharp and filleted, with the continuum at finite strains. Struts that break
  (`NonlinearFrame.path(rupture=...)`, `NonlinearFrame.surface_strains`): a beam whose
  surface reaches a rupture strain in tension keeps a residual of its stiffness, and the
  frame finds its equilibrium again at the same displacements until no other breaks.
  Latture et al.'s trusses rerun between frictionless platens, their resin plastic and
  breaking: they fail as the tests did, by their edge struts normal to the load, at strains
  of 0.030 to 0.038; fillets raise the peak by 7 to 9 % in the continuum, against the 20 %
  measured.
* A nonlocal ductile damage (`DuctileDamage(length=...)`): Lemaitre's damage grows at its
  point without bound, the source of an implicit-gradient field that degrades the stress,
  settled between the equilibria of each step on meshes; the energy to break a bar no
  longer goes with its elements. Along an arc length, once it grows, each step is predicted
  from the last one with its field, the passes are mixed (Anderson), and a step that only
  unloads the damaged structure elastically is given up: the paths no longer leave the
  fracture for that branch.
* The order of the paths of a toolpath (`toolpath(..., order="ranks")` or `"free"`,
  `Toolpath.ordered`; [printing](docs/printing.md#toolpaths), [theory notes](docs/theory.md)
  §203): the moves between the paths, which print nothing, are shortened by a search from
  nearest path to nearest path, then 2-opt and moves of short runs of paths. The contours
  stay before the hatches or the infill, rank by rank from the boundary inwards or mixed.
  `Toolpath.travel` and `ToolpathLayer.travel` give the length of these moves: for a bcc
  lattice of 10 mm by laser, 277 m as traced and 54 m once ordered, for 136 m of contours
  and hatches. By default the paths are printed as traced, as before. In a configuration:
  `outputs.toolpath: {order: ranks}`.
* Parts and channels as built by powder bed fusion (`morphogen.printing.as_built_part`,
  `as_built_channel`; §371; [the page of
  printing](docs/printing.md#parts-and-channels-as-built)): surfaces moved by their slope,
  for structures, voxel images and triangle surfaces, and `compensated_channel`, the
  section to draw so that a channel is built round. `AsBuilt` gains the terms `sink` and
  `in_plane`, off by default. Fitted on the channels of four parts scanned by NIST
  (`morphogen.validation.overhangs`) to 8 to 10 µm; the page gives its limits.
* popLA's files of textures (`morphogen.io.popla`, §385): measured pole figures (`.epf`) and lists of
  weighted orientations (`.wts`, `.tex`).
* Fatigue from the pores of a scan (`morphogen.homogenization.pore_fatigue`; [theory
  notes](docs/theory.md) §352; [a paragraph of the page of
  fracture](docs/fracture.md)): the severity of each pore from its projected `√area`, its
  distance to the surface and the stress there (`Pores`, from a labelled image or for a round
  bar in tension or rotating bending), by its stress intensity factor or by the fatigue limits
  of Murakami and El Haddad; Gumbel's law of the largest pore of a volume (`fit_largest`); the
  S–N curve of the porous alloy from that of the sound one (`PorousCurve`); Paris' law from
  the pore, a lower bound of the life (`growth_life`).
* The bars of ULTEM 9085 of Forés-Garriga et al. (2020), solid and with air gaps, against their
  beads (`validation.printed_bars`, §375): with a rounding and a modulus of the beads that come
  from solid bars, the fifteen moduli of the sparse bars are found within 19 % on average
  (−38 % to +6 %, all but one too soft). `examples/infill_ranking.py` asks the table of
  Aktepe & Ergün (2026) whether the infill patterns of PLA+ bars rank by stiffness.
* Printed beads (`models.PrintedBeads`, the model `printed_beads`, and `BeadStructure`;
  [theory notes](docs/theory.md) §373): the solid that the beads of material extrusion leave,
  gaps included. Beads of a width and a height, their section a rectangle with rounded
  corners, lie along rasters turned from layer to layer (density or air gap, stagger) or along
  infill patterns, in periodic cells or free boxes. The volume fractions of the lines and of
  the grid are exact. `printing.printed_solid` gives the same solid for a toolpath or for a
  file of G-code, whose bead heights it finds from what lies under each path, and their
  widths from the filament pushed.
  `homogenization.gaps.gap_sample` keeps, in the stiffness and the conductivity by the FFT, the
  gaps beside the contacts of the beads that are thinner than the voxels, which an image alone
  closes; the runs of a configuration do it by themselves. `bonded_width` and `bonded_height`
  set how far touching beads fuse, beyond or short of the flats that touch, and
  `PrintedBeads.with_voids` the rounding that then leaves the voids of a part.
* [Printed concrete, its layer interfaces from one bending test](docs/case_printed_concrete.md)
  (`validation.printed_concrete`, [theory notes](docs/theory.md) §413): 3849 specimens of the open
  interlaboratory study of RILEM TC 304-ADC, shipped without its laboratories. The strengths of
  the bulk and of the interface come from three-point bending, the other tests are predictions:
  four-point bending is 13 % too strong for cast beams and 10 % across the layers, splitting 42 and
  30 %, and the loss of stiffness of the printed specimens stays unexplained. `CrackPlane` opens
  one cohesive crack at mid-span of a beam, in milliseconds.
* NIST's printed polycarbonate, the benchmark AMB2018-03 (Cole et al. 2020;
  `validation.printed_polycarbonate`, §381), and a case study, [printed polycarbonate, its
  stiffness from its pores and its bonds](docs/case_printed_polycarbonate.md). `bead_section`
  gives the beads that leave a porosity, for the height bonded that it implies or another one;
  `bead_image` and `bead_stiffness` give their cell, the thin ends of the pores kept open: an
  image that closes them is 17 % too stiff across the beads with 128 voxels in a pitch.
  `compare_moduli` sets the cell against the tests at 0, 45 and 90 degrees from the beads.
  With the polymer that the test along the beads demands, the other two are within the
  validation uncertainty; the moulded polymer is a quarter too stiff along the beads.
* Seventeen printed steel lattices against the surfaces they were printed from
  (`morphogen.validation.printed_lattices`, [theory notes](docs/theory.md) §387): the
  tomographies of the dataset LatticeAlign (Amano 2026) fetched slice by slice, laid on their
  design (`place`), and how far their surfaces stand from it by the direction they face
  (`deviations`, `slope_profile`, `fit_law`), the build direction found from the scan. The
  measures of the seventeen are in the package (`measured_lattices`) and give the surface as
  built of each steel (`steel_surface`, an `AsBuilt`): the 4340 cubes are 3 to 8 % lighter than
  drawn, the 316L ones 4 to 19 % heavier. The law of a steel, fitted on two kinds of cells,
  gives the stiffness of the third as its scans do within 4 % (4340) and 8 % (316L) root mean
  square, where the design as drawn is 13 to 17 % off.
* The surfaces written for printing keep their sharp edges and their rims on the faces of
  the box (`morphogen.mesh.surface.sharpened`, after the feature meshing of the same
  paper): `part_surface(..., sharp=None)` and `write_part(..., sharp=None)` restore them
  by default, closed and oriented; `sharp=False` keeps the surface of the marching cubes.
* Four public datasets to check morphoGen against, each with its module and its example:
    * the 120,000 plane cells grown by reaction and diffusion of Deng et al. (2026;
      `morphogen.validation.reaction_cells`, `examples/reaction_cells.py`, §407): what the moduli of
      the record are over (two scales are mixed in its shear moduli), the stiffness of its cells
      converged (−0.9 % at the median) and, with the elements of its authors, its published moduli
      to a millionth (`as_published`), and cells grown from its parameters with its densities and
      its wavelengths;
    * the permeability of two sandstones (Andrä et al. 2013; Esteves Ferreira et al. 2023;
      `morphogen.validation.digital_rocks`, `examples/rock_permeability.py`, §408): the Fontainebleau
      image between the two published codes, and what its voxels add, about a quarter; a Castlegate
      plug, 1.9 times its laboratory value (1.4 to 1.5 without the error of the voxels);
    * a polyurethane foam compressed under the scanner (Ruf & Steeb 2023;
      `morphogen.validation.foam_scans`, `examples/foam_scans.py`, §409): its struts measured on the
      gray levels of the scan and compressed as a frame. An elastic polymer does not give the shape
      of the load curve. The three-pointed, flared sections of the ligaments of Gong et al.
      (2005; `flare`, `kelvin_modulus`) would make the frame 3.4 times stiffer;
    * a porous polycrystal of ice in creep (Védrine et al. 2025; `morphogen.validation.porous_ice`,
      `examples/porous_ice.py`, §410): one crystal exact, and a bound on the stress of a dense
      polycrystal (`uniform_strain`), which the published stress passes: the law of the record is not
      the one that was computed.
* The random fatigue limit (`morphogen.homogenization.random_fatigue_limit`; [theory
  notes](docs/theory.md) §389): the model of Pascual and Meeker (1999),
  `ln N = β0 + β1 ln(S − γ) + e` with a fatigue limit `γ` of each specimen, Weibull,
  lognormal, normal, constant or none, fitted by maximum likelihood with the run-outs kept
  (`fit_random_limit`, `RandomLimit`, `RandomLimitFit`): strengths at a life with their
  quantiles, mean and scatter over the specimens, intervals by the profile of the
  likelihood, specimens of several sizes by the weakest link; and the staircase of Dixon and
  Mood (`staircase`). Checked against the preprint of Pascual and Meeker on their laminate
  panels, to the digits printed.
* The fatigue of 316L printed by laser powder bed fusion against its diameter
  (`morphogen.validation.diameter_fatigue`; [theory notes](docs/theory.md) §389): the
  strengths at 10⁸ cycles of Trombley et al. (2025) at 5.0, 2.5 and 1.5 mm found again from
  their tests, read at run time from Materials Commons (dataset 2564, no licence stated:
  never shipped), with the calculator of the authors; and the size effect predicted, group
  from group, by the weakest link on the areas and the volumes, by the residual stress as a
  mean stress (Goodman, Gerber, Smith–Watson–Topper, a line calibrated on relieved
  specimens) and by both, with intervals (`explain`), and what the data cannot tell. A
  paragraph on it in [the fatigue of titanium lattices](docs/case_fatigue.md), section 5.
* The permeability of a rock image (`validation.digital_rocks.permeability`, §408), its faces joined,
  mirrored or open to layers of fluid, its voxels divided.
* Shape sensitivities on conforming meshes (`morphogen.optimization.shape`;
  [theory notes](docs/theory.md) §345): the velocity of the nodes of the interfaces under a
  parameter of the geometry (`shape_velocity`: a uniform offset of the phase, the leaves of
  a part or of a combination by name, any parameter by the finite differences of its
  structure, `parameter_speed`), which follows both faces of a sharp edge; the derivatives
  of the homogenized stiffness and conductivity tensors of a finite element problem under
  it (`tensor_sensitivity`: the energy of the elements of the moved mesh, the fields held,
  exact for the discrete tensor, without an adjoint solve) and of the volumes
  (`volume_sensitivity`). A laminate: its exact derivatives to 10⁻⁸; a gyroid sheet with
  curved elements: within 0.3 % of the differences of meshes made afresh.
* Sharp edges and named faces of the combinations of implicit functions: the function of a
  part (its shape, infill, shell, skins and supports) or of a union, intersection,
  difference or complement of models is a tree of smooth leaves
  (`morphogen.models.trees.Tree`, `Leaf`, `tree_of`; `Microstructure.implicit_tree`), whose
  winning margins (after Aebersold, Bräunlich and Fuge 2026), signs and dominations tell
  which leaf bounds the phase where ([theory notes](docs/theory.md) §344). The conforming
  meshes of parts and combinations, on the grid and on the exact route, cut the box by each
  leaf in turn where it may decide the phase and keep the lines where two leaves meet as
  sharp edges, which the curved 10-node elements follow; the faces of their interfaces are
  named after their leaves (`TetMesh.faces`, `face_leaves`, `leaf_names`,
  `TetMesh.named_faces()`: the shape, infill, shell and skins of a part, the components of
  a combination). The Steinmetz solid of two cylinders: its volume within 1.8·10⁻⁶ with
  curved elements, against 4.2·10⁻⁵ with the edges rounded and three times more elements.
* The laws of sheets from their measured fields and the force (`morphogen.behaviours.identify_fields`;
  [theory notes](docs/theory.md) §404; [behaviours](docs/behaviours.md)): the virtual fields method
  in finite strains, with the sensitivity-based virtual fields of Marek et al. (2017, 2019, 2020)
  and exact derivatives. `FieldTest` takes the displacements of image correlation,
  `HyperelasticSheet` and `laser.PlasticSheet` (Ludwik, Voce, Swift; von Mises, Hill, Yld2000-2d)
  are the laws. On the public simulated tests of notched sheets of A. Marek
  (`validation.notched_sheets`), measured through virtual cameras, the flow curve is found
  within 0.18 %, and the ten parameters of an anisotropic sheet with its yield stresses within
  0.6 %.
* The laws of a laser track and of the metal beside it from one tension test, and
  `laser.pattern_test`, which tells beforehand whether a pattern allows it ([theory
  notes](docs/theory.md) §405; [laser treatment](docs/laser.md)). In simulation, a gently
  corrugated track gives both laws within 1.7 and 3.6 %; a straight one along the pull does not
  hold them apart once the measure is noisy, and parallel tracks across the width never yield.
  `examples/laser_identification.py` compares the patterns.
* The T-shaped specimen of the polyurethane adhesive of Nowak et al. (2026)
  (`validation.fetch_polyurethane_fields`, `polyurethane_field_test`; [theory
  notes](docs/theory.md) §406; [case study](docs/case_polyurethane.md)): Yeoh's law from its
  published fields predicts the eighteen dumb-bells within 5 to 7 %; Mooney and Rivlin's is not
  determined by the test, and the published parameters are not found again.
* Slip resistances that depend on the size of the grains along each slip direction
  (`crystal_plasticity: {hall_petch: {k, lengths, cells}}`, `HallPetch`; [theory
  notes](docs/theory.md) §353): Hall and Petch's law with the mean chord of an elongated grain
  along the direction, or of the solidification cells of a printed alloy, in the finite
  elements and the FFT solver; and the yield stress in tension of a textured polycrystal
  between the bounds of Sachs and Taylor (`morphogen.homogenization.polycrystal_yield`).
* Stacking sequences by integer programming (`morphogen.laminates.optimize.milp_laminate`;
  [theory notes](docs/theory.md) §341; [the page of
  laminates](docs/laminates.md#3-choosing-plies-and-stacking-them)), after Haftka & Walsh
  (1992) and Nagendra, Haftka & Gürdal (1992): the best stack of a `LaminateDesign`
  proven, where the genetic algorithm finds good ones. A symmetric stack is a path of
  binary variables from its mid-plane outwards, each laying an allele from a height (in
  plies, or in a common divisor of their thicknesses where the bending stiffness counts),
  so that `A`, `D`, the mass, the thickness, the cost and Whitney's buckling are linear in
  them, and the rules of design are rows: balance, contiguity (across the mid-plane, where
  the innermost plies double), shares, outer angles, positions, numbers of plies. An
  unsymmetric stack has a path for each total thickness. The constraints that are not
  linear (the strength of the load cases, the moduli of the membrane, `buckling="ritz"`)
  are checked on each optimum, which is cut off when it fails, with every stack of its
  plies where the failure does not depend on their order, and the program solved again;
  an objective that is not linear takes every stack that meets the rules in turn. Whitney's
  buckling holds the rows of the modes `m, n <= 8` to start with, and the critical mode of
  an optimum is added where they lack it, the program solved again. HiGHS solves the
  programs (`scipy.optimize.milp`, no new dependency), to a relative gap of 10⁻⁹; the
  result is that of `optimize_laminate`, with what the programs proved (`MILPReport`: the
  status, the bound, the gap, the programs, cuts, nodes and modes added). The stack
  of §230 is proven in one program; on small designs the optimum is that of the
  enumeration of every stack; 64 plies of stacks of two are proven in 17 nodes, above the
  best of the genetic algorithm. Against the two papers (Haftka & Walsh's values from
  their report, NASA TM-104033, 1991), in their units: the formulation is theirs (their
  ply-identity binaries are the arcs of the path, the rows of contiguity Nagendra et al.'s
  Eqs. 16–17 at every height), and the optima they print come out, the 16-ply stacks of
  largest buckling load from `Ny/Nx` = 0.125 to 2.45, with the contiguity or a smallest
  `A11`, the fewest plies under a buckling load, the 48-ply stacks of two plies; every
  optimum of Nagendra et al. is that of the enumeration of its 3¹² stacks. Better stacks
  than those printed: for the buckling alone at `Ny/Nx` = 0.25 (0.017 %; the stack printed
  is the optimum with the contiguity), and under the strain limits and the contiguity at
  0.125 and 0.25 (0.03 % over their genetic algorithm, 0.05 % and 0.45 % over their
  linearized programs). Not in `milp_laminate`: Haftka & Walsh's ties broken by the largest
  load factor among the thinnest stacks (a second program does it), and Nagendra et al.'s
  strain limits with their objective of failure, open (the tests reach their exact optimum
  by the compositions, whose strains do not depend on the order of the plies). Some of
  their numbers are not those of their stacks: 1.02 for 1.033 at `Ny` = 45 lb/in in Haftka &
  Walsh's Fig. 5, and the strains of four rows of Nagendra et al.'s Table 1. New public
  names: `laminates.optimize.milp_laminate` and `laminates.optimize.MILPReport`;
  `OptimizationResult` takes the field `solver`.
* The stereom of sea urchins (`models.Stereom`, the model and the template `stereom`; [theory
  notes](docs/theory.md) §402): the porous calcite of echinoderms as layers of Primitive-like,
  Diamond-like and disordered networks that merge into one connected solid, each a nodal network
  on an oriented lattice displaced by a smooth random field. The solid fraction is exact at every
  height, across the transitions and in graded layers. `validation.sea_urchin` sets it against the
  24 samples and the public scan of Jessop et al. (2024): the surface, the widths of the
  trabeculae and the conduction are found within 12 %, the pores 4 to 14 % too narrow.
* `read_stl` reads STL files of text.
* The struts of an open foam or of a printed lattice from its image (`morphogen.analysis.strut_network`,
  §409): the nodes, the struts and their sections, on a segmented image or on gray levels where the
  struts are a few voxels wide; `StrutNetwork.frame` makes them a frame for the solvers of
  `morphogen.lattices`.
* Meshes of two phases without MMG (`morphogen.mesh.stuffed_mesh`;
  [theory notes](docs/theory.md) §348): isosurface stuffing (Labelle and Shewchuk 2007) of
  a body-centred cubic lattice that fills the box, its vertices near the surface warped
  onto it one after the other with the thresholds of the paper for one phase or both, its
  tetrahedra cut by the paper's stencils (its parity rule for the diagonals), conforming
  across the surface and the periodic faces, the dihedral angles off the faces of the box
  within the paper's bounds (9.3–161.6° for one phase, 7.7–168.0° for two), with 4-node or
  curved 10-node elements, in seconds where MMG takes a minute or two, and
  `dihedral_angles` to measure them.
* The synthetic scans of plies of Creveling et al. (2019), whose fibres are known one by one, in
  `morphogen.validation.fibre_scans` (`fetch_creveling`, `creveling_stack`, `compare_tracks`,
  `track_errors`) and in `examples/fibre_scans.py` (§383): from 8.8 pixels across, every fibre is
  followed whole, up to 60° from the axis. By the measures of their paper, more fibres of the plies
  at an angle are found than by their own algorithm, but the centres are less exact on the finest
  scans.
* The behaviour of thermoplastic polymers, viscoelastic and viscoplastic
  (`Material(thermoplastic=...)`, `morphogen.homogenization.thermoplastics`; [theory
  notes](docs/theory.md) §376), after Nguyen et al. (2016): Maxwell branches in volume and
  in shear, yield stresses of their own in tension and in compression, a flow that depends
  on the pressure and on the rate, a kinematic hardening. It works in small and finite
  strains, at a material point, by finite elements and on voxels. Two published sets
  describe laser-sintered polyamide 12 along its layers' normal and across it
  (`pa12_vertical`, `pa12_horizontal`; Wu et al. 2023). `identify_references` finds its
  parameters by their names, and `Thermoplastic.uniaxial` runs a tension or a compression
  in about a millisecond.
* Its thermomechanical extension (§377), after Jinaga et al. (2025): moduli that change
  with the strain and its sign, relaxation times and yield stresses that follow the
  temperature, Mullins' softening under cycles, and self-heating. The published
  `polypropylene` (−10 °C to 70 °C) and thermoplastic `polyurethane` come with it.
* Cracks measured in the tomography of a thin wall (`morphogen.analysis`; [theory
  notes](docs/theory.md) §360; [the page of
  measures](docs/measures.md#cracks-found-in-the-tomography-of-a-wall)). `register_wall` lays the
  toolpath of a wall on its scan, `straighten_wall` samples the wall in its own frame
  (`StraightenedWall`: its faces, its thickness, the flat sheet of its middle), and `find_cracks`
  finds the cracks of the sheet, narrower than a voxel, with their lengths, angles and
  openings (`CrackMap`); `false_cracks` counts what noise alone would give,
  `openings_through` and `crack_limits` follow the cracks through the thickness. The map gives
  its density, the model `cracks` fitted to it (`CrackMap.model`) and the stiffness left to
  the wall (`CrackMap.stiffness`, §361): the cracks as they lie, through the wall or inside it,
  by the FFT solver, extrapolated to cracks without width.
* Deposited walls as built (`morphogen.printing.DepositedWall`, `FaceRelief`, `section_moduli`;
  §362): the ripple of the layers and the random relief of each face, identified on the faces of
  a straightened scan, drawn again as periodic walls and voxels, and the even plates of the
  same stiffness; `COUPONS_316L`, four walls of 316L identified on public scans.
* The heat of directed energy deposition (`morphogen.laser.deposition_heat`; §363): the
  temperature of a plate under a beam that follows any path (`path_temperature`), the places of
  thermocouples found from what they read during the first layers (`locate_sensors`), and a wall
  that grows layer by layer on its plate (`grow_wall`, `BasePlate`; `growing_wall_profile` in
  closed form).
* Toolpaths of deposition (§364): `morphogen.io.read_automationml` reads those that planners write
  in AutomationML (`.aml`), with their speeds, powers and dwells.
* A case study, [thin walls built by laser, sound and cracked](docs/case_ded_walls.md), on
  thirteen coupons of 316L (Gonzalez-Val et al. 2021, Zenodo, CC BY 4.0): six of them are
  cracked, which their record does not say. `morphogen.validation.ded_coupons` reads their
  toolpaths, tomographies and process logs out of their archive, and holds what morphoGen
  measured in them.
* Binary designs by sequential integer linear programs: TOBS (topology optimization of
  binary structures, Sivapuram & Picelli 2018), `method="tobs"` of `CellOptimization` and
  of `UnitOptimization`. The voxels stay solid or void, and the units kept or removed
  (presences 0 or 1, without projection), at every iteration; each step is an integer
  linear program of the linearized objective and constraints, solved by HiGHS
  (`scipy.optimize.milp`, no new dependency) on the orbits of the symmetry of the cell,
  with the constraints relaxed toward their bounds (`relaxation`), a limit of the flips
  (`flip_limit`) and, where no step meets the constraints, the step of their least
  violation; it stops when the objective settles (`window`, `tolerance`: 0.001 by default
  for TOBS), and returns the best design evaluated that meets the constraints. The flip
  estimates are the mutual energies of the solid voxels, none of their own on the void
  (whose tangents overestimate a flip), filtered and averaged with those of the iteration
  before; a unit's are the changes of the scales of its voxels with and without it (for
  units, a filter of their radius and 5 % of flips by default; motions, turns and weights
  are refused). The history keeps the voxels or units added and removed. On 32² cells, 96 %
  of the bounds of Hashin and Shtrikman, within 2 to 3 % of BESO and MMA (in space, it
  trails MMA); on the units in place of the ground sets of §323, the largest conductivity
  along x reaches 0.24, 0.30 and 0.73 of the bound of Wiener (particles, fibres, grains)
  against MMA's 0.24, 0.31 and 0.65, and the conductors insulated across 0.41, 0.64 and
  1.03 of their targets along x against 0.96, 0.79 and 0.88 ([theory notes](docs/theory.md)
  §342). Checked against its three papers (Sivapuram & Picelli 2018; Sivapuram, Picelli &
  Xie 2018; Picelli, Sivapuram & Xie 2021, whose listing is their code): the cells of
  section 6.1 of the second, posed as theirs on 100² voxels, come within 0.9 % of their bulk
  modulus, D33 and conductivities (slow tests), while its problems of least volume, with
  constraints of isotropy, stay open; the departures from the papers are stated with their
  numbers (no estimate of its own on a void voxel, the relaxation of a constraint below its
  bound, the mean over two iterations whatever the constraints, the step of least violation,
  a tolerance of 0.001 where the listing takes 10⁻⁴). New:
  `morphogen.optimization.tobs` (`binary_step`, `relaxed_changes`, `settled`, `SLACK`),
  `Symmetry.orbits`, `Coverage.flip`, `UNIT_METHODS`, `TOBS_SETTINGS`; in configuration
  files `method: tobs` with `flip_limit`, `relaxation` and `window`; in the interface, the
  method *TOBS*, for designs of units too; `examples/unit_designs.py` takes the kind
  `binary`. The default `tolerance` of `CellOptimization` is now None: 0.01 as before,
  0.001 for TOBS; `CellOptimization` takes `flip_limit`, `relaxation` and `window`.
* Layouts of trusses: the pin-jointed truss of least volume chosen among the bars of a
  ground structure by linear programming (plastic design; Dorn, Gomory & Greenberg 1964),
  solved by HiGHS through scipy (`morphogen.lattices.truss_layout`, `cell_layout`,
  `ground_structure`, `ground_structure_of`, `least_density`, `GroundStructure`,
  `TrussLayout`; [theory notes](docs/theory.md) §343, [lattice structures](docs/lattices.md)
  section 11). The ground structures are the grids of boxes in the plane or in space (the
  bars within a `level`, none through a node), any set of nodes, or periodic cells; a part
  takes the supports and loads of `lattices.conditions` (or masks and nodal forces), under
  one or several load cases, a cell one or several macroscopic stresses, every node in
  equilibrium, with strengths in tension and compression. The members are added from the
  bars between near neighbours by the duals of the program (Gilbert & Tyas 2003; He,
  Gilbert & Song 2019), central ones from HiGHS's interior point without its crossover
  (8 programs on the cantilever of 40 x 20 divisions, against 26 to 35 with the duals of
  vertices), until no bar of the ground structure is violated; the layout gives the areas,
  the forces of each case, the volume or density, the virtual displacements and strains,
  the largest violation and a lower bound. Its members become a `LatticeStructure` (struts
  of radius √(a/π): frames of beams, voxels, 3MF) or, in a cell, a periodic `Framework`
  (frames and their stiffness), and a figure. Checked against exact layouts (the two-bar
  cantilever of equal and unequal strengths, 2PL/√(σ_T σ_C), in the plane and in space; the
  three-bar truss under two load cases, 3P/√2σ0), the cantilever of He et al. at 20 x 10,
  40 x 20 and 60 x 30 divisions (7.0747, 7.0454 and 7.0376 PL/σ0, theirs, 0.71, 0.30 and
  0.18 % above the exact 7.024707829 that Graczykowski & Lewiński 2010 tabulate,
  7.0247078278 by the closed form of Lewiński, Zhou & Rozvany 1994), the half strips of
  strengths σ_T = κ σ_C of Graczykowski & Lewiński (κ = 2 to 9: 0.68 to 0.80, 0.31 to 0.33
  and 0.19 to 0.20 % above their volumes on the same grids, and a load in each subdomain of
  their nets for κ = 3, always from above), the member adding against the program of the
  whole ground structure, and in cells the bound of a uniform stress,
  `(|σ1| + |σ2| + |σ3|)/σ0`.
* The ferrite and the austenite of a 316L steel printed by laser (`second_growth` of the model
  `laser_grains`, `STEEL_316L`; [theory notes](docs/theory.md) §395), after Rolchigo et al.
  (2027): the crystals at the border of the melt pool grow on as austenite, the nuclei in its
  middle as ferrite, which turns into austenite of the same orientation. The result marks the
  metal that solidified as ferrite, as etching does. The laws of growth can also be powers and
  exponentials (`growth_law`), as in ExaCA. On the etched section of the
  article (`morphogen.validation.two_phase_steel`), with its nuclei and the pool of its simulation,
  0.82 of the last layer is ferrite for 0.68 measured, whatever the cells and the pool. The size of
  its grains follows the length of the pool: a fifth under the measurement with a half ellipsoid as
  long as the simulated pool, equal to it with the melting history itself (below). On the part P22
  the article finds that the second phase removes very large grains; whether that comes from the
  ferrite or from the limit put on the velocity of growth depends on the length of its pool, not
  known here, and is left open.
* `SurfaceMesh.voxelize`: the solid that a closed surface encloses, on voxels, by its winding
  number (§386).
* The band gaps of a cell under load (`homogenization.loaded_band_structure`, `morphogen bands
  --load`, the tool *Bloch-wave band structure* of the interface; [theory notes](docs/theory.md)
  §398): the Bloch waves at states of a loading path in finite strains, of elastic and hyperelastic
  phases, and the first instability with the period of its pattern. `band_structure` and the command
  also take `waves="plane"`, the waves polarized in the plane of a planar cell, whose gaps the
  antiplane ones hide.
* Waves through a finite number of cells (`homogenization.row_scattering`,
  `homogenization.row_transmissibility`, `morphogen row`, the tool *Waves through a row of cells*;
  §399): the shares of the power of a wave that a row of cells reflects, transmits and dissipates in
  each cell, and the transmissibility of a row shaken at its base. The cells may differ; the row is
  a slab or a beam (`free="yz"`). `bloch_attenuation` also takes free faces and loss factors
  (`free=`, `loss_factors=`).
* The dynamic density of cells with resonators (`homogenization.dynamic_density`, `morphogen
  dynamic-density`, the tool *Dynamic density of a resonant cell*; §400): the density of the
  homogenized medium at each frequency, the resonances of its inclusions and the band gaps where it
  is negative, from the inclusions alone.
* Piezoelectric patches wired to circuits (`homogenization.shunts`: `Electrodes`, `Shunt`,
  `patch_capacitance`, `tuned_inductance`; `morphogen row --live --ground --shunt`; §401): the power
  that a load harvests in a row of cells, the same or graded, that a wave meets or that is shaken, and
  the Bloch waves of shunted cells (`bloch_attenuation(electrodes=, shunts=)`).
* Rows of cells under load (`homogenization.loaded_cell`, `morphogen row --shaken --load`;
  [theory notes](docs/theory.md) §414): a cell at a state of a loading path in finite strains,
  taken by `row_transmissibility` and `bloch_attenuation` in place of a mesh, its losses on the
  moduli of the phases and not on the stiffness of their stresses.
* The metamaterial beam of Cai et al. (2022), whose resonators soften when they are compressed
  (`validation.precompressed_beam`, §414): by the elastica of its curved beams, a transfer matrix
  and finite elements in finite strains. The resonance falls from 150 to 53 Hz where the article
  has 152 and 52; the gaps are those of the article; the measured ones agree under
  precompression, and at rest lie 17 to 28 % below every model.
* Piezoelectric patches on circuits in the interface (the tool *Piezoelectric patches on a circuit*,
  under Stability; §401): a beam with patches or a morphology whose phases are ceramics, in physical
  units, its circuits tuned to a frequency, against the row without them.
  `homogenization.patched_beam` meshes and wires such a beam; `piezoelectric_ceramic` gives PZT-4,
  PZT-5A and PZT-5H poled along an axis, or a `Ceramic` of other constants
  (`poled_ceramic(..., axis=)`).
* `patch_capacitance(held="ends")`: the capacitance of a patch in a cell held by its end faces, the
  one an inductance resonates with. The clamped one, still the default, is smaller (10.9 nF against
  19.6 nF for PZT-5H on an aluminium beam) and tunes a circuit too low.
* Wire-arc additive manufacturing among the processes of `morphogen.printing`
  (`ded_arc_m_wire`, or `waam`), with twelve results of the literature on it.
* The largest von Mises stress of each point of a cell over all the macroscopic loadings
  (`homogenization.worst_stress`, §412; after Panetta, Rahimian & Zorin 2017): an eigenvalue
  per point, the loading that gives it, the peak, quantiles and mean over the solid, and the
  macroscopic stress below which no point yields. The property `worst_stress` of
  `homogenize`, of the configurations, of the command line and of the tool of the linear
  tensors of the interface.

### Changed

* The condensation of a cell on its end faces (`row_scattering`, `row_transmissibility`,
  `bloch_attenuation`) is about ten times faster on 10,000 nodes, with the same results.
* The DOI of version 1.5.0, 10.5281/zenodo.25597627, replaces that of 1.4.0 in
  `CITATION.cff` and on the page on citing; the guide of releases lists it with the others.
* `track_fibres` looks for the second section of a fibre, whose motion is not known yet, within the
  radius of a fibre (`first_shift`) instead of half of it: fibres at 45° and more to the axis are
  followed from their first slice at a few pixels across ([theory notes](docs/theory.md) §383). Pass
  `first_shift` equal to `max_shift` for the former links; tracks near the axis hardly change.
* `track_fibres` gives the fibres cut by the sides of the image their true centres: `centre` holds
  that of the whole section, from the fibre's radius and direction (`FibreTracks.uncut`,
  `whole_centres`; §327), where it held the centroid of the part in the image, now in `centroid`. On
  the scans of Creveling et al. (2019) at 8.8 pixels a fibre and more, the centres of cut sections
  are 2 to 4 % of a diameter off instead of 5 to 11 %, and the mean error of the directions of
  oblique plies falls five to seven times (§383). A centre may now lie out of the image. The radius
  of a fibre whose every section is cut is the median of the others', and `FibreTracks.periodic`
  uses these centres instead of its own correction from the area.
* The new field `crack_energy` of `config.HomogenizationSpec` sits before `library`: pass the
  fields after `micromagnetics` by name.
* Medit files are written several times faster (a block of rows formatted at once), which
  speeds up every mesh that MMG makes.
* The conforming meshes of parts and of unions, intersections, differences and complements
  of models follow their sharp edges by default (`sharp_edges=None`, as for the unions of
  primitives); `sharp_edges=False` rounds them as before. Their meshes have fewer elements
  at the same size, and take longer to make (86 s against 58 s for a gyroid part with a
  shell and two skins).
* The public interface gains the modules `morphogen.models.trees`,
  `morphogen.models.fillets`, `morphogen.lattices.nonlinear`,
  `morphogen.models.implicit_particles` (`ImplicitShape` and `ImplicitParticleStructure` in
  `morphogen.models`), `morphogen.optimization.shape` and `morphogen.lattices.tolerances`
  (`ToleranceStudy` in `morphogen.lattices`), the method
  `Microstructure.implicit_tree`, the fields `faces`, `face_leaves` and `leaf_names` and the
  method `named_faces` of `TetMesh`, the function `morphogen.mesh.surface.sharpened` and the
  argument `sharp` of `part_surface` and `write_part` (`tests/public_api.txt`).
* `read_gcode` cuts a wall deposited in one continuous spiral into its turns, one layer each
  (`morphogen.io.gcode.spiral_turns`; §364): it returned a path at as many heights as points as so
  many layers without a move. Each layer now has the `heights` of its points.

### Fixed

* `band_structure` could miss a copy of a repeated frequency, one of the three translations at
  `k = 0` for instance, in a cell with a phase much lighter than another: the bands above were
  then numbered one too low.
* `morphogen.io.calculix.read_frd` reads the binary results files of CalculiX. Files with
  their coordinates in double precision, as CalculiX 2.22 writes them, were read as empty
  without an error; a truncated file or an unknown format is now refused.
* `loaded_band_structure` gave the frequency zero to the resonances of a heavy mass on thin
  springs, whose square is under `1e-10` of that of the elements.
* Ludwik's flow law given by its parameters, `laser.FlowLaw("ludwik", σ0, K, n)`, is `σ0 + K p^n`
  (`offset=0`, the new default). It was `σ0 + K((p + δ)^n − δ^n)` with `δ = 10⁻⁴`, the form of
  the laws fitted to tensile properties, which put parameters of the literature `K δ^n` too low:
  5 MPa for `K` = 504 MPa and `n` = 0.51, 79 MPa for 500 MPa and 0.2. The laws fitted to tensile
  properties or to a hardness keep their offset and do not change. `laser.Membrane` (a new
  argument `offset`), the cells, the architectures and `laser.solid.flow_plasticity` follow the
  offset of each law, which they ignored.
* The patterns of spinodal decomposition older than the age 9.6 (`coarsening` of `Spinodal`,
  `cahn_hilliard` with its default steps) had wrinkled interfaces and coarsened too slowly: the
  time steps grew up to `1/ω_m`, where the linear stabilization of the scheme slows the short
  waves by several times. The spread of the mean curvature of the interfaces, scaled by their
  length, was 0.43 at the age 160 for 0.32 published (Andrews, Voorhees & Thornton 2020). The
  steps stop at `0.2/ω_m` now (`LONGEST_STEP`, [theory notes](docs/theory.md) §390). The same
  seed gives another pattern past that age: at the default age, 10, no voxel of a pattern of
  48³ changes, at the age 20 2.6 % of them; the pattern is longer by 4 % at the age 30 and by
  15 % at 160.
* `RandomLattice.theory()` knows the coordination of every named cell: it raised a `KeyError`
  for those other than `cubic`, `bcc`, `fcc` and `octet`.
* The published records read by ranges of bytes out of their archives (`fetch_composite_paths`
  of `validation.composite_paths`, and `fetch` of `alsi_foam`, `ded_coupons`, `foam_crush` and
  `waam_walls`): a server that answered 502, 503 or 504 to the first request was reported as a
  file that is not a zip archive. It is asked again now, up to four times over 30 s, and the
  error is that of the server if it keeps failing.
* The records that `validation.multiaxial_fatigue` and `validation.ply_cracking` download: a
  repository offline for maintenance that sends its page in place of the file, with the status
  200 (4TU.ResearchData), was reported as a file whose size or sum is not the published one. It
  is a `ConnectionError` that says so now, as for a server that cannot be reached.
* The references of the [theory notes](docs/theory.md) listed 21 works twice, as each
  section adds its own to the list: 11 in the same words, 9 written otherwise (an ampersand
  between the authors, the journal in full, a reprint or the sections of a book left out),
  and Levin (1967) once in English and once in Russian, now one entry with both. A test
  checks that no work is listed twice, its authors, year and title compared without their
  punctuation.
* The panels of Ritz (`homogenization.panels`: `panel_buckling`, `panel_frequencies`,
  `panel_deflection`, `panel_result`, and so `Laminate.buckling`, `LaminateDesign(...,
  buckling="ritz")`, the property `plate_panel` and the tool *Plate buckling and strength*;
  `shells.panel.Panel`) had ten Legendre polynomials along each edge, which follow about
  four half-waves, and overrated the buckling of long and wide panels: an all-90° stack of
  graphite-epoxy (16 plies, `b` = 5 in) under `Nx` by 4.0 %, 6.3 % and 39 % at `a/b` = 4, 5
  and 8, where it buckles in 7, 9 and 14 half-waves, its clamped panels by up to 320 %, and
  their deflections and frequencies less. `order` is a number or a pair (along `x`, along
  `y`), and by default (`None`, `panel_orders`) as many as the half-waves of the modes need
  ([theory notes](docs/theory.md) §132): `m = f (a/b)(D22/D11)^(1/4)` half-waves along `x`,
  `f` 1 between simply supported edges across, 1.28 with one clamped and 1.53 with both, `D`
  that of the plate free in its plane; `2m + 2` polynomials for the deflection alone,
  `2m + 4` with the rotations of the transverse shear or the displacements of the plane of a
  coupled plate, at least 10 and at most 60 (a warning beyond); along `y` alike. The rule
  comes from a convergence study of 686 panels (against Whitney's exact factor where it is
  exact, against a converged Ritz for clamped edges, the transverse shear, `D16`, `D26` and
  the coupling), within 1.6 × 10⁻⁴ of the converged factor on all of them; the 90° panel
  above now within 10⁻⁴ of Whitney's factor without the shear, 0.5 % below it with it, at
  every `a/b`. A call takes 0.016 to 0.15 s from `a/b` = 1 to 10 for that stack (clamped, up
  to 0.34 s; 0.07 s before at every size, and 24 polynomials along both edges took 4 to
  7 s): the matrices are sums of Kronecker products of integrals along `x` and along `y`
  (the plate is the same over the panel), and the buckling is condensed onto the deflection
  (exactly, as its geometric stiffness holds the deflection alone: the load factors those of
  the whole problem to 1.2 × 10⁻¹²), its eigenproblem of a third or a fifth of the unknowns. Square panels keep ten polynomials along
  each edge (up to four half-waves of the deflection alone, three with the shear or the
  coupling), their results the same to round-off; the results of the theory notes and of the
  pages do not change (their panels are square or nearly so, or give their order). The
  shells' panels sample the stiffness of their plate at 8 × 8 points for the rule.
  The orders follow the load too. A compression with a tension across it shortens the
  half-waves: they take those of the plane waves of its least load factor (Whitney's
  half-waves, with `D16`, `D26` and `N12`), where the plate's rule takes fewer. Where the load
  has a tension they are checked as well, a quarter more polynomials along each edge in turn
  until more change the critical factor (or the lowest frequency) by less than 5 × 10⁻⁵:
  tensions across clamped edges, and shears with a tension across them, need more than their
  half-waves. Before, the orders of the plate alone overrated a 0°-rich stack under `Ny =
  -2 Nx` at `a/b` = 4 by 14 %, a long panel under a shear with a tension across it by 11 %;
  the defaults come within 1.02 × 10⁻⁴ of the converged factors on the 584 panels of the
  study (theory notes §132). A compression alone or two keep the rule. `panel_orders` takes the
  load (`resultants`, `temperature`, `content`, `held`). The shells' panels follow the
  membrane forces of their state before buckling (`buckling`, `frequencies` under loads,
  `path`) on a panel of more polynomials, kept for the loads that need it.
  The orders follow the modes asked as well. With more than one load factor or frequency
  asked (four and six by default) they also take the half-waves of the lowest modes `sin ·
  sin` of the plate under its load and are checked as above on every eigenvalue asked: the
  fourth load factor of a square 90° panel, clamped, was 2.1 % above with the orders of its
  critical mode, the sixth frequency of a long panel 0.86 %; the defaults come within 8.1 ×
  10⁻⁵ of every mode asked on the 192 panels of a second study. A call asking several modes
  takes several solves (the four load factors of a square panel 0.07 s, where one takes
  0.016 s; 0.49 s at `a/b` = 8); one mode asked keeps the rule, and `LaminateDesign(...,
  buckling="ritz")` asks one. `PanelModes.orders` gives the orders a call took, and
  `panel_orders(..., modes=..., vibrations=...)` those it starts from. The shells' modes
  name their panel (`PanelBuckling.panel`), and `path` takes the coefficients of any of a
  panel's own. The Legendre polynomials are evaluated by their recurrences. Where the
  transverse shear softens the plate at the scale of the panel (a sandwich over foam: the
  bending stiffness of the critical wave over its shear stiffness above 2 %), the orders are
  checked too, whatever the load and the modes asked: near the shear crimping of its core,
  ten polynomials left the clamped squares of the sandwich of the tutorial of plates 0.3 %
  above (0.649, where 0.6465 converges).
* `track_fibres(detect="templates")` found steep fibres twice in sharp images, from some 55° to the
  axis on: a disc fits near each end of their long sections. The templates of oblique fibres are now
  the ellipses of their sections, for the directions read from the image, several for the plies of a
  laminate; each fibre is found once, up to 68° ([theory notes](docs/theory.md) §327). Fibres
  near the axis are found as before. On the finest plies of Creveling et al. (2019), 4.1 pixels a
  fibre, 95 % of the fibres at +45/−60° are followed whole instead of 84 % (§383).
* The laminate of a symmetric string of genes (`LaminateDesign.decode`) was mirrored about
  its first gene, the outer face at the core, while the rules of the design read the genes
  from the outer face: a ply allowed on the faces only (`outer_angles`, `position="outer"`)
  ended at the mid-plane, an inner option (a foam core) on the faces, and the contiguity was
  counted about the other gene. It is mirrored about its last gene now. The results of the
  theory notes do not change (§230: the stacks of ±45° pairs have the same bending stiffness
  either way; §231: the wall of the tank is unsymmetric).
* `io.vtk.vti_names`, and with it the surfaces of the fields of a `.vti` file, took a time
  that grew much faster than the size of a file whose values are written inside its tags
  (VTK's binary mode; 11 s for 40 MB): every piece read was joined to those before it and the
  whole searched again. The file is read in one pass and its values are not kept (0.2 s for
  180 MB). The files that morphoGen writes, whose values follow the tags, were not concerned.
  A file that is not a VTK XML image is a `ValueError`.
* Whitney's buckling of a simply supported panel (`laminates.optimize.whitney_buckling`,
  the buckling of `LaminateDesign` and so of the genetic algorithm and of
  `enumerate_designs`) took the least of the modes of at most 8 half-waves each way, and
  overrated the long and wide panels whose critical mode has more: an all-90° stack of
  graphite-epoxy under `Nx` by 1.4 %, 11 % and 51 % at `a/b` = 5, 6 and 8, where it
  buckles in 9, 11 and 14 half-waves, and more under a transverse tension. It is the least
  over every mode now ([theory notes](docs/theory.md) §230): at each number of half-waves
  across the panel the load factor falls, then rises, with the number along it, so it is
  least at one of the two numbers next to the ratio that minimizes it, and a lower bound on
  the modes of more half-waves stops the search, which evaluates a few modes where it took
  64. `modes` is `None` (every mode) by default; `modes=8` keeps the former search. The
  integer program adds the critical modes of its optima to its rows (`MILPReport.modes`,
  §341). The results of the theory notes do not change (§230, §341: the panels of the
  papers buckle in at most 7 half-waves).

## 1.5.0 (2026-12-24)

### Added

* Designs of units: the topology optimization of a cell whose variables are the units of
  a microstructure, each kept or removed whole, so that the design stays made of them: the
  particles of Boolean or Cox models and packings, the fibres of networks (the chain of
  segments of a curved fibre at once), the struts of lattices, the grains of tessellations
  (`morphogen.optimization.UnitOptimization`, `UnitDesign`, `UnitSet`, `unit_coverage`,
  `fibre_chains`; [theory notes](docs/theory.md) §323). The voxels are covered by the union
  of the units present (an independent thinning of them), or by the sum of the grains,
  with exact derivatives; the partly covered voxels conduct as the cube of their coverage,
  checked against finer grids; the design is a morphology of the same kind (the spheres
  and segments kept, the tessellation with the grains kept in phase 1). A target above the
  conductivities of all the units is told (removing units only lowers them). In
  configuration files, `start` (a morphology, also the initial densities of a design of
  voxels) and `design: units`; `morphogen optimize` tells the units kept. In the tab
  Topology optimization of the interface, the choice *Design* for the morphologies of
  units, whose items have the trait `units`, a 3D view of the designs in space, and the
  warnings of an optimization (targets out of reach) under its progress.
* Units that move: with `motion`, the particles and fibres of a design of units move as
  well, each whole, their translations design variables beside their presences (a
  coverage smoothed over a voxel across their surfaces, with exact derivatives; `travel`,
  `step`), and particles may keep hard cores (`hard_core`); in configuration files and in
  the interface (*the units move too*). MMA takes a move limit for each variable.
* Units that turn: with `turn`, fibres, struts and groups of particles also turn, each
  rigidly about its centre (a rotation vector per unit, within `turn_limit` degrees about
  each axis), with exact derivatives (those of the smoothed coverage with respect to both
  ends of each segment, and that of a rotation in exponential coordinates); a curved fibre
  is unfolded into one periodic image first. Fibres that move and turn align with the
  conduction asked; in configuration files and in the interface (*and turn*).
* Grains that move: with `motion`, the grains of a design of units move by their germs
  (all the germs of a grain of seeds together), their faces following: soft cells, every
  face blurred over a voxel by the distance to it (a smooth partition whose volumes follow
  those of the exact cells; Voronoi and Laguerre cells), with exact derivatives with
  respect to the germs; the design is the tessellation of the germs moved. A start of grains all of one phase starts at random
  about the volume fraction (a uniform density that no derivative makes uneven, told). The
  designs of grains of seeds count the cells of each grain and keep the phases of the
  grains kept; in configuration files and in the interface (*the units move too*, for
  grains as well).
* Grains within bounds of their sizes: `size_limit` keeps the volume of every grain that
  moves within a factor of its volume at the start (one constraint a grain, with the
  derivatives of the volumes with respect to all the germs; *Size limit* in the
  interface), the germs of two grains no closer than a quarter of their mean spacing or
  than at the start (a norm of the lacks, whose slopes stay bounded). Bounds of 2 to 10
  suit polycrystals, whose grains span wide sizes (bimodal laws, harmonic structures): a
  bound of 4 lets grains of one size turn bimodal, and keeps the modes of a bimodal start
  apart; the comparison with voxel designs and the interface take 4. MMA can restart the
  asymptotes of some variables alone (`MMA.reset(fresh=...)`).
* Realizations drawn afresh in designs of intensity: `refresh=k` draws a new batch of
  realizations every `k` iterations (the batch `b` of the seeds of the spawn keys
  `(0, b N + r)`, the first one that of the same realizations throughout), as the fracture
  designs draw a batch every iteration, so that a design meets the model through many
  realizations rather than fitting a few (`IntensityOptimization.draw`; the history keeps
  the batch of each iteration): on 64 realizations that the designs never saw, the model
  designed for the largest k_x conducts 0.096 rather than 0.089, and the conductor
  insulated across comes within 16 % of its target along x rather than 24 %. In
  configuration files (`refresh`), in the interface (*Fresh every*) and in
  `examples/intensity_designs.py` (`--refresh`).
* Risk-averse designs of intensity: `risk="cvar"` makes a design of intensity for the
  worst of the realizations that train it rather than for their mean, its objective the
  mean of the objectives of the `ceil(alpha N)` worst (their conditional value at risk, as
  in `optimization.fracture`; `alpha` 1/2 by default, `1/N` the worst alone), with exact
  derivatives; the history of a design of intensity keeps the mean and the worst of the
  objectives of its realizations. In configuration files (`risk`, `alpha`), in the
  interface (*Made for* their worst, *Worst fraction*) and in
  `examples/intensity_designs.py` (`--cvar`).
* Designs of the intensity of random models: the retention field of an independent
  thinning of the units of a model (particles, fibres, struts, grains), its values at the
  nodes of a periodic grid, designed for the properties of several realizations of the
  model at once (`morphogen.optimization.IntensityOptimization`, `IntensityDesign`;
  [theory notes](docs/theory.md) §324). Every unit is kept by the projection of the
  designs of units with a threshold of its own, uniform, instead of 1/2: soft at first (the
  mean coverage of the thinned realizations), sharp at last (the realizations thinned);
  exact derivatives; the realizations that it never saw are checked
  (`IntensityDesign.validate`). The design is a random model, the new model `thinned` (the
  units of a model kept with the probability of a field at their centres: for Poisson
  germs, an inhomogeneous Boolean model), which draws the realizations that trained it from
  the same seeds and new ones at will. In configuration files (`design: intensity`,
  `model`, `realizations`, `controls`, `validation`; the model designed written for
  `morphogen generate`) and in the interface (*the intensity of its model*, for the
  realizations of a model of units). `UnitSet.anchors` (the centres of the units);
  `UnitSet.realize` records the model and seed of a realization.
* Grains that weigh: with `weights`, the Laguerre weight of each grain of a design of
  units varies too (0 at first for Voronoi cells; all the cells of a grain of seeds
  together), within `weight_limit` times the square of the mean spacing of the germs,
  each grain's step bounded by the distance to its nearest germ of another grain so that
  no face moves more than `step` voxels an iteration (a cell once empty cannot come
  back); exact derivatives; the design is the Laguerre tessellation of the weights found.
  In configuration files and in the interface (*the weights of the grains vary*); the
  grains of `examples/unit_designs.py` moving and weighing (`weighted`).
* Maximum conductivities: `max_conductivity` bounds the conductivities of a
  `target_conductivity` design from above along some axes, constraints beside the targets
  of the others, so that a conductor insulated across is a target along x and maxima
  across (a design far below a maximum meets it, where a target counts it a miss); in
  configuration files and in the interface (*At most*; `-` leaves an axis of a target
  free). The insulated conductors of `examples/unit_designs.py` are posed so, the volume of
  every design fixed for each ground set.
* Relative misfits for the target objectives: `target_error="relative"` measures every
  entry of a target against the target itself (the off-diagonal ones against the
  geometric mean of the two diagonal targets), where the absolute least squares weigh a
  small target little (0.01 across a conductor of 0.2 along x, 400 times less than the
  0.2); in configuration files too.
* Designs of units against designs of voxels (`examples/unit_designs.py`): particles,
  fibres and grains in place, moving, moving apart or turning, against voxel designs of the same
  volume and feature size, on a conductor insulated across and on the largest conductivity
  along x, with the bound of Wiener.
* `target_conductivity` solves only the load cases of the entries it targets (one, for a
  conductivity along x alone).
* Cells of a target conductivity: the topology optimization reaches the conductivities
  asked along the axes of a cell, or its whole conductivity tensor, for anisotropic
  conductors (`objective="target_conductivity"`, `target=[k_x, k_y]`; [theory
  notes](docs/theory.md) §322), from a morphology of the workspace too (in the interface,
  the clusters of a Cox model gathered into paths along x). The targets are checked
  against the bounds of two-phase conductors of Lurie & Cherkaev and Murat & Tartar
  (`morphogen.optimization.conductivity_bounds`): a target that no cell reaches at the
  volume fraction is told. The conductivities of a design are given along each axis with
  their anisotropy; the objective is in the tab Topology optimization of the interface.
* The control, the laws and the shell checked against their papers ([theory
  notes](docs/theory.md) §333, §336): the dissipation of Verhoosel, Remmers & Gutiérrez
  (2009) for paths of large rotations, `DissipationControl(measure="nonlinear")`, by the
  dissipative forces `f − f*` of the system (`LaminatePlate.dissipative_forces`: the
  damaging points of the interfaces alone); the tests of delamination run under it, the
  mixed-mode bending at 20 % refusing no step (58 under the secant measure), and their
  largest loads are now within −3.8, −0.9, −15.4, −6.3 and −9.6 % of those measured (the
  double cantilever beam, the end-notched flexure, the mixed-mode bending at 20, 50, 80 %),
  beside those of the journal version of Camanho et al. (2003). `follow_path(strict=False)`
  ends a path where no step converges. The laws of Yang & Thouless (`YangThouless`:
  unrelated trapezoids of the two modes, failed by the sum of their works over their
  toughnesses) and of Camacho & Ortiz (`CamachoOrtiz`: initially rigid, the tractions of
  its onset encoded as Papoulia et al. 2003 and falling linearly), by name in the cells
  (`"yang_thouless"`, `"camacho_ortiz"`); the state of an interface point holds 8 values.

* Delamination of laminates (`morphogen.laminates.delamination`; [theory notes](docs/theory.md)
  §331, §332; [the guide](docs/laminates.md#8-delamination)): plies as solid-like shells
  (Parisch 1995; Remmers, Wells & de Borst 2003: eight nodes on the faces of a sublaminate,
  four stretches through its thickness, transverse shears assumed natural, plies
  integrated layer by layer, exact tangent), split where they may delaminate into
  sublaminates joined by cohesive interfaces, precracks whose lips meet in smoothed contact
  (`LaminatePlate`); the double cantilever beam, the end-notched flexure and the mixed-mode
  bending test (`double_cantilever_beam`, `end_notched_flexure`, `mixed_mode_bending`)
  followed past their snap-backs under the control of the dissipation, with their closed
  forms. A thin strip bends as Euler and Bernoulli's within 1.3 % on ten elements; the
  double cantilever beam of AS4/PEEK follows the corrected beam theory. Against the tests
  of Camanho & Dávila (2002, NASA/TM-2002-211737; `morphogen.validation.delamination`):
  the largest loads of the double cantilever beam, the end-notched flexure and the
  mixed-mode bending at 20, 50 and 80 % within −4.8, −0.8, −14.8, −6.3 and −9.6 % of those
  measured (their model: +4.2, −5.2, −19.6, −14.1, −7.5 %; under the nonlinear measure of
  the dissipation, above). `fracture.control.follow_path`: the dissipation control for any
  system that gives its forces and tangent, with a tangent predictor.
* The cohesive laws of Xu & Needleman (`XuNeedleman`, its mixity parameters `q` and `r`),
  of van den Bosch, Schreurs & Geers (`variant="modified"`) and the trapezoid of Tvergaard
  & Hutchinson (`Trapezoidal`; in mixed modes by the effective separation, as van den Bosch
  et al. describe it), irreversible by secants ([theory notes](docs/theory.md)
  §330); named in the mappings of periodic cells (`"xu_needleman"`, `"trapezoidal"`).
* Paths controlled by the energy they dissipate (`morphogen.fracture.control`;
  [theory notes](docs/theory.md) §329): `CohesiveProblem.run(control=DissipationControl(...))`
  switches, once a step under the displacements dissipates more than a threshold, to steps
  that each dissipate a prescribed `½ (f₀ · u − u₀ · f)` (Gutiérrez 2004; Remmers 2006), the
  load factor an unknown solved with the equilibrium by the bordering algorithm, the steps
  scaled by the Newton iterations and bounded, and back under the displacements once
  nothing dissipates (`result.control`, `result.dissipated`). A bar whose interface snaps
  back follows the closed form of its path (bilinear and exponential laws) and dissipates
  `G_c A`; the double cantilever beam runs without viscosity, within 7.5 % of the
  corrected beam theory along its propagation (12 % with the viscosity it needed).
  `BendingSpecimen.run(control=...)` controls the sections broken by the phase-field
  cohesive zone model by the energy of their cracks (after Singh et al. 2016): the
  deflection becomes an unknown of the alternate minimization, and a brittle notched beam
  whose force fell at once is followed down its snap-back, its peak found again.
* The fibres of two public sets of scans measured against their papers
  (`morphogen.validation.fibre_scans`, `examples/fibre_scans.py`; [theory
  notes](docs/theory.md) §337): the pultruded and pre-preg carbon fibre scans of Jeppesen et
  al. (2021) on Zenodo (their crops, scales and masks; the median angle, the spreads of the
  projected angles and the orientation efficiency of the structure tensor), and the carbon
  fibre scan of Emerson et al. (2017) (their hand-marked test slice; their Table 2 from their
  own centre lines and from morphoGen's tracks, processed and turned as theirs). Readers for
  Zeiss TXM files and for zip archives cut before their directory.
* Fibres found by templates in `track_fibres` (`detect="templates"`): a disc of the fibre's
  radius (given or found) against its surround, matched to the grey levels, its peaks moved
  to the centroids of their cells; or the likelihood score of Creveling, Whitacre & Czabaj
  (2019) (`score="likelihood"`). It holds where the watershed of the sections fails: at four
  pixels across a fibre and in noise, and on the hand-marked slice of Emerson et al. (2017),
  99.7 % of the fibres found against 97.3 %. Broken tracks are stitched (`stitch`, two
  diameters by default), and the assignment of the links is solved cluster by cluster, so
  that slices of thousands of fibres cost little.
* A periodic cell of the fibres measured in a scan (`FibreTracks.periodic`; [theory
  notes](docs/theory.md) §328): the sections cut by the frame put back whole (the centre of
  the disc whose part inside has their area), the fibres whose centre lies in the box kept
  once, each fibre's drift over the height taken off so that it closes on itself, the
  overlaps on the torus removed by the steps of `long_fibers` (a fibre that cannot be freed
  dropped): a realization periodic along its three axes for the periodic solvers. The image
  of a periodic specimen, its periodicity forgotten, gives back its 37 fibres within 0.1 and
  its conductivity within 1.3 %.
* Fibres tracked through volume images, and the model of the fibres measured
  (`morphogen.morphology.fibre_tracking`; [theory notes](docs/theory.md) §327; [the page
  of measures](docs/measures.md#fibres-tracked-through-a-scan)): `track_fibres` links the
  sections of each slice (a phase, or a grey image above a threshold, smoothed or not;
  touching sections split by the watershed, now public as
  `analysis.stereology.separate_sections`) to the predictions of the fibres, bridges the
  slices missed, shares merged sections among the fibres they hold and passes by those
  left whole; `FibreTracks` gives the centre lines, radii, angles and the fibres clear of
  the frame, `structure` the fibres measured as a realization, and `identify` the
  parameters of `long_fibers` (fraction, radius, waviness length, transverse correlation,
  misalignment calibrated on a realization) with the model, about the mean direction of
  the fibres (`mean_tilt`), as Emerson et al. (2017) turn their scans; the links are the
  one-to-one set of least cost (`assignment`), as Czabaj et al. (2014) take theirs;
  `model_centrelines` gives the exact centre lines of a realization of `long_fibers`.
  Against them, on images of partial volumes and virtual scans of 2000 photons, no fibre
  is lost or swapped and the misalignment and the waviness length are found within 15 %.
* The compressive strength of plies by kinking, from the law of their misalignment
  (`morphogen.laminates.kinking`; [theory notes](docs/theory.md) §326; [the page of
  laminates](docs/laminates.md#7-compressive-strength-by-kinking)): Ramberg & Osgood's shear
  law and its fit (`ShearLaw`), Budiansky & Fleck's strength of one angle (`peak`), the path
  of the ply turned by the band, its fibres softening in compression (`kink_curve`), and
  the strength of a law of angles, measured in an image (`FibreOrientation`), a law of
  `orientations`, a normal law or one angle, by the curves of its angles summed at equal
  strains (`kinking_strength`, `misalignment_weights`); `KinkingResult.ply` gives the ply
  with that `Xc`. IM7/8552 in the catalog of plies (`im7_8552`), from NASA's
  characterization (Maurya et al. 2023): its moduli and strengths, no `Xc` (its specimens
  crushed at their ends), its three in-plane shear curves read from the vector figure of
  the report (`im7_8552_shear_curves`, their peaks those of its table within 0.02 %) and
  its shear law fitted to them (`ply.extra["shear_law"]`), its fibres softening as Murphey et
  al. (2015) measured (`ply.extra["softening"]`): a normal misalignment of 1° gives 1716 MPa.
  `ShearLaw.from_coefficient` and `from_matrix` take the laws as the papers write them, the
  shear of the turned ply is at its secant or tangent `modulus`, `gauge` gives the strains of
  a strain gauge, and `peak` a band inclined to the fibres. Against the papers: Ueda et al.
  (2021, Table 1) within 0.7 %, Ichihara et al. (2026, Table 2) to the digit, Ueda et al.
  (2023) within 0.2 % with their tangent modulus; the `K` printed in Ueda et al. (2021, Fig.
  5) is 0.00006, not 0.0006, and their matrix row uses the two-dimensional fibre fraction.
* The orientation of fibres in images by the structure tensor
  (`morphogen.analysis.fibre_orientation`; [theory notes](docs/theory.md) §325; [the page
  of measures](docs/measures.md#the-orientation-of-fibres)): `structure_tensor`
  (derivatives of a Gaussian, exact on linear fields at any scale, by slabs, periodic or
  not, anisotropic voxels) and `fibre_orientation`, the direction of each voxel of a mask,
  with the mean direction, the misalignment and its tilts in two planes, the orientation
  tensors and Voigt's and Reuss's stiffness of a ply whose fibres follow the directions
  (`orientation_average`, through the invariants of Advani & Tucker; a stiffness that is
  not transversely isotropic refused); in `orientations`, `orientation_tensors` and
  `fit_orientation`, the von Mises–Fisher, beta and girdle laws fitted to axes by maximum
  likelihood; the measure `fibre_orientation` (with the median angle and the spreads of
  the two tilts that Jeppesen et al. 2021 report). Against wavy long fibres of known
  directions and their virtual scans: a clean scan gives their RMS misalignment within 2 %
  at a window of 0.4 to 0.6 fibre radius; noise inflates it and the window deflates it.
* A cross-check of morphoGen's mean-field estimates against TFEL/Material
  (`morphogen.validation.tfel_mean_field`, `examples/tfel_mean_field.py`;
  [theory notes](docs/theory.md) §335), through the Python bindings of TFEL 5.2: Hill's
  polarization tensors of spheroids of aspects 0.2, 1 and 5 in a turned crystal of copper
  agree within 5e-9, the self-consistent estimates of polycrystals of copper of spherical
  and elongated grains within 1.1e-8 (TFEL's adaptive integration stops near 1e-9), and
  Hashin and Shtrikman's bounds of isotropic phases, well ordered or not, to round-off.
  TFEL 5.1.0's bounds of the shear modulus of phases that are not well ordered are too
  narrow, and it has no polycrystal without a matrix: the check asks for TFEL 5.2. The
  scheduled job of the programs runs it (it says so and skips while conda-forge's TFEL is
  5.1.0).
* Porous plasticity of a Hill matrix ([theory notes](docs/theory.md) §334): the potentials
  of Gurson–Tvergaard–Needleman and of compaction take Hill's equivalent stress
  (`porous_plasticity: {..., hill: {11: …, 22: …, 12: …}}`, the coefficients of
  `Plasticity`), the criterion of Benzerga & Besson (2001) with `q2 = 2 / h`
  (`anisotropy_factor`). Their points are updated by a closest point projection on the
  plastic strain increment, `Δp` and the porosity, with its analytical Jacobian and
  consistent tangent (whole: within 1e-9 of the differences of the stress), in small and
  finite strains, on the CPU. The coefficients all 1 give the isotropic update within
  1e-10, and a dense matrix Hill's plasticity within 1e-13. The MFront sources write them as
  TFEL 5.2's `GeneralisedGursonTvergaardNeedleman` of the brick (an orthotropic behaviour,
  Hill's criterion its equivalent stress), which MGIS integrates within 1e-10 of morphoGen
  along triaxial paths with coalescence and nucleation, viscous, and in finite strains.
  Rousselier's criterion (its vertex), kinematic hardening, the GPU and Z-mat's files refuse
  a Hill matrix. The revision of the kernels compiled into `update_points` and
  `update_points_finite` changes (`_KERNELS`), so that Numba's caches are compiled again.
* TFEL 5.2 (18/12/2026) in morphoGen's MFront behaviours ([theory notes](docs/theory.md)
  §36): `compile_mfront` compiles the sources in MFront's compatibility mode 5.2.0 from
  TFEL 5.2 on (`COMPATIBILITY_MODE`, `compatibility_mode=`; a source that declares its own
  mode keeps it), so that later versions of TFEL give them the same results; the library
  records it (`declared_compatibility_mode`), and so does the law that MGIS loads, with
  the version of TFEL that generated it (`MFrontLaw.compatibility_mode`, `.tfel`);
  `morphogen info` shows it. TFEL 5.1 has no modes and is served as before.
* MFront configuration files (TFEL 5.2's `--configuration-file`: the compiler, its flags,
  the options of the interfaces), named by `MORPHOGEN_MFRONT_CONFIGURATION` or given to
  `compile_mfront(configuration=...)`, passed to every compilation. Where `tfel-config`
  prints its flags with NUL bytes (conda-forge's TFEL 5.1.0, `broken_compiler_flags`),
  which broke every compilation, `compile_mfront` compiles with `CXXFLAGS="-O2
  -std=c++20"` unless `CXXFLAGS` or a configuration file gives the flags.
* The stress-free expansion of an MFront source, as TFEL 5.2's `mfront-query` answers it
  (`stress_free_expansion`; None before 5.2): the Abaqus inputs of finite strains refuse a
  user's law that declares one (MFront's abaqus interface drops it in finite strains), and
  a material that expands while its MFront behaviour computes no expansion warns that its
  own is not applied along the paths.
* The criteria in finite life against the multiaxial tests of an additively manufactured
  steel (`morphogen.validation.multiaxial_fatigue`; [theory notes](docs/theory.md) §319):
  the 313 tests of Karolczuk & Kurek (2025, Mendeley Data, CC BY 4.0) on thin-walled tubes
  of 18Ni300 maraging steel built by laser powder bed fusion, aged, as built, in 22
  axial–torsional load paths in phase and a quarter of a cycle apart, fully reversed and
  with means; fetched at run time from Mendeley Data or, where it refuses a script, from a
  copy of the same file, checked by the SHA-256 sum Mendeley publishes (`fetch_karolczuk`,
  `KAROLCZUK_*`), and read as documented (`karolczuk_tests`: amplitudes, not ranges; the
  nine tests without a crack as run-outs). In `life_ratios` each criterion now judges the
  tests but those of its own two curves (Sines the fully reversed tensions, the others the
  repeated ones), and the rows hold the `family` of their test; the lives of the two
  records before are unchanged. In phase, the four criteria calibrated on tension and
  torsion predict 0.58 to 0.82 times the lives measured; a quarter of a cycle apart,
  Findley 0.72 (72 % within a factor 2), Crossland 1.8 and Dang Van 2.4; a torsion from
  zero lasts 4.4 times less than the criteria of the invariants predict (Findley 0.64).
* Coupons of an additively manufactured alloy against the struts of its lattices
  (`morphogen.validation.am_coupons`; [theory notes](docs/theory.md) §318; a new section of
  [the case study of the fatigue of titanium lattices](docs/case_fatigue.md#5-the-struts-against-coupons-of-the-alloy)):
  the S–N tests of FatigueData-AM2022 (Zhang & Xu 2023), its workbook fetched at run time
  from figshare, checked by its MD5 sum and read without a spreadsheet library (`tests`: the
  amplitude and the largest stress of each test, its study, steps of processing, surface,
  loading, load ratio and notch); the tests of one alloy, process, surface and cycle
  (`select`: L-PBF Ti-6Al-4V as built, not pressed hot, axial, R = 0.1, plain), the
  scaffolds, lattices, thin struts and porous coatings that the record holds left out
  (`EXCLUDED`): 138 tests of ten studies; their S–N curves with the run-outs kept, per study
  and pooled (`strengths`): medians at 10⁶ cycles of 136 to 429 MPa by study, 229 MPa
  pooled, characteristic 108 MPa. The endurance of the struts that the case calibrates on
  the rhombic dodecahedron is that of a coupon at 130 to 137 MPa, 0.57 to 0.60 of the median
  coupon, in the lower tail of all of them; from the coupons alone the median coupon puts
  the cells that bend at a fifth of their yield stress (the rhombic dodecahedron's tests
  0.12), the characteristic one at a tenth, and by tension the cubic lattice above the 0.80
  that its tests survived.
* Critical distances (`morphogen.homogenization.critical_distance`; [theory notes](docs/theory.md)
  §320): El Haddad's length of a threshold and a plain limit (`critical_length`); the point,
  line and volume methods (`CriticalDistance`, `along`; the ball of radius `1.54 L` whose
  radius Bellett et al. chose, found again from the field of a crack); the inverse search of
  the length from a plain and a notched strength (`inverse_length`) or of the length and the
  intrinsic strength from two notches (`two_notches`), the lengths of lives as a power law
  (`length_of_life`); means over balls of the solid in each point's phase on voxel grids and
  over points (`ball_mean`). `fatigue` and `path_fatigue` take `distance=` (the volume
  method), and a configuration `homogenization.fatigue.distance`: the fields of a cell read
  over balls before the criteria judge them.
* The critical distances against the notched specimens of COST CA23109
  (`morphogen.validation.notched_fatigue`; §321): the bars and plates of Santus et al.
  (2018), Benedetti et al. (2022), Pedranz et al. (2023), Meneghetti et al. (2018), Susmel &
  Taylor (2007, 2008) and Braun et al. (2024) read from their drawings (`SPECIMENS`); their
  elastic fields on 9-node quadrilaterals (`notch_field`, `meridian_mesh`): round bars under
  a unit nominal tension, torsion and bending (the first harmonic), plates in their plane
  (plane stress, edge notches, cutouts, central holes, notches on both edges:
  `symmetric_axis`), the papers' stress concentration factors found again within 1 to 4 %
  (Braun et al.'s, 15 and 13 % above those of the plates they tested, a notch across from a
  cutout, are those of the same notches on both edges: within 0.5 %); along the bisector the
  readings held within the ligament; Santus et al.'s lengths within 2 % (`santus_lengths`)
  and Susmel & Taylor's power laws within 2 %; the lengths in finite life from a plain and a
  notched series, the paper's curves where the record lacks them (`PUBLISHED`), or from two
  notched ones (`calibrate`); the lives of the other notched tests predicted by the criteria
  in finite life read at the lengths or at the root, by the plain curve of their load ratio
  for plates (`notched_life_ratios`). The cast iron's tests in phase at median ratios of 1.0
  to 1.3 (Crossland, Findley, Matake), at the root 4 to 17 times too short; the length of
  torsion nearly ten times that of tension in 42CrMo4+QT, one length serving both in En3B.
* S–N curves fitted to fatigue tests whose run-outs are kept
  (`morphogen.homogenization.sn_curves`; [theory notes](docs/theory.md) §313): Basquin's
  law with a knee and a second slope or an endurance limit (`SNCurve`); its fit by Bayesian
  inference, the run-outs entering the likelihood by the survival of their lives and drawn
  by Gibbs' sampler, the slope free, held or given a prior (`fit_sn`, `SNFit`); the median
  and the characteristic curves (95 % survival with 75 % confidence, as the IIW and
  EN 1993-1-9 read them; without run-outs, exactly the noncentral-t tolerance limit), bands
  of the median and of one more test; the regression of ASTM E739 with its intervals, its
  band, its replication and its test of linearity (`astm_e739`).
* The five multiaxial criteria in finite life (`FiniteLife`; §314): their two limits
  replaced by S–N curves, the life of each point of a cell along a cycle where its
  utilization reaches 1, Findley's plane at the life found, the lives searched where the
  ratio of the curves keeps the criterion meaningful; `FatigueResult.life` and `shortest`,
  and in configurations curves in place of the limits (`bending: {strength, slope}`...)
  with the design life `cycles`, the field `fatigue_life` and the quantity
  `<path>.fatigue_life`.
* Strain–life (`morphogen.homogenization.strain_life`; §316): Coffin, Manson and Basquin's
  curve with Morrow's mean stress and Smith, Watson and Topper's parameter, the torsion
  curve after von Mises or given, the cyclic curve of the compatibility (`StrainLife`);
  its fit to strain-controlled tests, with their stresses as ASTM E606 or with their
  strains alone (`fit_strain_life`); a von Mises plasticity with four kinematic
  hardenings that follows the cyclic curve on stabilized cycles (`cyclic_plasticity`);
  three criteria of a critical plane on the strains and stresses of the points along a
  cycle (`SmithWatsonTopper`, `FatemiSocie`, `BrownMiller`), a period counted as one
  cycle or by rainflow (`rainflow`, ASTM E1049) with Miner's sum. `fatigue` and
  `path_fatigue` read the strains for them (`strain=`), and a configuration takes
  `criterion: fatemi_socie` with its `curve`; the lives of the points of a cell that
  yields along a cycle.
* The criteria of strain against the 914 tension–torsion tests under strain control of
  Chen et al. (2024) (`strain_life_ratios`; §317), each material calibrated on its own
  uniaxial and torsion tests, the stresses of a material point of its cyclic curve:
  Smith, Watson and Topper within a factor 2 for 81 % of the proportional tests and five
  times too long on non-proportional ones and in torsion; Fatemi and Socie and Brown and
  Miller within a factor 2 for about half of the non-proportional tests, their lives too
  long a quarter of a cycle apart (the plasticity has no additional hardening of
  non-proportional cycles). The archive's lives of the tests of Pejkowski and Skibicki
  are reversals, twice their paper's.
* The criteria against multiaxial tests of two open records
  (`morphogen.validation.multiaxial_fatigue`; §315): the benchmark of COST Action CA23109
  (Zenodo 23083493, 723 tests in 12 materials, plain and notched) and the tension–torsion
  tests of Chen et al. (2024, Materials Cloud), fetched at run time and checked by their
  MD5 sums; the records' errors read as documented (fills of the spreadsheet, rows of
  CX18 in 30NCD16, series left out); the error indices at the fatigue limit of ten series
  (`limit_errors`: within a few per cent on Nishihara and Kawamoto's hard steel, Crossland
  14 % on the unsafe side out of phase) and the lives predicted on the curves of each
  series' own tests (`life_ratios`: out of phase, Findley's median ratio 1.03, the
  criteria of the invariants three to four times too long).

* Persistent homology of images (`morphogen.analysis.persistence`): the components,
  tunnels and cavities of the sublevel sets of a field, or of the signed distance of a
  phase (`persistence(image, phase=1)`: its erosions below zero, its dilations above), each
  with the level at which it appears and the one at which it merges or is filled, as
  persistence diagrams. The complex is that of `euler_characteristic` and `betti_numbers`
  (the phase 6-connected), in planes and volumes, periodic along any axes; at every level
  its Betti numbers and Euler characteristic are those of the sublevel set. Components by
  a union-find, the top dimension by the same on the dual complex, the tunnels of a volume
  by a reduction with clearing, in compiled kernels: a 64³ field in a second, the
  diagrams of GUDHI to the last digit in about half its time. `Persistence` gives Betti and
  Euler curves, landscapes, persistence images, total persistence and entropy;
  `bottleneck` and `wasserstein` compare diagrams. The measure `persistence` (configuration
  files, `morphogen analyze --measure persistence`, the interface) writes, per dimension,
  the pairs that last longer than a voxel per unit volume, their mean and longest
  lifetimes and their entropy ([measures](docs/measures.md#persistent-homology),
  [theory notes](docs/theory.md) §312).
* The anisotropy of the foam's tests, in [its case study](docs/case_alsi_foam.md#8-the-anisotropy):
  the plates whole, from the 16 archives of their raw scans (12.4 GB, fetched by parallel
  range requests and checked against Zenodo's MD5 sums, each slice reduced to its grey
  levels over blocks of 4 x 4 pixels and its metal at 15.1 µm: `fetch_scans`, `scan_grey`);
  the frame of each plate measured (`plate_frame`, recorded in `PLATES`: the rectangle of
  least area of its footprint, the planes that bear on its faces, `bearing_plane`; its core
  overlaps the authors' with a Sørensen–Dice index of 0.69 to 0.86) and the plate turned
  into it (`plate`); its ends read at 15.1 µm (`plate_ends`), the plate stood on one of them
  between parallel platens that touch the walls standing out, crushed until they carry the
  load at the walls' flow stress (`seat`, `Seating`, `FLOW_STRESS`); the platen test of
  section 5 as a function, its platens bonded to the whole ends or to the walls that touch
  them, the strain of each face read by six virtual extensometers placed as the paper's
  (`platen_test`, `PlatenTest`, `EXTENSOMETERS`). The paper's photograph of B is the face +z
  of its plate. The plates are graded through their thickness (their share of solid rises
  by half from one face to the other) and isotropic in their plane: between bonded platens
  they differ by 2 to 6 % along x and y, by 1 to 10 % read on the face of the tests, which
  find 32 to 42 %; the paper's first explanation, defects outside the cores, does not hold.
  Their ends stand out of the planes that bear on them by tenths of a millimetre, the tests
  compress them by micrometres: with the walls the platens touch, crushed at 80 or 350 N,
  the face reads 0.75 to 2.2 times what bonded platens give, and E_x / E_y ranges over the
  placings from 0.75 to 0.94 (A), 0.44 to 0.85 (B) and 0.87 to 1.58 (C), against the tests'
  1.42, 0.76 and 1.32: the contacts make the plates as anisotropic as the tests, B's
  direction whatever end it stood on, but do not predict each test (not A's), which hangs on
  micrometres of crushing and on the end each stood on, which the paper does not report.
* A case study, [a closed-cell aluminium foam, its stiffness from its
  tomography](docs/case_alsi_foam.md): three plates of an AlSi10Mg foam made from powder
  (Schlüter et al. 2026, Production Engineering 20, 24; Zenodo record 16980358, CC BY 4.0),
  their porosity, cells and walls; their thickness read through their raw scans, 4.7 to
  5.1 mm as the paper cut them, of which the segmented volumes are cores 3.0 to 3.6 mm thick;
  the walls' modulus from 306 indents against the paper's 64.74 GPa; the moduli of the
  compression tests as the paper measures them (its Table 9 again within 2.8 % for ten ramps
  of eleven); each core compressed between platens by the FFT solver, and the effect of the
  voxels (a third less from 182 to 60.6 µm, not yet settled); against the tests, the paper's
  homogenization and simulated tests (its Tables 5 and 8; the record's own numerical archive
  holds another run, 11 to 34 % stiffer), and Gibson and Ashby's scaling. morphoGen's cores
  lie 13 % below to 23 % above the paper's simulated tests; the tests are 0.95 to 1.91 times
  morphoGen's, and their anisotropy is not predicted. `morphogen.validation.alsi_foam`
  holds the record and the paper's values with their tables (`PAPER`): `fetch` reads the
  tables of contents of the archives by HTTP range requests (`RemoteFile`) and takes out
  only the members read (5.5 MB of the 2.2 GB of three archives, and a workbook of 4 MB),
  each file checked against its SHA-256 sum (the whole archive, checked against Zenodo's
  MD5, where ranges are refused), with a User-Agent of its own; `read_xlsx` reads the
  workbooks without a spreadsheet library; `scan_slice` reads a raw slice of the scans out
  of their archives and `scan_thickness` the thickness of a plate from the profile of its
  scan (`SCANS`); `volume`, `quarters`, `homogenization`, `simulated_compression`,
  `nanoindentation` and `compression_tests` (`CompressionTest.modulus`, by default between
  the paper's stresses) read the volumes, the record's results, the indents and the tests.
* Beams: `beam_stiffness(cell, materials, axis=0, shear=True)` from the cell of a beam
  periodic along its axis, and `section_stiffness(section, materials)` from a cross-section
  (a mesh of the plane, solved as one layer). They give the stiffness of Euler and
  Bernoulli with Saint-Venant's torsion (4 x 4: extension, twist, two curvatures), the
  tension and shear centres, Timoshenko's 6 x 6 stiffness with its transverse shear, the
  thermal resultants and the mass per unit length. The shear comes from the gradient of the
  moments with the prestrain of their fluctuations: the energy of Saint-Venant's flexure,
  6 (1 + ν)² / (7 + 14ν + 8ν²) for a disc, 5/6 for a rectangle of Poisson's ratio zero,
  1/2 for a thin tube; the shear centre of a channel within 0.2 % of the thin-walled
  formula. The strains of the theory of beams are taken at the points of integration (exact
  on 3-node triangles and 4-node tetrahedra), a section's layer is tied along the axis (its
  fluctuations those of its triangles), and Timoshenko's compliance holds the energy that
  the shear states share with those of Euler and Bernoulli: the 6 x 6 of an anisotropic
  section, its couplings included, is OpenSG's on the same triangles to the digits it prints
  ([theory notes](docs/theory.md) §305).
* The local fields of plates and beams under given loads: `PlateProblem.fields` and
  `BeamProblem.fields` take generalized strains or resultants, shear forces and a change of
  temperature, and give the strain, stress and energy of each element of the cell;
  `homogenization.plates.write_cell_fields` writes them to a `.vtu` file (§306).
* OpenSG, the Mechanics of Structure Genome of Purdue University: `morphogen.io.opensg`
  writes the structure genome of a mesh of tetrahedra or of triangles of the plane with the
  materials of its phases (their frames, their voids) as the SG of a solid, a plate or a
  beam (`write_opensg`, `morphogen opensg export`), reads OpenSG's files back as morphoGen's
  meshes and materials (`read_opensg`; the strips, voxels, plate cells and laminates whose
  problems are those of its line elements, regular grids, 2-D plates and layups), runs it
  (`run_opensg`, `opensg` on the PATH or `MORPHOGEN_OPENSG`; `morphogen doctor opensg`) and
  reads its results (`read_opensg_output`: the law, its compliance, the expansion, the thermal
  resultants, the conductivity, the mass). `morphogen.validation.opensg_cases` fetches the
  cases of OpenSG's test suite at a pinned commit (SHA-256 sums) and solves them with
  morphoGen's laminates, plate cells, beams and periodic finite elements: 26 of the 34 cases
  agree with their references to the eight digits printed (the honeycomb sandwich beam of
  6,640 triangles, Timoshenko's 6 x 6, to 1.4 x 10⁻⁸), the eight others differ by their
  discretizations (quadrilaterals and hexahedra cut into triangles and tetrahedra), explained
  case by case against converged values; `beam_case` gives the beam cases to another beam
  solver; `cross_check` runs OpenSG on a cell of a plate and a section that morphoGen writes
  (as a solid and as a beam), the same laws to the digits printed, the transverse shear of
  the plate another theory (0.6 to 0.7 %); `examples/opensg_cases.py` runs both
  ([theory notes](docs/theory.md) §307).
* The rule of the layers of morphoGen, for its imports: a module imports, when it is
  imported, only the packages of its layer and of the layers below, and no cycle of imports
  joins packages of different layers. `morphogen.architecture.imports()` reads the imports
  between packages from the sources, `layer_breaks()` and `import_cycles()` find those that
  break the rule, and `EXCEPTIONS` lists the two that do on purpose, each with its reason;
  a test keeps the rule. `architecture.map_svg()` draws the layers, their packages and
  these imports, and the page of the architecture shows the drawing: point at a package
  to see what it imports and what imports it.
* The tortuosity factor of the pores of a voxel image, `morphogen.homogenization.
  tortuosity_factor`: the effective diffusivity between two faces of an image, no flux
  through the four others, by finite volumes on the voxels (fluxes through their faces
  only, the harmonic mean of the diffusivities of two neighbours, the concentrations held
  half a voxel outside) — the scheme and the conditions of TauFactor —, the phases at any
  diffusivity, boxes for voxels, closed pores and dead ends left out; the MacMullin
  number, the tortuosity factor, Bruggeman's exponent, the anisotropy and the porosity
  that percolates along each axis (`Tortuosity`). Conjugate gradients and smoothed
  aggregation solve it, the flux read from the energy of the field: 20 to 40 s per axis on
  a volume of 16 million voxels on four cores. `bruggeman_fit` fits Bruggeman's relation,
  or Archie's with a prefactor, to factors at several porosities. On the fourteen
  electrodes below it gives the factors of TauFactor within 0.25 %, the rounding of the
  published table.
* `SmoothedAggregation(..., radius="bound")`: Gershgorin's bound of the spectral radius
  that weights the smoothing of the prolongators, in place of its estimate by ARPACK,
  which took 60 s of the 75 of a hierarchy of 8 million unknowns of a conduction on
  voxels; the default is unchanged.
* `morphogen.validation.battery_electrodes`: the fourteen electrodes of NMC532 and graphite
  of the NLR battery microstructure library, calendered or not, with their generated
  carbon-binder domains (28 volumes, 119 MB, fetched at run time and checked against their
  SHA-256 sums, under NLR's terms of use of data), read with their through-plane axis
  along z (five of them store it along the columns of their stacks), and the values of
  Usseglio-Viretta et al. (2018): Tables I and III, the corrective factors of the carbon
  and binder, the footnotes.
* A case study, [the tortuosity of lithium-ion electrodes, images against
  measurements](docs/case_electrodes.md): on the paper's volumes, the factors of the pores
  and the carbon and binder together are TauFactor's within 0.25 %; with the carbon and
  binder impermeable, the pores alone are 1.11 to 1.86 times as tortuous, the corrective
  factors that the paper found on the same volumes; against the impedance of the
  electrodes, in the terms of V&V 20, they agree for 1-UNCAL, 1-CAL and 7-CAL and miss the
  eight others both ways (the uncalendered graphites measured 1.5 to 1.8 times as
  tortuous). A carbon and binder that conducts, the anisotropy (1.06 to 1.21 for the NMC,
  2.0 to 2.4 for the graphite), Bruggeman's exponents (1.8 to 2.1 and 2.8 to 2.9), and the
  resolution and size of the volumes. About half an hour.
* Anderson's acceleration of fixed points, `morphogen.homogenization.anderson.Anderson`:
  type II, a weighted norm, a ridge, and safeguards (a reach, the rejection of a candidate
  whose merit grows back to the plain update, a wait for a contracting stage, a projection
  on the admissible set). The alternate minimizations of the phase field of voxel images use it by
  default in small strains (`acceleration=5`; on request in finite strains, where an
  extrapolated damage can make Newton's iterations of a running crack fail): 209 → 171 alternations on
  a cell with a stiff inclusion, 97 → 77 on a row of slits, the same strength and fracture
  energy. The bending and section specimens of the phase-field cohesive zone model take it
  on request (`run(..., acceleration=5)`: 26 to 36 % fewer alternations, the peak nearer to
  that of a tight tolerance). The microdamage of cleavage planes mixes its updates through
  it, at depth one as before ([theory notes](docs/theory.md) §302).
* The fixed point of a homogeneous reference medium along loading paths:
  `NonlinearFEProblem(..., scheme="fixed_point")` and `NonlinearFFTProblem(...,
  scheme="fixed_point")`, `nonlinear: {scheme: fixed_point}` in the configurations. The
  stiffness of the reference replaces the tangent, factorized (or its multigrid built) once
  for the path on meshes, inverted in Fourier space on voxels (the basic scheme in the form
  of the displacement), accelerated by Anderson (`acceleration`, 5). On 10-node meshes
  solved by LU it reaches the stresses of Newton's method 3.7 times faster at 5,186
  unknowns and 6.2 times at 12,290; with multigrid Newton is 2.7 times faster, and on
  voxels the two are within 10 to 20 %. Newton's method stays the default
  ([theory notes](docs/theory.md) §303).
* The results of the loading paths count their work: `evaluations` (the integrations of the
  points) and their time `local_s`, `linearizations`, `linear_solves` and their time
  `linear_s`, and the `scheme`.
* An inelastic cross-check of morphoGen against Code_Aster and MFront,
  `morphogen.validation.notched_bar`: a notched round bar (10 mm in diameter, a groove of
  radius 4 mm leaving 6 mm) on a structured mesh of linear tetrahedra, under two cycles of
  tension (von Mises elasto-viscoplasticity) and under tension and torsion a quarter of a
  cycle out of phase (porous plasticity of Gurson, Tvergaard and Needleman). Code_Aster
  solves the same mesh, instants and laws, its points integrated by MFront's brick compiled
  from morphoGen's export. Over the whole histories the two codes differ by about 10⁻¹¹
  on the force, the torque and the mean cumulated plastic strain of the notch (relative),
  and by about 10⁻¹² on the cumulated plastic strain and the porosity of every point
  (absolute).
  The example `examples/notched_bar_code_aster.py` runs both cases ([theory
  notes](docs/theory.md) §304).
* `morphogen.validation.trajectory_errors`: the differences of two histories of a loading
  over all their steps, relative for global quantities, absolute for fields.
* `elastic_properties` in `morphogen.io.mfront.mfront_source` and `write_mfront`: the
  Young's modulus and Poisson's ratio of MFront's brick as the material properties
  `YoungModulus` and `PoissonRatio`, which Code_Aster asks of an MFront behaviour.
* A job of the CI, `.github/workflows/programs.yml`, weekly and on demand: MFront, MGIS,
  Code_Aster and CalculiX installed from conda-forge, and the tests that need them, which
  the CI skips.
* **Virtual X-ray tomography** (`imaging.tomography`): any structure scanned in parallel
  beam, laminography or cone beam by TomoJAX, its phases given linear attenuation
  coefficients, the projections recorded as Poisson counts and reconstructed (filtered
  backprojection, FDK, CGLS, FISTA and the other solvers of TomoJAX), against the exact
  attenuation averaged over the same voxels. `synthetic_series` takes a `tomograph`, whose
  reconstructions become the images of the series. TomoJAX is the optional extra `tomo`
  (Linux and macOS; on Windows, in WSL) ([theory notes](docs/theory.md) §301).
  `examples/virtual_tomography.py` compares the three geometries on a packing of spheres,
  and filtered backprojection with FISTA-TV from fewer and fewer views. New public
  names: `imaging.tomography.Tomograph`, `VirtualScan`, `scan` and `GEOMETRIES`; new
  keyword `tomograph` of `imaging.series.synthetic_series` and field of `Series`.
* The model `patchy_tiles` checked against the record of Lin et al. (2026) at a quarter of
  the paper's schedule (1.2 x 10⁷ steps): its tiles form the paper's kagome lattice, 80 % of
  their patches meeting in threes (92 % in the paper's run), and the paper's own run of the
  design is the 10th nearest of the 10,430 to morphoGen's assembly ([theory
  notes](docs/theory.md) §300).
* `patchy_tiles` run at the paper's whole schedule (5.2 x 10⁷ steps) for seven of the eight
  designs checked against the record: the paper's own run of the design is the nearest of
  the 10,430 to morphoGen's assembly, or the second, for six of them, and the 11th for
  3².4.3.4. Kagome is the nearest at each of four seeds, 86 to 91 % of its patches meeting in
  threes (92 % in the paper's run); at a quarter of the schedule, the same seeds put the
  paper's run 3rd to 613th ([theory notes](docs/theory.md) §300).
* A warm start for `design.invert`, by two keyword arguments added to the public
  interface: `warm` starts begin at the designs of `initial` of least surrogate loss, one
  design each, the logit of its category at `warm_logit` (3) and its continuous values as
  they are. None by default, so the search and the numbers of §298 and §300 do not
  change. On the rules of automata of the test, warm starts for half
  of the 400 starts raise the share of 20 training seeds whose top 10 candidates reach a
  cost below 0.15 from 25 to 85 % (from 60 to 100 % with 10,000 rules). A learning rate
  per variable, other temperatures, greedy bit flips and a search on an ensemble of
  surrogates did not help ([theory notes](docs/theory.md) §298).
* A case study, [a tailored composite wing box](docs/case_wing_box.md): the box of NASA
  Langley whose covers of unbalanced angle plies twist it as it bends (Wijayratne 2004,
  NASA/CR-2004-212650), its cross-section meshed ply by ply and homogenized into
  Timoshenko's beam with its couplings, set against the report's closed-form box (within
  2.6 %, which its code, run again, reproduces to the digits of its tables) and against the
  bending, twist and strains measured. The test takes the shear modulus of the report's text
  (0.64 Msi, not the 1.53 Msi of its Table 3-1) and brackets that the report does not
  dimension, read on the strains of the root; the beam then bends and twists the box under a
  force at the middle of the chord within 4 and 12 %, while under the torque the box twists
  ten times as much as any beam: its open tip loaded at a corner changes the shape of its
  sections. `morphogen.validation.wing_box` holds the record transcribed from the report
  (`WING_BOX`, the geometry, layups, material, the tables of the tests), fetches the report
  and checks its SHA-256 sum (`fetch_wing_box_report`), meshes the section with its brackets
  (`box_section`), runs the report's closed-form code (`closed_form`) and the prismatic
  cantilever of a 6 x 6 stiffness (`cantilever`).
* **Toolpaths as G-code** (`morphogen.io.gcode`; [theory notes](docs/theory.md) §203):
  `write_gcode` writes a toolpath in plain G-code, in millimetres and absolute coordinates
  whatever its unit, after a header of comments: each layer reached at its top, each path
  by a travel (`G0`) and traced by printing moves (`G1`) at the feed rate of its speed (the
  `laserspeed` or `depositionspeed` of its profile, or `speed`, a number or one per profile),
  a dwell between layers (`G4 P`). A beam is switched on and off around each path by
  commands of one's own (`on="M3 S{power}"` and `off="M5"` by default; `M106 S{power}` and
  `M107` for a machine that reads those), the power written as given, with no conversion;
  beads push filament along the axis `E`, relative (`M83`, the default) or absolute (`M82`),
  the volume of their bead over the cross-section of the filament (1.75 mm by default), and
  draw it back on the travels with `retract`. The numbers have a fixed number of decimals:
  the same toolpath gives the same file. `read_gcode` reads G-code back, the files of other
  programs too (moves, arcs `G2` and `G3` cut into chords within a tolerance, `G4`,
  `G20`/`G21`, `G90`/`G91`, `G92`, `M82`/`M83`, the commands of the source), as the printed
  paths of each layer with their filament, speed and power, the travels and the dwells.
  `Toolpath.write` writes `.gcode`, `.gco` and `.nc` files with the options of
  `write_gcode`. New public names: `io.write_gcode`, `io.read_gcode` and the module
  `io.gcode` with its constants; new keyword arguments `**options` of `Toolpath.write`.

### Changed

* Plates: the cell of a plate takes the strains of Kirchhoff and Love of its generalized
  strains, `E + (z - zr) K` in its plane, at the points of integration, as the beams do,
  instead of interpolating their displacements at the nodes. The curvatures' displacements
  are quadratic, which 4-node tetrahedra do not hold: their interpolation added transverse
  shears, and the plates of linear tetrahedra were too stiff in bending (on 2 x 2 x 2 boxes,
  `D` two to four times too stiff; a fifth on four layers of a homogeneous plate, now its
  contraction across it alone, 0.44 %). The stiffness is that of the fluctuations
  (`PlateProblem.fluctuations()`, new) with the energies of these strains; the bending
  gradient, the thermal, swelling and field resultants, the local fields
  (`PlateProblem.fields`), the elastic limits (`plate_strength`) and the prestress of the
  buckling of plate cells (`plate_buckling`, `plate_band_structure`, through
  `initial_stress_matrix(..., plate=...)` and `largest_strain(..., plate=...)`) take them
  likewise. `unit_displacements()` still gives the displacements at the nodes plus the
  fluctuations, for display. On straight 10-node tetrahedra, which hold the displacements,
  the results are unchanged to round-off; with `integration="bbar"` the loads stay those of
  the nodal displacements, consistent with its matrix. The translations of the fluctuations
  are held at one node where the material of the cell is one piece, without the shift of
  the diagonal. `PlateProblem(..., prismatic=0)` (or 1) ties the nodes of each line along
  that axis, for a plate the same along it: the cell of a plate extruded from its section,
  whose fluctuations are then those of its 3- or 6-node triangles whatever the width of the
  layer. OpenSG's plates of 2-D SGs of 3-node triangles (`validation.opensg_cases`, solved
  so, by LU) now agree with their references to 2.3 x 10⁻⁸, where `D` was 6 x 10⁻⁵ to
  1.2 x 10⁻⁴ higher: 26 of its 34 cases to the digits printed
  ([theory notes](docs/theory.md) §122, §307).
* The map of the program follows the imports: `optimization` moved from the layer
  Generation to Applications, and the layer Materials and behaviours now sits above
  Computation, whose material points its behaviours build on (`morphogen map` and the page
  of the architecture list them so). The rotations and Miller vectors of the lattices of
  crystals moved from `homogenization.crystal` to `orientations`, which `texture` and
  `variants` import instead; the models `part` and `mesh_particles` import the surfaces of
  `mesh` where they use them. Nothing public changed name.
* The phase fields of voxel images in small strains accelerate their alternate minimization by default:
  their results move within the tolerance of the alternations (`acceleration=0` gives the
  plain alternations of earlier versions).
* `morphogen.io.code_aster.read_aster_table` also reads the tables whose names hold no
  integral, by their `NUME_ORDRE` (the reactions of `POST_RELEVE_T`).
* The DOI of version 1.4.0, 10.5281/zenodo.25199666, replaces that of 1.3.0 in
  `CITATION.cff` and on the page on citing; the guide of releases lists it with the others.

### Fixed

* The porous plasticity of a Hill matrix (§334) integrates dense and nearly dense matrices
  along triaxial strain paths too, as the isotropic potentials do since the fix below: its
  update (the closest point projection of eight unknowns) holds the porosity of a dense
  point at zero unless pores nucleate in the step, and brackets the porosity at the end of
  the step where Newton's method fails (`_hill_solve`, `_hill_bracket`). Along the
  triaxial path of the MFront exports a dense GTN of a Hill matrix failed at `t = 4.0`
  (12.5 with the coefficients all 1; at step 2 of a shorter triaxial path), and `f0 = 1e-6`
  at 2.8; they now give Hill's plasticity (dense) and the cavitation of the isotropic
  kernel (the coefficients all 1, within 10⁻¹² in porosity). Paths that converged before
  give the same bits, the dense ones without their porosity of roundoff
  ([theory notes](docs/theory.md) §334).
* The porous plasticity of a dense or nearly dense matrix integrates along triaxial strain
  paths ([theory notes](docs/theory.md) §49). A dense point (`porosity` 0) of GTN,
  Rousselier's criterion or the elliptic one with `F(0) = 0` stays dense unless pores
  nucleate in the step, its volume change and porosity held at zero: the roundoff of its
  volume change had left a porosity of 10⁻²⁶ that grew as voids do, by GTN's relative rate
  `3/2 q1 q2 sinh(3 q2 Σm / 2σ*)` per unit of `εq`, until it cavitated and no step
  converged (GTN at `t = 3.6` of the triaxial path of the MFront exports, Rousselier's at
  6.6). A nearly dense matrix (`f0` from 10⁻⁸ to 10⁻⁴ there, Rousselier's too) cavitates:
  below a porosity of about `2 σ* / (3 q2 K)` its hydrostatic yield falls with the growth
  of the voids faster than the elastic relief of their volume change can follow (a
  snap-back of the point; Huang, Hutchinson & Tvergaard 1991), and the solution of the
  backward Euler step is a jump of the porosity, to 3 to 10·10⁻³ there, away from which
  Newton's method went from the porosity at the start of the step. Where Newton's method on
  the four equations fails, the kernel now brackets the porosity at the end of the step
  (the three other equations solved at a held porosity, the root of the residual of the
  porosity by Illinois' regula falsi). The jump converges as the steps are refined and
  forgets `f0`, and its consistent tangent is that of central differences. The GTN
  derivatives at `f* = 0` no longer form `0 · cosh`, which overflowed beyond a mean stress
  of `470 σ* / q2` (a dense point failed under a pressure of 660 `σ*`). Paths that
  converged before give the same bits, the dense ones without their porosity of roundoff.
  The CUDA port (and so the MFront sources of the porous plasticities outside MFront's
  brick) follows, and a test builds it for the host with a C++ compiler and compares it
  with the Numba kernel step by step.
* An MFront source is compiled again when MFront changes (`compile_mfront`: the key of
  its cache holds the path and the `--version` of `mfront` beside the source): a library
  compiled by TFEL 5.1.0 links `libTFELMaterial.so.5.1.0` and the other libraries of that
  version, which an update to TFEL 5.2.0 removes, and the cache served it all the same.
  The libraries already in the cache are compiled once more. morphoGen's MFront tests pass
  with TFEL 5.2.0 (18/12/2026, built from its sources; MGIS 3.1 loads its libraries), and
  the behaviours that morphoGen writes give the stresses of TFEL 5.1.0 within 1e-10 along
  the paths of those tests.
* morphoGen works with gmsh 5 (5.0.0, 18/12/2026): the extra `cad` asks for `gmsh>=4.13`
  again (also in the conda recipe), gmsh 4 and 5 alike. gmsh 5 writes the solids that
  share faces as one non-manifold product of a STEP file
  (`Geometry.OCCWriteSTEPNonManifold`, on by default), and its solids were read back
  without their names: `shape_step` and the parts of the verification write a product for
  each solid again, as with gmsh 4. gmsh 5 meshes the same `size` with 10 to 30 % fewer
  nodes (the optimizer of its Netgen no longer splits the longest edges): the benchmarks
  of `morphogen verify` stay within their tolerances on their default meshes, and their
  values extrapolated from finer meshes agree with those of gmsh 4 within 0.06 % (T1
  50.449 MPa against 50.475). Seven checks of the tests had bounds set on the meshes of
  gmsh 4: those of gmsh 5 missed five (the stresses recovered at the nodes of LE11 and T1
  and at the rim of a hole, the last on macOS only, the temperature across the slab of T4,
  the change of the cantilever from a mesh to the next) and barely met two (the spread of
  σzz along the circle of LE11, the nodes of T3).
  Their bounds hold now on the meshes of both (the cantilever's elements 0.4 and 0.2
  instead of 0.5 and 0.25). The types of the faces come from `getEntityType` where gmsh
  has it, instead of `getType`, deprecated since gmsh 4.14. The CI tests gmsh 4 on its
  Ubuntu job of Python 3.12 and gmsh 5 on the others
  ([structures](docs/structures.md#verification), [theory notes](docs/theory.md) §200,
  §219, §222).
* The counts of models: the draft of the paper said 47 models and the theory notes (§75)
  46 models of the registry, where the documentation has 139 (the registry 140, `voronoi`
  and `laguerre` sharing a row of the page of models). A test checks every "N models" of
  the README, the pages of the documentation and the draft of the paper against the rows
  of the page of models, and that each model of the registry has one row there.
* `Laminate.stiffness()` gave its thermal resultants and free thermal strains with the
  wrong sign for the form of `plate_stiffness` it has: the resultants `+∫ Q α dz` of the
  classical theory where `plate_stiffness` gives those of the plate held flat, `-∫ Q α dz`,
  and the free strains `-α` of a heated homogeneous laminate. A laminate panel held in its
  plane and heated (`Laminate.buckling(..., temperature=..., held="plane")`) was in tension
  and did not buckle, and cooled it buckled. The thermal resultants of `stiffness()` are now
  those of the plate held flat and its free strains those of `response(temperature=1)`; the
  property `Laminate.thermal_resultants` keeps the classical sign.
* The MFront sources of morphoGen's own porous kernels (Rousselier's criterion, the
  elliptic one, the nucleations and tables outside MFront's brick) compile again: they
  called `porous_update` without the argument that symmetrizes its tangent, which they
  now pass, as they declare a symmetric tangent. The exports to AMITEX_FFTP and Abaqus that
  hold them compile too.
* The test of the neural adjoint on automaton rules trains its surrogate in float64 and
  runs its top 20 candidates, as the example does. In float32 the surrogate changed with
  the processor's BLAS kernels: the best candidate cost 2.13 on some runners of the CI,
  below 0.15 on others. The docstring of `train_surrogate` and the theory notes (§298) now
  say that only float64 reproduces a surrogate across processors, and how many training
  seeds reach the test's bound.

## 1.4.0 (2026-12-14)

### Added

* **The order of point patterns** (`analysis.order`), after Lin et al. (2026) ([theory
  notes](docs/theory.md) §297):
  - the bond-orientational order `ψ_k` of points of the plane (`bond_order`) over their `k`
    nearest neighbours, a number of nearest, a cutoff or their Voronoi neighbours (weighted
    by the edges), and the laws of `|ψ_k|` for `k = 2..8` (`bond_order_histograms`, the
    descriptor BO), where `ties="average"` weighs every choice among tied neighbours alike;
  - the exact areas of the Voronoi cells of periodic points (`voronoi_areas`, volumes in
    3D) and their law free of scale (`voronoi_area_histogram`, the descriptor VC); the
    peaks of `g(r)` (`rdf_peaks`, the descriptor RDF), `analysis.radial_distribution` now
    also in a periodic rectangle of the plane;
  - Steinhardt's `q_l` and `ŵ_l` of spheres (`steinhardt`), with the averages of Lechner &
    Dellago, the global `Q_l`, the Minkowski weights of the Voronoi facets, and the solid
    spheres of ten Wolde et al. (`solid_particles`): morphoGen's packings grown fast stay
    amorphous, slowly grown some crystallize;
  - the exact periodic vertices of the eleven Archimedean tilings, of the Pythagorean
    tiling and of the gyrated truncated hexagonal and gyrated hexagonal targets of Lin et
    al. (`reference_tiling`; the gyrated hexagonal one, with their proportions, is the snub
    hexagonal tiling `3⁴.6`), the tiling nearest to a pattern (`nearest_tiling`, by
    Wasserstein distances between the laws, robust to disorder) and the correlation ratio
    `η²` (`correlation_ratio`).

* Inverse design by a neural adjoint (`design.adjoint`, after Lin et al. 2026;
  [theory notes](docs/theory.md) §298; `examples/neural_adjoint_rules.py`): a surrogate
  network of the descriptors of designs of categorical and continuous variables
  (`DesignSpace`, `train_surrogate`: Adam, min-max scaled descriptors, early stopping, the
  symmetries of the designs such as the rotations of a square tile, `CyclicBlocks`),
  inverted from many starts at once through a Gumbel-softmax relaxation of the categories
  and a penalty that keeps the continuous values where the surrogate was trained
  (`invert`); the distinct candidates are ranked for simulation. Against the genetic
  algorithm of `fit_rule` on the rules of automata of the plane, it reaches comparable
  costs once trained, for 20,000 runs up front.

* **Patchy tiles** (`patchy_tiles`), after Lin et al. (2026): square DNA-origami tiles of 3 x 3
  beads with patches at some of their twelve edge sites, protruding by a ratio `p`, assembled
  by Langevin dynamics of rigid bodies (BAOAB, Verlet lists) as the temperature falls along
  the paper's schedule (`steps: [1000000, 1000000, 50000000]`, some hours) or a shorter
  default; truncated Lennard-Jones attraction between patches, Weeks–Chandler–Andersen
  repulsion otherwise. The void, cores and patches have exact implicit functions, the final
  centres, angles and bonds of the tiles are kept, and the areas of the phases are exact
  (unions of discs by Green's theorem). Checked against the gradient of the energy, energy
  conservation, equipartition, Ornstein–Uhlenbeck diffusion, the melting of a dimer and the
  paper's own assemblies (design `2222` fourfold at `p = 0.1`, sixfold at `p = 0.6`).
  `morphogen.design.patches` counts the designs of patchy polygons up to rotations (and
  reflections) by Burnside's lemma: 1044 for the square of three sites per edge, the
  paper's 1043 and the bare tile ([theory notes](docs/theory.md) §299).

* **The record of Lin et al. (2026)** (`validation.patchy_assembly`; [theory
  notes](docs/theory.md) §300): their 10,430 runs of patchy tiles (Figshare) and the
  descriptors and split of their code, fetched at run time and checked against SHA-256
  sums, never shipped (neither states a licence), read without their code. The twelve bits
  of a design read clockwise around the tile, as the snapshots show. Their RDF and BO are
  recomputed as theirs; their VC follows its published definition in 63 runs only, while
  their targets follow it. Their inverse design retrained (`design.adjoint`: a test error of
  2.60 x 10⁻³ against the paper's 2.33 x 10⁻³) and set against every run of the record,
  whose best runs bound any inverse design: on that surrogate, the candidates as the paper
  selects them hold the best run for 4 of the 14 targets, `invert`'s default for 10. The
  model `patchy_tiles` nears the paper's assemblies as its anneal lengthens.
* More random sets of Jeulin (2021):
  - **Iterated dead leaves** (`iterated_dead_leaves`): the classes of a dead leaves
    tessellation, neither convex nor connected, laid as the leaves of the next one,
    generation after generation, by a perfect simulation on a lattice; a mosaic of phases on
    the last tessellation, or a Boolean model of its classes as grains; leaves of spheres or
    of cubes turned about z (the polycrystalline salt). The grains of generation k have the
    reduced covariogram r / (2^k − r (2^k − 1)), which the realizations follow
    ([theory notes](docs/theory.md) §292).
  - **Composite dead leaves** (`composite_dead_leaves`): the boundaries of the classes of a
    dead leaves tessellation of spheres dilated by a ball, a phase connected at every
    fraction, built as the dead leaves of composite spheres whose cores are the cells; the
    capacities of balls and segments, the covariances of the two phases (11.175) and the
    specific surface in closed form; `dilated_boundaries` for any realization of dead
    leaves of spheres ([theory notes](docs/theory.md) §293).
  - **Colour dead leaves whose intensities vary in time** (`colour_dead_leaves`): leaves of
    each phase falling at rates growing as powers of the time, a point taking the first
    leaf over it (germination in a melt) or the last (coverage), the uncovered points
    liquid; the fractions (11.36)–(11.37) and the covariances of all the phases, the
    germination's derived as the coverage's (11.40) ([theory notes](docs/theory.md) §294).
  - **Boolean aggregates of boxes** (`box_aggregates`): aggregates of rectangles implanted on
    the Poisson germs of a rectangle, extruded through the thickness (exercise 14.3.1), or
    of boxes in space; the measure of an aggregate dilated by a box in closed form, (14.73)
    and (14.74) in the plane, the capacities of boxes and the covariance
    ([theory notes](docs/theory.md) §295).
  - **The third order of the hierarchical Boolean model** (`hierarchical_boolean`):
    `trivariate` and `central_correlation`, the law of three points and the third central
    correlation function W3 on Poisson planes and STIT tessellations (exercise 6.15.2)
    ([theory notes](docs/theory.md) §296).

* Tessellations of Jeulin (2021) left out at the second round ([theory notes](docs/theory.md) §289 to §291):
  - `stit_tessellation`: `initial: voronoi` (`initial_intensity`) and `initial: dead_leaves`
    (`initial_radius`), the STIT dividing each class of the initial tessellation (Jeulin 2021,
    Remark 7.2; new microstructure kind `stit_of_cells`), with `same_class`, the covariance and
    `cell_intensity`; `boundary_cells: keep` (León et al. 2020: the cells cut by the window
    keep their shapes); `cell_statistics()["weight"]` and `edge_corrected_mean`
    (Miles–Lantuéjoul).
  - `geodesic_voronoi`: `stencil: 2` (98 neighbours: lengths within 4.9 %, against 12.8 %);
    `radius` with the metrics `speed` and `field` (geodesic Laguerre cells, exact on the
    lattice; `morphogen.models.geodesic.power_zones`).
  - `concrete`: `packing: absorption`, the book's sequential absorption (each polyhedron set
    with uniform axes and moved to the contact of another, the largest volumes first;
    `morphogen.models.particles.sequential_absorption`): 45 % of aggregates in a periodic
    box of side 8, against 30 % by random addition.

* The last models of Jeulin (2021), ch. 9, 10 and 15 ([theory notes](docs/theory.md) §285 to §288):
  - **Rough sheets** (`sheet_indentation`, `roughness_transfer`): a sheet indented by Poisson
    impacts, a dilution random function of craters and rims of zero volume (exercise 15.12.4),
    its covariance with a hole effect and its cumulants in closed form; the roughness transfer
    of a rolling mill (§9.10.2), the peaks of a roll pressing the sheet by increments and the
    metal rising in rims about their prints, the volume kept.
  - **Mixtures in thick slices** (`slice_mixture`): several kinds of particles in a slice,
    the mean and covariance of the image the sums over the kinds (§15.6.3); `thick_slice`
    turns its grains about the beam by a Fisher law (`orientation: fisher`, `concentration`).
  - **Two-scale tessellations** (`function_tessellation`): the probability that any set of
    points lies in one class (`two_scale_probability`, a Monte Carlo estimate on local germs
    with its standard error); the classes as the basins of the watershed of the function
    (`watershed`, `watershed_length`, `watershed_resolution`).
  - **The Poisson cluster random set** (`boolean_aggregates`, `construction: germs`): its
    covariance by quadrature of the measure of an aggregate dilated by two points (exercise
    15.12.1, `pair_measure`).

* Random functions of Jeulin (2021) left out at first ([theory notes](docs/theory.md) §281 to §284):
  - `mosaic_function`: mosaic random functions (Jeulin 2021, §8.2–8.5): the cells of Poisson
    planes each of a value drawn from a law, and the sums of independent Poisson mosaics
    ((8.26)–(8.27)); their levels as phases; the bivariate laws, the covariance, the
    third-order correlation and the laws of the supremum and the infimum along a segment
    exact.
  - `multivariate_function`: `supports: own` (an independent radius of the support of each
    component of a germ, Jeulin 2021, §11.6.2–11.6.4) and `combination: alternate` (the
    multivariate sequential alternate random function, §13.5, `deposit_fraction`, `top`),
    with the joint laws at a point and the cross bivariate laws (11.132), (13.30); the
    template `multivariate_alternate`.
  - `sequential_cox_function`: sequential Cox Boolean random functions (Jeulin 2021, §12.3,
    Definition 12.5): primary functions on the grains of a sequential Cox Boolean model,
    their supremum; the first order (12.32) and the closure on pairs.
  - `cox_mosaic_function`: multi-component sequential Cox mosaic random functions (§12.3.4,
    Definition 12.6): spheres of several kinds and values, each kept at the rate that the
    value under its germ sets for its kind; the first-order evolution (12.40)–(12.41).
  - `coupled_alternate`: coupled sequential alternate random functions (Jeulin 2021,
    §13.2.2): two functions driven by the same deposits and pits, their roles exchanged
    (13.7), after a finite coverage; the laws (13.9) of both; Proposition 13.2 does not hold
    (a counterexample and the law it claims, `claimed_supremum_law`).

* Point processes and lattice gases left out of Jeulin (2021), §5.7–5.8 and §16.5.5–16.5.6
  ([theory notes](docs/theory.md) §279 and §280):
  - **Other Gibbs germs** (`germ_grain`, `voronoi`, `laguerre`: `germs: multiscale`,
    `soft_core`, `saturation`): the multiscale Strauss potential of steps
    (`interaction_radii`, `interactions`; a hard core first), the soft core of Ogata and
    Tanemura (`softness`) and Geyer's saturation process (`saturation`; `interaction` above
    1 clusters), by birth–death Metropolis–Hastings chains, their activity from the
    Poisson–saddlepoint approximation (`kernels.point_processes.gibbs`, `saturation`,
    `saddlepoint_intensity`, `steps_integral`, `soft_core_integral`).
  - **Determinantal germs of Whittle–Matérn and Cauchy kernels** (`kernel`, `kernel_shape`):
    exact intensity, pair correlation `1 - (C/ρ)²`, the largest range from the spectral
    density (`kernels.point_processes.determinantal`, `spectral_density`,
    `kernel_max_range`).
  - **Germs of Voronoi and Laguerre cells**: every germ of `germ_grain` but the gradient one,
    the Laguerre weights drawn from the law of radii.
  - **Variants of the aggregation lattice gas** (`lattice_gas`): `disintegration`,
    continuous `germination`, a vertical `deflection` over a cold `plate`, multiphase
    aggregates (`colours`, `affinities`), and `scatterers` in every mode.
  - **The coating of a substrate** (`lattice_gas`, `mode: coating`): droplets of an
    immiscible lattice gas (Rothman & Keller) projected on a substrate, solidifying with the
    book's two probabilities (`droplets`, `droplet_radius`, `solidification`).

* More of Jeulin (2021), the random sets left out of the first models:
  - **Three phases of Gaussian fields** (`gaussian_excursion` with `thresholds` or
    `phase_fractions`, and `fields: 2`): two levels of one field, or the excursions of two
    independent fields (§4.4, §9.11.3); every covariance and cross covariance in closed
    form (`theory.bivariate_normal_box`).
  - **Boolean models in the cells of a tessellation** (`hierarchical_boolean`, exercise
    6.15.2): independent Boolean models of spheres in the cells of Poisson planes, STITs,
    Cauwe or Voronoi tessellations, at intensities drawn per cell: clusters at the scale of
    the cells, their fraction and covariance from the Laplace transform of the intensity.
  - **Boolean models of aggregates** (`boolean_aggregates`, §14.2.5): balls cut out of
    independent realizations of any random set, or spheres whose germs fall in balls.
  - **Poisson polyhedra of random intensities** (`boolean_polyhedra`, `chord_law`, (14.25))
    and **several components on Poisson planes and lines** (`multi_boolean`, `variety`,
    §6.14.5): coated strata and coated fibres.
  - **Dead leaves:** of rank m in a finite fall (`rank` with `coverage`), and Cox dead leaves
    whose fall is thinned by the phase of another model (`cox`, `contrast`, §11.2.10).
  - **The components of the multi-component sequential Cox Boolean model**
    (`conditional_dead_leaves`, `output: components`, §12.2.6): each point of the phase of
    the set of colours over it.

* More tessellations of Jeulin (2021), ch. 7–8:
  - **STITs started from a tessellation** (`stit_tessellation`, `initial: poisson | stit`,
    Remark 7.2): from a STIT, the STIT of the summed density (stability under iteration);
    from Poisson planes, cells of the summed density not face to face. **Modified STITs**
    (León et al. 2020): Gaussian divisions (`division: gaussian`) and lives set by the
    volumes (`lifetime: volume`, exactly `E N_0 + N_V V` cells), more regular cells.
  - **The random trees of the divisions of a STIT** (`stit_tree`): a branch from each cell
    to its two halves, tapering by generations.
  - **Hierarchical mosaics** (`hierarchical_mosaic`, §8.9.3): each cell of a STIT with its own
    realization of a model of a parameter drawn per cell, and their covariance in closed form.
  - **Concrete of Poisson polyhedra** (`concrete`, §7.7): classes of typical Poisson polyhedra
    sieved by their inscribed balls and packed, the largest first; the granulometry of the
    book's fit.
  - **Laguerre cells of the L^p metrics and crystals growing at the speeds of their births**
    (`geodesic_voronoi`, `radius`, `growth_exponent`; Eq. 7.7).
  - **Opening size distributions** of Poisson polyhedra and of their sections
    (`PoissonMosaic.opening_distribution`, `opening_survival`; the book's Eq. 7.35 writes
    π⁴/6 for π⁴/2, checked on exact typical cells) and of the sections of Cauwe cells
    (Matheron).

* Point processes, lattice gases and flooding trees of Jeulin (2021), ch. 5 and 16:
  - **Interacting germs** (`germ_grain`, and `germs` of `voronoi`): spheres or Voronoi cells
    on Strauss and hard-core Gibbs processes (a birth–death Metropolis–Hastings chain), on
    the Gaussian determinantal process (its spectral algorithm: exact intensity and pair
    correlation), on Poisson points of an intensity varying along an axis, or on Cox points
    in the phase of another model (the Cox–Voronoi tessellation).
  - **Lattice gases** (`lattice_gas`): particles on a hexagonal lattice whose collisions keep
    the mass and momentum of each node; the Schlögl reaction (two states of density), the
    decomposition of three species, and aggregates of a suspension growing from a seed with
    the fractal dimension of the book (1.74).
  - **Walgraef's model** (`reaction_diffusion`, `kinetics: walgraef`), the **Weibull law**
    (`{type: weibull, shape, scale}`) and **flooding trees** of functions
    (`analysis.flooding_tree`), whose leaves for a Boolean random function number `θ E[F(H)]`
    per unit volume ([theory notes](docs/theory.md) §268 to §270).

* More random functions of Jeulin (2021):
  - **Multivariate random functions** (`multivariate_function`, §9.14, §11.6, §15.2):
    components on the same Poisson germs (a common support, heights of their own) and on
    germs of their own, each the supremum, the last to fall or the sum of its primary
    functions; the phases the combinations of their levels, or the first component above its
    level. The joint law at a point and the laws or covariances between two components are
    exact; Boolean components never correlate negatively.
  - **Hybrid tokens** (`hybrid_tokens`, exercise 15.12.3): Poisson spheres and vertical
    cylinders, the points under one sphere or one cylinder alone; their fractions and
    covariances in closed form, the book's covariance of the spheres corrected (it leaves out
    one sphere over both points).
  - **Cox random functions** (`cox_function`, §9.12, ex. 15.12.2): Boolean, dilution or dead
    leaves functions whose germs gather in the phase 1 of another model: two-scale functions,
    or functions with a compact support (§14.2.9–14.2.10); the exact mean and the variance of
    a Cox dilution function.
  - **Hierarchical Boolean random functions** (`hierarchical_function`, ex. 9.15.2): Boolean
    functions of random intensities in the classes of a Poisson-Voronoi tessellation; their
    law and bivariate law exact.
  - **Markov jump functions** (`markov_jump_function`, §11.10): Gaussian fields falling one
    after another, each point keeping the first value above a level it receives; the law, the
    bivariate law and the probability of one event over two points exact.
  - **Restricted random functions** (`restricted_function`, §14.2.7): independent
    random-phase fields on Poisson balls, their supremum over a floor or the first over each
    point; their law and bivariate law.
  - **The intact primary functions** of the dead leaves function (§11.5.6:
    `RandomFunction.intact`, `DeadLeavesFunction.intact_density`), the **cumulants** of the
    dilution function (§15.10: `cumulant`, `skewness`, `excess_kurtosis`), its convergence
    towards a Gaussian function, and the **trivariate law** of the number of grains over three
    points (§15.9.3: `DilutionFunction.count_trivariate`).

* More of Jeulin (2021), ch. 9, 10, 13 and 15:
  - **The tessellations of random functions beyond pairs of points**
    (`function_tessellation`): the probability that any set of points lies in one class, by
    the measure of its flower (`compact_probability`), rough boundaries included (the
    two-point probability now works with them); classes eroded by a ball (`erosion`: thick
    boundaries, the eroded Poisson-Voronoi cells in closed form); two scales (`fine_intensity`,
    composite primary functions or fine cells given to the class of their germ); the
    watersheds of the function and of its erosions by segments (`watershed_labels`).
  - **Three-phase media of current collectors** (`three_phase_boolean`): a Boolean random
    function of flat primary functions of two levels, cores, coated cores and grains of the
    second phase; the fractions, the bivariate law of the three phases and the lineal path
    functions in closed form (the book's cross covariance corrected by its factor 4π/3).
  - **Images of thick slices** (`thick_slice`): grains deposited at random in a slice and their
    image in transmission, a dilution random function of their chords; its mean and
    covariance from the transitive covariogram of the chords, closed for aligned boxes and
    spheres, by the numerical method of §15.6.3 for turned boxes.
  - **Rough surfaces** (`examples/rough_surfaces.py`): the Hertz pressures of shot peening, a
    Boolean random function of half ellipsoids against its law, and electro-discharge textures
    of craters and rims, whose variogram overshoots its sill.

* Random functions of Jeulin (2021), ch. 9, 10, 11, 13 and 15:
  - **Boolean random functions** (`boolean_function`): the supremum (or infimum) of primary
    functions — cones and powers, half spheres, cylinders, Gaussian bumps — of random radii
    and heights on Poisson points, lines or planes; their thresholds are the phases, each a
    Boolean model of the sections; the law, the bivariate law and the law of the supremum
    over a ball are exact.
  - **Dead leaves random functions** (`dead_leaves_function`): the last primary function to
    fall at each point, simulated backwards until every point is settled; the law, the
    bivariate law, the infimum over a ball and the density of the visible summits.
  - **Sequential alternate random functions** (`alternate_function`): bumps deposited and
    pits dug in turn, simulated backwards by composing their clamps; the law (uniform for
    cones of power n) and the bivariate law.
  - **Dilution random functions** (`dilution_function`): the sum of primary functions
    (shot noise), and the random tokens: the number of grains over each point and its
    levels; the mean and covariance, the Poisson law of the number and its bivariate law,
    the balls inside a level.
  - **Tessellations of random functions** (`function_tessellation`): the zones of influence
    of cones, of cones raised by birth times or of paraboloids, in local metrics of random
    spheroids, with rough boundaries and thick boundaries from a growth stopped at a level;
    the fraction not reached and the probability of two points in one cell.
  - Seven formulas of the book corrected against the simulations (exercises 9.15.1 and
    §13.8, Theorems 15.4 and 15.5, the specific surface of §15.9.5, the modulation of
    §10.4.2), `examples/random_functions.py` ([theory notes](docs/theory.md) §260, §261).
* The sections of the random functions and tessellations are computed on their planes
  alone (`viz.sections`), and their kernels evaluate any grid of the box.

* Random tessellations after Jeulin (2021), ch. 7–8 (`examples/random_tessellations.py`; [theory notes](docs/theory.md) §256 to §259):
  - **STIT tessellations** (`stit_tessellation`): a box divided by random planes at random
    times, the tessellations stable under iteration of Nagel & Weiss, a model of networks of
    cracks. Their cells are Poisson polyhedra, not face to face. The mosaic and its covariance,
    chords and cells of a box are those of Poisson planes; the arrangement of the cells (14
    neighbours and 24 nodes on the boundary of a cell) follows Nagel & Weiss (2008), measured
    on the exact polyhedra.
  - **Cauwe tessellations** (`cauwe_tessellation`): Poisson planes doubled by parallel planes at
    random distances, the fragments of milled ores. As many cells as Poisson planes but more
    short chords; Theorem 7.5 and the law of the chords in closed form.
  - **Zones of influence of other distances** (`geodesic_voronoi`): Voronoi cells of the L^p
    metrics, exact for any p ≥ 1, and geodesic tessellations of a medium of speeds or of a
    Gaussian relief, from Voronoi cells to the catchment basins of the stochastic watershed,
    with Johnson–Mehl germs born at random delays; Theorems 7.1 and 7.2 checked.
  - **Superpositions of tessellations** (`superposed_tessellation`): the intersections of the
    cells of independent tessellations of any of these kinds, each class of a phase; STITs and
    Poisson planes superposed give Poisson polyhedra, and Voronoi cells follow Gilbert's flowers.

* **Boolean models on Poisson varieties** (`boolean_varieties`, Jeulin 2021, §6.13 and §5.6; [theory notes](docs/theory.md) §250 to §255):
  Poisson planes or lines dilated by random balls (strata, fibres; strips of the plane),
  or balls on Poisson points implanted on Poisson lines or planes, or on Poisson lines
  drawn in Poisson planes: grains in rows and in planes. The capacities of balls,
  covariance and specific surface in closed form (the generating functions of the book),
  an infinite integral range and the exponent of the variance (1/3, 2/3, 1/2). Planes
  are exact slabs (`SlabUnion`).
* **Boolean models of several components** (`multi_boolean`, §6.14): Poisson germs
  carrying a ball of every component at once, and germs of single balls; dependent
  components whose fractions, phases and cross covariances are in closed form.
* **Random trees** (`random_tree`, §5.9 and exercise 5.10.2): Galton–Watson trees (Markov
  trees for exponential lengths) embedded by normal, directed or isotropic random walks,
  as tubes tapering by generations; the moments of the generations, the extinction
  probability, the law of the number of branches, and the laws of the distances of the
  nodes.
* **Boolean models of polyhedra** (`boolean_polyhedra`, §6.10.2, §14.2.2–14.2.3): the
  Poisson Boolean model of WC–Co cermets, whose typical Poisson polyhedra are sampled
  exactly, and Boolean models of random parallelepipeds, aligned or turned; the covariance
  `q^(2 − exp(−λh))`, the lineal path `q^(1 + λl)`, the specific surface and Euler density.
* **Reaction–diffusion systems** (`reaction_diffusion` with `kinetics`, §16.4): Schlögl,
  Brusselator, Maginu, complex Ginzburg–Landau, and Decker's propeller and membrane models,
  integrated by a semi-implicit spectral scheme; their Turing conditions and wavelengths
  (`morphogen.automata.kinetics`).
* **Matérn's hard-core processes** (`hardcore_spheres` with `method: matern_i` or
  `matern_ii`, §5.4): their intensities, largest fractions (1/(8e) and 1/8) and pair
  correlation functions (Stoyan & Stoyan 1985).

* Models of the dead leaves and of sequential implantations, after Jeulin (2021), ch. 11–12:
  - **Packings of the intact grains of the dead leaves** (`dead_leaves_packing`): spheres
    falling on Poisson germs of space and time, kept when no sphere fallen before overlaps
    them; constant sizes (Matérn's hard-core process of type II, at most 1/8 of space) or
    sizes shrinking with time (denser packings). The volume fraction, numbers and sizes of
    the grains are exact. The pair correlation of their centres follows Matérn's formula,
    which the simulations confirm where the book's Corollary 11.1 overshoots it.
  - **Dead leaves of rank m** (`dead_leaves`, `rank`): each point takes the m-th leaf over
    it, a more fragmented tessellation; the probability of one leaf reproduces the book's for
    m = 2 to 6, and the covariances come from the order of the leaves over two points (the
    book's do not tend to p² at long range).
  - **Sequential Cox Boolean models** (`sequential_cox_boolean`): spheres of two kinds falling
    inside or outside the union of those already there, at their own intensities and
    sizes: aggregates or repulsion; two variants mixed with a Boolean model.
  - **Conditional dead leaves** (`conditional_dead_leaves`): spheres of n colours whose germs
    fall on the uncovered points or on each colour at the intensities of a matrix, each point
    keeping the first or the last colour over it.
  - **Their theory**: the book's first-order theory, exact without conditions, and a closure
    on pairs of points within a few per cent of the simulations where the first order is 10
    to 70 % off (`examples/dead_leaves_sequences.py`; [theory notes](docs/theory.md) §247 to §249).

* **`morphogen doctor`** (`morphogen.doctor`): the programs and Python packages that
  morphoGen uses when they are installed, checked in one place. The programs are MMG,
  CalculiX, ParaView, Xvfb, Code_Aster, OpenFOAM, OpenRadioss, MPI, AMITEX_FFTP, MFront,
  Blender and ffmpeg; the packages are those of the extras, MGIS, FEniCSx, mpi4py and h5py.
  Each program is found as the module that runs it finds it (its environment variable,
  then the path) and run to print its version; an environment variable that names nothing
  is reported, where a run would fail or silently pass it over. The packages that can fail
  to load (gmsh without the GLU library, CuPy without a GPU, MGIS, FEniCSx) are imported.
  Each one missing comes with how to install it. `morphogen doctor calculix gmsh` checks
  only those and exits with status 1 when one is missing; `--quick` only looks for them,
  `--json` writes the same as JSON. `morphogen info` points to it.

* **Synthetic images for digital volume correlation** (`morphogen.imaging`,
  [docs/imaging.md](docs/imaging.md), `examples/dvc_synthetic.py`), after the DVC Challenge
  2.0 of Tong et al. (2026):
  - **Images:** any structure is imaged as an instrument would: realizations of the models,
    voxel images of phases, or fluorescent beads placed at a minimum distance. The grey
    levels of the phases are averaged over each voxel, blurred by a Gaussian point spread
    function (given, or matched to widefield and confocal microscopes), and recorded in 8 or
    16 bits with shot noise and the Gaussian noise of the paper.
  - **Deformations:** the deformed images are rendered from the exact geometry mapped back
    through the displacement field, never resampled from the reference image. The fields
    are translations, rotations, stretches, the paper's sinusoidal field, fields on grids,
    and the elastic field of the microstructure itself under a macroscopic strain (the FFT
    solver, through the new `FFTElasticProblem.fluctuation`).
  - **Series:** a reference and its deformed images, each with its own noise, the ground
    truth in voxels, and the cases of the paper (translations, rotations, stretches,
    sinusoid). They are written as the paper's datasets: TIFF stacks, MATLAB or NumPy
    files, the ground truth and the metadata.
  - **Texture:** the radial autocorrelation of grey levels, its lengths at 1/e, 0.10 and
    0.01, and the representative volume of the texture by the criterion of the paper's
    Supplementary Material; the subset of its fit.
  - **Digital volume correlation** (`imaging.correlation`): displacement fields measured on
    a grid of subsets by the inverse compositional Gauss-Newton method, started from the
    affine map of the whole images or a previous field. Subsets without texture, not
    converged, of low correlation or failing the normalized median test are rejected. An
    optional compatible field fits the subsets in the metric of their Hessians (the fixed
    point of ALDVC with quadratic costs), which lowers the error of the gradients. Strains,
    series against the reference or image after image, subsets matched on threads.
  - **Noise floor:** the bias and noise floor of a measurement, and the noise floor in
    closed form, which the measurements match within 12 %. With the paper's noise clipped
    at 0 and 255, the closed form takes the clipped variance and the shift of its mean.
  - **The paper's data** (`validation.dvc_challenge`, `examples/dvc_challenge.py`): its 37
    volumes fetched from the NIST repository at run time, checked against their SHA-256
    sums and read from their archives, with its tables and its authors' noise floors. On
    its synthetic wood and beads, the autocorrelation lengths are found again within 0.8
    voxel at 1/e and 2.3 at 0.10. The noise floors measured match their closed form, and the
    paper's are 1 to 2.4 times larger, except its balsa (3 to 6, unexplained). The paper's
    x and y are morphoGen's y and x. The model `wood_cells`, built from the cell size and the
    lumen fraction alone, gives the lengths of its spruce and birch within 8 %. The field of
    its beads is measured; the bundle holds no ground truth to check it against.

* [From tomographies and micrographs to stochastic models](docs/tutorial_images.md)
  (`morphogen.morphology.identification`, `morphogen.validation.digital_rocks`):
  - **Candidates:** the Poisson mosaic joins them.
  - **Imaging:** `identify(..., imaging=...)` measures the models through the blur, noise
    and thresholds of the image, their fraction calibrated with their length, so that the
    bias of the segmentation is not fitted. A scan of hard spheres gives back the radius and
    fraction of the truth.
  - **Testing:** `envelope_test` tests a model against an image by the global envelope
    test of extreme rank length (Myllymäki et al. 2017). It compares the covariance, the
    capacities of balls and segments and the density of the Euler characteristic, each by
    itself, then combines them in two steps (Mrkvička et al. 2017). The Euler density
    measures how the phase is connected, which the two-point functions leave free (Arns et
    al. 2001).
  - **Micrographs:** `spheres_from_sections` builds the model of spheres from a micrograph,
    by Saltykov's unfolding and Delesse's principle.
  - **Benchmark:** the digital rock physics benchmark of Andrä et al. (2013) is fetched at
    run time and checked: its Fontainebleau sandstone and sphere pack, and the properties
    of its codes. `examples/images_to_models.py` identifies them and computes the
    formation factor of the pack.
  - **Tutorial:** a new tutorial follows the whole chain.
* **Jeulin's checks of the Boolean hypothesis** (`morphogen.morphology.boolean_checks`,
  `examples/boolean_checks.py`): the properties that the capacities of a Boolean model must
  have (Jeulin 2021, §6.8), checked on an image in seconds, without simulations. They can
  only reject:
  - **The checks:**
    - for convex grains: the Steiner polynomials of segments, digital balls and cubes (the
      Minkowski functionals of their hulls);
    - for isotropic grains: one set of coefficients for every convex set, and Miles'
      formulas for the Euler density of the volume and of its sections;
    - for any grains: the convexity of `log Q(l)`, the inequalities of infinite
      divisibility of the second and third order, and no negative correlation.
  - **Errors:** each check reports its worst point and its error by the block jackknife,
    and fails beyond a tolerance from Student's law (Bonferroni's bound: a Boolean image
    fails a check by noise at most once in a thousand). In an image that is not periodic,
    the terms of a check share their anchors.
  - **Results:**
    - 40 Boolean realizations pass. Hard spheres, the sphere pack of the digital rock
      benchmark and the tutorial's scan fail on their negative correlations.
    - The heather passes on Diggle's digitization and fails convex grains on the finer
      ones, as the envelope test found.
    - The pores of the Fontainebleau sandstone fail the convexity of `log Q(l)` along the
      three axes. This rejects every Boolean model and Poisson variety of them, the
      Poisson fibres that the envelope test let pass included.
* Layered fibres (`layered_fibers`, `morphogen.models.layered_fibers`): the model of
  non-woven gas-diffusion layers of Gaiselmann et al. (2012), independent layers one fibre
  diameter thick, each a Boolean model of horizontal fibres.
  - **Courses:** straight, or curved by the three autoregressive processes of the paper
    (straight, left- and right-curved parts), started in their stationary laws; the
    published fit is the default, its segments scaled with the radius.
  - **Sampling:** plus sampling of fibres of centimetres (a course is left once it cannot
    reach the box any more), or courses wrapped around a periodic box.
  - **Closed forms:** the fibre fraction averaged across the layers, the fraction of their
    middle planes, the specific surface and the length densities; the intensity of a
    fraction.
  - **Checked** against the paper (`examples/gas_diffusion_layer.py`): its intensity is a
    fibre fraction of 0.257 (the paper's approximation: 0.25; stated: 0.235); the
    curvature of the parts as in its figures; the kinds of the parts that its printed
    parameters give differ from its fig. 15.
* The law of the geometric tortuosity along the skeleton of a phase
  (`morphogen.analysis.skeleton_tortuosity`, Thiedmann et al. 2009): the shortest paths
  along the skeleton (scikit-image's thinning, the phase mirrored across the faces) from
  random points of a face to the opposite face, simplified into polygonal tracks, with
  the radius of the largest ball rolled along each and the Voronoi area of its point.
  On the multilayer model of that paper it finds, as the paper does, the binder filling
  whole cells the most tortuous, its values 22 to 32 % above the paper's (another
  thinning).
* Dense packings of spheres by the force-biased algorithm of Mościński and Bargieł, for any
  law of the diameters (Bezrukov, Bargieł & Stoyan 2002; `method: force_biased` of
  `hardcore_spheres` and `penetrable_spheres`, `force_biased_packing`, `contact_numbers`):
  the overlapping spheres are pushed apart while their outer spheres shrink. From a nominal
  fraction of 1, equal spheres jam at 0.625 to 0.649 as the contraction slows, and lognormal
  diameters of geometric standard deviation 1.4 at 0.651 to 0.677. This is Fig. 3 of the
  paper within 0.006 (theory notes §239). Laguerre tessellations take the centres of such
  packings as germs (`packing_method: force_biased`, or `lubachevsky_stillinger`; up to
  0.74).
* The exact statistics of the cells of tessellations (`Tessellation.cell_statistics`):
  - per cell: the volume, area, faces, edges, vertices, edge length and mean width;
  - the edges of each face, and the intensities of the vertices, edges and faces;
  - checked on the truncated octahedra of the bcc lattice, the rhombic dodecahedra of the
    fcc lattice and the Poisson-Voronoi cells (15.5 faces, 5.23 edges per face, mean width
    1.460) (§240).
* The Laguerre models of foams of Redenbach (2009) (`morphogen.validation.redenbach`,
  `examples/laguerre_foams.py`):
  - the laws of the volumes of the spheres (`gamma`, `radius_of_volume`);
  - his tables, the polynomials of the statistics of the cells, and his fits of an
    aluminium and a polymer foam, all eight reproduced;
  - the cells of 10 000 force-biased spheres match his Tables 1 and 2 at 60 %:
    14.20 ± 1.43 faces for a coefficient of variation of 0.2 (14.145 ± 1.429), and
    13.40 ± 5.90 for 2.0 (13.371 ± 6.001);
  - at 30 % and a coefficient of 0.2 they have 0.18 to 0.20 face more than his.
* [Public datasets to check morphoGen against](docs/benchmarks.md#public-datasets-to-check-morphogen-against):
  - **Mechanical MNIST** (Lejeune 2020; `morphogen.validation.mechanical_mnist`,
    `examples/mechanical_mnist.py`) is fetched at run time. Its blocks of handwritten digits,
    pulled in the linear range with the sections of pixels, give its reaction forces within
    0.09 % on average over 100 samples.
  - **The digital rock benchmark:** its sphere pack's formation factor, 4.58, falls within
    the range of the codes of the paper (4.3 to 4.8).
  - **The Fontainebleau sandstone of the benchmark** (`formation_factor`, `dry_moduli`,
    `examples/digital_rocks.py`): its formation factor, with the faces treated as the
    paper's finite elements treated them, is 29.4 (a layer of brine: FEM-C found 29.4) and
    28.5 (mirrored: FEM-F 29.6), and 32.5 joined across the box. Its dry moduli, 24.15 and
    26.41 GPa, are those of the finite elements (24.1 to 24.3 and 26.6). The guaranteed
    bounds give fluxes across the faces alone 1.20 times the formation factor of trilinear
    voxels, about 39 where the explicit jumps found 41.6: the boundaries and the
    discretization explain the spread of the codes. Its eight octants measure the
    heterogeneity of the rock (porosities 0.137 to 0.164, mirrored formation factors 21.8
    to 32.6). The pore networks of Lindquist et al. (2000), on other images of
    Fontainebleau sandstones, are kept as references (`LINDQUIST`).
  - **Diggle's heather** (Diggle 1981; `morphogen.validation.heather`,
    `examples/heather.py`) is fetched from CRAN at run time (spatstat.data, GPL ≥ 2) and read
    without R. On Diggle's own digitization, the identification finds Boolean discs of 2.03
    per m² and a mean radius of 32 cm, against Diggle's 2.1 to 2.2 per m² and 31 cm.
* [Checks against the literature](docs/benchmarks.md#checks-against-the-literature): the
  models and methods set against the papers and books that define them. The closed forms
  of Poisson mosaics, Boolean models, Voronoi tessellations, fibres and stereology agree
  with Chiu et al. (2013). The Gaussian kinematic formulae match the lattice measures of
  Arns et al. (2001) within 1 to 4 %. The voxels bias the Euler density of Boolean models
  at any resolution, which the theory notes now say.
  - **A survey** of other datasets lists their licences and what each would check.
* [Composite laminates and pressure vessels](docs/laminates.md) (`morphogen.laminates`,
  the model `composite_laminate`):
  - **Plies:** unidirectional composites (from constants, a catalog, or a fibre and a
    matrix of the library by micromechanics), fabrics, mats random in their plane, 3D
    weaves, metal and ceramic plates, and foams by the laws of Gibson and Ashby. The
    catalog holds E-glass/MY750 of the World-Wide Failure Exercise and T700S/epoxy of its
    data sheet, with their sources.
  - **Laminates:** their stiffness and transverse shear by the classical lamination theory;
    their stresses, free or with held curvatures; eight failure criteria; their failure ply
    by ply; their panels (buckling, vibrations, deflection).
  - **Stacking:** a genetic algorithm chooses the plies and their stacking under loads,
    strengths, buckling and rules of design. It finds the optimum of the enumeration of
    every stack.
  - **Pressure vessels:** filament-wound vessels with geodesic isotensoid domes. A hydrogen
    tank of 700 bar bursts by the failure of its plies where netting says, after its matrix
    cracks just below the working pressure (`examples/isotensoid_tank.py`).

  The library gains the T700S carbon fibre ([theory notes](docs/theory.md) §229 to §231).
* [The World-Wide Failure Exercise](docs/laminates.md#6-the-world-wide-failure-exercise)
  (`morphogen.laminates.wwfe`, `examples/wwfe.py`), after Soden, Hinton & Kaddour (1998,
  2002) and Hinton, Kaddour & Soden (2002):
  - **Its data:** its four laminae join the catalog of plies (AS4/3501-6, T300/BSL914C,
    E-glass/LY556 and E-glass/MY750, from the table of the paper). Its six laminates and
    fourteen cases come with the stress-free temperatures of its laminae.
  - **Envelopes:** the stresses of a laminate at its first or its last ply failure, along
    the directions of a plane of stresses, by any criterion, with or without the residual
    stresses of the cure.
  - **Against the tests:** the strengths of the 55 cases by which the exercise ranked its
    theories, predicted and scored as it scored them. Tsai-Wu predicts 21 of the 46 final
    failures within 10 % and 38 within 50 %, where the theories of the exercise place 14 to
    24 and 29 to 42. The laminae come within a few per cent and
    the ±55° tubes fail far above a linear theory (their matrix softens without letting
    go). The initial failures come at about half the measured stresses.
  - **Its tests:** the 294 tests of its envelopes that Soden, Hinton & Kaddour (2002)
    tabulate, each with its table and row, scored the same way. Tsai-Wu places 28 % of the
    265 final failures within 10 % and 85 % within 50 %. The tests repeated at the same
    ratio of stresses scatter about as much as the narrower band, and nine of the 46 final
    ranking cases are the strengths given for the laminae. The envelopes of four cases are
    drawn over these tests ([theory notes](docs/theory.md) §237).
* [Kirigami of the eleven Archimedean tilings](docs/kirigami.md#9-sheets-of-the-archimedean-tilings)
  (`archimedean_kirigami`, `morphogen.kirigami.archimedean`), after Avanzini & Mizzi
  (2026). At each vertex of a tiling, slits run along its edges, all turned by the same
  angle, so that the two slits of each edge are parallel with a ligament between them.
  The sheet is set by the edge, the width of the cuts, the ligament and the neck at the
  free end of each slit, measured as in the paper's Supporting Information (or, with
  `neck_rule="clearance"`, as the true gap). The tilings come in the periodic cells of the
  paper. The lengths of the slits, the slenderness of the ligaments, the narrowest wall and
  the porosity are exact, and the conditions of the paper are mapped over its domain of
  designs. Finite sheets between clamping pads are kirigami patterns, with their checks and
  cut files (the eleven prototypes of the paper at their sizes). The moduli and Poisson's
  ratios of the cell come from finite elements in plane stress: from 0 for the squares to
  -0.94 for the honeycomb. They are within 0.013 of the ratios that the paper simulated for
  its eleven prototypes, and within 0.02 for six more designs of its Supporting Information
  ([theory notes](docs/theory.md) §228).
* [Poisson mosaics](docs/models.md#tessellations-and-polycrystals) in any dimension
  (`poisson_mosaic`, `morphogen.models.poisson_mosaic`): the cells of Poisson planes, each
  of a phase drawn independently (Matheron 1975), with walls of a phase along the planes.
  The normals follow any law (isotropic Poisson polyhedra; in a plane, prisms of Poisson
  polygons), or the planes are normal to the axes (Poisson cuboids, columns, layers) and
  periodic in a periodic box. The theory gives the exponential covariance with or without
  walls, the chords, specific surfaces and Euler characteristics of the phases, the faces
  of the cells (6, 12 and 8 on average in space) and the mean number of cells of a box. A
  realization counts and labels its cells exactly, the same on every grid, and gives the
  signed distances to its interfaces, found through the faces of the planes near each
  point. `Hyperplanes`, `mosaic_image` and the closed forms work in any dimension
  ([theory notes](docs/theory.md) §227).
* [Panels and shells](docs/shells.md) of variable stiffness and thickness by Ritz's method
  (`morphogen.shells`), after Oliveri and Weaver (2027). The stiffness of a plate varies
  over a panel (`morphogen.shells.fields`): the homogenized plates of a graded
  architecture interpolated in its parameter (`GradedPlate`), plies of variable angle and
  thickness by the classical theory of laminates (`LaminatePlate`, `Layer`), steered along
  the paths of Gürdal and Olmedo (`linear_angle`) and thickened by continuous tow shearing
  (`sheared_thickness`), any function of the points (`FunctionPlate`).
* Rectangular panels of such plates (`morphogen.shells.panel.Panel`): each edge with its
  own conditions out of its plane and in it (free, held, kept straight, displaced), loads
  proportional to a factor (`Loads`: a shortening, resultants on the edges, temperature,
  content, pressure, point forces); their static response, their buckling from the state
  before it, whose membrane forces vary over the panel, their vibrations, and their paths
  of large deflection (von Kármán) from an imperfection.
* The arc-length method (`morphogen.shells.continuation.arc_length`): the normal plane of
  Riks with the cylindrical length of Crisfield, through limit points and snap-backs.
* Layered shells in three dimensions of variable kinematics (`morphogen.shells.solid.
  Shell`): the orders of each component of the displacement along each direction (the
  first order, the third, three dimensions; `orders`), one expansion through the stack or
  one per layer, the strains of Green and Lagrange, layers of any anisotropy (`Orthotropic`,
  `Anisotropic`, a morphoGen material, a homogenized stiffness) turned by angles varying
  over the surface, a variable thickness and the offset of the reference surface, supports
  by penalty on faces, lines and points with prescribed displacements, dead loads; their
  statics, buckling, vibrations and paths in finite rotations, assembled by sum
  factorization. Their reference surfaces (`morphogen.shells.surfaces`): planes,
  cylinders, rings, rational B-spline and Bézier patches, any mapping.
* The cases of Oliveri and Weaver (`morphogen.shells.cases`, `examples/shells_paper.py`):
  the tow-sheared panels of their Table 3, the slit ring, the hinged roof, the fan blade.

* [The analysis of parts verified](docs/structures.md#verification) on benchmarks of
  published reference values (`morphogen.structures.verification`, `morphogen verify`):
  NAFEMS LE1, the elliptic membrane (σyy at D 92.60 MPa against 92.7 MPa), NAFEMS LE10,
  the thick plate under pressure (−5.378 MPa against −5.38 MPa), and Cook's membrane
  (23.960 against 23.96). Each part is built by gmsh's OpenCascade kernel and meshed with
  10-node tetrahedra. `convergence` solves a case on three meshes and estimates its
  error by Richardson's extrapolation: the observed order, the extrapolated value and the
  grid convergence index (`grid_convergence`).
* The selections of the conditions of a part hold lines of nodes (`line`): the nodes of
  the faces selected on a plane or in a box, such as an edge of the part, the line where a
  face meets a plane, or a knife edge.
* [Simulations compared with experiments](docs/case_mortar.md) in the terms of ASME
  V&V 20 (`morphogen.validation`): the comparison error, the validation uncertainty of
  the numerics, the inputs and the data, and the interval of the model's error
  (`compare`, `input_uncertainty`, `numerical_uncertainty`). The package holds the
  force–deflection curves of six notched mortar beams in three-point bending (Carpiuc
  2015, published by Poncelet 2018 under CC BY 4.0; `mortar_beams`), and downloads and
  checks the raw files (`fetch_mortar_beams`, `prepare_mortar_beams`).
* The sections in bending (`fracture.bending`) soften by the linear, exponential or
  Cornelissen law of Wu's phase-field cohesive zone model (`softening`), read their
  deflection by a yoke, relative to the supports and without the indentation under the
  nose (`gauge`), and give the fracture energy of a notched beam as RILEM (1985) defines
  it (`rilem_fracture_energy`).
* A case study, [six notched beams of mortar, computed and measured](docs/case_mortar.md):
  the model fed by three readings of the mortar's tests, the uncertainty of its grids, of
  its inputs and of the data, and what the comparison says.
* Fitted laws judged on the tests they were not fitted to (`morphogen.validation`): the
  score of each group of tests held out by the model fitted on the others
  (`cross_validate`: a coupon, a strain rate, a range), and the stretch up to which a
  fitted uniaxial response keeps rising (`stable_range`). The package holds the tension
  curves of eighteen dumb-bells of a polyurethane adhesive at three strain rates (Nowak et
  al. 2026, CC BY 4.0; `polyurethane_curves`), and downloads and checks the raw files
  (`fetch_polyurethane_curves`, `prepare_polyurethane_curves`).
* A case study, [a polyurethane adhesive, fitted and tested on coupons it has not
  seen](docs/case_polyurethane.md): four hyperelastic laws scored on a coupon, a rate and a
  range of strain held out, and the stretches where the best fits stop being materials.
* [Heat in parts](docs/structures.md#heat-and-thermal-stresses)
  (`morphogen.structures.thermal`): the conduction of heat with the homogenized behaviour
  of an architecture, whose cell gives its effective conductivity, heat capacity and
  expansion (`effective_material(..., thermal=True)`), steady or transient by the
  θ-method (`conduct`), under held temperatures, fluxes, powers, exchanges with a fluid
  and sources (`temperature`, `heat_flux`, `convection`, `heat_source`), their values
  varying in time; the heat entering through each condition and its balance, the fields of
  each time kept for ParaView. The temperature strains the part from a reference
  temperature (`analyze(..., temperature=..., reference=...)`), the local stresses of the
  cell taking it into account, and goes to the inputs of Abaqus and CalculiX; a section
  `thermal` in the configurations of parts.
* NAFEMS T3 (36.640 °C against 36.60 °C) and T4 (18.258 °C against 18.25 °C), the thermal
  stresses of NAFEMS LE11, a solid of revolution heated by a temperature that varies in it
  (σzz at A −104.38 MPa against −105 MPa), and of T1, a membrane whose hot spot expands
  (σyy at D 50.33 MPa against 50 MPa), and those of a thick hollow sphere (−203.96 MPa
  against −204.08 MPa) among the benchmarks of the analysis of parts
  (`morphogen verify le11 t1 t3 t4 sphere`; `le11_step`, `t1_step`). T1 is plane stress,
  computed in plane strain with the constants of `plane_strain_constants`, whose plane
  strain has the in-plane stresses of the plane stress of E, ν and α.
* The stresses at the nodes averaged over the elements of some solids alone
  (`StructuralResult.nodal_stresses(solids=...)`, their indices or names), as CalculiX and
  Abaqus average within a section: where a stress jumps between two materials, each side
  keeps its own.
* [Learned laws that say how far to trust them](docs/behaviours.md#trusting-a-learned-law)
  (`morphogen.learning.trust`). `Dataset.partition` holds test and calibration paths out
  of the training beside its validation paths, and `morphogen learn` reports the errors
  of the test paths, which neither the training nor its early stopping saw (`data: {test,
  calibration}`, none by default: the configurations of before train the same models). A
  learned model keeps the domain of its training strains (`Domain`: their box and their
  Mahalanobis ellipsoid, turned by the rotations of the training), and its law counts
  the points that it evaluates outside it, with a warning, an error or nothing
  (`learned: {model: ..., guard: warn | raise | off}`). `conformal_band` gives the band of
  the stresses within which a new path, drawn like the calibration paths, lies at all its
  points with a chosen probability (split conformal prediction; `trust: {level: 0.9}`),
  and `break_even` the number of new paths beyond which the model, its data and its
  training included, costs less than the behaviour it learned.
* Sections of pixels broken by the phase-field cohesive zone model of the sections in
  bending under displacements prescribed on sets of their nodes
  (`morphogen.fracture.section`, `SectionSpecimen`): edges of the image or masks of
  nodes, each driven along the path by a function of the step and of the coordinates or
  by an array of values (`affine_motion`: a translation, a stretch and a rotation along
  an edge), with the force and the moment that each set carries at each step, the damage
  and its field at the steps asked (`SectionFracture`). The sections in bending and the
  driven sections share their solver.
* The two mixed-mode crack propagation tests of the CARPIUC benchmark (Poncelet 2018,
  published under CC BY 4.0) in `morphogen.validation` (`mixed_mode_tests`,
  `MIXED_MODE_TESTS`): for every correlated image of each test, the motion of the upper
  and lower edges of the section seen on both faces, reduced to an affine field along
  each edge, the shear and tensile forces and the torque; `fetch_mixed_mode_tests`
  downloads and checks the raw files and `prepare_mixed_mode_tests` processes them again.
* A case study, [mixed-mode cracks in mortar, driven by their measured
  edges](docs/case_mixed_mode.md): the notched section driven through the whole of both
  tests, its forces and its cracks against the measured ones, and the comparison of
  V&V 20 of the peak shear of the first propagation of each test: over-predicted by 25 and
  26 %, within twice the validation uncertainty in the first test and not in the second.
* [Guaranteed bounds of the effective conductivity](docs/physics.md#guaranteed-bounds)
  (`morphogen.homogenization.guaranteed`). `conductivity_bounds` bounds the effective tensor
  of a periodic voxel medium (scalar or tensor conductivities, any transport property) from
  above by the energies of trilinear temperatures, and from below by the complementary
  energies of fluxes of Raviart and Thomas free of divergence, the curls of edge fields of
  Nédélec. Both are integrated exactly, so that `lower <= K* <= upper` in the order of
  Loewner on any grid and after any number of iterations (the bounds of Wiener after none).
  The upper bound is the apparent conductivity of the FFT solver of voxel images; `refine`
  tightens both on the same medium. `inner_outer` and `guaranteed_conductivity` bound a
  finer image, or a model sampled at `factor³` points per voxel, on a grid `factor` times
  coarser, through its inner and outer media (the smallest and the largest conductivity of
  the phases in each voxel).
* A page of [verification and validation](docs/verification.md): the verification of
  the code (its tests, `morphogen verify`, the benchmarks shared with other codes), of
  the solutions (Richardson's extrapolation and the grid convergence index, the size of
  the volume element, guaranteed bounds) and the validation of the models against
  experiments (the comparison of ASME V&V 20, tests held out, the trust of learned
  laws), and what is left out.
* [Struts as built by powder bed fusion](docs/lattices.md#10-struts-as-built-by-powder-bed-fusion)
  (`morphogen.lattices.asbuilt`), by their angle from the build plate: the stair steps of
  the layers, the dross under their downward surfaces, dense or in beads of fused powder,
  the powder particles stuck to them (the more on their downward side) and a residual
  roughness. A strut is measured as a scan measures it (its volume, caliper, envelope and
  inscribed diameters, the offset and aspect of its sections). The FFT solver gives its
  mechanically equivalent diameter, that of the smooth cylinder of the same axial
  stiffness, and its bending diameters in its vertical and horizontal planes. `as_built`
  gives each strut of a structure the diameter it bears with, for its frames of beams;
  `as_built_image` and `as_built_stiffness` draw and homogenize a cell as built,
  `offset_for_density` finds the offset of the cores that gives a cell its measured
  density, and `section_circles` fits circles to the sections of a strut, as scans are
  read, each to the piece of the section that holds the axis (a bead or a particle apart
  from the strut there left out). The tab Lattices of the interface gains
  *Struts as built*. The particles and the beads of a seed are drawn by thinning, their
  sizes the quantiles of their marks: a thicker core keeps those of a thinner one in
  place, each a little larger, and adds the smallest, so that the density of a cell rises
  smoothly with the offset of its cores and `offset_for_density` reaches its target. The
  defaults, Ti-6Al-4V in layers of 30 µm, put the dross, three quarters beads, within
  9 µm (rms; 64 seeds, voxels of 0.01 mm) of the excess thickness measured on such struts
  at seven angles, and the cores 0.02 mm thinner than drawn. On scanned IN718 struts the
  overmelt bears a seventh of what it adds by volume, the beads three eighths and a dense
  dross seven tenths to nine tenths (two seeds, voxels of 0.01 mm); the model's
  mechanical diameter comes out about 4 % high upright and 5 % at 35°, their notches
  bearing less than its surface does. Checked against five more studies: struts of three
  other processes, whose dross and offset differ and whose downward surfaces, two to four
  times rougher than their upward ones, the beads roughen; IN625 bcc and bccz lattices,
  as built 30 to 50 % stiffer than their moduli of unloading; seven octet lattices of
  Ti-6Al-4V (seed 0, voxels of 0.01 mm), with the defaults from 16 % lighter to 11 %
  denser than measured and 1.04 to 1.95 times as stiff as tested, and 1.09 to 1.70 times
  (the sparsest 2.4) given their measured density, 1.07 to 1.52 times (2.3) with a dense
  dross of 0.18 mm. Their struts vary along them about four times less than the circles
  fitted to the sections of their scans (16 seeds, voxels of 5 µm); long waves that give
  them the measured spread take 11 to 17 % off the modulus of a cell at the same density,
  part of the gap (1.01 to 1.56 times, the sparsest 2.1), and from one seed to the next
  the modulus at the measured density stays within 4 % of the mean of three.

### Changed

* `PolyhedronUnion.voxelize` and `contains` evaluate the grains within one voxel of their
  bounds (they took a band of one unit of length): the realizations of many small
  polyhedra or boxes voxelize in seconds, unchanged.

* `Model.parameters()` writes a model used as the default of a parameter (the inner model
  of `hierarchical_mosaic`) as its configuration, so that the interface can save it.

* `reaction_diffusion`: `threshold` defaults to `None`, the default of each kinetics
  (0.2 for Gray–Scott, as before).

* New fields of `voronoi` and `laguerre` (the parameters of their germs) and of
  `reaction_diffusion` (`kinetics` and its coefficients) sit among the others: give the
  fields of a model by name, not by position.

* `laguerre` takes `packing_fraction` up to 0.74 for its dense packing methods.
  `hardcore_spheres`, `penetrable_spheres` and `laguerre` have a new parameter, `contraction`.
* The DOI of version 1.3.0, 10.5281/zenodo.24988324, replaces that of 1.2.0 in
  `CITATION.cff` and on the page on citing; the guide of releases lists it with the others.

### Fixed

* `geodesic_voronoi.theory()` no longer gives a mean cell volume of 1/θ to Laguerre germs
  (`radius`, of any metric): some germs have no cell.

* Rhino files (`write_3dm`, `micro_3dm`) are written again with rhino3dm 9, whose table
  of layers no longer gives the index of the layer it adds and whose table of the
  document's strings is no longer read and set by key; rhino3dm 8 is still served.
* A displacement prescribed on some components only (`displacement(where, {"z": ...})`)
  and left unnamed no longer fails in `analyze`: the copy that names it took the values of
  its components for a vector of three.
* The lognormal Boolean spheres of the identification (`boolean_spheres_lognormal`) fitted
  to a section: one radius was assumed, so the variance of the radii came out zero and the
  law was always refused. The third moment of the radii now comes from the fraction, and
  the capacity of discs or balls is fitted with each point weighted by its precision.
* The stochastic reconstruction of a volume from a section (`reconstruction`, method
  `annealing`, `image` one voxel thick): the third axis took the targets of an uncorrelated
  medium (`p^2` and 0) instead of those of the section. It now takes the mean of the two
  axes of the section, the medium taken as isotropic, as Yeong & Torquato (1998, part II)
  reconstructed a sandstone from one slice.
* Kirigami cut files in DXF (`read_cut_file`, `morphogen kirigami import`): a drawing in
  decimetres (`$INSUNITS` 14) was read as if each unit were 1e-4 mm instead of 100 mm. The
  arcs, circles, ellipses, bulges and splines of a drawing in any unit other than the
  millimetre were flattened within the tolerance taken in the unit of the file. A drawing
  in inches thus deviated by up to 0.25 mm, not 0.01 mm. A test now reads a drawing in each
  unit of the table.

## 1.3.0 (2026-12-08)

### Added

* [Kirigami sheets written in one line](docs/kirigami.md) (`morphogen.kirigami`) follow
  the line notation of KiriSMILES (Hanakata 2026): slits, cracks, polylines, holes and
  solids (polygons, ellipses, Bézier strips), kerfs and groups of symmetries in the free
  form, lattices of cells in the lattice form. Each design has a canonical string and a
  geometry key, the same however it is written and under the mirrors of the sheet.
* The checks of a pattern locate its faults: pieces that reach a clamped end or leave the
  sheet, cuts of zero width that meet, cuts into holes, polygons that are not simple,
  ligaments narrower than a width, clamped ends cut apart, pieces cut loose.
* A corpus of twenty published designs (rotating squares and triangles, actuator cells,
  skins and shells, hierarchical, graded, multistable and random patterns), each with its
  sheet.
* Cut sheets are meshed in triangles graded to their cuts, tips and hinges, the nodes of
  the cuts duplicated, and written for gmsh, Abaqus, Nastran, VTK and XDMF with their
  groups.
* Their mechanics: the Föppl-von Kármán plate (Morley's element for the deflection) gives
  the stiffness, the buckling thresholds and modes, Koiter's post-buckling coefficient and
  the path past the threshold; the geometrically exact membrane (St Venant-Kirchhoff,
  neo-Hookean) gives the in-plane mechanisms of sheets held flat. The single cut of the
  paper is found again within 2 %.
* Cut files for laser cutters (SVG, DXF) are written, and read back as strings of the
  notation, those drawn elsewhere too; a cut sheet is written as a solid to print (STL).
* The model `kirigami` (`models.Kirigami`, its realization `models.KirigamiSheet`) and its
  template make a cut sheet a prism for the rest of morphoGen (voxels, implicit function,
  the exact share of its material).
* The command `morphogen kirigami` gives the canonical string, the key and the checks of
  a design, lists the corpus, writes and reads cut files, meshes and simulates; the
  example `examples/kirigami.py` runs the single cut of the paper.
* The geometrically exact Kirchhoff-Love shell of a cut sheet (`kirigami.Shell`,
  `simulate(model="shell")`, `morphogen kirigami simulate --shell`) follows the pitch,
  roll and lift of multi-cut actuators through rotations of tens of degrees, where the
  plate overestimates the deflection: quadratic elements in three dimensions, the kinks
  across their edges penalized as in the paper (C0 interior penalty), the clamped ends
  held by Nitsche's terms, exact forces and stiffness. Probes record the tilt, the
  in-plane rotation and the lift of parts of the sheet along the path. It is checked
  against finite rotations, a rolled cylinder, Euler's elastica up to rotations of 65°
  and the paper's shell.
* The multi-cut actuators of the paper are run with the shell
  (`examples/kirigami_actuators.py`): two cuts that lift a strip, the pitch cells concave
  and convex, the roll and yaw cells, a chain of three pitch cells and a supercell of
  pitch and roll cells, built as the paper describes it; their motions against the
  stretch, their shapes, and the paper's values beside them ([kirigami](docs/kirigami.md),
  §7).
* A path of the plate or of the shell can be seeded by any buckling mode or by the sum of
  several (`run(..., mode=k)`, `mode=(0, 1)`; `koiter(mode=k)`), where nearly equal modes
  leave the branch to their order or stand on separate parts of the sheet, and stops at
  the displacements asked for (`run(..., at=[...])`).
* At a fold of a path, where the sheet snaps, Newton's steps are damped (Levenberg and
  Marquardt) and the next step is tried whole with room to snap, rather than creeping
  toward the fold; each step is logged with its deflection and its probes.
* The shell's stiffness is assembled a third faster (batched products of the local
  Hessians).
* The paths of the plate and of the shell minimize their energy: a Newton step must lower
  it, which reaches the same equilibria in fewer iterations (half as many on the shell's
  single cut).
* [Lattice structures of struts](docs/lattices.md) (`morphogen.lattices`) are built cell by
  cell: hybrid cells of several families of struts with their own radii, shared struts
  merged, gradients of the radii, sizes and materials, removed cells, random radii and
  nodes, cylindrical and surface mappings, trims by shapes; saved as JSON and 3MF beam
  lattices.
* They are computed as frames of Timoshenko beams whose joints are stiffened (penalized
  ends over the lengths that the angles of their neighbours set, rigid ends, or none),
  with the exact sensitivities of the compliance and of any displacement to the radii.
* Large structures are solved cell by cell: the cells condensed on their faces, the
  interface solved by conjugate gradients, and the Schur complements of the cells given
  by surrogates (a greedy reduced basis interpolated in the radii).
* The radii are optimized globally, by family, by cell or graded, for the compliance, a
  displacement or a mechanism under a relative density, by MMA or SLSQP.
* Rough struts have self-affine surfaces, voxelized and homogenized seed by seed.
* The beam models of a cell are compared with its solid, voxelized and homogenized: the
  errors of the published beam models found again with an independent solid.
* The command `morphogen lattice`, its configuration files and the template
  `lattice_beam` run a structure, its optimization and its periodic cell; the tab
  Lattices of the interface does the same, and compares rough struts and beams with
  solids.
* [Their buckling, level by level](docs/lattices.md#9-buckling-level-by-level)
  (`linear_buckling`): the critical loads and modes of a finite structure, a lattice
  column between rigid plates or any structure under its conditions, and for each mode the
  level that buckles (the structure as a whole, a level of its hierarchy, its struts), its
  coupling with another level, and where it lies: near the ends, at the rims of the end
  faces, at the lateral faces, in the core or inside. Hierarchical structures carry their
  levels: lattices whose struts are lattice beams (`nested_lattice`), and the fractal
  frames of the hierarchical lattices (`fractal_column`).
* [Printing by a process](docs/printing.md) gives the limits of ten additive manufacturing
  processes of ISO/ASTM 52900, each with its sources, or those of a machine of one's own.
* The printability of a part by a process checks its walls, holes, closed cavities,
  drainage, loose pieces, overhangs and struts, ranks its build directions and makes it
  printable.
* 3MF packages hold beam lattices, slices and toolpaths besides bodies, and are read back
  and checked against their specifications.
* `toolpath` traces the layers of a part: contours and hatches for a beam, perimeters and
  infill for beads.
* The section `printability` of configurations, the command `morphogen printability` and a
  tool of the interface check the parts of a run and fix them.
* The model [`aperiodic_tiling`](docs/models.md#struts-on-aperiodic-tilings) puts struts
  along the edges of tilings without a period: the Penrose, Ammann–Beenker and icosahedral
  tilings as stationary windows or periodic approximants, and the pinwheel, hat and spectre
  tilings by substitution.
* `Tiling.edges` lists the edges of the cells of the tilings of the automata, each once.
* Generalized continua take temperature and electricity: thermal strains in every theory,
  heated chiral media that twist, and second grade heat conduction
  ([generalized continua](docs/continua.md)).
* Flexoelectric second gradient media couple strain gradients with the electric field, and
  periodic cells of a solid that is not piezoelectric show an apparent piezoelectricity.
* Conduction and diffusion are homogenized to the second order: the second gradient tensor
  of a cell and the dispersion of its waves.
* Three [auxetic models](docs/models.md) build re-entrant, arrowhead, star, missing rib
  and chiral lattices, rotating units, and perforated sheets and cubes, each along its
  mechanism.
* The theory of each auxetic structure gives its Poisson's ratio along its mechanism, and
  `micro.frame()` gives its beams to the frame solver.
* The [properties of a tensor in every direction](docs/properties.md) are drawn as
  surfaces: Young's and shear moduli, Poisson's ratio, compressibility, wave speeds,
  conductivities.
* The command `morphogen directional` prints the extremes and anisotropy of a material and
  writes its figure and its surface for ParaView.
* Six [models of food microstructures](docs/models.md) build ground coffee in an espresso
  puck, the wheat endosperm, chocolate and its bar, apple and pear flesh and the coconut
  shell.
* The flow of water through a packed bed gives its permeability, channelling and
  extraction, and a chocolate bar snaps along its grooves by phase-field fracture.
* [Parts from CAD files](docs/structures.md) (STEP, IGES, BREP) are meshed and computed
  with the homogenized stiffness of an architecture, or filled with it.
* The commands `morphogen cad` and `morphogen structure` read, mesh, fill and compute
  parts; CATIA and SolidWorks parts are converted to STEP by these programs when
  installed.
* The new package `morphogen.continua` models [generalized continua](docs/continua.md):
  Cosserat, micromorphic and second gradient media, their elasticity, finite elements,
  crystal plasticity and homogenization.
* Eleven [models of biological materials](docs/models.md) build growing and remodelling
  bone, mollusc shell layers, wood cells, tesserae, sutures, nacre-like composites,
  tubules, quills and swelling honeycombs.
* The model `graded` varies a parameter of any model across the domain, along an axis or
  in rings, as in the gradients of biological materials.
* The measure `scattering` gives the [small-angle scattering](docs/measures.md) of an
  image: its intensity, its invariant, Porod's law and the T parameter of bone minerals.
* Eight [models of metallic alloys](docs/models.md) build precipitates in a matrix, the
  γ/γ' structure of superalloys, harmonic structures, steels, titanium alloys,
  Widmanstätten structures, dendrites and defective polycrystals.
* The models `cracks`, `interlocking` and `granular` build cracked media, topologically
  interlocked layers and packings of grains of many convex shapes.
* A shared engine of convex particles, `morphogen.models.particles`, places and packs
  spheres, ellipsoids, cuboids, polyhedra and their clumps for any model.
* The new biological, alloy and granular models come with templates,
  [gallery](docs/gallery.md) cards and their families in the interface.
* The model `coextrusion` builds the wires made by accumulative drawing and bundling, with
  their nested channels, straight or twisted in three dimensions.
* The models `strand` and `wire_rope` build strands and wire ropes from layers of helical
  wires about a core.
* Strands can be loaded in tension, bending and twist, with contact and friction between
  their wires, from Python, configurations or the tab Cables.
* The model `part` fills a box, cylinder, tube, sphere or closed surface from a file with
  any two-phase model, adding shells, skins and supports.
* The model `spinodoid` builds spinodoids from sums of waves of one wavelength, isotropic
  or directional, uniform or graded.
* The model `hybrid` blends two models across a plane, a cylinder or a sphere, such as a
  gyroid into a Schwarz P along a beam.
* The model `tpms` offers ten surfaces instead of four, the network on either side of the
  surface, graded volume fractions and cells wrapped around an axis.
* Strut lattices gain octahedral and rhombic dodecahedral cells, reinforced and curved
  struts, and cells of custom struts.
* The section `printability` checks a morphology for
  [additive manufacturing](docs/measures.md): thin walls, narrow holes, overhangs, islands
  and cavities that trap powder.
* The bodies of the phases can be written as STL, 3MF and STEP files for
  [additive manufacturing and CAD](docs/interop.md).
* The tab Additive manufacturing of the [interface](docs/interface.md) designs a part to
  print, checks its printability and writes its bodies.
* morphoGen reads and writes [Rhino files](docs/interop.md), serves Grasshopper
  components, and fills a body in Autodesk Fusion or Rhino 8 with a TPMS, lattice or
  spinodoid.
* Voxel and tetrahedral meshes can be written as LS-DYNA keyword files and as
  [ANSYS Mechanical APDL inputs](docs/interop.md).
* The command `morphogen openfoam forchheimer` runs [OpenFOAM](docs/interop.md) at several
  Reynolds numbers and fits the Forchheimer law of the pores.
* The [library of materials](docs/library.md) adds 80 minerals, rocks and biological
  materials, with trigonal, orthorhombic and orthotropic elastic constants.
* A homogenized viscoelastic medium gives the phase velocity and the
  [attenuation of its plane waves](docs/physics.md) along any direction.
* [Spherical volume elements](docs/rve.md) with antipodal boundary conditions give
  apparent properties for elastic, transport and nonlinear problems.
* Periodic cells of the plane can be [designed for their fracture](docs/design.md), which
  a phase-field cohesive zone model computes on a disordered solid.
* [`interlocking`](docs/models.md#cracked-and-interlocked-media) lays any of the five
  Platonic solids in a layer of identical, interlocked blocks: dodecahedra and icosahedra
  join the tetrahedra, cubes and octahedra, with their contacts and shares in closed form.
  The template `interlocked_icosahedra` shows a layer of icosahedra.
* Metals take [flow stresses](docs/behaviours.md#flow-stresses-at-high-rates-and-temperatures)
  for impacts and fast forming: the laws of Johnson–Cook, Zerilli–Armstrong,
  Cowper–Symonds, Ludwik, Swift and Hockett–Sherby, of the plastic strain, its rate and the
  temperature, with the adiabatic heating of the plastic work and the failure of Johnson
  and Cook, at a material point, on meshes and on voxels, in small and finite strains.
* The Johnson–Cook law of [explicit dynamics](docs/dynamics.md) (OpenRadioss's LAW2)
  softens with the temperature that its plastic work raises, and a `flow_stress` of
  Johnson and Cook is written as LAW2.
* The limits of the printing processes are set against
  [the peer-reviewed literature](docs/printing.md#the-limits-against-the-literature): 64
  results from 34 articles, theses and proceedings, each with its kind, material,
  conditions and source; `compare_literature` and `morphogen printability --literature`
  say whether a limit is within, stricter or laxer, and a check that fails cites them.
* The roughness of the steps of the layers of a surface (`stair_step_roughness`,
  `surface_roughness`) and the tracks of a wall of directed energy deposition
  (`deposited_wall`).
* The model [`sandwich`](docs/models.md#multi-material-sandwiches) stacks the layers of
  multi-material armour along an axis: plates of metal, ceramic or adhesive, square or
  hexagonal tiles with their joints, layers of any model (honeycombs, lattices, TPMS,
  foams) and fibrous media (nonwoven felts, chopped strand mats, 2D and 3D weaves), with the
  share of each phase in the stack and the implicit function of each phase (glued across
  the faces where a phase continues), from which the exact meshes are cut. The template
  `armour_sandwich` is a hybrid armour of alumina tiles, an aluminium plate, an octet core,
  woven aramid and a felt.
* [`dynamics.armour`](docs/dynamics.md#layered-armour-closed-forms-of-impacts) gives the
  closed forms of impacts on layered armour: areal densities of stacks and realizations,
  impedances and the stresses transmitted across interfaces, the stress of an impact, yarns
  struck across (Smith et al.), Cunniff's figure of merit of fibres and residual velocities
  (Lambert and Jonas, Recht and Ipson).
* The new package `morphogen.behaviours` assembles
  [behaviours from elementary bricks](docs/bricks.md): elasticities (by Young's modulus
  and Poisson's ratio, by shear and bulk moduli, anisotropic), the criteria of von Mises,
  Hill and Drucker–Prager, rate-independent and viscous flows (Norton, Garofalo, double
  Norton, exponential, strain hardening, a drag stress that hardens), isotropic
  hardenings (linear, Voce, Swift, tables), backstresses (Prager, Armstrong–Frederick,
  Ohno–Wang, Burlet–Cailletaud, a recovery that evolves with the strain, with static
  recovery), Kelvin units and dashpots, several mechanisms in a chain and branches side by
  side. They are written in Python, in configurations or as rheological formulas of
  springs, dashpots and sliders (`spring(200e3) - (slider(250) | spring(2e3))`), drawn as
  networks, and integrated by compiled kernels (implicit, Newton with the Jacobian of the
  complex step, the consistent tangent) at the material points of tests and in the
  solvers, where `Material(bricks=...)` is a material like any other.
* The linear viscoelastic behaviours of bricks (springs and dashpots) give the Prony
  series of their relaxation functions, exactly (`rheology.prony`), and a Prony series
  gives its generalized Maxwell model of bricks.
* The tests of a material point (tension, shear, cycles, creep, relaxation, any history)
  run on a behaviour of bricks or are read from data files.
* `calibrate` identifies the parameters of a behaviour on one or several tests, by a
  trust region, the simplex of Nelder and Mead or differential evolution, with their
  standard errors and correlations, and `discover` searches the bricks themselves: the
  assembly that explains the tests with the fewest parameters, by an information
  criterion.
* The command `morphogen behaviour` shows, runs, fits, discovers and exports behaviours of
  bricks, and the tab Behaviours of the interface has a catalogue of the bricks, a
  behaviour of bricks from a classic behaviour, a formula, its bricks or the workspace,
  and its identification on curves (data files, pasted columns, demonstrations).
* Two tutorials: [a steel, from its tests to its bricks](docs/tutorial_steel.md) and [a
  resin that creeps](docs/tutorial_resin.md).
* A Z-mat file whose `*kinematic nonlinear` has a static recovery (`M` and `m`), which
  neither morphoGen's plasticity kernels nor MFront's brick have, now runs on the bricks
  of `morphogen.behaviours`: [each potential a mechanism](docs/zmat.md), each such
  backstress an Armstrong–Frederick brick with `M` and `m` as they are. `zmat_material`, a
  `{zmat: ...}` material, `morphogen zmat` and the import of the interface give the
  material of bricks; MFront asked for (`native: false`) still refuses it.
* [A map of the program](docs/architecture.md): `morphogen.architecture` places each
  package in a layer and each command in a stage of a study, `morphogen map` prints it,
  and `import morphogen as mg` reaches every package by name.
* [The periodic element of a cell of any shape](docs/properties.md#the-periodic-element-of-a-cell-of-any-shape):
  `PeriodicElement` has the macroscopic strain, or its dual stress, among the degrees of
  freedom of the mesh of one cell (a box, the cells of an oblique lattice, whole grains),
  and solves any mix of prescribed strains and stresses by the exact condensation of its
  law or by the bordered system, in space, in plane strain, in plane stress and in
  generalized plane strain.
* The periodic element couples fields: cells in conduction and the other transports, and
  piezoelectric, piezomagnetic, magnetoelectroelastic, magnetoelectric and thermoelectric
  cells, loaded by any mix of gradients and fluxes (`"E11=0.01 S22=0 G3=-1e5 dT=10"`).
* The periodic element follows loading paths with every behaviour of the nonlinear solver
  (plasticity, crystals, bricks, MFront...), in space and in the plane. Its large meshes of
  10-node tetrahedra are solved by the two-level multigrid of the finite element solver,
  and its paths by inexact Newton iterations.
* `morphogen.mesh.periodic` links the nodes of a periodic mesh of any shape to their
  translates by the periods of any lattice (its multi-point constraints), and
  `whole_cell_mesh` meshes the whole cells of the Voronoi and Laguerre diagrams of oblique
  lattices of the plane.
* `whole_cell_mesh` meshes the whole cells of germs repeated by any lattice of space too
  (three periods: tetrahedra by MMG), the facets bounding their union in pairs of
  translates with the same nodes, so that every node of the boundary is linked; a cell
  alone in the cell of its lattice, as the Voronoi cell of the face-centred cubic lattice,
  is meshed alike. `periodic_cells` takes the `periods` of any lattice, `reduce_periods`
  reduces three periods (Lenstra, Lenstra and Lovász), and `lattice_classes` finds the
  translates of points by a lattice. `morphogen periodic` with three `--periods` and the
  tool Periodic element mesh the germs of a periodic tessellation repeated by them.
* The periodic equations for Abaqus and CalculiX and the table of the links of the nodes
  are written for the cells of oblique lattices too, with a reference node per period.
* The command `morphogen periodic` and the tool Periodic element of the tab Mechanics give
  the law of a cell, its response to a loading and the links of its nodes.
* [The open-source chain of a structural analysis](docs/structures.md#solved-by-calculix-drawn-by-paraview):
  `solve_with_calculix` runs CalculiX on the analysis of a part meshed by Gmsh, turns its
  results into the files of ParaView with a script of ParaView that draws the deformed
  part coloured by its von Mises stress and animates it, and compares the displacements,
  stresses and reactions of CalculiX with those of morphoGen on the same mesh.
  `outputs.run: [calculix]` does the same from a configuration.
* `morphogen.io.calculix` runs `ccx`, reads its results files (`.frd`: every element,
  field, increment and mode) and printed tables (`.dat`), and writes them for ParaView
  (`.vtu` and `.pvd`) with the script that draws them. The command `morphogen calculix`
  does it for any input deck or results file, and `--render` draws them with ParaView.
* The stresses at the nodes of a structural result (`nodal_stresses`,
  `nodal_von_mises`) are extrapolated from the integration points and averaged as
  CalculiX does, and written among its fields.
* The example `gmsh_calculix_paraview.py` solves a plate with a hole (its stress
  concentration factor) and a cantilever (against Euler–Bernoulli) with morphoGen and
  CalculiX, and draws them with ParaView.
* `io.vtk.write_vtu` writes meshes of cells of several types, and `write_pvd` and
  `read_pvd` write and read the collections of ParaView.
* [morphoGen for newcomers](docs/introduction.md): what a microstructure is, why its
  arrangement matters as much as its material, the three ideas of a study and a first
  computation, with no prior knowledge.
* [Case studies](docs/cases.md) compute published work again, with its sources and data:
  the sizing of a porous titanium implant against the tests of its specimens, the
  fatigue of titanium lattices by their stresses, the scaling laws of the stiffness and
  strength of lattices, and the permeability of random packings of spheres.
* Three [tutorials of applications](docs/tutorials.md#applications): the tortuosity of
  a battery electrode (spheres, flakes, carbon and binder), the sound absorption of an
  open-cell foam (its parameters of Johnson, Champoux and Allard, the thickness and
  cells of a layer), and the conductivity of a thermal interface material (spheres and
  flakes of boron nitride against Maxwell's formula and the bounds).
* [Benchmarks](docs/benchmarks.md) open to every code: spheres in a matrix (stiffness and
  conduction), two architected cells (stiffness and stresses) and the flow through
  arrays and packings of spheres (permeability), each case given by its exact geometry,
  with reference values and their uncertainties, results files of morphoGen, Code_Aster
  and OpenFOAM, and `morphogen benchmark` to write the inputs of other codes and check
  their results. The new package `morphogen.benchmarks` does the same from Python.
* The references of the benchmark `flow` are checked against the literature: the drag of
  cubic arrays of spheres computed again at the fractions of Zick and Homsy (1982; simple
  and face-centred) and of Sangani and Acrivos (1982; simple), with
  `compute_references.py literature`, and that of random packings against the lattice
  Boltzmann simulations of van der Hoef, Beetstra and Kuipers (2005).
* The multigrid (`homogenization.amg`) chooses between the threads and the calling thread:
  `Pace` times a loop of kernels both ways and keeps the faster, `crowded()` says whether
  other processes keep the cores busy, and `SHARED`, `PATIENCE`, `CROWDED`, `PROBED` and
  `fe.THREADED_ELEMENTS` set the choice. `product`, `dense_product` and the sweeps of
  `Smoother` take `threads` (true by default), `Smoother.least` gives the smallest colour
  relaxed on threads, and `SmoothedAggregation.apply`, `TwoLevelPreconditioner.apply` and
  `NodeBlocks.multiply` run a cycle or a product the way given.
* `NodeBlocks.refresh` and `Smoother.refresh` (`homogenization.amg`), which take the
  values of each tangent of a loading path, take `threads` as well: none by default, on
  threads while the cores are not crowded (`crowded()`), the same values either way.

### Changed

* The map of the program lists the package `kirigami` among the applications and the
  command `morphogen kirigami` in the stage Simulate.
* The continuous integration installs Gmsh (the extra `cad`, and on Ubuntu the system
  libraries it needs), so that the tests of the CAD files and of the structural chain run
  there too; `tools/ci_local.sh` does the same.
* The help of `morphogen` lists its commands by the stages of a study, and the menus of
  the interface follow the same stages: Create, Characterize, Materials & behaviours,
  Simulate, Export & compare.
* The template `platonic_solids` is now an interlocked layer of identical dodecahedra; the
  random packing of the five Platonic solids it was is the template `platonic_packing`.
* `io.printing.read_3mf` reads the whole package (meshes and their materials, lattices,
  slices, toolpath); `read_3mf_bodies` returns its bodies as `read_3mf` did.
* The inputs of Abaqus and CalculiX of a structure give an isotropic material by its
  Young's modulus and Poisson's ratio, and sum the reactions of each held set in the
  `.dat` file of CalculiX.
* The specification, the change log, the architecture notes and the README are rewritten
  shorter and plainer.
* The documentation cites the papers behind its methods; other programs are named where
  morphoGen exchanges data with them.
* The theory notes of the generalized continua, the alloys and the granular media come
  before the references, which they now share with the other notes.
* A parameter that takes a list of numbers also takes a single number, read as a list of
  one.
* New fields of `OutputSpec` (`surface_phases`, `surface_unit`) sit among the others:
  give its fields by name, not by position.
* The DOI of version 1.2.0 replaces that of 1.0.0 in `CITATION.cff` and on the page on
  [citing morphoGen](docs/citing.md).
* OpenFOAM runs where its function objects cannot be read (its issue 2481, v1912 of
  Ubuntu 24.04): `Allrun` runs the flow again without them, and the flow rate of a
  periodic flow is read from the log of its source, that of a flow driven by a pressure
  drop from the flux through the outlet written with the last time
  (`OpenFoamRun.flow_rate_from`).
* The OpenFOAM of Debian and Ubuntu (the package `openfoam`), its solvers on the path
  without their environment, runs: `run_openfoam` sources its
  `/usr/share/openfoam/etc/bashrc` when no environment of OpenFOAM is set or named.
* The [installation guide](docs/installation.md) warns that the builds of OpenFOAM v2412
  of conda-forge solve wrongly the flows along x between walls normal to z (0.66 of the
  permeability of a slit), which `test_with_openfoam` now checks and
  `benchmarks/openfoam_x_flow` shows with OpenFOAM alone, and says how to use v1912 of
  Ubuntu 24.04 instead.

### Fixed

* Five lines of the theory notes that began with a per cent sign, cut from the number
  ending the line above, were left out of the site: MyST reads such a line as a comment.
  A test now checks every page for them.
* The inputs of Abaqus and CalculiX write each number in the 20 characters that these
  programs read (13 significant digits). A number of 15 digits with a negative exponent
  took 21 characters, and CalculiX read it cut short: the load `-7.91033905045424e-16` of
  a cantilever became -0.791, and its reaction 102.55 instead of 100. The round-off zeros
  of the loads are now left out.
* A part read from a 3MF package (`io.cad.read_cad`) no longer fails since `read_3mf`
  reads the whole package.
* Solves by multigrid no longer run tens of times slower when other processes keep the
  cores busy: their sweeps and products, and the loops over the elements of the finite
  element problems, run on the calling thread while the cores are crowded or where the
  work is too small to share (the stiffness of a cell of 2,370 unknowns: 0.19 s under
  load for 6.9 s, of 34,000 unknowns: 2.1 s for 27 s; the same results to the bit).
* The loading paths of the finite element problems no longer run ten times slower or more
  when other processes keep the cores busy: the integration of the points and the
  assembly of the tangents, the nodal forces and the couplings run on the calling thread
  while the cores are crowded, and otherwise share a colour of elements between the
  threads only where it is large enough to pay (eight steps of a plastic path on 5,445
  unknowns: 0.63 s under load for 8 to 10 s; the same results to the bit).
* The material points of the ductile damage laws of Lemaitre and Kachanov no longer run
  forty times slower when other processes keep the cores busy: their plasticity is
  integrated on the calling thread for fewer than 128 points or while the cores are
  crowded (a point pulled in 100 increments: 20 ms under load for 0.8 s; the same
  results to the bit).
* The static analysis of lattice structures and their decomposition into cells no longer
  slow down, nor lose digits, when their struts are curved or short against the unit of
  length: their sparse factorizations keep the pivots on the diagonal, which SuperLU's
  partial pivoting left for the couplings of the translations and rotations of the nodes
  (a column of 3 × 3 × 4 curved octet cells, 19,320 unknowns, factorized in 0.05 s instead
  of 52 s; in metres, with cells of 10 mm, a column of 6 × 6 × 8 octet cells solved in
  1.2 s instead of 24 s, its rotations exact to 1e-13 instead of 2e-8; a cantilever of
  12 × 6 × 6 BCC and cubic cells decomposed in 0.34 s instead of 2.0 s). The Bloch waves
  of plate cells and their local buckling (`plate_buckling`) factorize their Hermitian
  matrices the same way: 1.6 to 1.8 times faster, the same frequencies and load factors
  within 1e-12.
* The coupling and strain gradient tensors of `strain_gradient` no longer depend on the
  numbering of the nodes in cells without a centre of symmetry: the first-order
  correctors have zero mean.
* In the interface, a single number typed in a field that takes a list is no longer
  refused.
* Convex particles no longer overlap where one lies in the mid-plane of another (a needle
  on a triple line of a defective polycrystal, a lens on a face sharing it): their distance
  no longer loses the contact in the round-off of their positions.
* A Z-mat file whose kinematic hardening has a static recovery (`*kinematic nonlinear`
  with `M` and `m`) is no longer translated into an Armstrong–Frederick backstress without
  it: it runs on the bricks of `morphogen.behaviours` (see Added), or is refused with the
  reason where they do not take it (MFront, `porous_plastic`). A file whose `gen_evp` or
  `porous_plastic` bricks carry any other coefficient that their type does not take,
  which was dropped without notice, is refused with the reason too.

## 1.2.0 (2026-12-01)

### Added

* morphoGen computes the stiffness of [periodic plates](docs/properties.md) from their
  cell, with their transverse shear, conductance, thermal bowing and swelling.
* Periodic plates also give their Bloch waves, their local, thermal and hygral buckling,
  their elastic limits and their collapse by yield lines, prestressed or not.
* Rectangular panels of a homogenized plate, with supported, clamped or free edges, give
  their buckling, natural frequencies, deflection under pressure and collapse.
* Perforated plates give the permeance and inertance of their holes, and a
  micro-perforated panel gives its sound absorption over a cavity.
* Panels give their sound transmission loss, their critical frequencies and their weighted
  sound reduction index `Rw` as defined in ISO 717-1.
* The stiffness of a periodic plate can be written as an [Abaqus](docs/interop.md) shell
  section, for computations of structures.
* The menu Periodic plates of the [interface](docs/interface.md) holds three tools: Plate
  stiffness, Plate waves, and Plate buckling and strength.
* A [tutorial on periodic plates](docs/tutorial_plates.md), two examples on the sound of
  sandwich and perforated panels, and the template `perforated_panel` show these tools.
* The model `hierarchy` nests any models four or five levels deep, in chains or trees, and
  [homogenizes them level by level](docs/tutorial_hierarchy.md).
* Hierarchical lattices of struts or tubes give the buckling stress of each level, and the
  solid fractions of the levels that maximize it.
* The yarns of a woven textile can hold a level of a hierarchy, such as fibres that follow
  their paths.
* Micromagnetics computes the [magnetic domains](docs/tutorial_domains.md) of
  ferromagnetic microstructures in a field: their hysteresis loops, their dynamics and
  their thermal fluctuations.
* The magnetic domains also give their magnetostriction, their elastic interactions and
  their first-order reversal curves (FORC).
* Nonlinear magnetostatics gives the magnetization curve of composites whose ferromagnetic
  phases saturate.
* Magnetoelasticity at finite strains models
  [magnetorheological elastomers](docs/tutorial_mre.md), with the model `sphere_chains`
  for their chains of particles.
* Harmonic regimes on conforming meshes give the complex stiffness and conductivity of
  composites and the relaxation spectrum of viscoelastic ones.
* A [library of 57 materials](docs/library.md) (metals, single crystals, ceramics,
  glasses, polymers, rubbers, fibres, air and water) can be called by name in
  configurations.
* The command `morphogen materials` lists, searches and charts the library, and the tab
  Materials of the interface shows it.
* The model `plate_lattice` builds closed cells walled by plates on the planes of cubic
  lattices, alone or mixed.
* [Mathematical morphology](docs/tutorial_morphology.md) works on the exact geometry of a
  realization: Minkowski functionals, dilation, erosion, opening and Choquet capacity.
* The model `image` turns grey-level images and stacks into phases and identifies the
  random model that matches them best.
* The model `spinodal` builds the two phases of a spinodal decomposition from the
  Cahn-Hilliard equation.
* The model `reconstruction` rebuilds a structure from its statistical descriptors by
  gradient descent.
* The model `seeded_laguerre` grows grains from ellipsoidal or box-shaped seeds of one or
  several phases, in space or in the plane.
* Woven textiles gain the variability of their tows along their paths and 3D weaves of any
  binding depth.
* Sections can be meshed with triangles and
  [solved in their plane](docs/tutorial_plane.md): elasticity, conduction, Stokes flow and
  nonlinear loading paths.
* The sections of fibres, spheres, capsules, honeycombs and coated or hollow fibres are
  meshed along their exact contours, with curved triangles.
* Orientation maps (EBSD) are meshed in their plane, with two triangles per pixel.
* Three [tutorials](docs/tutorials.md) solve fibre composites, honeycombs and polycrystals
  in their plane.
* The tool Linear tensors of the interface solves a section in its plane.
* The Stokes flow through the pores of conforming meshes in space gives their permeability
  and their velocity fields.
* Misaligned plies give their stiffness and thermal expansion from the section of the ply
  and the paths of its fibres, with the template `misaligned_ply_plane`.
* Aligned fibres in a matrix get their effective material from the composite cylinder
  assemblage, for example in the tows of woven textiles.
* Thermo-chemo-elastic computations solve in time the temperature, a diffusing species and
  the stresses of their expansions in a microstructure.
* The [inverse design of active structures](docs/design.md) lays out two materials so that
  heat or swelling moves chosen points to their targets.
* The computations of morphoGen can serve as models of [VIMSEO](docs/interop.md), to show
  the credibility of simulations (the extra `vimseo`).
* The commands `morphogen code-aster` and `morphogen openfoam` write, run and read back
  studies of [Code_Aster and cases of OpenFOAM](docs/interop.md).

### Changed

* Bloch bands and the Bloch buckling of plates are faster, solved in complex arithmetic.
* A configuration of the model `ebsd` meshes its map in its plane by default.
* The loading paths of meshes of the plane use a direct solver by default, much faster on
  their thin layer.
* The local buckling of plates warns when its load factor goes beyond small strains.
* Bloch computations keep their threads within the available memory, including the limits
  of containers and cluster jobs.
* New fields of `HomogenizationSpec`, `OutputSpec` and the model `reconstruction` sit
  among the others: give these fields by name, not by position.
* The documentation credits Microgen to its authors and presents the model `microgen` as a
  call to it.

### Fixed

* Bloch bands no longer miss copies of a degenerate mode, so the bands above such a mode
  may change.
* The initial-stress matrix of curved ten-node elements follows their curved geometry,
  which changes the buckling factors of curved meshes.
* Opening and closing in `morphogen.analysis` take the voxel size into account in both
  steps.
* The model `reaction_diffusion` asks for at least 24 cells across instead of dividing by
  zero.
* The mesher of the plane no longer fails where a contour meets a side of the box at a
  grazing angle or near a corner.
* The size field of meshes of the plane no longer hides smaller sizes near finely traced
  contours.
* The meshing time of meshes of the plane is recorded instead of 0.
* Under Windows, the server of the interface answers a request that it refuses instead of
  resetting the connection.
* Code editors show the signature and documentation of each model instead of those of the
  base class.

## 1.1.0 (2026-11-25)

### Added

* [Installers](docs/installation.md) of *morphoGen JupyterLab* for Windows and macOS set
  up a ready-to-use notebook environment with its own Python, without administrator
  rights.
* The model `long_fibers` builds unidirectional composites: fibres that cross the box
  along an axis, of one size or of a distribution of sizes.
* The model `woven_textile` builds woven composites, warp and weft yarns along the paths
  of 2D and 3D weaves, meshed from their exact geometry.
* The model `nested_grains` fills the grains of a tessellation with subgrains or with
  another structure, meshed from their exact geometry.
* Every model whose objects have a size takes
  [one size or a distribution of sizes](docs/models.md), and the interface edits these
  distributions.
* The particles of a phase can be written for [discrete element codes](docs/interop.md):
  STL, OBJ, VTU, LAMMPS, LIGGGHTS, YADE and Gmsh files for LMGC90.
* Voxel images pass to JAX, PyTorch and CuPy as arrays without copies, for spectral
  solvers of phase-field equations.
* The model `microgen` builds the shapes of Microgen 2 inside morphoGen.
* Blender can settle the particles of a phase as rigid bodies, and receive the phases of a
  realization as scenes for its fluid simulations.
* An alloy described by the results of alloy design tools (composition, phases,
  precipitates, grain size) gives its microstructure and its elasticity.
* A cross on each item of the workspace closes it in one click, and Undo brings it back.
* The fields of a loading path appear in the 3D view of the interface, step by step, with
  a slider and Play, without ParaView.

### Changed

* A configuration without a method computes by finite elements on a light conforming mesh
  instead of the FFT solver; `method: fft` keeps the voxels.
* The size parameters of a built model are distributions:
  `PoissonFibers(radius=0.03, volume_fraction=0.1).radius` is `Constant(0.03)`, and
  `.mean()` gives its value.
* The tools of the interface write a video only when asked.

## 1.0.2 (2026-11-19)

### Changed

* The page on [laser-architectured sheets](docs/laser.md) describes the model only; the
  package `morphogen.laser`, its interface and its templates are unchanged.

### Removed

* The studies of laser-architectured sheets, their figures, survey of the literature and
  scripts `examples/laser_*.py` are withdrawn from the documentation.

## 1.0.1 (2026-11-18)

### Added

* The documentation site is published on
  [GitHub Pages](https://jdirr.github.io/morphoGen/) at each push to `main`.
* A Windows installer sets up the stand-alone application for the current user, without
  administrator rights.
* morphoGen has a DOI on Zenodo, given in `CITATION.cff`, the README and the page on
  [citing morphoGen](docs/citing.md).

### Changed

* The README is a short presentation, and the user guide has one page for each step of a
  study.

### Fixed

* The window of the stand-alone application on Windows no longer closes as soon as it
  opens.

## 1.0.0 (2026-11-18)

### Added

* This is the first public release: morphoGen is on PyPI, and each published GitHub
  release is uploaded there.
* From this version on, the public interface follows
  [semantic versioning](docs/stability.md): public names, commands, configuration keys and
  file formats.

## Before 1.0.0

Versions 0.1.0 (2026-10-21) to 0.6.0 were internal and never released. Version 1.0.0
gathered what they built:

* Random [models of microstructures](docs/models.md): Boolean spheres and cylinders,
  Poisson fibres, hard-core and dense packings of spheres, dead leaves, Gaussian
  excursions and TPMS, with their closed-form characteristics.
* Polycrystals from Voronoi and Laguerre tessellations, with crystal orientations,
  grain-boundary phases, whole periodic grains and hyperuniform seeds.
* Straight, curved, hollow and entangled fibres, fibre networks, strut lattices (rotated
  or graded), quasi-periodic tilings and scale-rich networks.
* Nested and bio-inspired models (coatings, nanocomposites, nacre, twisted plywoods,
  honeycombs, wood, bone), foams, and combinations of models by set operations.
* Cellular automata, reaction-diffusion, nucleation and growth, and aggregation, on
  square, triangular, hexagonal, Penrose and three-dimensional lattices.
* Combinatorial design of tile assemblies, topology optimization of periodic cells, and
  the search of the automaton rule that matches an image.
* [Measures](docs/measures.md) of images and structures: volume fraction, specific
  surface, covariance, chords, granulometry, tortuosity, correlation functions,
  stereology, fabric tensors and percolation thresholds.
* Stochastic reconstruction of a structure from its correlation functions.
* Statistical studies of the [size of the representative volume](docs/rve.md), by
  ensembles of realizations or windows of one large image.
* Conforming tetrahedral meshes, exact from the geometry of each model wherever it is
  known, with linear or quadratic elements.
* Finite element and FFT solvers of [apparent properties](docs/properties.md) under
  kinematic, static, mixed and periodic conditions, the FFT solvers on NVIDIA GPUs too.
* Elastic and conduction properties, thermal expansion, bounds, Bloch waves in periodic
  cells, and frames of beams for lattices and networks.
* [Nonlinear behaviours](docs/behaviours.md) along loading paths, in small and finite
  strains: von Mises and Hill plasticity, porous plasticity, damage and hyperelasticity.
* Crystal plasticity, twinning and cleavage, crystallographic textures and orientation
  maps (EBSD).
* [Multiphysics](docs/physics.md): thermal, electrical, electromagnetic and diffusion
  properties, flow through pores, acoustics of porous media, and couplings of transport,
  chemistry and mechanics.
* [Fracture](docs/fracture.md): phase field, cohesive zones, interfaces that debond, crack
  growth in two and three dimensions, the probability of cleavage and high-cycle fatigue.
* Contact, self-contact and friction of the surfaces of a mesh, between themselves and
  with rigid obstacles.
* Post-bifurcation of periodic cells and lattices, with the patterns that their symmetry
  groups allow.
* Micromorphic continua, isogeometric analysis and shape optimization.
* Reduced models (NTFA), behaviours learned from data, and the identification of the
  parameters of a macroscopic law.
* MFront behaviours, MFront sources of morphoGen's behaviours, and Z-mat material files.
* Exports to Abaqus, CalculiX, Gmsh, DAMASK, FEniCSx, AMITEX_FFTP and the common formats
  of images, meshes and surfaces ([other codes](docs/interop.md)).
* Explicit dynamics with [OpenRadioss](docs/dynamics.md).
* The design of [laser-architectured sheets](docs/laser.md), with the package
  `morphogen.laser` and the command `morphogen laser`.
* A database of results with Ashby charts, and parallel runs on a machine or a cluster.
* A [graphical interface](docs/interface.md) in the web browser or in a window of its own,
  with a workspace, a 3D view and a tool for each computation.
* Figures, 3D views and videos of the realizations, of their formation and of the computed
  fields.
* A Python interface, configuration files in YAML, JSON or TOML, a command line, templates
  and a [gallery](docs/gallery.md) of examples.
* The licence: GNU General Public License v3 or later.
