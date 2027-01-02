# Configuration files and commands

The keys of the configuration files, the commands of `morphogen` and the files that a
run writes. [Configuration files and the command line](running.md) shows them at work,
and `morphogen template` gives a configuration to start from for every example of the
[gallery](gallery.md).

## Configuration files

```yaml
model:                 # required: type + parameters (morphogen models <type>)
  type: boolean_spheres
  radius: 1.0          # number, or {type: uniform|lognormal|normal|discrete, ...}
  volume_fraction: 0.3
domain:                # size required except for RVE studies
  size: 20.0           # or [Lx, Ly, Lz]
  periodic: true
  unit: um
seed: 1                # base seed (realization r uses SeedSequence(seed, spawn_key=(r,)))
realizations: 2
voxels:                # images, voxel meshes, surfaces, measurements, FFT solver
  voxel_size: 0.2      # or shape: n | [nx, ny, nz]
  supersampling: 1     # >1: exported images hold partial volume fractions
  section: null        # x | y | z: the run studies one layer of voxels through the middle
                       # of the volume, normal to that axis (a planar study: a plane strain
                       # for the FFT solver, far fewer voxels; not with xfem nor windows)
mesh:                  # conforming tetrahedral meshes (MMG), FE solver
  size: 0.5            # largest edge (required)
  order: 2             # 10-node tetrahedra, the default of a mesh analysed by finite
                       # elements; 1: 4-node tetrahedra, the default of a mesh only written
  curved: true         # 10-node elements (6-node triangles of the plane): their nodes on
                       # the interfaces of the phases (curved edges); false: the flat
                       # faces (straight edges) of the mesher
  phases: auto         # all | solid (pores not meshed); auto: solid if a phase is a void
  hausdorff: null      # interface accuracy (default size / 20)
  min_size: null       # default size / 10
  gradation: 2.0       # size ratio of neighbouring elements
  background: null     # level-set sampling (default size / 2): must resolve thin features
  grains: null         # tessellations: one subdomain per grain (default), false: phases
  min_feature: null    # grains: features below this length removed (default size / 4; the
                       # cells in space, the polygons of the plane)
  cells: whole         # periodic tessellations: whole grains (default) or box (cut cells)
  method: auto         # exact: no background grid, the exact cells, convex pieces or
                       # point-wise level set (theory §94; background unused); grid: the
                       # level set on a grid; auto: exact when possible, grid otherwise
  plane: auto          # true: triangles of the plane (theory §119; the exact columnar
                       # grains of a tessellation of coplanar germs, the section of any
                       # other structure at z) and the finite elements of the plane;
                       # false: tetrahedra (those grains extruded through the box);
                       # auto: triangles for those tessellations and for the orientation
                       # maps (ebsd: two triangles per pixel), tetrahedra otherwise
  z: null              # plane: the height of the sections (default: the middle of the box)
  plate:               # the cell of a plate stacked over the mesh of the plane (theory
    - {thickness: 0.05, phase: 1}    # §122): its layers from the lower face of the box,
    - {thickness: 1.0, divisions: 4} # each of one phase (the skins of a sandwich) or of
    - {thickness: 0.05, phase: 1}    # those of the plane (its core), `divisions` layers
                       # of elements across it; with the property plate_stiffness; or a
                       # map of the phases of the plane, {thickness: 0.1, map: {0: 1}}
                       # (the cells of the core filled with phase 1 in that layer)
outputs:
  directory: out/run   # relative to the configuration file
  name: sample         # file stem
  geometry: [json, csv, geo]
  image: [vti, vtk, mhd, npz, npy, tif]
  labels: [vti]        # tessellations: cell labels
  level_set: [vti]
  mesh: {formats: [inp, msh, vtu], phases: [1]}   # voxel hexahedra; also k (LS-DYNA) and
                       # ans (ANSYS APDL), with the elastic materials of the run
  conforming_mesh: [vtu, inp, msh, mesh, xdmf, mail]   # tetrahedra (needs the mesh section);
                       # the triangles of the plane: vtu, inp (plane strain elements), msh,
                       # mesh and the formats of meshio
  periodic_pairs: true
  periodic_equations: true   # *EQUATION files for the meshes written (periodic domains;
                       # the plane elements of the meshes of the plane too)
  damask: true         # tessellations with orientations: DAMASK grid and material file
  neper: true          # tessellations: Neper seeds, weights, orientations, command
  amitex: true         # AMITEX_FFTP runs of the image (needs homogenization), or options:
                       # {fields, tolerance, elastic_only, processes, library}; the
                       # nonlinear materials as MFront laws, along the paths
  code_aster: true     # the study of Code_Aster of the conforming mesh (needs the mesh
                       # section and the materials of homogenization), or options:
                       # {physics: [elastic, thermal], conditions: periodic | kinematic,
                       # mesh_format: aster | med, fields, memory, time_limit, threads}
  openfoam: true       # the case of OpenFOAM of the image (or sample: mesh, the conforming
                       # mesh), or options: {kind: flow | diffusion, phases: [0], axis,
                       # lateral: symmetryPlane | cyclic, viscosity, pressure_drop,
                       # diffusivity, difference, iterations, tolerance, connected,
                       # dual: the flow through the mesh on its polyhedral dual,
                       # velocity: the flow periodic along the axis at this filtration
                       # velocity, convection: linear | linearUpwind}
  surface: [stl]       # or {formats: [stl, 3mf, step, 3dm], phases: all | [0, 1], unit:
                       # micron}: the closed bodies of the phases asked for, which
                       # share their interfaces and tile the box; 3MF (one file, a
                       # material per body), STEP (a solid per connected piece) and 3DM
                       # (Rhino: a layer per body, the axes of the struts, fibres and
                       # wires as curves with their radii; needs morphogen[rhino]). unit:
                       # micron, millimeter, centimeter, meter, inch or foot (the last two
                       # not in STEP), by default that of the domain; millimeter when it
                       # gives none or another (nm, px: a warning says so)
  database: null       # SQLite file recording the run and its results (results.py)
  tables: [txt, xlsx]  # the tables of the run in these formats too (besides .csv)
  shell_section: true  # the homogenized plate of each realization as a section of Abaqus'
                       # shells, <name>_<index>_section.inp (needs plate_stiffness or
                       # plate_shear): *SHELL GENERAL SECTION of its A, B, D, and with
                       # plate_shear *TRANSVERSE SHEAR STIFFNESS of its F
  beams: true          # the struts of each realization as a 3MF beam lattice (unions of
                       # spherocylinders), <name>_<index>_beams.3mf (docs/printing.md)
  toolpath: {layer: 0.03}  # its toolpath as 3MF, <name>_<index>_toolpath.3mf: true, a
                       # process, or the options of morphogen.printing.toolpath (process,
                       # layer, hatch, angle, infill, pattern, order: ranks or free, to shorten
                       # the moves between the paths...; the process of printability by default)
analysis: [volume_fraction, specific_surface, connectivity, phase_fractions, cells]
                       # on the voxels (the surface of an image one voxel thick: that of its
                       # walls when the domain is periodic, of an isotropic medium in a box,
                       # docs/measures.md); on the implicit geometry itself, without voxels:
                       # exact_fraction, exact_surface (with the deviations of their
                       # probes), exact_chords, exact_minkowski (the four densities of a
                       # union of spheres exactly: exact_V_V, exact_S_V, exact_M_V, exact_chi_V),
                       # exact_grains (the grains of a tessellation on its exact cells; the
                       # grains of seeds against their seeds)
printability:          # the checks of additive manufacturing of every realization, on its
  build: +z            # voxels (needs the voxels section): the direction of the build
  min_wall: 0.3        # the thinnest wall the process builds; min_hole: the narrowest
  min_hole: 0.5        # channel that drains; overhang_angle: 45 (from the horizontal);
                       # <name>_<index>_printability.json and the columns printability.*
                       # (printable, overhang_fraction, islands, trapped_voids...).
                       # With process: lpbf (a process of docs/printing.md, or its name
                       # alone), the checks of its limits on voxels of a sixth of the
                       # smallest (voxel_size otherwise, no voxels section needed), its
                       # limits replaced by keys of their own (min_wall: 0.3 mm,
                       # overhang: 40...), checks: [walls, struts...], fixes: [trapped,
                       # islands] (the part made printable: <name>_<index>_printable.3mf),
                       # strict: true (the run stops at a part that is not printable);
                       # the columns printability.process.<check> and ..._passed
strand_mechanics:      # the mechanics of the cell of a model strand (theory §149-151): its
  materials: {young: 210000.0, poisson: 0.3}   # wires beams of deformable sections in
  friction: 0.2        # contact and Coulomb's friction (Durville); materials: one for all,
  tension: 1.0e-3      # or by phase {1: {young, poisson}, 2: ...}; tension: the axial
  elements_per_lay: 24 # strain that presses the wires before the tangent; contact_stiffness:
  contact_stiffness: 1.0   # of the penalty, relative to E times the spacing of the elements;
  bending: {curvature: 1.0e-4, steps: 5, cycle: true}   # optional: bent under the tension
                       # (cycle: back to the opposite curvature and up again);
                       # <name>_<index>_strand.json (the tangent stiffness against the thin
                       # rods and Papailiou's bounds), <name>_<index>_strand_bending.csv and
                       # the columns strand.* (axial_stiffness, torsional_stiffness,
                       # bending_stiffness_1, thin_rod_*, bending_least, bending_most...)
coextrusion:           # the wire of a model coextrusion homogenized scale by scale (theory
  materials:           # §156): materials as in homogenization.materials, 1 the filaments,
    units: GPa         # 2 the channels Cu-0 (Cu-1 ... Cu-n and the cores take its material
    1: niobium_crystal # and its options unless given); crystals become polycrystals (H0)
    2: copper_crystal  # of their textures, transversely isotropic about the wire
  textures:            # by phase, fibre components: direction along the wire ([1, 1, 1];
    1: [{direction: [1, 1, 0], spread: 10}]   # null: random), share, spread (FWHM, deg)
    2: [{direction: [1, 1, 1], share: 0.7, spread: 10}, {direction: [1, 0, 0], share: 0.3}]
  grain_aspect: 10     # the grains spheroids elongated along the wire (1: equiaxed; inf)
  conduction:          # the size effect of the channels on the electrons (Dingle, Thilly):
    1: {bulk: 6.0 MS/m, free_path_product: niobium}   # bulk (default: the electrical
    2: {bulk: 56.8 MS/m, free_path_product: copper}   # conductivity of the material) and
                       # free_path (a length) or free_path_product (rho l in Ohm m^2, or
                       # copper | niobium); without it, the conductivity of the material
  strength:            # by phase: a yield stress, elastic, or Orowan's bowing in the
    1: elastic         # channel: {bulk, shear_modulus, burgers, alpha: 0.6}; the proof
    2: {bulk: 350 MPa, shear_modulus: 42.5 GPa, burgers: 0.256 nm}   # stress of the wire
                       # in tension, its phases strained as one
                       # widths: {phase: width} instead of those of the stacking;
                       # length_unit (default: domain.unit); transverse_shear: gscs |
                       # lower | upper; <name>_<index>_coextrusion.json (the phases H0,
                       # the scales H1 ... Hn, S, the flow) and the columns coextrusion.*
                       # (E1, nu12, K23, mu12, mu23, conductivity_axial,
                       # conductivity_transverse, proof_stress)
homogenization:        # apparent properties of every realization
  method: auto         # fe (mesh section) | fft (voxels, periodic) | xfem (the level set
                       # of the model cut by the grid of the voxels section, periodic) |
                       # levels (a model hierarchy: its levels homogenized one after the
                       # other from the smallest, the tensors of each the material of the
                       # phase it fills above; periodic) | auto: levels for a hierarchy,
                       # fe (a light mesh of edge/10 when none), fft only for what only
                       # voxels do (config.voxels_only) or without MMG
  materials:           # one per phase: void, {young, poisson, conductivity}, {bulk, shear}
    0: void            # or crystals: {cubic: [C11, C12, C44]}, {hexagonal: [C11, C12,
    1: {young: 210000.0, poisson: 0.3, conductivity: 100.0}   # C13, C33, C44]},
                       # or a material of the library of materials by its name (e.g.
                       # 2: epoxy; docs/library.md), {library: NAME, behaviour: NAME,
                       # isotropic: true, and values of its own that replace its}; with
                       # units: SI | GPa | 'MPa mm' | {stress: MPa, ...} (the units in
                       # which the library gives its values: required when phases of the
                       # library meet values written by hand) and libraries: [FILE, ...]
                       # (materials of one's own, relative to this file)
                       # {stiffness: 6 x 6}, conductivity: k | [k_a, k_c] | 3 x 3;
                       # tows: {unidirectional: {fibre, matrix, fibre_fraction}}
                       # paths: plasticity: {...}, crystal_plasticity: {families,
                       # tau0, Q, b, C, D, K, n, interaction, or dislocations:
                       # {temperature, density, burgers, storage, annihilation,
                       # shear_modulus, energy, ...} for Q to n; hall_petch: {k,
                       # lengths, cells} (the size of the grains); c_over_a (hexagonal
                       # families); twins: {twin1012: {tau0: ..}}, twin_saturation,
                       # twin_reorientation (the fraction at which the lattice of a
                       # point becomes that of its twin, or {threshold, growth}:
                       # grain by grain), twin_detwinning (true; a share of the
                       # resistance); cleavage: {planes: cube, strength, energy and
                       # length (or softening), shear, K, n, closure (true; a share
                       # of the strength), friction, coupling (the rate at which
                       # the slip lowers the strength of the planes),
                       # regularization: {width, ratio} of the damage band of the
                       # planes, with their energy (or {modulus, length} of their
                       # microdamage, with their linear softening)}} or
                       # mfront: law.mfront | {source | library, behaviour,
                       # material_properties, parameters, external_state_variables,
                       # temperature, plastic_strain} (sources relative to this file)
                       # other physics: electrical_conductivity, permittivity,
                       # permeability, diffusivity (as conductivity; 0: an inert phase),
                       # refractive_index: n | [n, k], swelling: beta | [..] | 3 x 3,
                       # coupling: {piezoelectric: {e31, e33, e15}, piezomagnetic: {q31,
                       # q33, q15}, magnetoelectric: 3 x 3, seebeck: s, pyroelectric: [..]}
                       # magnetism: magnetization: {susceptibility, saturation, law}
                       # (magnetization_curve), ferromagnet: {saturation, exchange,
                       # anisotropy, law: uniaxial | cubic, magnetostriction: lambda_s |
                       # [lambda100, lambda111]} (SI: A/m, J/m, J/m^3; the domains of
                       # hysteresis, along the crystal axes of each grain)
                       # behaviours: viscoelasticity: {shear: [[g, tau], ...], bulk:
                       # [[k, tau], ...], wlf: [C1, C2]}, hyperelasticity: {model:
                       # neo_hookean | mooney_rivlin | yeoh | arruda_boyce | gent | ogden |
                       # saint_venant_kirchhoff, mu | c10, c01 | ..., bulk}, damage:
                       # {strength | threshold, fracture_energy + length | ultimate,
                       # softening, equivalent, split: none | volumetric | spectral,
                       # viscosity}; concrete: damage: {law: mazars, threshold,
                       # tension: [A_t, B_t], compression: [A_c, B_c], beta}; with a
                       # plasticity: damage: {law: lemaitre, S, s, threshold, closure}
                       # or {law: kachanov, A, r, k, alpha, beta} (and critical,
                       # viscosity: the damage of the effective stress)
  boundary_conditions: [kubc, mixed, periodic, subc]   # aliases: utg, mbc/mtbc, pbc, uhf
  plane: generalized   # the meshes of the plane: generalized (generalized plane strain:
                       # the anti-plane fluctuation free, the stiffness of the structure in
                       # space; the default) | strain (plane strain); kubc, periodic, subc;
                       # their paths on their layer in space, periodic (generalized)
  misaligned: false    # the meshes of the plane of misaligned fibres, with the stiffness or
                       # the transport tensors: those of the ply from those of its section
                       # turned along the segments of its fibres, stiffness_voigt and
                       # stiffness_reuss (its bounds) and stiffness_layers (fibres that wave
                       # together), .<bc>.E3 ..., conductivity_tensor_voigt.<bc>.C33 ...
                       # beside those of the section, and the thermal expansion with the
                       # stiffness, thermal_expansion_layers.<bc>.A33 ... (theory §119)
  properties: [bulk_modulus, shear_modulus, conductivity, stiffness, conductivity_tensor,
               thermal_expansion]   # materials with expansion: alpha | [a_a, a_c] | 3 x 3
               # the other transports: electrical_conductivity, permittivity, permeability,
               # diffusivity and their tensors (<name>_tensor); worst_stress (fe, fft: the
               # largest von Mises stress over all the macroscopic stresses of unit norm, its
               # peak, q99, q95 and mean; with fields, that of each point); weak couplings:
               # swelling, poroelastic; strong couplings (fft): piezoelectric, piezomagnetic,
               # magnetoelectroelastic, magnetoelectric, thermoelectric; harmonic regimes
               # (fft): dynamic_stiffness, complex_conductivity, refractive_index,
               # wave_attenuation (the waves of the homogenized medium: densities);
               # magnetism: magnetization_curve, magnetostriction, field_stiffening (fe),
               # hysteresis, reversal_curves (fft: the magnetic domains, their loop and
               # their first-order reversal curves, homogenization.micromagnetics);
               # crack_energy (fft: the least energy of a crack through the cell in each
               # direction, homogenization.crack_energy; materials not needed for it);
               # crack_front (fft: the toughness of the planes of the cell for a crack held
               # in them, homogenization.crack_front; no materials either); crack_onset (fe,
               # mesh.plane: the load of the first crack, homogenization.crack_onset); flow
               # through the pores (fft, the voids, cubic voxels): hydraulic_permeability,
               # acoustic; hydraulic_permeability on the conforming meshes too (fe, the
               # pores meshed with the solid; auto on the meshes of the plane); plates
               # (fe, periodic: the cell of mesh.plate, or the box meshed in space, its
               # faces along z free): plate_stiffness, its A, B, D (A11 ... D66) and
               # membrane and bending moduli, and with expansion its NT, MT, alpha and
               # kappa (the strains and curvatures of the free plate per kelvin);
               # plate_shear (the same solutions, six more): F11, F12, F22 (the shear
               # stiffness of Reissner and Mindlin by the bending gradient of Lebee and
               # Sab), G13, G23 (the moduli of the homogeneous plate of the same), warping;
               # plate_sound (the densities; homogenization.sound): mass (kg/m^2),
               # critical1, critical2 (Hz), Rw and TL100 ... TL3150 (dB) of the plate as
               # a panel between two rooms, its transverse shear with it;
               # plate_strength (the yield stresses of the plasticity of the materials,
               # or homogenization.strength): N11 ... Q2, the elastic limit of each
               # resultant alone (and -N11 ... under Rankine's criterion);
               # plate_collapse (the yield stresses of the plasticity of the materials,
               # or homogenization.collapse): N11 ... M12, the limit load of each
               # resultant alone, its phases perfectly plastic (von Mises), and
               # reserve_N11 ... its ratio to the elastic limit (a loading path each);
               # with lines, yield_moment_x, yield_moment_y (the plastic moments of
               # the yield lines normal to x and to y), yield_moment_min, _max; with a
               # panel, panel_collapse (its collapse pressure by yield lines);
               # plate_buckling (homogenization.buckling): G, X, M (the lowest load
               # factor at each corner of its path) and local (the lowest local minimum
               # of the lowest band, the global buckling rising from zero at G left out;
               # under a change of temperature alone, the critical changes over it);
               # plate_panel (homogenization.panel, the shear of the plate with it):
               # buckling, buckling2... (the load factors of the panel), omega1... (its
               # angular frequencies, with the densities), deflection (per unit pressure);
               # plate_bowing (the conductivities and the expansions): N1 ... M6 (the
               # plate held flat), alpha1 ... kappa6 (the free plate) per unit difference
               # of temperature between its faces, G (its conductance across);
               # plate_conductance (the conductivities): K11 ... (along the plane, the
               # faces insulated), G, k33, R (across, the faces at given temperatures);
               # plate_permeance (mesh.plate, the holes its void phases): permeance (a
               # unit viscosity), resistance (1 / permeance), open_area, thickness;
               # plate_inertance (the same): length (the mass of the potential flow per
               # unit area over the density), conductivity, tortuosity, end_correction
  frequencies: [0.1, 10.0]   # angular frequencies of dynamic_stiffness, complex_conductivity,
                             # wave_attenuation
  applied_fields: [1.0e3, 1.0e5, 1.0e6]   # magnetization_curve: the applied mean fields
                       # (A/m: magnitudes along x, or vectors [Hx, Hy, Hz]); the tetrahedral
                       # mesh of the whole cell (finite elements), its saturating phases
                       # given a magnetization: {susceptibility, saturation, law: langevin |
                       # tanh | arctan | frohlich}; a phase with neither a permeability nor a
                       # magnetization is vacuum. Also those of magnetostriction (the strains
                       # of a free specimen in each field: strain_along_k, strain_across_k,
                       # magnetization_k) and field_stiffening (the shear modulus of the film
                       # between the plates of a rheometer: shear_modulus, shear_modulus_k,
                       # relative_k, normal_stress_k), at finite strains, the fields along
                       # one axis of the cell and the phases elastic, hyperelastic or
                       # viscoelastic (relaxed)
  specimen: rod        # of magnetostriction: rod (a long rod along the field) or film (a
                       # thin film across it)
  crack_energy:        # crack_energy (fft, periodic): the effective crack energy, the least
    {toughness: {0: 1.0, 1: 10.0}, interfaces: 0.5, angles: [0, 45, 90, 135]}
                       # energy of a crack through the cell for each normal, with its bounds
                       # (theory notes §397). toughness (energy per unit area): one value, or
                       # one per phase: a number (0: a void, as the voids of the materials),
                       # [g1, g2, g3] (the cracks normal to the axes 1, 2, 3 of the crystals of
                       # the grains) or a symmetric 3 x 3 tensor; interfaces: one value, or
                       # {phases: ..., grains: ..., 0-1: ...} (the boundaries of the grains,
                       # the interface of two phases); normals ([x, y, z]; or vectors) and
                       # angles (degrees) in the plane (xy) from its first axis; tolerance
                       # (the relative width of the bounds, 1e-3), max_iterations (10000).
                       # Results: for each normal (x, n1 for the first vector of a list, xy45)
                       # energy_x, lower_x, upper_x, mean_x (the mean toughness), area_x;
                       # energy (their mean), anisotropy (the largest over the smallest);
                       # <name>_<k>_crack_energy_periodic.csv (one row per normal, the shares
                       # of the phases and of the interfaces) and, with fields: true, the
                       # cracks (.vti: crack_x...)
  crack_front:         # crack_front (fft, periodic): the toughness of the planes of the image
    {toughness: {0: 1.0, 1: 2.0}, normals: [x, z], planes: 6, stiffness: 1.0,
     strips: [1, 2, 4], error: 0.05}
                       # for cracks that stay in them, their fronts held by the tough places
                       # (theory notes §436). toughness and interfaces as for crack_energy;
                       # normals (default x, y, z): of the planes, the cracks growing along the
                       # two other axes (backwards: true, both ways); planes (8): evenly spaced,
                       # for each normal; stiffness: of the specimens in their machine, the fall
                       # of the energy release rate over a growth of their width over the
                       # toughness (0, a dead load; 4 W / a for a double cantilever beam); arm:
                       # the thickness of their arms (default thick); step: the advance of a
                       # point of the front, in pixels (default 1/32; 0.15 with bridges).
                       # bridges (false): fronts of any shape, that go round the places too tough
                       # for them (from some 8 times the rest on) and leave them behind, bridges
                       # that hold the crack until they break (theory notes §444; a hundred times
                       # slower; no arm); then refine (1): the parts in which each voxel is cut
                       # along each axis, for tough places of less than some ten voxels, and
                       # periods (6): how many times a front crosses the image, at most, until
                       # the load stops rising (an image shorter than it is wide counts for as
                       # many copies as make it about as long). strips (three numbers or
                       # more): the specimens cut side by side in each plane, whence the
                       # toughness of a wide one and the width of one that measures it to the
                       # error (0.05) (theory notes §437). Results, for a crack normal to z that
                       # grows along x: toughness_zx, least_zx (the weakest plane), measured_zx
                       # (with a stiffness), limit_zx and width_zx (with strips),
                       # toughness_zx_back...; toughness (their mean), mean (that of the
                       # planes), anisotropy (the largest over the smallest: infinite where the
                       # planes of a direction lie in voids);
                       # <name>_<k>_crack_front_periodic.csv (one row per plane; with bridges,
                       # whether its load has stopped rising, steady, otherwise the toughness is
                       # that reached so far, and the length of the zone that they hold, zone)
                       # and ..._specimens.csv (one per width and stiffness)
  crack_onset:         # crack_onset (fe, mesh.plane: true, periodic): the load under which the
    {strength: 100.0, toughness: 8.0, stresses: {y: [0, 1, 0]}, sizes: [1, 10, 100]}
                       # first crack of the section appears, by strength and energy together
                       # (theory notes §439). It leaves the edge of a pore: a cell without any
                       # is refused. strength (a stress) and toughness (that stress times the
                       # unit of length of the domain): one value, or one per solid phase and
                       # per interface that has its own ({0: 100.0, 2: 90.0, 0-2: 20.0}: the
                       # straight ones that end at a pore are followed, with a warning if none
                       # does);
                       # stresses: the macroscopic stresses [xx, yy, xy] by name (default x and
                       # y), of which the loads are the factors; sizes ([1]): the cell so many
                       # times as large; criterion: mean (the stress over the crack, the
                       # default) | point (everywhere on it); plane: strain | stress; lines (8):
                       # those that the finite elements compute (up to three times as many if
                       # their estimates are close); turn (30): their largest angle to the
                       # normal of the tension, degrees, twice as much from the sharp corners of
                       # the pores; length: the longest crack.
                       # Results: load_y, length_y (the first size); and
                       # <name>_<k>_crack_onset_periodic.csv (one row per stress and size: the
                       # load, inf where nothing pulls on the pores, the length of the crack,
                       # where it stops, its start, its angle)
  micromagnetics:      # hysteresis (fft, periodic): the hysteresis loop of the magnetic
    {amplitude: 6.0e+6, steps: 20, length_unit: 1.0e-9}   # domains of the phases whose
                       # material has a ferromagnet (the others not magnetic), along the
                       # crystal axes of the grains: the loop from amplitude to -amplitude
                       # and back (A/m) in steps along direction ([0, 0, 1]), or fields:
                       # [...] (A/m: magnitudes along direction, or vectors); coupling (the
                       # exchange between two grains, 0 to 1; 1), demagnetizing (medium |
                       # sphere | film, three factors or 3 x 3: the shape of the specimen;
                       # medium), dipolar (true: the field of the magnetization between the
                       # voxels; false: independent particles), length_unit (the metres of a unit of length of the domain;
                       # 1), tolerance (1e-5) and max_iterations (20000) of each
                       # relaxation, initial (random | a direction; along the first field),
                       # seed, keep (the steps whose domains are written; all up to 41),
                       # stress (a uniform applied stress on magnetostrictive phases, Pa:
                       # [s11, s22, s33, s23, s31, s12] or 3 x 3), elastic ([young,
                       # poisson] of a homogeneous elasticity: the free strains of the
                       # domains interact by the stresses of their incompatibility).
                       # Results: coercivity (A/m), remanence (over the saturation),
                       # field_k, magnetization_k; with magnetostriction, magnetostriction
                       # (the strain along the field at saturation), _remanence, _k;
                       # <name>_<k>_hysteresis_periodic.csv (the loop, the six components
                       # of the strain of each step) and, with fields: true, its domains
                       # (.vti: m_x, m_y, m_z). reversal_curves: on the grid of amplitude
                       # and steps (not fields; steps^2/2 relaxations), results
                       # coercivity, remanence (of the descending branch),
                       # coercivity_peak, interaction_peak (of the FORC distribution, A/m),
                       # irreversible; the curves (<...>_reversal_curves_periodic.csv) and
                       # the distribution (..._distribution.csv: coercive_field,
                       # interaction_field, rho)
  wavelengths: [0.6]         # of refractive_index
  mean_temperature: 300.0    # thermoelectric: the absolute temperature of the law (K)
  fluid_bulk_modulus: null   # poroelastic: the fluid of the pores (undrained response)
  sound:                     # plate_sound: the units of the lengths (m, mm, um or metres),
    {length_unit: mm, modulus_unit: GPa, density_unit: 1.0, loss: 0.01, limit: 78}
                       # of the moduli (Pa ... GPa or pascals) and of the densities (kg/m^3),
                       # the loss factor (or [bending, shear]), the largest angle of the
                       # diffuse field (degrees); by default the lengths in domain.unit (mm
                       # without one), the moduli and densities in the units of
                       # materials.units, when the materials give them
  strength:                  # plate_strength: von_mises (default), tresca or rankine, and
    {criterion: von_mises, strengths: {1: 0.276}}   # the strengths of the phases (rankine:
                       # [tension, compression]); the others their plasticity's yield
  collapse:                  # plate_collapse: the strengths of the phases (von Mises; the
    {strengths: {1: 0.276}, resultants: [N11, M11]}   # others their plasticity's yield
                       # stress) and the resultants whose limits it gives (default: the
                       # six membrane forces and moments); lines: the number of the angles
                       # of the yield lines (2 or more, a loading path each; default none,
                       # 8 with a panel); panel: {size: [a, b], edges: SSSS}, the panel
                       # whose collapse pressure by Johansen's yield lines it gives
  buckling:                  # plate_buckling: the membrane forces N11, N22, N12 (a
    {forces: [-1.0, 0.0, 0.0], path: [G, X, M, G], points: 4, modes: 2}   # compression
                       # among them; per unit length), the corners of the path (G, X, Y,
                       # M), its points per segment (1 to 24) and the modes at each (1 to 12);
                       # or a change of temperature or of content (the expansions and the
                       # swellings of the phases), the plate held in its plane (its edges
                       # fixed) or flat, the forces then zero unless given:
                       # {temperature: 1.0, held: plane}; held: plane | flat | [N11, ...]
  panel:                     # plate_panel: its edges a and b, those x = 0, y = 0, x = a,
    {size: [200.0, 200.0], edges: SSSS, modes: 3}   # y = b (S simply supported, C
                       # clamped, F free; a C, or two S), the loading of its buckling
                       # (forces, by default [-1, 0, 0]; or temperature / content with
                       # held: plane, all its edges S or C) and its modes (1 to 12)
  levels:                    # method levels: the voxels along the cell of each level
    {shape: 32, depth: null}   # (one value, or one per level from the first) and the
                       # deepest level homogenized (all by default; the phase it fills
                       # then takes its own material); properties: stiffness,
                       # thermal_expansion and the tensors of the transports; the
                       # results: those of the first level, level_k_E1... of each level
                       # below it (levels.level_1_E1) and branch_i_E1... of each branch
                       # of a tree (levels.branch_0_E1); for a hierarchy of lattices
                       # of struts, buckling: true gives the compression along z at which
                       # each level buckles, the struts of the last of the material of
                       # phase 1 (levels.buckling.factor, .factor_k, .weakest), with
                       # yield_stress the yield of those struts (.yield_factor); tubes
                       # at the last level (wall_thickness): the local buckling of
                       # their walls (.shell_factor)
  fracture:                  # the paths break the voxels (fft): phase field
    {toughness: {0: 100.0}, length: 0.5, model: AT1, split: spectral}   # or AT2;
                       # irreversibility: bound | history; staggered_tol, max_staggered, acceleration
  fatigue:                   # the points along a cycle of a path (fe, fft): its fields are
    {criterion: dang_van, bending: 110.0, torsion: 80.0, path: cycle, cycle: [1, 3]}
                       # kept at each step. criterion: crossland | sines | dang_van |
                       # findley | matake, with the fatigue limits of the phase (bending
                       # and torsion, fully reversed; torsion and repeated for sines) or
                       # its coefficients (alpha, beta; k, limit), or in finite life the
                       # S-N curves of the two tests in place of the limits ({strength:
                       # 400, slope: 10, cycles: 2.0e+6, knee, after}) with the design life
                       # cycles and the lives searched (lowest, highest); phases: those
                       # judged (default: the solid ones), or criteria: {phase: {...}};
                       # cycle: its times (default: the whole path). A criterion of
                       # strain for cycles that yield: smith_watson_topper | fatemi_socie |
                       # brown_miller, with its curve {modulus, strength, exponent,
                       # ductility, ductility_exponent} (yield_stress and k; s), counting:
                       # block | rainflow, and its design life cycles. distance: a
                       # critical distance L (or {length, method: volume}): the fields
                       # averaged over balls of radius 1.54 L of the solid. Results:
                       # fatigue_utilization, fatigue_safety, fatigue_beyond (fatigue_life
                       # in finite life and for the criteria of strain, the shortest); the
                       # map <path>_<bc>_fatigue
  beremin:                   # cleavage by the local approach, on the fields of a path (fe,
    {modulus: 22.0, scale: 1550.0, volume: 1.25e-10, planes: cube, plastic: 1.0e-4}
                       # fft): the Weibull stress of the points of the plastic zone (those
                       # beyond the plastic strain) and the probability that the weakest
                       # link has failed. planes: the cleavage planes of the grains, whose
                       # normal stress drives them (left out: the principal stress); path.
                       # Curves: beremin_weibull, beremin_probability; the field
                       # <path>_<bc>_beremin
  loadings:            # named macroscopic loadings (the periodic element): components not
    tension: {stress: {"11": 100.0}}                       # given are stress-free
    mixed: {strain: {"11": 0.001, "22": 0.0}}             # prescribed strains, free rest
    heating: {strain: {"11": 0, "22": 0, "33": 0, "23": 0, "31": 0, "12": 0},
              temperature: 100.0}                       # blocked: thermal stresses
  paths:               # loading paths with the nonlinear behaviours (fe or fft)
    tension: {times: [0, 20], increments: 10, strain: {"11": [0, 0.02]}}
    release: {times: [0, 20, 21], strain: {"11": [0, 0.02, null]}}   # null: not prescribed
                       # at the end of the segment (free, or by the stress of the
                       # component); hold: the value reached, held
  nonlinear:           # options of the Newton iterations of the paths
    tolerance: 1.0e-6
    max_iterations: 25
    max_cuts: 10
    kinematics: small  # or finite
    integration: bbar  # of the paths: bbar (B-bar, F-bar) | full; default: bbar on
                       # voxels (fft), the integration of the section on a mesh (fe)
    tangent: auto      # symmetric (conjugate gradients) | full (GMRES) | auto: by the laws
                       # and, for Krylov solvers, by the asymmetry of their tangents
    scheme: newton     # newton | fixed_point: the fixed point of a reference medium, its
                       # stiffness factorized once (meshes) or inverted by FFT (voxels)
    acceleration: 5    # the depth of Anderson's acceleration of the fixed point (0: none)
    microdamage: {tolerance: 1.0e-3, passes: 200, acceleration: true}
                       # cleavage planes regularized by their microdamage: the change
                       # of the microdamage at which a step has settled (over the
                       # damage that breaks a plane), its most equilibria, and whether
                       # the alternate scheme is accelerated
    contact: {friction: 0.3}   # fe, porous samples: the walls of the pores that close
                       # press on each other, and on their images across the faces of a
                       # periodic cell (morphogen.contact); true, or friction, stiffness,
                       # tangential, depth, augmentations, tolerance, points (gauss |
                       # nodes: corners and edges that touch); finite strains
                       # unless kinematics: small; the curves get contact_area,
                       # contact_pressure, contact_penetration, contact_dissipation
    interfaces: {normal_strength: 30.0, mode_I: 0.05, friction: 0.3, viscosity: 0.02}
                       # fe: the interfaces of the phases debond (morphogen.fracture.
                       # periodic). law: bilinear (normal_strength, mode_I; shear_strength,
                       # mode_II, eta, stiffness) | exponential (strength, energy; beta,
                       # penalty) | contact (lips without adhesion; stiffness); friction
                       # of the broken lips; faces: phases | grains | pairs [[0, 1]];
                       # viscosity: the time of the regularization of the damage; slip:
                       # the elastic slip of the friction; the curves get debonded_area,
                       # interface_damage, interface_opening, interface_dissipation.
                       # A law per pair of phases: laws: {0-1: {...}, 0-2: {...}} (with
                       # faces: grains, 1-1: the boundaries of the grains of phase 1)
  integration: full    # fe, 10-node tetrahedra: full | bbar (also: reduced), the volume
                       # change of each element as its mean, for nearly incompressible
                       # phases (elastomers) and plastic flow; the paths of voxels too
  device: cpu          # FFT solvers: cpu | gpu | auto (NVIDIA GPUs, CuPy)
  solver: auto         # auto | direct | amg | cg (FE linear solver)
  tolerance: 1.0e-8
  max_iterations: null
  fields: false        # write the local fields (.vtu for FE, .vti for FFT)
visualization:         # figures and videos of the first realizations (viz/workflow.py)
  realizations: 1
  cmap: viridis        # matplotlib colormap of every view
  fps: 24
  size: [640, 480]     # pixels of the 3D views (VTK) and of the videos
  elevation: 25        # the camera of the 3D views (degrees)
  azimuth: 30
  dpi: 200             # figures
  figures:             # of: image | labels | mesh | <property|loading|path>.<bc>
    - {of: image, kind: sections, formats: [png, svg, tex]}   # or surface (phase)
    - {of: mesh, color: phase}                                # 3D view (bitmaps)
    - {of: shear_modulus.periodic, color: von_mises, magnification: null,
       part: total, section: {axis: 2, fraction: 0.5}, clim: null}
    - {of: tension.periodic, kind: curves, formats: [pdf]}   # or kind: field
  videos:              # formats: mp4 | gif | frames; mode: once | loop | bounce
    - {of: image, kind: orthoslices, mode: bounce}   # or sections (axis), surface
    - {of: mesh, kind: turntable, frames: 72}        # or sweep (axis)
    - {of: shear_modulus.periodic, wave: sine, mode: loop, repeat: 3}   # or ramp
    - {of: tension.periodic, color: p, frames: 60}   # the steps, interpolated
                       # the fields of a path: von_mises, p, displacement, stress_11...,
                       # strain_11..., plastic_strain_11...; interface_damage and
                       # interface_opening (nonlinear.interfaces); fatigue_utilization,
                       # fatigue_equivalent, fatigue_amplitude, fatigue_hydrostatic_max
                       # (homogenization.fatigue, at the end of the path)
rve:                   # turns the run into an RVE study
  method: ensemble     # or windows
  sizes: [10, 20, 40]  # cube edges (ensemble)
  realizations: [64, 16, 4]
  size: 100.0          # windows: edge of the single realization
  window_sizes: [5, 10, 20]
  shifts: 1            # windows: tilings per axis, shifted around the periodic realization
  properties: [volume_fraction, bulk_modulus.kubc, conductivity]   # measures, <prop>.<bc>,
               # quantities of the paths: <path>.<quantity>[@<time>][.<bc>], tension.S11@5,
               # tension.strength, tension.work (and .fracture_energy with a fracture);
               # named results: <property>.<result>[.<bc>], piezoelectric.e33,
               # dynamic_stiffness.shear_loss_1, wave_attenuation.s_attenuation_1,
               # worst_stress.q95, poroelastic.biot_coefficient,
               # hydraulic_permeability.mean, acoustic.tortuosity, plate_stiffness.A11
               # (plate_stiffness.bending_E1, .swelling_kappa1 ...: the windows of a
               # plate of mesh.plate by their areas);
               # stiffness (or stiffness.<bc>): the mean C and S = C^-1 per size, and
               # conductivity_tensor; windows: volume_fraction and these tensors (by FFT)
  relative_errors: [0.01, 0.05]
  n_realizations: [1, 10]
  gamma: null          # impose the exponent (e.g. 0.6667 for Poisson fibres): that of the
                       # cubes of the sizes, also for sections and meshes of the plane (2/3
                       # of that of their areas); that of the areas for plates
  min_volume: null     # range of volumes used in the fit
  max_volume: null
  bootstrap: 1000      # replicates for the confidence intervals (0: none)
  weights: none        # none | n: weight the sizes by (n - 1) / 2 in the fit
threads: null
```

Without a `voxels` section, the volume fraction is measured on the conforming mesh.
Crystals are turned by the orientations of the grains of tessellations
(`crystal_orientations: true`), on conforming meshes (grain by grain) and on voxels.
`morphogen template` lists the example configurations shipped with the package.

Topology optimizations have their own configuration files (`morphogen optimize`):

```yaml
optimization:
  objective: poisson_ratio   # bulk_modulus | shear_modulus | poisson_ratio | conductivity |
                             # target | target_conductivity
  volume_fraction: 0.35      # required, but for a design of units or from a start
  grid: [64, 64, 1]          # required: voxels (nz = 1: planar, prismatic cell)
  cell_size: 1.0             # edge of the cell along x (from a start: its box)
  start: null                # a morphology (.json of a realization): the initial densities
  design: voxels             # voxels | units: those of start (its particles, fibres,
                             # struts or grains), each kept or removed whole, on a grid of
                             # its box in space | intensity: the retention field of a
                             # thinning of the units of model, for its realizations
  model: null                # intensity: the random model of units (a mapping with a type)
  realizations: 4            # intensity: the realizations of the model that train it
  controls: null             # intensity: nodes of the field along each axis (null: one
                             # every median diameter of the units)
  validation: 8              # intensity: realizations it never saw, checked at the end
  risk: mean                 # intensity: mean | cvar: the mean of the worst alpha of the
  alpha: 0.5                 # realizations that train it (their conditional value at risk)
  refresh: 0                 # intensity: a new batch of realizations every refresh
                             # iterations (0: the same ones throughout)
  supersampling: 4           # units: samples per voxel edge of their coverage
  motion: false              # units: they move too (particles, fibres whole; grains by
                             # their germs)
  size_limit: null           # moving grains: the factor by which the volume of each may
                             # grow or shrink (null: free)
  weights: false             # grains: their Laguerre weights vary too
  weight_limit: 1.0          # weighing grains: the largest change, times D^2 (D: the mean
                             # spacing of the germs)
  travel: null               # moving units: the largest translation (a quarter of the box)
  step: 0.5                  # moving units: voxels an iteration at most
  hard_core: null            # moving particles: their closest centres over the sum of radii
  turn: false                # units: they turn too about their centres (fibres, struts)
  turn_limit: 90             # turning units: the largest rotation about each axis, degrees
  material: {young: 1.0, poisson: 0.3, conductivity: 1.0}
  method: mma                # oc | mma | beso | hca | tobs (oc, beso, hca: monotone
                             # objectives; units: mma | tobs, presences 0 or 1)
  penalty: 3.0               # SIMP exponent
  filter_radius: 3.0         # voxels
  projection: 8.0            # final Heaviside sharpness (0: none)
  symmetry: cubic            # none | orthotropic | cubic (square in 2D)
  stiffness_floor: 0.001     # SIMP stiffness of void voxels
  min_stiffness: 0.05        # poisson_ratio: mean normal stiffness / E
  outline_tolerance: 0.0     # mma: voxels by which the process may move the outline of the
                             # cell; the worst of the thinner, drawn and thicker cells
  iterations: 300
  tolerance: 0.01            # largest change of the design variables (tobs: 0.001, the
                             # change of the objective over two windows)
  move: 0.2
  target: null               # target: a 6 x 6 stiffness (NaN entries ignored);
                             # target_conductivity: [k_x, k_y(, k_z)] or the tensor
  target_error: absolute     # absolute (least squares, small targets weigh little) |
                             # relative (each entry against its target)
  max_conductivity: null     # target_conductivity: the largest conductivities along the
                             # axes, constraints ([null, 0.01, 0.01]: insulated across)
  evolution_rate: 0.02       # beso
  flip_limit: 0.02           # tobs: the largest fraction of the voxels (units) that flip
                             # an iteration
  relaxation: 0.02           # tobs: the fraction of its value by which a constraint moves
                             # toward its bound an iteration (the volume down from the start)
  window: 5                  # tobs: the objective settles over twice as many iterations
  initial: centered_void     # centered_void | random | uniform
seed: 1
outputs:
  directory: out/cell
  name: cell
  image: [vti]               # thresholded design
  density: [vti]             # densities
  geometry: [json]           # LatticeField
  check_refinement: 2        # constants of the design on a grid twice as fine (0: none)
```

The cells of the plane designed for their fracture ([design.md](design.md#cells-designed-for-their-fracture))
are run by `morphogen optimize` too, from a section `fracture_design`:

```yaml
fracture_design:
  grid: [48, 48]             # required: pixels of the cell along x and y
  width: 1.0                 # of the cell (pixels of side width / nx)
  objective: work            # work | peak | modulus
  direction: random          # an angle in degrees, or random (one per realization)
  volume_fraction: 0.35
  solid: {young: 210, poisson: 0.3, toughness: 8.0e-4, strength: 0.32, length: 0.05,
          plane: strain}     # the phase-field cohesive zone model
  disorder: {correlation_length: 0.15, strength_cov: 0.25, toughness_cov: 0.25,
             cross_correlation: 0.75}   # false: a deterministic solid
  batch: 4                   # realizations per iteration
  alpha: 0.5                 # the CVaR: the mean of the weakest half
  iterations: 300
  move: 0.012                # largest step of a variable per iteration
  filter_radius: 2.5         # pixels
  gray: 0.04                 # penalty of the grey densities
  beta_start: 1.0            # sharpness of the projection, times beta_factor up to beta_max
  path: {strain: 0.02, steps: 20, sweeps: 2}
  local_volume: [6, 0.15]    # optional: every disk of 6 pixels at least 15 % solid
  initial: squashed_honeycomb   # optional: a warm start from a canonical motif
  certify: {realizations: 8, steps: 40, sweeps: 3}   # the rose of the design, 12 directions
  motifs: true               # its descriptors and nearest canonical motif
  checkpoint: true           # the state beside the results: a run started again goes on
seed: 1
jobs: 4                      # processes for the realizations of a batch
outputs:
  directory: out/fracture
  name: cell
  image: [vti]               # the black-and-white design
  density: [npy]             # the densities
```

Results: `fracture_design.json` (settings, summary, certification and motifs),
`history.csv` and `rose.csv`.

The parts designed for the conduction of heat
([design.md](design.md#parts-designed-for-the-conduction-of-heat)) are run by `morphogen optimize`
from a section `heat_design`:

```yaml
heat_design:
  size: [200, 200, 1]        # a box and its elements (nz = 1: a planar part), or
  grid: [80, 80, 1]
  # part: bracket.step       # a CAD file, or {box: ..., holes: [...]} as in morphogen structure
  # mesh: 2.0                # the size of its tetrahedra (and unit, file_unit)
  conductivity: 1.0          # of the material
  void: 1.0e-3               # the conductivity of the void over it
  volume_fraction: 0.275     # required
  conditions:                # required: those of a section structure.thermal, steady, their
    - {type: source, value: 5.0e-4}      # sinks all at one temperature
    - {type: temperature, value: 0, plane: {x: min}, box: [[0, 90, 0], [0, 110, 1]]}
  cell: graded               # solid | uniform | graded | aligned | walls
  family:                    # of uniform (with its density), graded and aligned cells, one of
    design: {grid: [48, 48, 1], volume_fraction: 0.5, objective: conductivity}   # a cell to
                             # optimize (a section optimization), model (of the registry),
                             # start (a realization, .json) or law (a DensityLaw saved)
    refinement: 2            # of a design; voxels: 64 for a model or a start
    width: 2.0               # of the skeleton kept, in voxels (skeleton: false: none)
    frame: {width: 1, kind: faces}   # optional: faces | edges, held in every cell
    samples: 9               # densities homogenized for its law
  # widths: [0.05, 1.0]      # of walls: the least and the largest, fractions of the cell
  layout: true               # may an element be void? (always for solid and uniform)
  filter_radius: 7.5         # a length of the part (3 elements by default)
  iterations: 300
  bound: {tolerance: 2.0e-3, iterations: 100}   # true by default; false: none
  resolve: {cell_size: 5.0, voxels: 16}   # or a list: the cells drawn, and the part solved;
                             # binary: true makes every voxel solid or void
outputs:
  directory: out/heat_sink
  name: plate
  image: [vti]               # density, grading or widths, flux and temperature
  drawing: [vti]             # the cells drawn
```

Results: `heat_design.json` (settings, compliance, bound, largest rise of temperature, the
drawings solved, the law of the cells), `history.csv` and the images; `<name>.vtu` for a part of
a CAD file, whose cells cannot be drawn. The `optimization` of a cell takes no voxels held: they are
in the Python interface (`held_solid`, `held_void` of `CellOptimization`).

The parts designed for their stiffness
([design.md](design.md#topology-optimization-of-solid-parts)) are run by `morphogen optimize` from a
section `solid_part_design`:

```yaml
solid_part_design:
  size: [60, 36, 10]         # a box and its voxels; origin: its lowest corner
  grid: [50, 30, 8]
  young: 68900
  poisson: 0.33
  density: 2.7e-9            # for a mass, a frequency or gravity
  zones:                     # solid or void: box, sphere, cylinder (with inner, from, to, round), beyond
                             # (point, normal), file or outside (a CAD file); the last one wins
    - {type: solid, name: boss, cylinder: {center: [6, 18, 0], axis: z, radius: 6}}
    - {type: void, name: bolt, cylinder: {center: [6, 18, 0], axis: z, radius: 3}}
  conditions:                # required: fixed, force, traction, pressure, gravity, mass, on a plane,
    - {type: fixed, names: [bolt]}       # a box, a sphere, a normal or the names of zones
    - {type: mass, plane: {x: max}, value: 2.0e-4, at: [70, 18, 5]}
  cases:                     # optional: the loads that do not act together, by name
    push: [{type: force, plane: {x: max}, value: [0, 0, -50]}]
  objective: mass            # compliance (default), frequency or mass
  limits: {frequency: 300, compliance: {push: 5}}      # at least one: mass, volume_fraction,
                             # frequency, compliance and stress (a value, or one for each case)
  # apart: 1.0               # the stresses are not limited closer than this to what is held
  # weights: {push: 1}       # of the cases in the objective compliance
  symmetry: y                # the design the same on both sides of the middle plane
  filter_radius: 3.0         # a length (2 voxels by default)
  iterations: 200            # and penalty, projection, modes, move, tolerance
  bound: {tolerance: 1.0e-2, iterations: 80}    # or true; none by default: it takes about as
                             # long as the design
  body: {size: 2.5}          # the smooth body meshed and solved again (true by default), by elements
                             # of this size at most (2 voxels by default, 1 without MMG); its order,
                             # its mesher (mmg or stuffing); passes: with limits on the stresses, how
                             # many times the design is taken again with those of the last body, until
                             # one bears its loads (2 by default, 0 with a shaping); shaping: true, the
                             # CAD body corrected until its stresses keep their limits on two meshes,
                             # or its options {trim: 0.15, least: 0.5, rounds: 6, margin: 0.02};
                             # buckling: true, by how much the loads can grow before it buckles
  # finer: {times: 2, reach: 2, iterations: 80}      # designed again on voxels times smaller, within
                             # reach (in the first voxels) of the first design; tolerance, move and
                             # filter_radius too. Without a bound nor an architecture
  # architecture:            # voxels of oriented walls first, then the walls drawn
  #   {kind: walls, cell: 4.0, thickness: 0.8}   # or struts; the distance between the walls and
                             # their least thickness; gap; refine: voxels so many times smaller;
                             # polish: iterations on them (40), with a filter of 1.5 thicknesses;
                             # iterations and filter_radius of the first design, else those above.
                             # The body is then left out, unless it is asked for
  # cells:                   # voxels filled with the cells of a family, each of its own density: model
  #   {model: {type: tpms, surface: gyroid, variant: sheet, volume_fraction: 0.3}, voxels: 32}
                             # (or design, start, law, seed, refinement, phase, width, skeleton and
                             # frame, as the family of a heat_design); samples of its law (9);
                             # layout: false, no voxel void but by a zone; finish: iterations once the
                             # layout is fixed (50). Without limits on the stresses nor a body
  # resolve: {cell_size: 4.0, voxels: 16}      # or a list: the cells drawn at a size and solved
outputs:
  directory: out/bracket
  name: bracket
  # drawing: [vti, stl]      # the cells of each resolve, as an image or as their surface
  image: [vti]               # layout, density, zones and stress (that of von Mises over the one
                             # allowed); architecture_density and architecture_share
  body: [stl, step]          # or {formats: [stl, step], unit: meter}: the smooth body, its surface, or
                             # a CAD solid with true bores (with gmsh; of plane triangles without it,
                             # and a warning). unit: that of the lengths of the section (millimeter by
                             # default; micron, centimeter, meter, inch or foot), for the STEP file,
                             # in millimetres; the STL file has the numbers of the section
```

A section `bracket` stands for the part of a problem of NASA's challenge
([interop.md](interop.md)): `problem` (its file), `voxel`, and optionally `margin`, `lower`,
`upper`, `depth`, `wall` and `loads` ([bolted parts](design.md#parts-held-and-loaded-by-bolts)).
`limits: {stress: allowed}` then stands for the yield stress of the problem over its safety factor.

Results: `solid_part_design.json` (settings, mass, compliances, frequencies, bound, the body solved
again, the rounds of its `shaping`), `history.csv`, the images, `<name>.stl` or `.step`, and
`<name>_body.vtu` with the displacements, the stresses and the modes.

Laser-architectured sheets have their own configuration files (`morphogen laser`,
[laser.md](laser.md)): a `laser_sheet` section (the material, a preset or a mapping
`preset` + changes; the `treatment` and its `alloying`; the `configuration`, single or
symmetric; the `layers`; the `laser` beams `beam` and `bottom` and the `pause` between
tracks; the `specimen`; the `element` size; the `pattern`, its `kind` and parameters;
`compare`, named reference patterns; `loading`, options of the tensile test), an
optional `optimization` (`method`, `evaluations`, `objective`, `parameters` as dotted
names with bounds, `constraints` on measures, `target`, `check_element`), `seed` and
`outputs` (`directory`, `figures`, `fields`, `gcode`, `resolution`); `loading` may be
`{kind: bending, span, deflection}` on a strip, and `directions` a list of angles. The
template `laser_corrugated` is the reference case of the thesis with its optimization,
`laser_bending` a strip hardened on one face in three-point bending.

Structures from CAD files have their own configuration files too (`morphogen structure`,
[structures.md](structures.md)): a `structure` section (the `part`, a CAD file or a simple
part `{box: ..., holes: [...]}` written as STEP; its `unit` and `file_unit`, the `angle`
of the faces of a mesh; the `mesh`: `size`, `order`, `min_size`, `curvature`,
`optimize`; the `material` of every solid, or `materials` by solid: an `architecture`
(`model`, `volume_fraction`, `solid` or `materials`, `units`, `cell_size`, `voxels`,
`method`, `mesh_size`, `seed`, `tolerance`, `thermal`, `capacity`), a `polycrystal`
(`crystal`, `orientations`, `weights`, `aspect`, `axis`), a `stiffness` or a material, with its `density`, its `expansion`, `conductivity` and `capacity` and the
`rotation` of its axes; the `conditions`, each a `type` (`fixed`, `displacement`,
`pressure`, `traction`, `force`, `gravity`, `centrifugal`) with its `value`, its `components`, its
`name` and its selection: `faces`, `names`, `plane`, `box`, `sphere`, `normal` and
`angle`, `line`, or `point`; `thermal`, the heat conducted in the part before its
analysis (`conditions`, each a `type`: `temperature`, `flux`, `heat`, `convection` with
its `ambient`, `source`, their values numbers or tables `[[t, value], ...]`; `transient`:
`duration`, `steps`, `theta`, `initial`, `save`; the `reference` temperature free of
stress; `stresses`); the `grains` of a polycrystal (`size`, a number or `{surface, core,
depth}`, `seed`, `hard_core`, `neighbours`, `measure`, `largest`, `count`, `resolved`); the
`solver` (`method`: `auto`, `direct`, `amg`, `cg` or `feti`; `tolerance`; with `feti`, the
`subdomains`, `directions`, `threshold`, `groups`, `iterations`); `local` (`points`,
`candidates`, `strength`, or `false`); `fill` (`model`, `shell`, `resolution`,
`formats`); `integration`) and `outputs` (`directory`, `name`, `fields`: `vtu`, `xdmf`;
`solvers`: `abaqus`, `calculix`, `code_aster`; `run`: `calculix`, the analysis solved by
CalculiX too). The template `structure_gyroid_beam` is
a cantilever beam made of a gyroid sheet, `structure_polycrystal` a turning plate and its
grains.

Lattice structures of struts have theirs (`morphogen lattice`, [lattices.md](lattices.md)):
a `lattice` section (the `cells` along x, y, z, the `cell_size`, the `families` of each
cell, names or mappings `{cell, reinforcement, axis, curvature}`, a `radius` per family,
the `origin`, the `gradients` of the radii, sizes and materials, the cells to `remove`,
`random` radii `{low, high}` or `{cv}`, nodes `perturb`ed by `{sigma}`, a `map`
`{cylindrical | surface | coordinates: ...}` and a `trim` `{shape, ...}`), the `material`
and `units`, an `analysis` (the `conditions`, each a `type` — `fixed`, `pinned`,
`displacement`, `force`, `moment`, `gravity` — with `where` and its `value`,
`components` or `per_node`; the `joints`, `penalized`, `rigid` or `none`, their `rule`,
`factor` and `fraction`; the `shear`; the `solver`, `direct`, `cg` or `decomposition`,
and its `surrogate` `{lower, upper, samples, sampling, interpolation, tolerance,
scale}`), an optional `optimization` (`parameterization`: `global`, `family`, `cell`,
`graded` with `axes` and `degree`; `objective`: `compliance`, `displacement` with
`where`, `component` and `sense`, `mechanism` with `output` and `output_component`;
`density`, `bounds`, `method`, `maxiter`, `tol`, `move`), `homogenization` (the
stiffness of the periodic cell) and `outputs` (`directory`, `vtu`, `structure`,
`beams_3mf`, `figures`). The template `lattice_beam` is a beam of hybrid cells in
three-point bending, its radii optimized cell by cell.

Behaviours learned from data have theirs too (`morphogen learn`,
[behaviours.md](behaviours.md#reduced-and-learned-models)): a `learning` section, or the
file itself, with the `material` of a material point, or a voxel image (`sample`, the
`materials` of its phases and the condition `bc`, periodic by default); the `kinematics`;
the `data`, the options of the random paths (`paths`, `segments`, `increments`,
`amplitude`, `volumetric`, `kind`, `components`, `free`, `rate`, `seed`) and the
fractions of the paths held out of the training: `validation` (0.25: the paths of its
early stopping), `test` (0: paths that neither the training nor its early stopping see,
for unbiased errors) and `calibration` (0: the paths of the conformal band); the `model`
(`kind`, `hidden`, `rate`, `internal`, `strain`, `seed`); the `training` (`epochs`,
`batch`, `learning_rate`, `final`, `patience`, `clip`, `rotate`, `seed`); `trust`, the
`level` of the conformal band (0.9: at least 9 calibration paths for a finite band); named
`paths` that the learned law runs at a material point against the reference; `output`
(the model, `.npz`) and `save_data` (the data). The fractions, of a sum below 1, round to
whole paths (one at least for each fraction above zero) and leave at least one path to
the training:

```yaml
learning:
  material: {young: 200000, poisson: 0.3, plasticity: {yield: 200, hardening: 10000}}
  data: {paths: 160, validation: 0.15, test: 0.15, calibration: 0.2}
  training: {epochs: 200, rotate: true}
  trust: {level: 0.9}
  output: steel.npz
```

## Command line

| Command | Purpose |
|---|---|
| `morphogen run CONFIG [-o DIR] [--seed S] [--task-id I\|auto --n-tasks N] [-j J] [--threads T] [--resume] [--mpi]` | batch or RVE study, in J processes, one task of a split run, or one task per MPI rank |
| `morphogen merge DIR [--no-report]` | gather the records of the tasks of a split run into its results and report |
| `morphogen status DIR [--json]` | realizations done and missing in a run directory |
| `morphogen submit CONFIG --scheduler slurm\|pbs\|torque\|sge\|oar\|lsf --tasks N [-j J] [--threads T] [--time T] [--memory M] [--queue Q] [--account A] [--setup LINE...] [--launcher L] [--submit]` | job array and merging job scripts for a cluster, submitted with `--submit` (the merging job waits for the array); for a part (a section `structure`), one MPI job of N ranks started by L (`mpirun -n {ranks}`) |
| `morphogen fit RESULTS... [--property P] [--group-by C] [--volume-column C] [--eps E...] [--n N...] [--gamma G] [--bootstrap B] [--weights n] [-o DIR]` | statistical RVE analysis of CSV tables (morphoGen results directories, or external FE/FFT results) |
| `morphogen homogenize SAMPLE --material P=... [--units U] [--material-library FILE] [--bc ...] [--property ...] [--size H --order O --min-feature F] [--voxels N] [--device cpu\|gpu\|auto] [--fields DIR] [--save-mesh FILE] [--json]` | apparent properties of a geometry (`.json`: meshed, by default a light mesh of the shortest edge of its domain over 10, or voxelized with `--voxels` for the FFT solver), a tetrahedral mesh (`.vtu`, `.mesh`: FE) or an image (FFT, on the CPU or an NVIDIA GPU); the materials of the library by their names (`P=epoxy`, `P=epoxy,young:3.0`, their values in `--units`); crystals as `P=cubic:C11/C12/C44` or `hexagonal:...`; a stiffness printed with its compliance S = C^-1, their notation and its engineering constants (in the JSON: `tensor`, `compliance`, `notation`) |
| `morphogen homogenize ... [--path [NAME:]PATH ...] [--paths FILE] [--finite] [--contact [MU]] [--interfaces KEY:VALUE,...] [--curves DIR]` | loading paths followed with the nonlinear behaviours of the materials (their curves as `.csv`); in finite strains; with the contact of the walls of the pores of a mesh (friction `MU`); with the interfaces of the phases of a mesh that debond (`normal_strength:30,mode_I:0.05,friction:0.3,viscosity:0.02`; `law:exponential,strength:..,energy:..`; `law:contact`; `faces:phases\|grains\|0-1+0-2`) |
| `morphogen analyze IMAGE [--array A] [--measure M...] [--json]` | measurements on an image file |
| `morphogen analyze GEOMETRY.json [--measure exact_...] [--seed S] [--json]` | the measures of the implicit geometry of a realization (exact_fraction, exact_surface, exact_chords, exact_minkowski, exact_grains), beside the theory of its model (`theory_*`) |
| `morphogen texture MAP [--threshold T] [--min-size N] [--axes map\|file] [--setting 1\|2\|3\|4] [--poles HKL...] [--direction x\|y\|z\|a,b,c] [--halfwidth H] [-o DIR] [--format png\|svg\|pdf] [--convert FILE [--clean]] [--json]` | the grains and the texture of an orientation map (`.ang`, `.ctf`): their numbers phase by phase; the tables of the grains and of their boundaries, the map in the colours of its orientations, the pole figures, the inverse pole figure and the disorientations (`-o`); the map written in the other format, as it is or cleaned |
| `morphogen texture FIELDS [--lattice cubic\|hexagonal] [--poles HKL...] [--direction D] [--halfwidth H] [-o DIR] [--json]` | the texture of the lattices of the fields of a loading path (`.vti`, `.vtu`: crystals in finite strains, or turned by their twins): the largest densities of its pole figures and of its inverse pole figure, and their figures |
| `morphogen compress SAMPLE --material P=... --strain E [--axis 0\|1\|2] [--friction MU] [--no-self-contact] [--points gauss\|nodes] [--steps N] [--small] [--size H --order O] [--curve F] [--fields F] [-o F] [--json]` | compression of a sample (a geometry, meshed, or a tetrahedral mesh; its solid phases) between two rigid platens, with contact and friction on the platens and of its walls on themselves: nominal stress against strain, areas in contact |
| `morphogen indent SAMPLE --material P=... --depth D [--indenter sphere\|cone] [--radius R] [--half-angle A] [--point U V] [--unload] [--base fixed\|smooth] [--poisson NU] [--steps N] [--small] [--curve F] [--fields F] [-o F] [--json]` | indentation of the upper face of a sample by a rigid sphere or cone: force against depth, area of the contact, the reduced modulus read (Hertz, Sneddon, the layer on its base, the slope of the unloading) |
| `morphogen bands SAMPLE --material P=... [--waves elastic\|plane\|acoustic\|shear\|tm\|te\|electromagnetic] [--plate [--forces N11 N22 N12] [--temperature DT --held plane\|flat]] [--load PATH [--at T ...]] [--path G X M G] [--bands N] [--points N] [--order O] [--coarsen N] [-o bands.csv] [--figure F] [--json]` | band structure of the Bloch waves of a periodic cell (an image or a tetrahedral mesh): elastic waves, the scalar waves of sonic and planar photonic crystals, or light in a three-dimensional crystal (plane waves on the voxels of an image, `--coarsen` times coarser with averaged interfaces); the band gaps along the path; with `--plate` the guided waves of the cell of a plate, prestressed by membrane forces or held and heated (its flexural waves softening toward its buckling); with `--load` the waves of the cell at states of a loading path in finite strains, their gaps, the first instability |
| `morphogen row SAMPLE [SAMPLE ...] --material P=... [--count N] (--frequencies W ... \| --range LOW HIGH N) [--wave P\|S\|X Y Z] [--axis x\|y\|z] [--free yz] [--shaken [--held] [--decibels DB] [--load PATH [--at T]]] [--loss P=ETA ...] [--live P:SIDE ... --ground P:SIDE ... [--shunt R=.. L=.. C=.. RL=.. [series]] [--dielectric-loss P=TAN ...]] [--order O] [-o row.csv] [--figure F] [--json]` | a wave through a finite number of cells, the same or graded: the shares of its power reflected, transmitted and dissipated in each cell; with `--shaken` the transmissibility, in decibels, of the row whose first face moves, its cells at a state of a loading path in finite strains with `--load`; with `--live` and `--ground`, the electrodes of piezoelectric patches (`1:+z`: the upper side of the phase 1), the power harvested by the resistance of their circuit |
| `morphogen dynamic-density SAMPLE --material P=... [--matrix P ...] [--modes N] [--frequencies W ... \| --range LOW HIGH N] [--loss P=ETA ...] [--order O] [--axis x\|y\|z] [-o density.csv] [--figure F] [--json]` | the dynamic density of a cell with soft resonators in a stiff matrix: the resonances with the mass that each moves, the band gaps where the density is negative along each axis |
| `morphogen percolation CONFIG [--parameter P] [--lower L] [--upper U] [--phase N] [--axis x\|y\|z\|any\|all] [--connectivity 4\|6\|8\|18\|26] [--periodic\|--no-periodic] [--method labels\|fire] [--directions axes\|lattice\|N] [--sizes L1,L2,...] [--nu NU] [--fit-nu] [--rigidity] [--cut C] [--exponent thermal\|elastic] [--threshold P] [--threshold-stderr S] [--fractions F1,F2,...] [--contrast C] [--device cpu\|gpu\|auto] [--solver fft\|fe] [--realizations N] [--tol T] [--seed S] [--json]` | percolation threshold of the model of a configuration (its domain and voxel grid) against a parameter, by default the volume fraction: the threshold, its bracket and the probabilities tried (a 2-D configuration, one voxel along z: along x or y, through 4 or 8 neighbours); with `--directions`, its anisotropy: the thresholds across the cores of the box along the axes, the axes and diagonals of the lattice or N directions sampled, their paired deviations and ratio, the threshold tensor; with `--sizes`, the thresholds of cubes of these sizes at its voxel size extrapolated to p_c + a L^(-1/nu); with `--rigidity`, those of its elastic moduli by the solver of the voxels (where half the realizations bear a uniaxial strain above `--cut`, 1e-8 of the phase's modulus, the others void), extrapolated alike, with the solutions counted; with `--exponent`, the critical exponent of the conductivity (t) or of the elastic moduli (f) by the solver of the voxels: the means of the realizations of the `--sizes` at the threshold (given, or extrapolated first: through 26 neighbours wrapping around the box for t, by the moduli as with `--rigidity` for f) fitted to L^(-t/nu), the error of the threshold propagated, a sweep over `--fractions`, the other phases at `--contrast` (1e-8); `--solver fe`: the voxels assembled and factorized instead of the FFT solver (on the CPU; a few iterations near the rigidity threshold, void around) |
| `morphogen homogenize ... [--cells whole\|box] [--loading [NAME:]COMPONENTS ...]` | whole periodic grains; macroscopic loadings such as `tension: S11=100`, `E11=0.001 S22=0 dT=10` (strain `E`, stress `S`, gradient `G`, flux `Q`; components not given are free) |
| `morphogen frame-stiffness FILE [--seed S] [--realization R] [--beams euler-bernoulli\|timoshenko] [--shear-coefficient K] [--rigid-joints C] [--young E] [--poisson NU] [--softening axial\|bending\|modulus\|area ...] [--axis x\|y\|z] [--replicas N] [--cv CV ...] [--distribution normal\|lognormal\|bimodal] [--replica-seed S] [--table CSV] [--figure FILE] [--json]` | the stiffness of the frame of beams of a realization of `delaunay_network`, `open_foam` or `random_lattice` (a configuration, realized as the realization R of its batch run, or a geometry `.json`; its framework kept in its metadata): Euler–Bernoulli or Timoshenko beams (Cowper's coefficient, or K), rigid over C radii at the joints, fibres of modulus E and Poisson's ratio NU; the Voigt stiffness (per unit area for a planar network) and its compliance S = C^-1 with their notation (JSON: `stiffness`, `compliance`, `notation`), its engineering constants, along each axis the Young's modulus, Poisson's ratio, ratio to the affine estimate, energy split (stretching, bending, torsion, shear) and non-affinity of a uniaxial stress, their means (the summary of the models), and Ban et al.'s softening coefficients s and v of the modes given along an axis; with `--replicas`, N replicas per CV of the stiffness of the beams of each mode (the law of `--distribution`, seed S) against them: the plain and corrected means of E/E0 with their standard errors, 1 - s CV^2, the scatter against v CV^2 (`--table`: CSV; `--figure`: the means against CV and the scatter against v CV^2) |
| `morphogen amitex export SAMPLE --material P=...\|--materials FILE [--voxels N] [--loading ...] [--path ...] [--stiffness] [--fields] [--tol T] [--elastic-only] [--name NAME] [-o DIR]` | AMITEX_FFTP runs of an image (or of a geometry with `--voxels`): the six unit strains of the stiffness by default, named loadings and paths; the files and `<name>_run.sh` in DIR |
| `morphogen code-aster export SAMPLE --material P=...\|--materials FILE [--size H] [--order 1\|2] [--periodic] [--physics elastic thermal] [--conditions periodic\|kinematic] [--format aster\|med] [--fields] [--name NAME] [-o DIR]` | the study of Code_Aster of the apparent properties of a conforming mesh (a geometry meshed with `--size`, or a mesh `.vtu`, `.mesh`): the mesh and its groups, the command file of the six unit strains and three unit gradients, the export file of `run_aster`, in DIR |
| `morphogen code-aster read DIR [--name NAME] [--json] [-o CSV]` | the results of a study: the mean stress or flux of each loading, the apparent stiffness and its compliance (JSON: `stiffness`, `compliance`, `notation`), the conductivity and the moduli (a row appended to a CSV table: `C11` ... `C66`, `S11` ... `S66`) |
| `morphogen code-aster run DIR [--name NAME] [--json] [-o CSV]` | the study run by Code_Aster (`run_aster` on the path, or the program that `MORPHOGEN_RUN_ASTER` names; its output in `<name>.log`), then its results as `read` gives them; a job that fails stops with its diagnostic |
| `morphogen opensg export SAMPLE --material P=...\|--materials FILE [--size H] [--order 1\|2] [--periodic] [--model solid\|plate\|beam] [--refined] [--axis 0\|1\|2] [--aperiodic] [--name NAME] [-o DIR]` | the structure genome of OpenSG (YAML) of a mesh of tetrahedra or of triangles of the plane (a geometry meshed with `--size`, or a mesh `.vtu`, `.mesh`) and the materials of its phases: the law of a solid, a plate normal to z (to y in the plane) or a beam along `--axis` (across the plane); `--refined`: Reissner-Mindlin, Timoshenko ([interop](interop.md#opensg)) |
| `morphogen opensg run SG.yaml [--timeout S] [--json]` | the structure genome run by OpenSG (`opensg` on the path, or the program that `MORPHOGEN_OPENSG` names; its output in `<sg>.log`), then its results as `read` gives them |
| `morphogen opensg read SG.out\|SG.yaml [--json]` | the results of a run of OpenSG: the law (its stiffness), the conductivity, the mass matrix, the expansion, the thermal resultants and strains, the engineering constants and the mass properties (JSON: `stiffness`, `compliance`, ...) |
| `morphogen openfoam export SAMPLE [--kind flow\|diffusion] [--phases P...] [--axis 0\|1\|2] [--lateral symmetryPlane\|cyclic] [--viscosity NU] [--pressure-drop DP] [--diffusivity D] [--difference DT] [--iterations N] [--all-cells] [--dual auto\|yes\|no] [--velocity U] [--convection linear\|linearUpwind] [--voxels N\|--size H] [--periodic] [-o DIR]` | the case of OpenFOAM of an image, a geometry (voxelized, or meshed) or a tetrahedral mesh: its polyMesh, the flow through the pores (`simpleFoam`; through tetrahedra on their polyhedral dual, `--dual`; periodic along the axis at the filtration velocity `--velocity`, `meanVelocityForce`) or the diffusion through the phases (`laplacianFoam`), `Allrun` |
| `morphogen openfoam read DIR [--json] [-o CSV]` | the results of a case run by OpenFOAM: the flow rate, the mean velocity and Darcy's permeability, or the effective diffusivity and its ratio to that of the phase; the verdict of `checkMesh` |
| `morphogen openfoam forchheimer SAMPLE [--reynolds RE...] [--fit-from RE] [--viscosity NU] [--phases P...] [--axis 0\|1\|2] [--lateral symmetryPlane\|cyclic] [--convection linear\|linearUpwind] [--iterations N] [--voxels N\|--size H] [--periodic] [-o DIR] [--json]` | Forchheimer's law of the pores of a periodic sample, by OpenFOAM: a creeping flow (Darcy's permeability `k`) and periodic flows at the Reynolds numbers `U √k / ν` (default 0.1 0.3 1 3 10), run, read and fitted: `k_F`, `β` and `c_F = β √k` from `--fit-from` (default 1), the weak inertia `k / k_app − 1 = A Re²` below, the exponents from flow to flow; the flows that do not converge left out; `forchheimer.json` and `forchheimer.csv` |
| `morphogen openfoam run DIR [--json] [-o CSV]` | the case run by OpenFOAM (`Allrun`, with its solvers on the path, or after the file that `MORPHOGEN_OPENFOAM` names, its `etc/bashrc`), then its results as `read` gives them; a program that fails stops with the end of its log |
| `morphogen cad install fusion\|rhino [--target DIR] [--python PYTHON]` | the add-in of Autodesk Fusion (its folder `MorphoGen`, in Fusion's folder of add-ins by default) or the script of Rhino 8 (`morphogen_rhino.py`, in `Documents/morphoGen/rhino`), with the bridge and the Python of morphoGen they run (`settings.json`): a body of the program filled with a TPMS, a strut lattice or a spinodoid inside a shell ([Rhino, Grasshopper and Autodesk Fusion](interop.md#rhino-grasshopper-and-autodesk-fusion)) |
| `morphogen structure CONFIG [-o DIR] [--mpi] [--threads T] [--json]` | the static analysis of a part read from its CAD file with the homogenized behaviour of an architecture: its displacements, stresses, reactions and compliance, its natural frequencies with the masses that it carries (`modes`), the local stresses of the architecture at the most loaded points, the fields for ParaView, the inputs of Abaqus, CalculiX and Code_Aster, the analysis solved by CalculiX (`outputs.run: [calculix]`), the part filled, the stress of its grains; shared between the ranks of MPI with `--mpi` ([structures.md](structures.md)) |
| `morphogen verify [CASES] [--refine F] [--size H] [--order N] [--convergence] [--refinements F F F] [-o DIR] [--json]` | the analysis of parts checked on benchmarks of published reference values, NAFEMS LE1 and LE10 and Cook's membrane, the thermal stresses of NAFEMS LE11 and T1, the natural frequencies of NAFEMS FV32, and the conduction of heat and its stresses, NAFEMS T3 and T4 and a thick hollow sphere: each value against its reference (exit status 1 outside its tolerance), or its convergence on three meshes with Richardson's extrapolation ([structures.md](structures.md#verification)) |
| `morphogen text-to-structure PROBLEM [DESIGN.step] [--size H] [--loading-size S] [--solver S] [--modes N] [--buckling] [--geometry] [--team T] [--method M] [--category C] [-o DIR] [--threads T] [--json]` | a problem of NASA's Text-to-Structure Design Challenge (its bolts, components and limits), or a design checked against its requirements: stresses of the load cases, first frequency, mass, volumes in the obstacles and behind the mounting slabs, bores, threads, seats and ways of the bolts, and with `--buckling` the buckling factors under the loads in both directions; `-o` writes `check.json`, `results.json` (the numbers of a submission) and `fields.vtu`; exit status 1 when a requirement is not met ([interop](interop.md#the-brackets-of-nasas-text-to-structure-challenge)) |
| `morphogen calculix FILE [-o DIR] [--name N] [--threads N] [--field F] [--view V] [--scale S] [--levels N] [--frames N] [--render] [--json]` | an input deck of CalculiX run by `ccx` (or a results file `.frd` read): the files of ParaView (`.vtu`, `.pvd`), the script of ParaView that draws the deformed part coloured by a field and animates it, the largest displacement and von Mises stress of each output and the sums of the reactions; `--render` draws the picture with ParaView, `--view=-z` from above ([CalculiX and ParaView](interop.md#calculix-and-paraview)) |
| `morphogen cad info\|mesh\|fill FILE [--unit U] [--file-unit U] ...` | a part of a CAD file (STEP, IGES, BREP, STL, OBJ, PLY, 3MF, 3DM, CATIA V5 and SolidWorks files): its solids, faces, volume, area and box (`info [--json]`), its tetrahedral mesh (`mesh --size H --order 1\|2 -o MESH`), the part filled with an architecture inside a shell (`fill --architecture A --cell-size C --volume-fraction F --shell T --resolution N -o OUT`) |
| `morphogen cad convert FILE [-o STEP] [--program catia\|solidworks]` | the STEP file of a CATIA V5 or SolidWorks part, exported by the program itself (Windows, pywin32) |
| `morphogen cad run REQUEST.json` | the request of the add-in or of the script: the body put back in its unit, filled, the part written beside it (STL, 3MF, STEP, 3DM) with `result.json` (the volumes and their ratio, the printability, or the error); the lines `progress <fraction> <text>` follow the steps |
| `morphogen printability [FILE] [--list] [--process P] [--limit NAME=VALUE ...] [--unit U] [--voxel-size H] [--build +z\|-z\|+x...] [--solid K] [--seed S] [--realization R] [--fix walls pores trapped unsupported islands] [--output PART.stl\|.3mf] [--beams] [--toolpath PATH.3mf] [--report R.json] [--map M.vti] [--strict] [--json]` | the printability of a part (a configuration, realized as the realization R of its batch run, a geometry `.json` or a voxel image) by an additive manufacturing process (`--list`: the processes and their limits): the findings of its checks, its report and the map of its faults; the part made printable and written as STL or 3MF (its surface, or its struts as beams), its toolpath as 3MF; exit code 1 with `--strict` for a part that is not printable ([printing](printing.md)) |
| `morphogen hops [--host HOST] [--port PORT]` | the components of Grasshopper served through Hops at `http://HOST:PORT/morphogen/<name>` (model, tpms, lattice, infill, strand, printability; `pip install "morphogen[rhino]"`) |
| `morphogen mfront --material P=...\|--materials FILE [--kinematics small\|finite] [--name NAME] [-o DIR]` | the MFront sources of the nonlinear materials (`<name>Phase<p>.mfront`; no underscore, for Abaqus; the learned laws too), with the command that compiles them for an interface |
| `morphogen amitex read DIR [--name NAME] [--json] [-o CSV]` | the results of the runs of an export: averages, apparent stiffness and its compliance (JSON: `stiffness`, `compliance`, `notation`) and moduli (a row appended to a CSV table, for `morphogen fit`: `C11` ... `C66`, `S11` ... `S66`) |
| `morphogen db add\|list\|keys\|export\|remove [ITEMS] [--db FILE] [--where COND...] [-o CSV]` | database of the runs: add run directories, list them, the keys of their records, export the records, remove runs |
| `morphogen ashby [--db FILE] [--x KEY] [--y KEY] [--by KEY] [--where COND...] [--guides N...] [--theme light\|dark] [-o CHART] [--table CSV]` | normalized Ashby chart of the records |
| `morphogen run CONFIG --db FILE` | also record the run in a database (`outputs.database`) |
| `morphogen models [NAME] [--json]` | list the models / describe their parameters |
| `morphogen materials [NAME ...] [--category C] [--search TEXT] [--units U] [--properties P ...] [--config [--phases P ...]] [--chart FILE [--x X] [--y Y]] [--library FILE] [--json]` | the library of materials: its table, the values, sources and notes of the materials named, their block `materials` for a configuration, an Ashby chart (docs/library.md) |
| `morphogen template [NAME] [-o FILE]` | example configurations |
| `morphogen info` | versions, threads, models, the GPU (or why none is usable) |
| `morphogen doctor [NAME ...] [--quick] [--json]` | the programs (MMG, CalculiX, ParaView, Code_Aster, OpenSG, OpenFOAM, OpenRadioss, MPI, AMITEX_FFTP, MFront, Blender, ffmpeg) and the Python packages (the extras, MGIS, FEniCSx, mpi4py, h5py) that morphoGen uses when they are installed: each one found or missing, where, its version, an environment variable that names nothing, how to install it; `NAME`: only these, with the exit status 1 when one is missing; `--quick`: without running the programs or importing the packages ([installation](installation.md#check-the-installation)) |
| `morphogen optimize CONFIG [-o DIR] [--seed S]` | topology optimization of a periodic cell (`optimization`), a cell designed for its fracture (`fracture_design`), a part designed for the conduction of heat (`heat_design`) or for its stiffness (`solid_part_design`) |
| `morphogen laser CONFIG [-o DIR] [--seed S] [--evaluations N] [--no-optimization] [--json]` | laser-architectured sheet: the treatment of its pattern, its tensile test, the reference patterns and the optimization of the laser path |
| `morphogen lattice CONFIG [-o DIR] [--iterations N] [--no-optimization] [--json]` | lattice structure of struts (a section `lattice`): its frame of beams with stiffened joints, solved whole or cell by cell, the optimization of its radii and the stiffness of its periodic cell ([lattice structures](lattices.md)) |
| `morphogen alloy ALLOY [--config DIR] [--homogenize] [--shape N] [--seed S] [--json FILE]` | the scales of an alloy described by a tool of alloy design (`.json`, `.yaml`: its phases, fractions, radii and elastic constants; `morphogen.interop.alloys`): the configuration of each scale for `morphogen run`, and their effective elasticity by FFT beside the modulus predicted |
| `morphogen learn CONFIG [-o MODEL] [--data FILE] [--model feedforward\|potential\|recurrent\|standard] [--epochs N] [--paths N] [--seed S] [--json]` | a behaviour learned from data: random paths of a material point (`material`) or of a voxel image (`sample`, `materials`), a network trained and saved (`.npz`), its errors on the validation paths, on the test paths held out of the training and on named `paths` that the learned law runs at a material point, the conformal band of its stresses from the calibration paths, and the number of new paths beyond which it costs less than the behaviour it learned |
| `morphogen fit-rule IMAGE [--neighbourhood N] [--steps S] [--lattice L] [--tiling T] [--population P] [--generations G] [-o CONFIG] [--json]` | automaton rule whose structures match an image, on the grid or the cells of a tiling `T`; writes the configuration that generates them |
| `morphogen view FILE [--shape N] [--labels] [--tile T] [--surface] [--history] [--kinetics] [--animate GIF --frames F] [-o PNG]` | figures of a geometry, configuration or image; animation of the formation of a structure |
| `morphogen export INPUT OUTPUT [--kind K] [--field F] [--displacement U] [--magnification M] [--wave ramp\|sine] [--section AXIS FRACTION] [--frames N] [--fps F] [--mode once\|loop\|bounce] [--repeat R] [--cmap C] [--clim LO HI] [--size W [H]] [--shape N] [--format frames]` | an image, a mesh with its arrays (`.vtu`), a geometry or a table to another format (by the suffix), a figure or a video |
| `morphogen export INPUT OUTPUT --particles PHASE [--format yade] [--tetrahedra] [--element-size H] [--shape N]` | the particles of a phase of a geometry or an image without its matrix, for the discrete element method: a closed surface per particle (`.stl`, `.obj`, `.vtu`; `.msh`, Gmsh 2.2 as LMGC90 reads it, its tetrahedra with `--tetrahedra`), whole across periodic faces, remeshed by MMG at `--element-size`; a table (`.csv`, `.txt`, `.xlsx`); the spheres of a union of spheres and segments as a LAMMPS / LIGGGHTS data file (`.data`) or YADE's columns (`--format yade`) |
| `morphogen zmat [FILE] [--behaviour K] [-o DIR] [--coverage] [--json]` | how a material file of Z-mat is translated (native kernels, or the MFront source written in DIR), or the coverage of Z-mat's library |
| `morphogen gui [--port P] [--no-browser]` | web interface on http://127.0.0.1:P/ |
| `morphogen desktop [--session DIR] [--browser] [--debug]` | the interface as a stand-alone application, in a window of its own (pywebview), with the dialogs of the system; `morphogen-desktop [--check]` |
| `morphogen radioss info\|install\|export\|run\|read [SOURCE] [-o DIR] [--materials FILE] [--loading compression\|tension\|shear\|impact\|drop] [--strain E] [--rate R] [--velocity V] [--mass M] [--gravity G] [--voxels N \| --mesh conforming --element-size H] [--units "Mg mm s"] [--threads T] [--mpi N] [--json]` | explicit dynamics with OpenRadioss: the installation found or installed from GitHub, the inputs of a geometry or an image, their run, their results (summary, `curves.csv`, `energies.csv`, frames) |
| `morphogen drop (--stiffness K \| --modulus E --area A --height H) --mass M (--speed V \| --fall H) [--gravity 9.81] [--relaxation G:TAU ...] [--duration T] [-o drop.csv] [--json]` | the drop of a rigid striker on a specimen, at once: the peak of the force, the impulse, the stroke, the time in contact, the rebound and the energy absorbed ([dynamics.md](dynamics.md#drop-tests)) |

**Parallel and cluster runs.** A study is a list of items `(size index, realization)`.
Task `i` of `N` processes items `i, i + N, i + 2N, ...`, and each item's seed depends
only on its indices, so results do not depend on `N`, nor on the number of processes.
On one machine, `morphogen run study.yaml -j 8` runs eight realizations at a time
(spawned processes sharing the threads). On a cluster:

```bash
morphogen submit study.yaml --scheduler slurm --tasks 32 -j 4 --time 02:00:00 --submit
# or by hand, in a job array script:
morphogen run study.yaml --task-id auto --n-tasks 32 --resume --seed 7
# then, once all tasks are done (submit chains it after the array):
morphogen merge out/study
```

The seed must be fixed for split runs (`submit` draws one if the configuration has
none). `--resume` reruns only the realizations without a record, e.g. after a time
limit; `morphogen status` lists them. Under MPI, `mpirun -n 64 morphogen run study.yaml
--mpi` gives each rank its share and merges at the end (mpi4py, optional). One part is
shared between the ranks by `mpirun -n 32 morphogen structure part.yaml --mpi`, and
`submit` writes its MPI job (`--tasks` its ranks, `--launcher` what starts them). Scripts using
`-j` above 1 must guard their entry point with `if __name__ == "__main__":` (processes
are spawned).

## Output files

A run directory contains:

* `<name>_<index>.*` for each realization (`<name>_L<size>_<index>.*` in RVE studies);
* `<name>_<index>_tet.*`: conforming meshes; `<name>_<index>_<property>_<bc>.vtu`
  (FE) or `.vti` (FFT): local fields (energy density, von Mises stress, stress and
  strain components, displacement or temperature at the nodes);
* `results.csv`, or `results_task<i>of<n>.csv` for split runs: one row per
  realization (measures, apparent properties `<property>.<bc>`, tensor components:
  of a stiffness the upper triangles of `C` and of its compliance `S = C^-1`,
  `stiffness.<bc>.C11` ... `C66` and `stiffness.<bc>.S11` ... `S66`, beside its
  engineering constants `E1`, `nu12`, `G23`..., phase fractions, mesh size and quality);
* `homogenization.csv` (`homogenization_task<i>of<n>.csv`): one row per realization,
  property and boundary condition (value, energy estimate, isotropy, response, solver
  data);
* with `outputs.tables`, `results.txt`, `results.xlsx`, `homogenization.*` and the curves
  of the paths in these formats too;
* with a `visualization` section, `<stem>_<view>.<format>`: the figures and videos of
  the first realizations (`<stem>_image_orthoslices.mp4`, `<stem>_mesh.png`,
  `<stem>_<result>_<bc>_<field>.mp4`, `<stem>_<path>_<bc>_curves.pdf`...; the images of
  TikZ figures beside them);
* `records/<stem>.json`: the record of each realization (its rows and timing), from
  which `merge` rebuilds the tables of split or interrupted runs;
* `run.json` (`run_task<i>of<n>.json` for the tasks of split runs): configuration, model,
  theory, seed, versions and timing, and `stiffness_notation` when the stiffness is
  computed (Voigt order 11 22 33 23 31 12, engineering shears; TFEL and Abaqus order
  their shears 12 13 23);
* `<scheduler>_array.sh`, `<scheduler>_merge.sh`: job scripts written by `submit`;
* a laser run (`morphogen laser`) writes `laser.json` (the configuration, versions and the
  measures of each design: the pattern, the references, the optimum and its check on
  finer elements), `curves.csv` (the engineering curves of every design), `history.csv`
  (the evaluations of the optimization: parameters, measures, objective, violation,
  cost), `path.gcode` and `path.csv` (the tracks of the best design), `fields.vti`
  (hardness, treated share, peak temperature and carbon of the parallel part, a pixel
  per `resolution` mm and a slice per layer) and the figures `hardness.png`,
  `curves.png`, `strain.png` and `history.png`;
* a lattice run (`morphogen lattice`) writes `lattice.json` (the settings, the structure,
  the analysis, the optimization and the homogenization), `structure.json` and
  `optimized.json` (the structures), `results.vtu` and `optimized.vtu` (the struts and
  their fields), `history.csv` (the iterations of the optimization) and the figures
  `stress.png`, `optimized.png` and `history.png`;
* exports for other codes: `<stem>_tet_equations.inp` and `<stem>_equations.inp`
  (periodic constraints of the conforming and voxel meshes), `<stem>_damask.vti` and
  `<stem>_damask_material.yaml`, `<stem>_seeds.txt`, `<stem>_weights.txt`,
  `<stem>_ori.txt` and `<stem>_neper.sh`;
* for RVE studies, `rve_report.json`, `rve_report.md`, `rve_report.tex` and figures
  (`rve_<property>.png`, when matplotlib is installed); with the stiffness, the mean
  stiffness C̄ and its compliance S = C̄⁻¹ per condition and size with the standard
  deviation of each component (`tensors` in `rve_report.json`, its tables, the RVE size
  of each component, `rve_stiffness.csv` and `rve_stiffness_<bc>.png`; Voigt order 11 22
  33 23 31 12, engineering shears).

A design of units (`design: units`, [theory notes](theory.md) §323) starts from the units
of a morphology in a periodic box: the spheres of Boolean or Cox models and packings, the
fibres of networks (the chain of segments of a curved fibre is one unit), the struts of
lattices, the grains of tessellations. The optimization keeps or removes each unit whole
(MMA, no filter nor symmetry), the volume fraction, optional, bounds that of the units kept
(that of the start by default), and the design is a morphology of the same kind: the
spheres and segments kept, or the tessellation with the grains kept in phase 1. With
`motion: true` the particles and fibres move too, each whole, and the grains by their
germs (their faces follow), and the design is the units kept where they moved (the
tessellation of the germs moved); `weights: true` lets the Laguerre weight of every grain
vary too, its germ where it is unless it moves (the design: the Laguerre tessellation of the
weights found); `size_limit: 4` lets every grain grow or shrink fourfold
at most, so that grains of one size may turn bimodal (polycrystals span far wider sizes:
bimodal laws, harmonic structures), and 1.25 keeps them near their sizes; `hard_core: 1`
keeps the particles from entering each other; `turn: true` turns the fibres too, each about
its centre.

A design of intensity (`design: intensity`, [theory notes](theory.md) §324) designs a
random model rather than one realization: the units of `realizations` realizations of a
`model` (Boolean or Cox spheres, fibres, a tessellation...) in the periodic cell of edge
`cell_size` are each kept with the probability of a retention field at its centre, whose
values at `controls` nodes along each axis are optimized for the mean of the objective over
the realizations, the volume fraction bounding their mean volume and `max_conductivity`
every one of them. The seeds of the realizations derive from `seed`. The design is the
model `thinned` (the model thinned by the field; for a Boolean model, an inhomogeneous
Boolean model), written as a configuration of `morphogen generate`, `<name>_model.json`,
whose seeds draw new realizations at will; `validation` realizations that it never saw are
checked at the end, their tensors and volumes in `optimization.json` (`validation`, beside
those of the realizations that trained it, `training`). With `risk: cvar` the design is
made for its weak realizations rather than for their mean: the objective is the mean of the
objectives of the worst `alpha` of the realizations (their conditional value at risk; 0.5:
the worse half, `1/realizations`: the worst alone). It equalizes the realizations that
train the design, but a few realizations do not make the tail of the model: check those
that it never saw ([theory notes](theory.md) §324). `refresh: 1` draws a new batch of
realizations every iteration (two to five times the cost), so that the design meets its
model through many realizations rather than fitting a few: its realizations that it never
saw come closer to those that trained it, for the mean and for the worst alike.

An optimization directory contains `<name>.json` (the design as a `LatticeField`, the
units kept by a design of units, or the first realization that trained a design of
intensity, with `<name>_model.json`, the model designed, and `<name>_retention.vti`, its
field on the grid),
`<name>.vti` (thresholded design), `<name>_density.vti`, `history.csv` (objective,
volume, change, projection sharpness, solver iterations per iteration) and
`optimization.json` (settings, homogenized tensors of the density and thresholded
designs, `tensor` and `binary_tensor`, their compliances `compliance` and
`binary_compliance` with their `notation` for the elastic designs, engineering
constants, convergence, versions, the number of hinges, and the
constants of the design voxelized `outputs.check_refinement` times finer from its level
set).

| Format | Content |
|---|---|
| `.vti` | VTK XML ImageData, cell data (one array per image, e.g. `phase`, `cell`), appended raw binary, zlib-compressed by default; read by ParaView/VTK |
| `.vtk` | legacy STRUCTURED_POINTS, CELL_DATA, big-endian binary (FFT codes) |
| `.mhd` + `.raw` | MetaImage (ITK, Fiji, 3D Slicer); `Offset` is the centre of the first voxel |
| `.xdmf` + `.raw` | XDMF 3 (ParaView, VisIt): an XML header and one little-endian raw file per array (images, also written slab by slab); tetrahedral meshes: ASCII XDMF with the grids `mesh`, `phase`, `grain`, `faces` (FEniCSx tags) |
| `.npz` / `.npy` | NumPy; `.npz` keeps spacing, origin, periodicity and metadata |
| `.tif` | multi-page TIFF (one page per z slice), ImageJ metadata when possible |
| `.json` | full microstructure description (regenerates the realization exactly) |
| `.csv` | `<stem>_spheres.csv`, `<stem>_segments.csv`, `<stem>_cells.csv` |
| `.geo` | Gmsh OpenCASCADE script of phase 1 (union clipped by the box) or phase 0 |
| `.inp` | Abaqus/CalculiX: `*NODE`, `*ELEMENT, TYPE=C3D8` (voxels) or `C3D4`/`C3D10` (tetrahedra)`, ELSET=PHASE_<p>`, `*ELSET CELL_<id>` (grains), `*ORIENTATION` per grain and `*SOLID SECTION` with the materials, `*NSET X0 ... Z1` |
| `_equations.inp` | `*EQUATION` of periodic displacements (or temperatures) between facing nodes, with reference nodes `REF_X`, `REF_Y`, `REF_Z` carrying the macroscopic strain (`REF_1`, `REF_2`... one per period for the cells of an oblique lattice), and the `CORNER` node set |
| `_damask.vti`, `_damask_material.yaml` | DAMASK grid (cell data `material`, origin and size) and material file: one material per grain (quaternion with P = −1 convention), elastic constants of the phases |
| `.msh` | Gmsh 2.2 ASCII: hexahedra or tetrahedra (types 4, 11) with physical volumes `phase_<p>` (tag p + 1), element faces on the box faces with physical surfaces `x0 ... z1` (tags 101–106) |
| `.vtu` | VTK XML UnstructuredGrid with cell data `phase` (and `cell`); tetrahedral meshes store their box and periodicity as field data, and fields as cell and point data |
| `.mesh` | Medit (MMG): tetrahedra (reference phase + 1), boundary triangles (references 1–6), box in a comment |
| `_periodic.csv` | facing nodes on opposite faces (1-based, as in `.inp`/`.msh`) |
| `.stl` | binary STL, watertight, outward normals |
