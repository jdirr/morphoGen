"""Morphological models (see :func:`list_models`).

===========================  ===============================================================
``boolean_spheres``          Boolean model of spheres (Poisson germs, random radii)
``boolean_cylinders``        Boolean model of finite fibres (cylinders / spherocylinders)
``poisson_fibers``           Infinite fibres on isotropic Poisson lines (non-periodic)
``hardcore_spheres``         Non-overlapping spheres: random sequential addition, or dense
                             packings grown by the Lubachevsky-Stillinger algorithm
``penetrable_spheres``       Spheres with impenetrable cores (Torquato's cherry-pit model)
``sphere_chains``            Chains of spheres along an axis (particles aligned by a field:
                             magnetorheological elastomers cured in a field)
``hardcore_fibers``          Non-overlapping straight fibres by random sequential addition
``curved_fibers``            Boolean model of curved fibres (worm-like chains of segments)
``random_walk_fibers``       Bending fibres packed without overlap by forces (Altendorf &
                             Jeulin's random walks), drawn into contact (Keilmann et al.)
``cross_linked_fibers``      Straight fibres bonded by cross-links at their contacts
                             (entangled cross-linked fibres, Chatti et al.)
``long_fibers``              Long fibres along an axis (unidirectional composites): parallel
                             or misaligned, their sections packed at random or in arrays
``voronoi``                  Poisson-Voronoi tessellation (multiphase mosaic, polycrystal)
``laguerre``                 Laguerre (power) tessellation with random weights
``seeded_laguerre``          Grains grown from ellipsoidal seeds (MicroStructPy): the Laguerre
                             cells of the spheres of each seed gathered into its grain
``gaussian_excursion``       Excursion set of a Gaussian random field
``tpms``                     TPMS of ten surfaces (gyroid, Schwarz P/D, Neovius, I-WP, F-RD,
                             Fischer-Koch S, lidinoid, split P, I2-Y): sheets, networks, graded
``tpms_layers``              Layers of a TPMS: bands of its levels, phases of several materials
                             (interpenetrating phase composites)
``spinodoid``                Spinodoids: levels of sums of waves of one wavelength in random
                             directions or cones (Kumar et al. 2020), graded
``hybrid``                   Two models blended across a plane, a cylinder or a sphere
                             (multi-morphology architectures)
``part``                     A part ready to print: an infill in a box, cylinder, tube,
                             sphere or closed surface, with shell, skins and supports
``strut_lattice``            Cubic, BCC, FCC and octet strut lattices
``plate_lattice``            Plate lattices: closed cells of plates on the {100}, {110} and
                             {111} planes (cubic, bcc, fcc) and their isotropic mixtures
``cellular_automaton``       Two-phase structure grown by a cellular automaton from noise
``activator_inhibitor``      Turing-like patterns of Young's activator-inhibitor automaton
``reaction_diffusion``       Turing patterns of the Gray-Scott reaction-diffusion system
``nucleation_growth``        Nucleation and growth (JMAK): Voronoi / Johnson-Mehl grains
``aggregation``              Diffusion-limited, Eden or ballistic clusters and deposits
``tile_assembly``            Compatible assemblies of building blocks (combinatorial design)
``random_lattice``           Strut lattices with missing struts and displaced nodes
``random_laminate``          Layers of random thicknesses with holes (nanolayered films)
``dead_leaves``              Dead leaves of spheres or spheroids, of families of their own
                             sizes, over a background (finite coverage)
``transparent_dead_leaves``  Excursion of the random function of transparent leaves
``reconstruction``           Annealed to the two-point probability and lineal path of a
                             Debye medium, a model or an image (Yeong-Torquato)
``combination``              Union, intersection, difference or complement of models,
                             inclusions in a matrix (a polycrystal...), or nested models
``cox_spheres``              Spheres clustered in the phase 1 of another model (aggregates)
``coating``                  A coating around the phase 1 of a model, or hollow members
``hierarchical_lattice``     Frames of generation G of (hollow) tubes on an fcc lattice
``fractal_sponge``           Menger sponge, Vicsek fractal, Cantor dust (iterated functions)
``hierarchy``                Models nested in the phases of others at any number of
                             scales: lattices of lattices, porous walls, fibrils
``nacre``                    Brick-and-mortar stacks of mineral tablets (bio-inspired)
``bouligand``                Twisted plywood of fibres: arthropod cuticles, fish scales
``honeycomb``                Prismatic cells: hexagonal, square or random honeycombs, wood
``osteons``                  Haversian bone: osteons remodelled one after another
``open_foam``                Open-cell foams and trabecular bone (struts on Voronoi edges)
``delaunay_network``         Fibre networks on the edges of Delaunay triangulations (Ban et
                             al.), in space or in a plane
``level_set_foam``           Foams as level sets of distance fields: Plateau borders, nodes
``branching``                Vascular trees grown by space colonization (Murray's law)
``ebsd``                     Polycrystal of a measured orientation map (EBSD): its grains
                             and their orientations, in windows of the map
``image``                    The microstructure of an image (a tomography, a stack of
                             sections), segmented into phases with implicit functions at
                             any point, in windows of the image
``nested_grains``            Grains with subgrains turned by small angles, or filled with
                             another structure turned grain by grain (lamellar colonies)
``scale_rich_network``       Ligaments of power-law thicknesses grown until they meet: scale-
                             rich networks (Both et al. 2026), extruded prisms, or plates
                             (closed cells) or beams (struts) in 3D
``woven_textile``            Woven composites: warp and weft yarns of elliptic, lenticular
                             or power-ellipse sections along crimped paths, 2D weaves
                             (plain, twill, satin, basket) and 3D weaves (orthogonal,
                             layer-to-layer, through-thickness angle interlock)
``strand``                   Stranded structures: helical wires in layers about a core,
                             cross-lay or equal lay (Seale, filler), periodic along the axis
``wire_rope``                Ropes of strands laid about a core strand (wire ropes, cables
                             of strands): wires along nested helices, regular or Lang's lay
``spinodal``                 Spinodal decomposition by the Cahn-Hilliard equation, at an age of
                             the coarsening of its pattern
``microgen``                 A shape of Microgen (3MAH): TPMS sheets and skeletons, spinodoids,
                             primitives, by their fields (needs the package microgen)
``precipitates``             Precipitates of a shape (spheres, cuboids, plates, needles,
                             lenses, polyhedra) of a law of sizes, oriented on the variants of
                             the crystal of the matrix, placed at random with a gap, on a
                             lattice, in clusters, rows or bands
``superalloy``               The gamma/gamma-prime structure of nickel-based superalloys:
                             rounded cuboids on the cubic array of the crystal, separated by
                             channels of a width; rafted; tertiary precipitates
``harmonic``                 Harmonic structures: powder particles with shells of fine grains
                             joined into a network around cores of coarse grains
``steel``                    Steels: ferrite, pearlite (colonies of lamellae), lath martensite
                             (packets, blocks, sub-blocks, laths, films), bainite and retained
                             austenite in prior austenite grains, with the variants of KS or NW
``titanium``                 Titanium alloys: lamellar colonies and basketweave of the Burgers
                             variants of the prior beta grains, bimodal, equiaxed, martensite
``widmanstatten``            Widmanstätten plates on the habit planes of their parent grains:
                             sideplates grown from the boundaries, or the intersecting plates
                             of a family (octahedrites), allotriomorphs
``defective_polycrystal``    Polycrystals with defects: pores and precipitates in the grains,
                             on their faces (lenses of a dihedral angle), triple lines and
                             quadruple points, free zones, films and cracks on boundaries
``dendrites``                Microstructures of solidification: columnar and equiaxed dendrites
                             of their primary, secondary and tertiary arm spacings, cells
``cracks``                   Pre-cracked media: penny-shaped, elliptic or polygonal cracks of
                             a law of sizes and normals (sets of joints), intersecting or
                             apart; crack density, clusters, percolation, effective moduli
``interlocking``             Topologically interlocked layers: blocks of tilted faces on
                             square or hexagonal tilings (tetrahedra, cubes, octahedra),
                             osteomorphic blocks of curved contacts
``granular``                 Discrete assemblies: packings of spheres, ellipsoids, cuboids,
                             cylinders, Platonic solids, jacks and tetrapods, random, dense or
                             poured; contacts, coordination, fabric, order
===========================  ===============================================================

The point processes, tessellations, fields, leaves, growths and lattices take an
``anisotropy``, the same field everywhere: their realizations are mapped by a stretch
along principal axes preserving volumes (:mod:`morphogen.models.affine`).
"""

from morphogen.models.affine import AffineStructure, Anisotropy
from morphogen.models.automata import (
    ActivatorInhibitorModel,
    CellularAutomatonModel,
    ReactionDiffusionModel,
)
from morphogen.models.base import (
    Microstructure,
    Model,
    get_model,
    list_models,
    model_from_config,
    register,
)
from morphogen.models.boolean import BooleanCylinders, BooleanSpheres
from morphogen.models.bouligand import Bouligand, BouligandStructure
from morphogen.models.branching import BranchingNetwork
from morphogen.models.combination import Combination, Combined
from morphogen.models.cracks import CrackNetwork, Cracks
from morphogen.models.deadleaves import DeadLeaves, DeadLeavesModel
from morphogen.models.defects import DefectivePolycrystal, DefectivePolycrystalModel
from morphogen.models.dendrites import Dendrites
from morphogen.models.design import RandomLattice, TileAssembly
from morphogen.models.ebsd import EBSD
from morphogen.models.fibers import (
    CrossLinkedFibers,
    CurvedFibers,
    HardcoreFibers,
    PoissonFibers,
    RandomWalkFibers,
)
from morphogen.models.foam import DelaunayNetwork, OpenFoam
from morphogen.models.gaussian import GaussianExcursion, GaussianField
from morphogen.models.granular import Granular, GranularAssembly
from morphogen.models.growth import AggregationModel, NucleationGrowthModel
from morphogen.models.hardcore import HardcoreSpheres, PenetrableSpheres, SphereChains
from morphogen.models.harmonic import Harmonic, HarmonicStructure
from morphogen.models.hierarchical import HierarchicalLattice
from morphogen.models.hierarchy import HierarchicalStructure, Hierarchy
from morphogen.models.honeycomb import Honeycomb, PrismaticCells
from morphogen.models.hybrid import Hybrid, HybridStructure
from morphogen.models.image import ImageModel, ImageStructure
from morphogen.models.interlocking import Interlocking, OsteomorphicLayer
from morphogen.models.laminate import Laminate, RandomLaminate
from morphogen.models.lattice import StrutLattice
from morphogen.models.lattice_field import LatticeField
from morphogen.models.levelset_foam import (
    DistanceFieldFoam,
    LevelSetFoam,
    SeedCalibration,
    calibrate_seeds,
)
from morphogen.models.long_fibers import LongFibers
from morphogen.models.mesh_particles import MeshParticles
from morphogen.models.microgen import Microgen, MicrogenStructure
from morphogen.models.nacre import Nacre, NacreStructure
from morphogen.models.nested import (
    ClusteredSpheres,
    CoatedStructure,
    Coating,
    CoxSpheres,
    FractalSponge,
    FractalStructure,
)
from morphogen.models.nested_grains import NestedGrains, NestedGrainStructure
from morphogen.models.osteons import Osteons, OsteonStructure
from morphogen.models.part import Part, PartStructure
from morphogen.models.particles import ParticleStructure
from morphogen.models.plate_lattice import PlateLattice, PlateLatticeStructure
from morphogen.models.precipitates import Precipitates
from morphogen.models.reconstruction import Reconstruction
from morphogen.models.scale_rich import ScaleRichNetwork, ScaleRichStructure
from morphogen.models.scale_rich_3d import ScaleRichBeams, ScaleRichPlates
from morphogen.models.seeded import SeededLaguerre, SeededTessellation
from morphogen.models.spinodal import Spinodal, SpinodalStructure
from morphogen.models.spinodoid import Spinodoid, SpinodoidStructure
from morphogen.models.steel import Steel
from morphogen.models.strand import RopeStructure, Strand, StrandStructure, WireRope
from morphogen.models.superalloy import Superalloy
from morphogen.models.tessellation import Laguerre, Tessellation, Voronoi
from morphogen.models.textile import TextileStructure, WovenTextile
from morphogen.models.tiling_field import TilingField
from morphogen.models.titanium import Titanium
from morphogen.models.tpms import TPMS, TPMSLayers, TPMSLayersStructure, TPMSStructure
from morphogen.models.transformed import TransformedStructure
from morphogen.models.transparent import TransparentDeadLeaves, TransparentDeadLeavesModel
from morphogen.models.union import PrimitiveUnion
from morphogen.models.widmanstatten import Widmanstatten

__all__ = [
    "EBSD",
    "TPMS",
    "ActivatorInhibitorModel",
    "AffineStructure",
    "AggregationModel",
    "Anisotropy",
    "BooleanCylinders",
    "BooleanSpheres",
    "Bouligand",
    "BouligandStructure",
    "BranchingNetwork",
    "CellularAutomatonModel",
    "ClusteredSpheres",
    "CoatedStructure",
    "Coating",
    "Combination",
    "Combined",
    "CoxSpheres",
    "CrackNetwork",
    "Cracks",
    "CrossLinkedFibers",
    "CurvedFibers",
    "DeadLeaves",
    "DeadLeavesModel",
    "DefectivePolycrystal",
    "DefectivePolycrystalModel",
    "DelaunayNetwork",
    "Dendrites",
    "DistanceFieldFoam",
    "FractalSponge",
    "FractalStructure",
    "GaussianExcursion",
    "GaussianField",
    "Granular",
    "GranularAssembly",
    "HardcoreFibers",
    "HardcoreSpheres",
    "Harmonic",
    "HarmonicStructure",
    "HierarchicalLattice",
    "HierarchicalStructure",
    "Hierarchy",
    "Honeycomb",
    "Hybrid",
    "HybridStructure",
    "ImageModel",
    "ImageStructure",
    "Interlocking",
    "Laguerre",
    "Laminate",
    "LatticeField",
    "LevelSetFoam",
    "LongFibers",
    "MeshParticles",
    "Microgen",
    "MicrogenStructure",
    "Microstructure",
    "Model",
    "Nacre",
    "NacreStructure",
    "NestedGrainStructure",
    "NestedGrains",
    "NucleationGrowthModel",
    "OpenFoam",
    "OsteomorphicLayer",
    "OsteonStructure",
    "Osteons",
    "Part",
    "PartStructure",
    "ParticleStructure",
    "PenetrableSpheres",
    "PlateLattice",
    "PlateLatticeStructure",
    "PoissonFibers",
    "Precipitates",
    "PrimitiveUnion",
    "PrismaticCells",
    "RandomLaminate",
    "RandomLattice",
    "RandomWalkFibers",
    "ReactionDiffusionModel",
    "Reconstruction",
    "RopeStructure",
    "ScaleRichBeams",
    "ScaleRichNetwork",
    "ScaleRichPlates",
    "ScaleRichStructure",
    "SeedCalibration",
    "SeededLaguerre",
    "SeededTessellation",
    "SphereChains",
    "Spinodal",
    "SpinodalStructure",
    "Spinodoid",
    "SpinodoidStructure",
    "Steel",
    "Strand",
    "StrandStructure",
    "StrutLattice",
    "Superalloy",
    "TPMSLayers",
    "TPMSLayersStructure",
    "TPMSStructure",
    "Tessellation",
    "TextileStructure",
    "TileAssembly",
    "TilingField",
    "Titanium",
    "TransformedStructure",
    "TransparentDeadLeaves",
    "TransparentDeadLeavesModel",
    "Voronoi",
    "Widmanstatten",
    "WireRope",
    "WovenTextile",
    "calibrate_seeds",
    "get_model",
    "list_models",
    "model_from_config",
    "register",
]
