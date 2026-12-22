"""Morphological models: the random sets, fields and architectures that morphoGen generates.

:func:`list_models` gives their names, :func:`get_model` the class of a name and
:func:`model_from_config` the model that a configuration file describes. Each class gives
the ``family`` of its model (``morphogen.models.base.FAMILIES``); the page *Models of
microstructures* of the documentation (docs/models.md) has a row for each, by family, and
``morphogen models <name>`` prints the phases and the parameters of one.

The point processes, tessellations, fields, leaves, growths and lattices take an
``anisotropy``, the same field everywhere: their realizations are mapped by a stretch
along principal axes preserving volumes (:mod:`morphogen.models.affine`).
"""

from morphogen import _lazy
from morphogen.models.affine import AffineStructure, Anisotropy
from morphogen.models.aggregates import AggregateUnion, BooleanAggregates
from morphogen.models.aperiodic import AperiodicTiling
from morphogen.models.archimedean_kirigami import ArchimedeanKirigami
from morphogen.models.automata import (
    ActivatorInhibitorModel,
    CellularAutomatonModel,
    ReactionDiffusionModel,
)
from morphogen.models.auxetics import AuxeticLattice, PerforatedAuxetic, RotatingUnits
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
from morphogen.models.box_aggregates import BoxAggregates
from morphogen.models.branching import BranchingNetwork
from morphogen.models.cauwe import CauweStructure, CauweTessellation
from morphogen.models.chocolate import (
    Chocolate,
    ChocolateBar,
    ChocolateBarStructure,
    ChocolateStructure,
)
from morphogen.models.coconut import CoconutEndocarp, CoconutStructure
from morphogen.models.coextrusion import CoextrudedStructure, Coextrusion
from morphogen.models.coffee import CoffeeBed, CoffeeBedStructure
from morphogen.models.colour_leaves import ColourDeadLeaves
from morphogen.models.combination import Combination, Combined
from morphogen.models.composite_laminate import CompositeLaminate
from morphogen.models.composite_leaves import CompositeDeadLeaves
from morphogen.models.concrete import Concrete
from morphogen.models.coupled_functions import CoupledAlternateFunction, CoupledAlternateStructure
from morphogen.models.cox_functions import (
    CoxFunction,
    HierarchicalFunction,
    HierarchicalFunctionStructure,
)
from morphogen.models.cracks import CrackNetwork, Cracks
from morphogen.models.crossed_lamellar import CrossedLamellar, CrossedLamellarStructure
from morphogen.models.dead_leaves_packing import DeadLeavesPacking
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
from morphogen.models.foam_core import FoamCoreStructure, FoamCoreTube
from morphogen.models.fruit import FruitTissue, FruitTissueStructure
from morphogen.models.function_tessellation import FunctionTessellation, InfluenceTessellation
from morphogen.models.gaussian import GaussianExcursion, GaussianField, GaussianPhases
from morphogen.models.geodesic import GeodesicVoronoi
from morphogen.models.germ_grain import GermGrainSpheres
from morphogen.models.graded import Graded, GradedStructure
from morphogen.models.granular import Granular, GranularAssembly
from morphogen.models.growth import AggregationModel, NucleationGrowthModel
from morphogen.models.hardcore import HardcoreSpheres, PenetrableSpheres, SphereChains
from morphogen.models.harmonic import Harmonic, HarmonicStructure
from morphogen.models.hierarchical import HierarchicalLattice
from morphogen.models.hierarchical_boolean import CellBooleanStructure, HierarchicalBoolean
from morphogen.models.hierarchical_mosaic import HierarchicalMosaic, HierarchicalMosaicStructure
from morphogen.models.hierarchy import HierarchicalStructure, Hierarchy
from morphogen.models.honeycomb import Honeycomb, PrismaticCells
from morphogen.models.hybrid import Hybrid, HybridStructure
from morphogen.models.image import ImageModel, ImageStructure
from morphogen.models.interlocking import Interlocking, OsteomorphicLayer
from morphogen.models.iterated_leaves import IteratedDeadLeaves
from morphogen.models.kirigami import Kirigami, KirigamiSheet
from morphogen.models.laminate import Laminate, RandomLaminate
from morphogen.models.lattice import StrutLattice
from morphogen.models.lattice_field import LatticeField
from morphogen.models.lattice_gas import LatticeGas, LatticeGasStructure
from morphogen.models.layered_fibers import LayeredFibers
from morphogen.models.levelset_foam import (
    DistanceFieldFoam,
    LevelSetFoam,
    SeedCalibration,
    calibrate_seeds,
)
from morphogen.models.long_fibers import LongFibers
from morphogen.models.markov_jump import MarkovJump, MarkovJumpFunction
from morphogen.models.mesh_particles import MeshParticles
from morphogen.models.microgen import Microgen, MicrogenStructure
from morphogen.models.mosaic_functions import MosaicFunction, MosaicRandomFunction
from morphogen.models.multi_boolean import MultiBoolean
from morphogen.models.multivariate_functions import (
    HybridTokens,
    HybridTokensStructure,
    MultivariateFunction,
    MultivariateRandomFunction,
)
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
from morphogen.models.patchy import PatchyTiles, PatchyTileStructure
from morphogen.models.plate_lattice import PlateLattice, PlateLatticeStructure
from morphogen.models.poisson_mosaic import PoissonMosaic, PoissonMosaicStructure
from morphogen.models.polyhedra import BooleanPolyhedra, PolyhedronUnion
from morphogen.models.precipitates import Precipitates
from morphogen.models.prismatic import PrismaticLayer, PrismaticStructure
from morphogen.models.random_functions import (
    AlternateFunction,
    BooleanFunction,
    DeadLeavesFunction,
    DilutionFunction,
    RandomFunction,
)
from morphogen.models.random_tree import RandomTree
from morphogen.models.reconstruction import Reconstruction
from morphogen.models.remodelling import BoneRemodelling, RemodelledBone
from morphogen.models.restricted_functions import RestrictedFunction, RestrictedRandomFunction
from morphogen.models.sandwich import Sandwich, SandwichStructure
from morphogen.models.scale_rich import ScaleRichNetwork, ScaleRichStructure
from morphogen.models.scale_rich_3d import ScaleRichBeams, ScaleRichPlates
from morphogen.models.seeded import SeededLaguerre, SeededTessellation
from morphogen.models.sequential import ConditionalDeadLeaves, SequentialCoxBoolean
from morphogen.models.sequential_functions import CoxMosaicFunction, SequentialCoxFunction
from morphogen.models.shapes import ShapeStructure
from morphogen.models.sheets import RoughnessTransfer, SheetIndentation, SheetSurface
from morphogen.models.spinodal import Spinodal, SpinodalStructure
from morphogen.models.spinodoid import Spinodoid, SpinodoidStructure
from morphogen.models.stacking import AccumulativeStacking, StackedStructure
from morphogen.models.staggered import StaggeredComposite, StaggeredStructure
from morphogen.models.steel import Steel
from morphogen.models.stit import StitStructure, StitTessellation, StitTree
from morphogen.models.strand import RopeStructure, Strand, StrandStructure, WireRope
from morphogen.models.superalloy import Superalloy
from morphogen.models.superposition import SuperposedStructure, SuperposedTessellation
from morphogen.models.sutures import Suture, SutureStructure
from morphogen.models.swelling import SwellingHoneycomb, SwellingStructure
from morphogen.models.tessellation import Laguerre, Tessellation, Voronoi
from morphogen.models.tesserae import Tesserae, TesseraeStructure
from morphogen.models.textile import TextileStructure, WovenTextile
from morphogen.models.thick_slice import SliceMixture, ThickSlice
from morphogen.models.thinned import ThinnedModel
from morphogen.models.three_phase_boolean import ThreePhaseBoolean
from morphogen.models.tiling_field import TilingField
from morphogen.models.tissue import TissueGrowth, TissueStructure
from morphogen.models.titanium import Titanium
from morphogen.models.tpms import TPMS, TPMSLayers, TPMSLayersStructure, TPMSStructure
from morphogen.models.transformed import TransformedStructure
from morphogen.models.transparent import TransparentDeadLeaves, TransparentDeadLeavesModel
from morphogen.models.tubules import Tubules, TubuleStructure
from morphogen.models.union import PrimitiveUnion
from morphogen.models.varieties import BooleanVarieties, SlabUnion
from morphogen.models.wheat import EndospermStructure, WheatEndosperm
from morphogen.models.widmanstatten import Widmanstatten
from morphogen.models.wood import WoodCells, WoodCellStructure

__all__ = [
    "EBSD",
    "TPMS",
    "AccumulativeStacking",
    "ActivatorInhibitorModel",
    "AffineStructure",
    "AggregateUnion",
    "AggregationModel",
    "AlternateFunction",
    "Anisotropy",
    "AperiodicTiling",
    "ArchimedeanKirigami",
    "AuxeticLattice",
    "BoneRemodelling",
    "BooleanAggregates",
    "BooleanCylinders",
    "BooleanFunction",
    "BooleanPolyhedra",
    "BooleanSpheres",
    "BooleanVarieties",
    "Bouligand",
    "BouligandStructure",
    "BoxAggregates",
    "BranchingNetwork",
    "CauweStructure",
    "CauweTessellation",
    "CellBooleanStructure",
    "CellularAutomatonModel",
    "Chocolate",
    "ChocolateBar",
    "ChocolateBarStructure",
    "ChocolateStructure",
    "ClusteredSpheres",
    "CoatedStructure",
    "Coating",
    "CoconutEndocarp",
    "CoconutStructure",
    "CoextrudedStructure",
    "Coextrusion",
    "CoffeeBed",
    "CoffeeBedStructure",
    "ColourDeadLeaves",
    "Combination",
    "Combined",
    "CompositeDeadLeaves",
    "CompositeLaminate",
    "Concrete",
    "ConditionalDeadLeaves",
    "CoupledAlternateFunction",
    "CoupledAlternateStructure",
    "CoxFunction",
    "CoxMosaicFunction",
    "CoxSpheres",
    "CrackNetwork",
    "Cracks",
    "CrossLinkedFibers",
    "CrossedLamellar",
    "CrossedLamellarStructure",
    "CurvedFibers",
    "DeadLeaves",
    "DeadLeavesFunction",
    "DeadLeavesModel",
    "DeadLeavesPacking",
    "DefectivePolycrystal",
    "DefectivePolycrystalModel",
    "DelaunayNetwork",
    "Dendrites",
    "DilutionFunction",
    "DistanceFieldFoam",
    "EndospermStructure",
    "FoamCoreStructure",
    "FoamCoreTube",
    "FractalSponge",
    "FractalStructure",
    "FruitTissue",
    "FruitTissueStructure",
    "FunctionTessellation",
    "GaussianExcursion",
    "GaussianField",
    "GaussianPhases",
    "GeodesicVoronoi",
    "GermGrainSpheres",
    "Graded",
    "GradedStructure",
    "Granular",
    "GranularAssembly",
    "HardcoreFibers",
    "HardcoreSpheres",
    "Harmonic",
    "HarmonicStructure",
    "HierarchicalBoolean",
    "HierarchicalFunction",
    "HierarchicalFunctionStructure",
    "HierarchicalLattice",
    "HierarchicalMosaic",
    "HierarchicalMosaicStructure",
    "HierarchicalStructure",
    "Hierarchy",
    "Honeycomb",
    "Hybrid",
    "HybridStructure",
    "HybridTokens",
    "HybridTokensStructure",
    "ImageModel",
    "ImageStructure",
    "InfluenceTessellation",
    "Interlocking",
    "IteratedDeadLeaves",
    "Kirigami",
    "KirigamiSheet",
    "Laguerre",
    "Laminate",
    "LatticeField",
    "LatticeGas",
    "LatticeGasStructure",
    "LayeredFibers",
    "LevelSetFoam",
    "LongFibers",
    "MarkovJump",
    "MarkovJumpFunction",
    "MeshParticles",
    "Microgen",
    "MicrogenStructure",
    "Microstructure",
    "Model",
    "MosaicFunction",
    "MosaicRandomFunction",
    "MultiBoolean",
    "MultivariateFunction",
    "MultivariateRandomFunction",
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
    "PatchyTileStructure",
    "PatchyTiles",
    "PenetrableSpheres",
    "PerforatedAuxetic",
    "PlateLattice",
    "PlateLatticeStructure",
    "PoissonFibers",
    "PoissonMosaic",
    "PoissonMosaicStructure",
    "PolyhedronUnion",
    "Precipitates",
    "PrimitiveUnion",
    "PrismaticCells",
    "PrismaticLayer",
    "PrismaticStructure",
    "RandomFunction",
    "RandomLaminate",
    "RandomLattice",
    "RandomTree",
    "RandomWalkFibers",
    "ReactionDiffusionModel",
    "Reconstruction",
    "RemodelledBone",
    "RestrictedFunction",
    "RestrictedRandomFunction",
    "RopeStructure",
    "RotatingUnits",
    "RoughnessTransfer",
    "Sandwich",
    "SandwichStructure",
    "ScaleRichBeams",
    "ScaleRichNetwork",
    "ScaleRichPlates",
    "ScaleRichStructure",
    "SeedCalibration",
    "SeededLaguerre",
    "SeededTessellation",
    "SequentialCoxBoolean",
    "SequentialCoxFunction",
    "ShapeStructure",
    "SheetIndentation",
    "SheetSurface",
    "SlabUnion",
    "SliceMixture",
    "SphereChains",
    "Spinodal",
    "SpinodalStructure",
    "Spinodoid",
    "SpinodoidStructure",
    "StackedStructure",
    "StaggeredComposite",
    "StaggeredStructure",
    "Steel",
    "StitStructure",
    "StitTessellation",
    "StitTree",
    "Strand",
    "StrandStructure",
    "StrutLattice",
    "Superalloy",
    "SuperposedStructure",
    "SuperposedTessellation",
    "Suture",
    "SutureStructure",
    "SwellingHoneycomb",
    "SwellingStructure",
    "TPMSLayers",
    "TPMSLayersStructure",
    "TPMSStructure",
    "Tessellation",
    "Tesserae",
    "TesseraeStructure",
    "TextileStructure",
    "ThickSlice",
    "ThinnedModel",
    "ThreePhaseBoolean",
    "TileAssembly",
    "TilingField",
    "TissueGrowth",
    "TissueStructure",
    "Titanium",
    "TransformedStructure",
    "TransparentDeadLeaves",
    "TransparentDeadLeavesModel",
    "TubuleStructure",
    "Tubules",
    "Voronoi",
    "WheatEndosperm",
    "Widmanstatten",
    "WireRope",
    "WoodCellStructure",
    "WoodCells",
    "WovenTextile",
    "calibrate_seeds",
    "get_model",
    "list_models",
    "model_from_config",
    "register",
]

__getattr__, __dir__ = _lazy.attributes(__name__)
