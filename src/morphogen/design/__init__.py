"""Combinatorial design: tile assemblies, strut frameworks and search algorithms.

* :mod:`morphogen.design.tiles`: tile sets with labelled faces (polarized blocks of
  combinatorial metamaterials, pipe networks), rotations, geometry of assemblies;
* :mod:`morphogen.design.csp`: compatible assemblies by wave function collapse with
  backtracking, exact counting and uniform sampling by transfer matrices, exact count
  of polarized-block assemblies;
* :mod:`morphogen.design.frames`: periodic pin-jointed frameworks, random dilution and
  perturbation, Maxwell-Calladine rigidity analysis;
* :mod:`morphogen.design.search`: simulated annealing, genetic algorithm, inverse
  design of cellular-automaton rules;
* :mod:`morphogen.design.adjoint`: inverse design by a neural adjoint over categorical
  and continuous variables: a surrogate network of the descriptors of designs, inverted
  from many starts through a Gumbel-softmax relaxation of the categories.
* :mod:`morphogen.design.checks`: the errors of a surrogate on whole designs it was not shown,
  for each descriptor, against those of the mean, of an affine fit and of the nearest design;
* :mod:`morphogen.design.patches`: designs of patchy polygons (patches at the sites of their
  edges), counted and listed up to rotations and reflections (Burnside's lemma);
* :mod:`morphogen.design.pixels`: pixelated cells, the solid quadrants of ``n x n`` pixels
  whose mirror images make a periodic cell in one piece, listed completely.
"""

from morphogen.design.adjoint import (
    CyclicBlocks,
    DesignSpace,
    Inversion,
    Network,
    Surrogate,
    design_groups,
    gumbel_softmax,
    invert,
    split_designs,
    train_surrogate,
)
from morphogen.design.checks import SurrogateCheck, check_surrogate, cross_check
from morphogen.design.csp import (
    TransferMatrix,
    count_assemblies,
    count_polarized_blocks,
    sample_uniform,
    wave_function_collapse,
)
from morphogen.design.frames import Framework
from morphogen.design.patches import (
    canonical_design,
    count_designs,
    edge_codes,
    parse_design,
    patch_designs,
)
from morphogen.design.pixels import (
    canonical_quadrant,
    count_pixel_quadrants,
    format_quadrant,
    is_valid_quadrant,
    mirrored_cell,
    parse_quadrant,
    pixel_quadrants,
)
from morphogen.design.search import (
    RuleFit,
    SearchResult,
    descriptor_cost,
    fit_rule,
    genetic_algorithm,
    simulated_annealing,
    structure_descriptors,
)
from morphogen.design.tiles import TILE_SETS, TileSet, pipe_tiles, polarized_blocks

__all__ = [
    "TILE_SETS",
    "CyclicBlocks",
    "DesignSpace",
    "Framework",
    "Inversion",
    "Network",
    "RuleFit",
    "SearchResult",
    "Surrogate",
    "SurrogateCheck",
    "TileSet",
    "TransferMatrix",
    "canonical_design",
    "canonical_quadrant",
    "check_surrogate",
    "count_assemblies",
    "count_designs",
    "count_pixel_quadrants",
    "count_polarized_blocks",
    "cross_check",
    "descriptor_cost",
    "design_groups",
    "edge_codes",
    "fit_rule",
    "format_quadrant",
    "genetic_algorithm",
    "gumbel_softmax",
    "invert",
    "is_valid_quadrant",
    "mirrored_cell",
    "parse_design",
    "parse_quadrant",
    "patch_designs",
    "pipe_tiles",
    "pixel_quadrants",
    "polarized_blocks",
    "sample_uniform",
    "simulated_annealing",
    "split_designs",
    "structure_descriptors",
    "train_surrogate",
    "wave_function_collapse",
]
