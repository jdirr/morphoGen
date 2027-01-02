"""Mathematical morphology of the realizations on their implicit geometry.

The realizations of the models are random closed sets described exactly, at any point, by
the implicit functions of their phases (:mod:`morphogen.models.implicit`); voxel images
and meshes are cut from these functions afterwards. This package measures the
realizations on that geometry itself, so that the measures compare with the theory of
random closed sets without the bias of a discretization:

* :mod:`morphogen.morphology.balls`: the Minkowski functionals of unions of balls (volume,
  surface, integral of mean curvature, Euler characteristic) and of their plane sections,
  unions of discs (area, perimeter, Euler characteristic), exactly, from the power diagram
  and the dual complex of the balls;
* :mod:`morphogen.morphology.measures`: probes of any structure — points, pairs, segments,
  balls, lines — answered exactly by the functions of its phases (the fraction, the
  covariance, the Choquet capacities, the contact distributions, the chords, the specific
  surface by Crofton's formula), with the standard deviations of the estimators, and the
  measures of a realization beside the closed forms of its model;
* :mod:`morphogen.morphology.junctions`: what is left of the solid where two models merge, in
  a hybrid or between the cells of an arrangement: the least section of the pieces that
  cross, the density, whether the two sides hold together;
* :mod:`morphogen.morphology.identification`: models fitted to images and volumes, from
  their measures and the closed forms of the models (or their simulations), ranked by how
  well they reproduce what was not fitted;
* :mod:`morphogen.morphology.boolean_checks`: the checks of the hypothesis of a Boolean
  model on the capacities of an image (Jeulin 2021, §6.8), without simulations: the
  Steiner polynomials of convex grains, Miles' formulas, the infinite divisibility and no
  negative correlation, each with its error by the block jackknife;
* :mod:`morphogen.morphology.segmentation`: grey-level images and stacks turned into phases
  and particles (thresholds, the separation of touching particles), and the statistics of
  the particles that models of their own take;
* :mod:`morphogen.morphology.reconstruction`: structures rebuilt from their descriptors by
  gradient descent (the two-point probability at every lag, the lineal paths), towards the
  closed forms of a model or the measures of an image — a volume from a section;
* :mod:`morphogen.morphology.fibre_tracking`: the fibres of a unidirectional composite
  tracked through the slices of a scan, their centre lines, a realization of them and the
  parameters of the model ``long_fibers`` identified from them.
"""

from morphogen.morphology.balls import (
    BallUnion,
    DiscUnion,
    minkowski_functionals,
    section_discs,
    section_functionals,
    union_of_balls,
    union_of_discs,
)
from morphogen.morphology.junctions import Junction, junctions
from morphogen.morphology.measures import (
    Chords,
    Comparison,
    Curve,
    Estimate,
    capacity,
    chords,
    compare_with_theory,
    contact_distribution,
    covariance,
    crossings,
    dilation,
    first_hits,
    isotropic_directions,
    phase_function,
    phases_at,
    sample_points,
    specific_surface,
    volume_fraction,
)

__all__ = [
    "BallUnion",
    "Chords",
    "Comparison",
    "Curve",
    "DiscUnion",
    "Estimate",
    "Junction",
    "capacity",
    "chords",
    "compare_with_theory",
    "contact_distribution",
    "covariance",
    "crossings",
    "dilation",
    "first_hits",
    "isotropic_directions",
    "junctions",
    "minkowski_functionals",
    "phase_function",
    "phases_at",
    "sample_points",
    "section_discs",
    "section_functionals",
    "specific_surface",
    "union_of_balls",
    "union_of_discs",
    "volume_fraction",
]
