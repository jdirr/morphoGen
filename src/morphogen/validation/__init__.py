"""Validation: experiments to set the models against, and the comparison of a simulation
with them.

* :mod:`morphogen.validation.mortar`: the three-point bending of six notched beams of
  mortar (:func:`mortar_beams`), shipped with their source, their licence and how they
  were processed, and the functions that fetch the raw files and process them again;
* :mod:`morphogen.validation.comparison`: the comparison of a simulated value with the
  measured one in the terms of the ASME V&V 20 standard: the comparison error ``E = S - D``,
  the standard uncertainty of the validation ``u_val`` (from the numerical, input and
  experimental uncertainties) and the interval ``E +- k u_val`` that holds the error of the
  model.

The verification of the code against reference solutions is elsewhere
(:mod:`morphogen.structures.verification`, :mod:`morphogen.benchmarks`); the docs page
*Verification and validation* sets them in one vocabulary.
"""

from morphogen.validation.comparison import (
    ValidationComparison,
    compare,
    input_uncertainty,
    numerical_uncertainty,
)
from morphogen.validation.mortar import (
    MORTAR_BEAMS,
    Beam,
    fetch_mortar_beams,
    loading_stiffness,
    mortar_beams,
    prepare_mortar_beams,
    read_raw_beam,
)

__all__ = [
    "MORTAR_BEAMS",
    "Beam",
    "ValidationComparison",
    "compare",
    "fetch_mortar_beams",
    "input_uncertainty",
    "loading_stiffness",
    "mortar_beams",
    "numerical_uncertainty",
    "prepare_mortar_beams",
    "read_raw_beam",
]
