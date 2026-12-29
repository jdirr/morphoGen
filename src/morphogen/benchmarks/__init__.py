"""Benchmarks open to every code: the apparent properties of periodic cells, and the
descriptors of images.

Three benchmarks of properties, each a few cases given by their exact geometry, their materials
and the quantities to report with their units (:mod:`morphogen.benchmarks.definitions`):

* ``spheres``: the stiffness and the conductivity of glass spheres in an epoxy, a simple
  cubic array and a random packing of 50 spheres;
* ``lattices``: the stiffness, its anisotropy and the stresses of the octet truss and of
  the sheet gyroid;
* ``flow``: the permeability of arrays and of a random packing of spheres to a Stokes
  flow.

:func:`solve` computes them with morphoGen; :func:`write_inputs` writes the inputs of
other codes (the exact geometry, images, meshes); :func:`template`, :func:`read_results`
and :func:`check` hold, read and check results files against the references
(:func:`references`).

A fourth one, ``descriptors``, scores any list of numbers measured on images by what it says of
their structure and of their conductivity: its images are in
:mod:`morphogen.benchmarks.structures`, its scores and its results files in
:mod:`morphogen.benchmarks.descriptors`. See the page ``docs/benchmarks.md``.
"""

from morphogen.benchmarks import descriptors, structures
from morphogen.benchmarks.definitions import (
    NAMES,
    VERSION,
    Benchmark,
    Case,
    Quantity,
    benchmark,
    benchmarks,
    microstructure,
)
from morphogen.benchmarks.inputs import protocol, write_inputs
from morphogen.benchmarks.results import (
    check,
    compare,
    format_rows,
    read_results,
    references,
    summary,
    template,
    template_text,
    write_results,
)
from morphogen.benchmarks.solve import METHODS, QUICK, RESOLUTIONS, document, solve

__all__ = [
    "METHODS",
    "NAMES",
    "QUICK",
    "RESOLUTIONS",
    "VERSION",
    "Benchmark",
    "Case",
    "Quantity",
    "benchmark",
    "benchmarks",
    "check",
    "compare",
    "descriptors",
    "document",
    "format_rows",
    "microstructure",
    "protocol",
    "read_results",
    "references",
    "solve",
    "structures",
    "summary",
    "template",
    "template_text",
    "write_inputs",
    "write_results",
]
