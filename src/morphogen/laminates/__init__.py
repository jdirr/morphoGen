"""Laminates: plies of composites, fabrics, mats, 3D weaves, metals, ceramics and foams
stacked through the thickness, their stiffness, strength and panels, the choice of their
plies and stacking sequences by a genetic algorithm or by integer programming, and
filament-wound pressure vessels.

* :mod:`morphogen.laminates.plies`: the plies (:class:`Ply`) and their catalog;
* :mod:`morphogen.laminates.failure`: the failure criteria of plies in plane stress;
* :mod:`morphogen.laminates.clt`: the laminate (:class:`Laminate`), its stiffness
  ``[[A, B], [B, D]]`` and transverse shear, its stresses, its first-ply and last-ply
  failures, its panels (buckling, vibrations, deflection);
* :mod:`morphogen.laminates.holes`: the stress around a round or elliptic hole in closed form
  and the strength of the laminate that has one;
* :mod:`morphogen.laminates.optimize`: the choice of the plies and of their stacking
  under loads, strengths, buckling and design rules, by a genetic algorithm
  (:func:`~morphogen.laminates.optimize.optimize_laminate`) or proven by integer
  programming (:func:`~morphogen.laminates.optimize.milp_laminate`);
* :mod:`morphogen.laminates.vessels`: the netting analysis of filament-wound cylinders,
  geodesic isotensoid domes and the design of composite pressure vessels.
* :mod:`morphogen.laminates.wwfe`: the World-Wide Failure Exercise, its laminae, laminates
  and cases, the envelopes of failure of its laminates, and the scores of its ranking cases
  and of every test of its envelopes.
* :mod:`morphogen.laminates.delamination`: plies as solid-like shells and the cohesive
  interfaces that open between them (:class:`~morphogen.laminates.delamination.
  LaminatePlate`), the tests of delamination (double cantilever beam, end-notched flexure,
  mixed-mode bending) and their closed forms.
* :mod:`morphogen.laminates.cracking`: the stiffness of laminates whose plies are cracked and
  delaminated (:class:`~morphogen.laminates.cracking.CrackedLaminate`), and the growth of the
  cracks under load and cycles (:class:`~morphogen.laminates.cracking.CrackGrowth`).

The model ``composite_laminate`` (:class:`morphogen.models.CompositeLaminate`) makes a
laminate a microstructure of morphoGen.
"""

from morphogen.laminates.clt import Failure, Laminate, Layer, Progressive, Response
from morphogen.laminates.failure import CRITERIA, failure_index, strength_ratio
from morphogen.laminates.plies import CATALOG_NAMES, KINDS, Ply, catalog

__all__ = [
    "CATALOG_NAMES",
    "CRITERIA",
    "KINDS",
    "Failure",
    "Laminate",
    "Layer",
    "Ply",
    "Progressive",
    "Response",
    "catalog",
    "failure_index",
    "strength_ratio",
]
