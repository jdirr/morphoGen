"""Panels and shells of variable stiffness and thickness, by the method of Ritz: the plates
of graded architectures and of tow-steered laminates over rectangular panels, and layered
shells in three dimensions, curved, of variable kinematics, through finite rotations
(after Oliveri and Weaver 2027); and the flat shell elements of folded walls.

* :mod:`morphogen.shells.materials`: the materials of layers and plies in their axes
  (orthotropic, of any anisotropy, a morphoGen material, a homogenized stiffness) and the
  layers (:class:`~morphogen.shells.materials.Layer`: a material, a thickness and an
  angle, each varying over the panel or the shell);
* :mod:`morphogen.shells.paths`: the fields over panels and shells: steered fibre paths,
  the thickness of tows sheared, angles fitted to points, functions of the parameters;
* :mod:`morphogen.shells.fields`: the stiffness of a plate varying over a panel (graded
  architectures interpolated in their parameter, laminates by the classical theory, any
  function);
* :mod:`morphogen.shells.panel`: rectangular panels of such plates: the conditions of
  their edges in and out of their plane, their static response, buckling from the state
  before it, vibrations and paths of large deflection (von Kármán);
* :mod:`morphogen.shells.continuation`: the arc-length method, through limit points and
  snap-backs;
* :mod:`morphogen.shells.surfaces`: the reference surfaces of shells (planes, cylinders,
  rings, rational B-spline and Bézier patches, any mapping);
* :mod:`morphogen.shells.solid`: layered shells in three dimensions of variable
  kinematics, the strains of Green and Lagrange, supports by penalty, statics, buckling,
  vibrations and paths in finite rotations, assembled by sum factorization;
* :mod:`morphogen.shells.elements`: flat shell finite elements of four nodes, for walls
  that fold (tubes, boxes, skins; the walls of :mod:`morphogen.lattices.walls`);
* :mod:`morphogen.shells.cases`: the cases of Oliveri and Weaver (2027) and their
  reference values.

The names of the modules are imported when first used:
``from morphogen.shells.panel import Panel``.
"""
