"""The beam models of lattice cells against their solid cells (Cadart et al. 2026, Table 3):
the effective stiffness of the periodic cell of a family of struts as a frame of beams
(:func:`~morphogen.lattices.analysis.effective_stiffness`, its joints ``none``,
``penalized`` or ``rigid``) and as a solid (the union of its struts with round caps,
voxelized and homogenized by the FFT solver with periodic conditions), and their relative
difference ``‖C_beam - C_solid‖ / ‖C_solid‖`` (Frobenius norms; morphoGen's Voigt order
with engineering shears for both).

The solid cell resolves its struts on ``shape`` voxels along its edge: a strut of radius
``r`` of a unit cell is ``2 r shape`` voxels across, and the stiffness of the voxels
converges from above as they shrink (Moulinec & Suquet 1998); take ``2 r shape`` above
ten or so. The volume of thin struts also jumps with the place of their axes on the grid, a
few percent, and their stiffness with it: ``corrected`` scales the stiffness by the true density
over that of the voxels, which leaves the error of the grid alone (theory.md §502). The true
density is the share of a million points of a Sobol sequence that lie in the struts, known to
about 2e-4.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import qmc

from morphogen.lattices.analysis import effective_stiffness, material_values
from morphogen.lattices.joints import JOINTS

#: The binary logarithm of the number of points that measure the density of a solid cell
POINTS = 20


def solid_stiffness(structure, material=None, *, units=None, shape: int = 96, tol=1e-6,
                    corrected: bool = False):  # fmt: skip
    """The effective stiffness (6 x 6) of the periodic cell of ``structure`` as a solid
    (its struts with round caps on ``shape`` voxels along its longest edge; FFT solver,
    the pores void) and the volume fraction of its image; ``corrected``: its true density, and
    the stiffness in proportion (see the module)."""
    from morphogen.domain import Domain
    from morphogen.homogenization import VOID, Material, homogenize

    young, poisson, _ = material_values(material, units)
    lower, upper = structure.lower, structure.upper
    domain = Domain(size=tuple(upper - lower), origin=tuple(lower), periodic=True)
    solid_cell = structure.realization(domain)
    image = solid_cell.voxelize(int(shape))
    solid = Material(young=young, poisson=poisson)
    res = homogenize(image, {0: VOID, 1: solid}, properties=["stiffness"], tol=tol)
    c = np.asarray(res["stiffness.periodic"]["tensor"], dtype=float)
    c, density = 0.5 * (c + c.T), float(np.asarray(image.data, dtype=bool).mean())
    if corrected:
        points = qmc.Sobol(3, seed=0).random_base2(POINTS) * (upper - lower) + lower
        true = float(np.mean(solid_cell.contains(points)))
        c, density = c * (true / density), true
    return c, density


def beam_versus_solid(
    families,
    radii,
    material=None,
    *,
    units=None,
    joints=JOINTS,
    shear="cowper",
    shape: int = 96,
    tol: float = 1e-6,
) -> list[dict]:
    """For each radius of ``radii`` (relative to the edge of the cell), the relative
    differences between the stiffness of the unit cell of ``families`` as beams (each kind
    of ``joints``) and as a solid (:func:`solid_stiffness`), the solid's density and
    Young's modulus ``E1``, and those of the beams."""
    from morphogen.lattices.structure import lattice_structure

    rows = []
    for r in np.atleast_1d(np.asarray(radii, dtype=float)):
        cell = lattice_structure((1, 1, 1), 1.0, families, float(r))
        c_solid, density = solid_stiffness(cell, material, units=units, shape=shape, tol=tol)
        norm = float(np.linalg.norm(c_solid))
        row = {"radius": float(r), "density": density, "E1_solid": _e1(c_solid)}
        for kind in joints:
            c_beam = effective_stiffness(cell, material, units=units, joints=kind, shear=shear)
            row[kind] = float(np.linalg.norm(c_beam.stiffness - c_solid)) / norm
            row[f"E1_{kind}"] = _e1(c_beam.stiffness)
        rows.append(row)
    return rows


def _e1(stiffness) -> float:
    return float(1.0 / np.linalg.inv(stiffness)[0, 0])
