"""The analysis of a part grain by grain: each element has the stiffness and the thermal
expansion of the crystal of its grain.

The mesh knows the grain of each element and its orientation
(:func:`morphogen.mesh.grains.grain_mesh`). The analysis is that of
:mod:`morphogen.structures.problem`, with its conditions, its loads and its temperature; the
stresses jump across the grain boundaries, so that those at the nodes are averaged within each
grain alone, and a node of several grains takes the highest::

    alloy = Polycrystal(Material.cubic(259.6e3, 179.0e3, 109.6e3))
    part = mesh_cad("blade.step", size=1.0)
    grains = part_grains(part, 2.0, polycrystal=alloy, seed=1)
    mesh = grain_mesh(part, grains, order=2)
    result = analyze_grains(mesh, alloy, conditions)
    resolved_stresses(result).highest(10)

It is the reference of :func:`~morphogen.structures.grains.grain_stresses`, which estimates the
same means without meshing the grains, and the only one of the two where a grain is not small
before the part: a wall of a few grains, a notch of their size. It gives the stress inside the
grains too, at their boundaries and triple lines, where it grows with the refinement.
"""

from __future__ import annotations

import numpy as np

from morphogen.homogenization.localization import Polycrystal
from morphogen.orientations import euler_to_matrix
from morphogen.structures.grains import GrainStresses, PartGrains
from morphogen.structures.material import EffectiveMaterial
from morphogen.structures.problem import StructuralProblem, StructuralResult, solid_materials

__all__ = ["GrainProblem", "analyze_grains", "resolved_stresses"]


class GrainProblem(StructuralProblem):
    """The linear elastic static analysis of a part grain by grain (see the module): ``mesh``
    a :class:`~morphogen.io.cad.CadMesh` whose elements know their grain, ``materials`` the
    :class:`~morphogen.homogenization.localization.Polycrystal` of its solids (one for all, a
    list or a mapping of their names, where a solid without grains may have an ordinary
    material), and the ``conditions``, ``integration``, ``temperature`` and ``reference`` of
    :class:`~morphogen.structures.problem.StructuralProblem`."""

    jumps = True

    def __init__(self, mesh, materials, conditions=(), **options):
        tets = mesh.mesh
        if tets.cell is None or tets.orientations is None:
            raise ValueError(
                "GrainProblem: a mesh whose elements know their grain and the "
                "grains their orientation (morphogen.mesh.grains.grain_mesh)"
            )
        super().__init__(mesh, materials, conditions, **options)
        crystals = [m.cell if isinstance(m.cell, Polycrystal) else None for m in self.materials]
        solid = np.asarray(tets.phase, dtype=np.int64)
        in_grains = np.array([c is not None for c in crystals])[solid]
        if not in_grains.any():
            raise ValueError("GrainProblem: a Polycrystal among the materials")
        # a region for each grain of each solid, one for a solid without grains (cell -1)
        cell = np.where(in_grains, tets.cell, -1)
        n = int(tets.cell.max()) + 2
        pairs, regions = np.unique(solid * n + cell + 1, return_inverse=True)
        self._regions = np.ascontiguousarray(regions.reshape(-1), dtype=np.int64)
        self._owners = [(int(p // n), int(p % n) - 1) for p in pairs]
        self._stiffnesses = np.empty((len(pairs), 6, 6))
        self._strains = np.zeros((len(pairs), 6))
        for k, crystal in enumerate(crystals):
            own = np.flatnonzero(pairs // n == k)
            if crystal is None:
                self._stiffnesses[own] = self.materials[k].part_stiffness
                self._strains[own] = self.materials[k].thermal_strain
                continue
            angles = tets.orientations[pairs[own] % n - 1]
            self._stiffnesses[own] = crystal.stiffnesses(angles)
            if crystal.expands:
                self._strains[own] = crystal.expansions(angles)

    def _materials(self, materials) -> list[EffectiveMaterial]:
        def homogenized(m):
            return m.effective() if isinstance(m, Polycrystal) else m

        if isinstance(materials, dict):
            materials = {k: homogenized(m) for k, m in materials.items()}
        elif isinstance(materials, (list, tuple)):
            materials = [homogenized(m) for m in materials]
        else:
            materials = homogenized(materials)
        out = solid_materials(self.cad, materials)
        for m in out:
            if isinstance(m.cell, Polycrystal) and not np.allclose(
                m.rotation, np.eye(3), rtol=0.0, atol=1e-12
            ):
                raise ValueError(
                    "GrainProblem: the orientations of the grains in the axes of "
                    "the part, without a rotation of their material"
                )
        return out

    @property
    def regions(self) -> np.ndarray:
        """The region of each element: its grain in its solid, numbered from 0."""
        return self._regions

    def region_stiffnesses(self) -> np.ndarray:
        """The stiffness of the crystal of each region, in the axes of the part."""
        return self._stiffnesses

    def _expansions(self) -> np.ndarray:
        return self._strains

    def sections(self) -> list[tuple[str, str, np.ndarray, EffectiveMaterial]]:
        """The groups of elements that the inputs of the solvers write: the grains, each with
        its crystal turned."""
        order = np.argsort(self._regions, kind="stable")
        ends = np.cumsum(np.bincount(self._regions, minlength=len(self._owners)))
        out = []
        for (k, cell), own in zip(self._owners, np.split(order, ends[:-1]), strict=True):
            solid, material = self.cad.body.solids[k], self.materials[k]
            if cell < 0:
                out.append((f"SOLID_{k + 1}", f"solid {k + 1}: {solid.name}", own, material))
                continue
            angles = self.mesh.orientations[cell]
            grains = material.cell
            crystal = EffectiveMaterial(
                grains.crystal,
                rotation=euler_to_matrix(angles)[0],
                density=material.density,
                name=material.name,
                expansion=grains.crystal_expansion if grains.expands else None,
            )
            out.append(
                (
                    f"GRAIN_{k + 1}_{cell + 1}",
                    f"grain {cell} of the solid {k + 1}: {solid.name}",
                    own,
                    crystal,
                )
            )
        return out

    def solve(self, *, solver: str = "auto", tolerance: float = 1e-10) -> StructuralResult:
        """The solution (:class:`~morphogen.structures.problem.StructuralResult`): ``solver``
        and ``tolerance`` those of :meth:`StructuralProblem.solve
        <morphogen.structures.problem.StructuralProblem.solve>`."""
        return super().solve(solver=solver, tolerance=tolerance, local=False)


def analyze_grains(mesh, materials, conditions, **options) -> StructuralResult:
    """:class:`GrainProblem` of a mesh, its polycrystals and conditions, solved (``options``:
    ``solver`` and ``tolerance``, ``integration``, ``temperature`` and ``reference``)."""
    setup = {k: options.pop(k) for k in ("integration", "temperature", "reference")
             if k in options}  # fmt: skip
    return GrainProblem(mesh, materials, conditions, **setup).solve(**options)


def resolved_stresses(result: StructuralResult, macro: StructuralResult | None = None):
    """The mean strain and stress of each grain of an analysis grain by grain
    (:class:`~morphogen.structures.grains.GrainStresses`); ``macro``: the homogenized analysis
    of the same mesh, whose means over the grains are the macroscopic ones."""
    problem = result.problem
    if not isinstance(problem, GrainProblem):
        raise ValueError(
            "resolved_stresses: an analysis grain by grain (GrainProblem); "
            "grain_stresses estimates them from a homogenized one"
        )
    solids = [k for k, m in enumerate(problem.materials) if isinstance(m.cell, Polycrystal)]
    grains = PartGrains.of_mesh(problem.cad, solids=solids)
    if macro is not None and macro.mesh.n_elements != result.mesh.n_elements:
        raise ValueError("resolved_stresses: the homogenized analysis of the same mesh")
    changes = problem.element_changes()
    return GrainStresses(
        grains,
        problem.materials[solids[0]].cell,
        grains.means(result.strains(engineering=True)),
        grains.means(result.stress),
        None if macro is None else grains.means(macro.strains(engineering=True)),
        None if macro is None else grains.means(macro.stress),
        None if changes is None else grains.means(changes),
    )
