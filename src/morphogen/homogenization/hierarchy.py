"""Homogenization of hierarchical structures, scale by scale (theory.md §137).

A hierarchy (:mod:`morphogen.models.hierarchy`) is homogenized from its smallest level
up. The periodic cell of the last level is voxelized and homogenized with the materials
of its phases (FFT solver, periodic conditions); its effective law — stiffness,
transport tensors, thermal expansion, density — becomes the material of the phase it
fills in the cell of the level above, turned in each element of that level by its frame
(the elements are the grains of the solver, the rotations of their frames their
orientations), and so on up to the first level, whose effective law is that of the whole
structure: four or five small problems in the place of one that no voxel grid holds.

Iterated homogenization is exact when the scales separate, each cell small before the
members of the level above it (Bensoussan, Lions & Papanicolaou 1978; Lakes 1993):
exactly for laminates of laminates, whose effective tensors are those of the iterated
formula of lamination (Milton 2002, ch. 9), the layers of each level fine before those
of the level above. Where the scales are close, the levels interact and the iterated law
is an approximation, which a voxel image of a few levels (``depth``) checks.

References: A. Bensoussan, J.-L. Lions, G. Papanicolaou, Asymptotic Analysis for
Periodic Structures (1978); R. Lakes, Nature 361 (1993) 511; G. W. Milton, The Theory of
Composites (2002).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from morphogen.homogenization.materials import TRANSPORT, Material
from morphogen.homogenization.postprocess import engineering_constants
from morphogen.image import VoxelImage
from morphogen.orientations import matrix_to_euler

log = logging.getLogger("morphogen")

#: The tensors that a level passes to the level above: the stiffness, its thermal
#: expansion and the tensor of each transport phenomenon
LEVEL_TENSORS = (
    "stiffness",
    "thermal_expansion",
    *(f"{name}_tensor" for name in TRANSPORT.values()),
)
#: The field of a material that holds the tensor of each transport phenomenon
_FIELDS = {f"{name}_tensor": name for name in TRANSPORT.values()}
_FIELDS["conductivity_tensor"] = "conductivities"


@dataclass
class LevelLaw:
    """The effective law of the cell of one level of a hierarchy, in the axes of that
    cell: the ``level`` (0 the first), the ``shape`` of its voxel image, the volume
    ``fractions`` of the phases of the hierarchy in it (the phase that the level below
    fills shared as the phases of that level are), its ``tensors`` (by the names
    of :data:`LEVEL_TENSORS`), its ``density``, the :class:`Material` that it is in the
    level above, and the ``results`` of :func:`~morphogen.homogenization.apparent.
    homogenize` for its cell (``"stiffness.periodic"``...: the tensors with their constants)."""

    level: int
    shape: tuple[int, int, int]
    fractions: dict[int, float]
    tensors: dict[str, np.ndarray]
    density: float | None
    material: Material
    results: dict = field(default_factory=dict)

    @property
    def stiffness(self) -> np.ndarray | None:
        return self.tensors.get("stiffness")

    def entries(self) -> dict[str, float]:
        """Scalar entries: the engineering constants of the stiffness, the diagonal of
        each transport tensor and of the expansion, the density and the phase fractions."""
        out: dict[str, float] = {}
        if self.stiffness is not None:
            out.update(engineering_constants(self.stiffness))
        for name, tensor in self.tensors.items():
            if name == "stiffness":
                continue
            base = name.removesuffix("_tensor")
            for i in range(3):
                out[f"{base}_{i + 1}{i + 1}"] = float(tensor[i, i])
        if self.density is not None:
            out["density"] = float(self.density)
        for phase, value in self.fractions.items():
            out[f"fraction_{phase}"] = float(value)
        return out


@dataclass
class HierarchyLaw:
    """The effective laws of the levels of a hierarchy, homogenized from the smallest up
    (:func:`homogenize_levels`): ``levels[0]`` is that of the first level, the effective
    law of the whole structure."""

    levels: list[LevelLaw]

    @property
    def effective(self) -> LevelLaw:
        return self.levels[0]

    def entries(self) -> dict[str, float]:
        """The entries of the effective law, and those of each level below the first
        (``level_k_E1``...)."""
        out = dict(self.effective.entries())
        for law in self.levels[1:]:
            out.update({f"level_{law.level}_{k}": v for k, v in law.entries().items()})
        return out

    def to_dict(self) -> dict:
        out: dict = {"entries": self.entries()}
        for law in self.levels:
            out[f"level_{law.level}"] = {
                "shape": list(law.shape),
                "tensors": {k: v.tolist() for k, v in law.tensors.items()},
                "fractions": {str(k): v for k, v in law.fractions.items()},
            }
        return out


def _material(tensors: dict[str, np.ndarray], density: float | None) -> Material:
    """The anisotropic material of the effective tensors of a cell."""
    kwargs: dict = {"density": density}
    stiffness = tensors.get("stiffness")
    if stiffness is not None:
        kwargs["stiffness"] = tuple(map(tuple, np.asarray(stiffness, dtype=float)))
        kwargs["symmetry"] = "anisotropic"
    for name, tensor in tensors.items():
        if name == "stiffness":
            continue
        value = tuple(map(tuple, np.asarray(tensor, dtype=float)))
        if name == "thermal_expansion":
            kwargs["expansion"] = value
        else:
            kwargs[_FIELDS[name]] = value
    return Material(**kwargs)


def _shapes(shape, count: int) -> list:
    """The voxels along the longest edge of the cell of each level (one value for all)."""
    if np.ndim(shape) == 0:
        return [int(shape)] * count
    values = [int(v) for v in shape]
    if len(values) != count:
        raise ValueError(f"shape: one value per level ({count}), or one for all")
    return values


def homogenize_levels(structure, materials: dict[int, Material], *,
                      properties=("stiffness",), shape=32, depth: int | None = None,
                      solver: str = "auto", tol: float = 1e-8, maxiter: int | None = None,
                      device: str = "cpu") -> HierarchyLaw:  # fmt: skip
    """The effective law of a hierarchy (a :class:`~morphogen.models.hierarchy.
    HierarchicalStructure`, or its model, generated in a unit cube), homogenized level by
    level from the smallest (see the module): ``materials`` gives the materials of the
    phases of the hierarchy (its pores, its solid...; the phase that a level fills takes
    the effective law of that level), ``properties`` the tensors computed at each level
    (:data:`LEVEL_TENSORS`; ``thermal_expansion`` with the stiffness), ``shape`` the
    voxels along the longest edge of the cell of each level (the domain for the first;
    one value, or one per level from the first), ``depth`` the deepest level homogenized
    (the phase it fills then takes its own material in ``materials``). FFT solver with
    periodic conditions (``solver``, ``tol``, ``maxiter``, ``device``): the first level
    is that of a periodic domain. :class:`HierarchyLaw`."""
    from morphogen.domain import Domain
    from morphogen.homogenization.apparent import homogenize
    from morphogen.models.base import Model

    if isinstance(structure, Model):
        structure = structure.generate(Domain.cube(1.0, periodic=True))
    names = [str(p) for p in properties]
    unknown = sorted(set(names) - set(LEVEL_TENSORS))
    if unknown:
        raise ValueError(f"properties: tensors of {LEVEL_TENSORS}, not {unknown}")
    if "thermal_expansion" in names and "stiffness" not in names:
        names.insert(0, "stiffness")
    last = structure.depth if depth is None else max(0, min(int(depth), structure.depth))
    shapes = _shapes(shape, last + 1)
    laws: list[LevelLaw] = []
    effective: Material | None = None
    inner: dict[int, float] = {}  # the fractions of the phases in the cell of the level below
    for k in range(last, -1, -1):
        part = structure.parts[k]
        grid = part.grid(shape=shapes[k])
        raw = np.asarray(part.voxelize(grid=grid).data, dtype=np.uint8)
        pores = structure.levels[k - 1].pores if k >= 1 else 0
        fill = structure.levels[k].fill if k < last else None
        below = structure.levels[k] if k < last else None
        phases = [int(p) for p in np.unique(raw)]
        table: dict[int, Material] = {}
        fractions: dict[int, float] = {}
        for p in phases:
            share = float(np.mean(raw == p))
            if fill is not None and p == fill:
                table[p] = effective
                for label, f in inner.items():
                    fractions[label] = fractions.get(label, 0.0) + share * f
                continue
            label = pores if p == 0 else p
            if label not in materials:
                raise ValueError(f"level {k}: no material for the phase {label} of the "
                                 f"hierarchy (materials of {sorted(materials)})")  # fmt: skip
            table[p] = materials[label]
            fractions[label] = fractions.get(label, 0.0) + share
        grains = orientations = None
        if below is not None and below.rotations is not None and fill in phases:
            inside = raw == fill
            pts = grid.center_points().reshape(*raw.shape, 3)[inside]
            element, _ = structure.elements(k).of(pts)
            labels = np.zeros(raw.shape, dtype=np.int64)
            labels[inside] = np.where(element < 0, 0, element)
            grains = labels
            orientations = matrix_to_euler(below.rotations)
        image = VoxelImage.from_grid(raw, grid, name="phase")
        out = homogenize(image, table, properties=names, solver=solver, tol=tol,
                         maxiter=maxiter, grains=grains, orientations=orientations,
                         device=device)  # fmt: skip
        tensors = {name: np.asarray(out[f"{name}.periodic"]["tensor"], dtype=float)
                   for name in names}  # fmt: skip
        densities = [m.density for m in table.values() if m is not None and not m.void]
        density = None
        if all(d is not None for d in densities) and densities:
            density = float(sum(np.mean(raw == p) * (0.0 if table[p].void else table[p].density)
                                for p in phases))  # fmt: skip
        effective = _material(tensors, density)
        inner = dict(sorted(fractions.items()))
        results = {f"{name}.periodic": out[f"{name}.periodic"] for name in names}
        laws.append(LevelLaw(k, tuple(int(n) for n in raw.shape), inner, tensors, density,
                             effective, results))  # fmt: skip
        log.info("hierarchy: level %d homogenized on %s voxels", k, raw.shape)
    return HierarchyLaw(laws[::-1])
