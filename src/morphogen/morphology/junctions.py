"""What is left of the solid where two models merge: the junctions of the hybrids
(:mod:`morphogen.models.hybrid`) and of the arrangements of cells
(:mod:`morphogen.models.cell_arrangement`).

The transition between two models is where the weight of each passes from 0.9 to 0.1, within
``2.2 w`` of the surface between them (at most half a cell in an arrangement, half the radius
in a cylinder or a sphere).
:func:`junctions` cuts it in sections parallel to this surface — planes, cylinders or
spheres, one voxel apart — and measures, on the voxels of the structure:

* the **pieces that cross** it, from its first section to its last one (voxels that share a
  face). None: the two sides do not hold together there, whatever solid there is between
  them (``joined``);
* the **least section** of these pieces, a fraction of the area of the section: what carries
  a load across the transition. It is set beside that of each model alone in the same
  sections (``section_alone``, the smaller of the two), which a junction cannot be blamed for;
* the **density** of the transition, beside that of the two models mixed in proportion to
  their weights at each point (``density_mixed``).

::

    from morphogen.morphology.junctions import junctions

    for one in junctions(model.generate(domain, seed=1)):
        print(one)      # 0 | 1 across x: least section 0.112 (alone 0.151), density ...
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from morphogen.models.blending import BlendedStructure
from morphogen.models.cell_arrangement import CellArrangementStructure
from morphogen.models.hybrid import HybridStructure

#: The distance to the surface between two models, in widths, where the weight of one is 0.9
#: (half the radius at most, around a cylinder or in a sphere)
TRANSITION = 2.2
#: The voxels of the default grid, and the least number of them along the edge of a cell
#: beyond which it is not refined
_VOXELS = 6e6
_PER_CELL = 48


@dataclass(frozen=True)
class Junction:
    """The junction of two ``models`` (their ranks) ``across`` the surface between them,
    within ``reach`` of it (see the module): the least ``section`` of the solid that crosses
    it and that of the models alone (``section_alone``), its ``density`` and that of the
    models mixed (``density_mixed``), whether the two sides are ``joined``; ``faces``, the
    number of faces of cells where the two models meet so (all of them joined, the least
    section of them all, their mean densities), and the edge ``voxel`` of the voxels."""

    models: tuple[int, int]
    across: str
    reach: float
    section: float
    section_alone: float
    density: float
    density_mixed: float
    joined: bool
    faces: int
    voxel: float

    def __str__(self) -> str:
        where = f"{self.models[0]} | {self.models[1]} across {self.across}"
        if not self.joined:
            where += ": NOT JOINED"
        return (
            f"{where}: least section {self.section:.3f} (alone {self.section_alone:.3f}), "
            f"density {self.density:.3f} (mixed {self.density_mixed:.3f})"
        )

    def to_dict(self) -> dict:
        """The measures by name, for a table or a file."""
        return {
            "models": list(self.models),
            "across": self.across,
            "reach": self.reach,
            "section": self.section,
            "section_alone": self.section_alone,
            "density": self.density,
            "density_mixed": self.density_mixed,
            "joined": self.joined,
            "faces": self.faces,
            "voxel": self.voxel,
        }


def _pieces(solid: np.ndarray, wrapped=()) -> tuple[np.ndarray, int]:
    """The pieces of a solid (voxels that share a face), through the sides of the axes
    ``wrapped``: their labels and their number."""
    labels, n = ndimage.label(solid)
    if not n or not wrapped:
        return labels, n
    ends = [np.stack([np.take(labels, 0, axis=a).ravel(), np.take(labels, -1, axis=a).ravel()])
            for a in wrapped]  # fmt: skip
    pairs = np.concatenate([e[:, np.all(e > 0, axis=0)] for e in ends], axis=1)
    graph = coo_array((np.ones(pairs.shape[1]), pairs), shape=(n + 1, n + 1))
    count, same = connected_components(graph, directed=False)  # the void is a piece, 0
    return same[labels], count - 1


def _crossing(solid: np.ndarray, rank: np.ndarray, count: int, wrapped=()) -> np.ndarray:
    """The part of ``solid`` in the pieces that go from the first of the ``count`` sections
    to the last one; ``rank``: the section of each voxel, negative outside them all."""
    labels, n = _pieces(solid & (rank >= 0), wrapped)
    first = np.zeros(n + 1, dtype=bool)
    last = np.zeros(n + 1, dtype=bool)
    first[labels[rank == 0]] = True
    last[labels[rank == count - 1]] = True
    through = first & last
    through[0] = False
    return through[labels]


def _least(crossing: np.ndarray, rank: np.ndarray, count: int) -> float:
    """The least fraction of a section that ``crossing`` takes."""
    inside = rank >= 0
    area = np.bincount(rank[inside], minlength=count)
    return float(np.min(np.bincount(rank[inside], crossing[inside], minlength=count) / area))


def _grid_of(micro: BlendedStructure, voxel_size: float | None):
    if voxel_size is None:
        voxel_size = (micro.domain.volume / _VOXELS) ** (1.0 / 3.0)
        if isinstance(micro, CellArrangementStructure):
            edge = float(micro.cell_size.min())  # a whole number of voxels along it
            voxel_size = edge / min(_PER_CELL, max(1, int(edge / voxel_size)))
    return micro.grid(voxel_size=voxel_size)


def _mixed(weights, functions) -> np.ndarray:
    return sum(a * (f <= 0.0) for a, f in zip(weights, functions, strict=True))


def _of_hybrid(micro: HybridStructure, grid) -> list[Junction]:
    weights, functions, blend = micro.grid_fields(grid)
    h = float(max(grid.spacing))
    distance = micro.signed_distance(grid.center_points()).reshape(grid.shape)
    reach = TRANSITION * micro.width
    if micro.transition != "linear":  # the shells have an inner side
        reach = min(reach, 0.5 * micro.radius)
    reach = max(reach, 2.0 * h)
    if micro.transition == "linear":  # the planes of the voxels
        a = micro.axis
        along = distance[tuple(slice(None) if k == a else 0 for k in range(3))]
        planes = np.flatnonzero(np.abs(along) <= reach)
        rank = np.full(len(along), -1)
        rank[planes] = np.arange(len(planes))
        rank = np.broadcast_to(
            rank.reshape([-1 if k == a else 1 for k in range(3)]), grid.shape
        )  # fmt: skip
        count, across = len(planes), "xyz"[a]
    else:  # shells one voxel thick
        rank = np.floor((distance + reach) / h).astype(np.int64)
        rank[(distance < -reach) | (distance > reach)] = -1
        found = np.unique(rank[rank >= 0])  # a reach beyond the centre or the sides
        again = np.full(int(found.max(initial=0)) + 2, -1)
        again[found] = np.arange(len(found))
        rank, count = again[rank], len(found)
        across = (
            f"a cylinder about {'xyz'[micro.axis]}"
            if micro.transition == "cylindrical"
            else "a sphere"
        )
    if count < 2:
        raise ValueError("junctions: the transition is outside the domain")
    solid, inside = blend <= 0.0, rank >= 0
    section = _least(_crossing(solid, rank, count), rank, count)
    alone = min(_least(_crossing(f <= 0.0, rank, count), rank, count) for f in functions)
    density = float(solid[inside].mean())
    mixed = float(_mixed(weights, functions)[inside].mean())
    return [Junction((0, 1), across, reach, section, alone, density, mixed, section > 0, 1, h)]


def _of_cells(micro: CellArrangementStructure, grid) -> list[Junction]:
    weights, functions, blend = micro.grid_fields(grid)
    h = float(max(grid.spacing))
    solid = blend <= 0.0
    alone = [f <= 0.0 for f in functions]
    mixed = _mixed(weights, functions)
    counts = micro.cells.shape
    # the cell of each voxel along each axis, by its centre
    own = [np.minimum((np.arange(n) + 0.5) * c / n, c - 0.5).astype(int)
           for n, c in zip(grid.shape, counts, strict=True)]  # fmt: skip
    out = []
    for a in range(3):
        size, step = float(micro.cell_size[a]), float(grid.spacing[a])
        reach = min(max(TRANSITION * micro.width, 2.0 * h), 0.5 * size)
        across = [k for k in range(3) if k != a]
        wrapped = [k + 1 for k in range(2)] if micro.domain.periodic else []
        found: dict[tuple[int, int], list] = {}
        faces = micro.faces(a)
        for layer in np.unique(faces[:, a]):
            face = (layer + 1) * size  # from the lower side of the domain
            planes = np.arange(
                int(np.ceil((face - reach) / step - 0.5 - 1e-9)),
                int(np.floor((face + reach) / step - 0.5 + 1e-9)) + 1,
            )
            count = len(planes)
            slab = [
                np.moveaxis(np.take(field, np.mod(planes, grid.shape[a]), axis=a), a, 0)
                for field in (solid, mixed, *alone)
            ]
            below = np.take(micro.cells, layer, axis=a)
            above = np.take(micro.cells, (layer + 1) % counts[a], axis=a)
            for pair in np.unique(np.stack([below, above])[:, below != above].T, axis=0):
                met = (below == pair[0]) & (above == pair[1])
                open_ = met[np.ix_(own[across[0]], own[across[1]])]  # the voxels of the faces
                rank = np.where(open_, np.arange(count)[:, None, None], -1)
                pieces = [
                    _crossing(one, rank, count, wrapped)
                    for one in (slab[0], *(slab[2 + k] for k in pair))
                ]
                rows = found.setdefault(tuple(sorted(int(k) for k in pair)), [])
                for i, j in np.argwhere(met):  # each face
                    window = np.ix_(np.arange(count), own[across[0]] == i, own[across[1]] == j)
                    least = [float(p[window].mean(axis=(1, 2)).min()) for p in pieces]
                    rows.append((least[0], min(least[1:]), float(slab[0][window].mean()),
                                 float(slab[1][window].mean())))  # fmt: skip
        for pair, rows in sorted(found.items()):
            section, single, density, both = zip(*rows, strict=True)
            out.append(Junction(pair, "xyz"[a], reach, min(section), min(single),
                                float(np.mean(density)), float(np.mean(both)),
                                min(section) > 0, len(rows), h))  # fmt: skip
    return out


def junctions(micro, *, voxel_size: float | None = None) -> list[Junction]:
    """The junctions of a realization of a hybrid (one) or of an arrangement of cells (one
    for each pair of models that meet across each axis), measured on voxels of
    ``voxel_size`` (by default six million voxels, or 48 along the edge of a cell)."""
    if not isinstance(micro, (HybridStructure, CellArrangementStructure)):
        raise ValueError("junctions: of a hybrid or of an arrangement of cells "
                         "(models hybrid and cell_arrangement)")  # fmt: skip
    grid = _grid_of(micro, voxel_size)
    if isinstance(micro, HybridStructure):
        return _of_hybrid(micro, grid)
    return _of_cells(micro, grid)


def junction_columns(micro) -> dict[str, float]:
    """The measures of the weakest of the :func:`junctions` of a realization, for a table of
    realizations: the least section and that of the models alone there, the density of the
    lightest transition beside that of its models mixed, and whether all are joined (1 or
    0)."""
    found = junctions(micro)
    if not found:
        return {"junctions": 0.0}
    weakest = min(found, key=lambda one: one.section)
    lightest = min(found, key=lambda one: one.density / max(one.density_mixed, 1e-12))
    return {
        "junctions": float(len(found)),
        "junction_section": weakest.section,
        "junction_section_alone": weakest.section_alone,
        "junction_density": lightest.density,
        "junction_density_mixed": lightest.density_mixed,
        "junctions_joined": float(all(one.joined for one in found)),
    }
