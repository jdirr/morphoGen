"""Lattices of several kinds of cells: another cell, or other radii, in each zone of a
structure (theory.md §500).

A kind of cell is its families of struts with their radii (and a material): cells of
:data:`morphogen.models.lattice.CELLS`, custom ones, or the struts and cables of a tensegrity
module (:mod:`morphogen.lattices.tensegrity`). :func:`cell_zones` draws the map of the kinds,
an array of their ranks over the cells:

``layers``
    the layers of cells across ``axis`` take the kinds in the ``order`` given, repeated;
``column``
    blocks of ``inner`` cells across ``axis``, through the whole structure, one within
    another: the kind 0 in the smallest, 1 in the next one, the last around;
``core``
    the same with boxes of ``inner`` cells, closed along the three axes;
``map``
    the kind of each cell, nested lists ``[x][y][z]``, repeated over the structure.

The blocks stand at the centre of the structure, or against its faces (``at``: ``min``,
``center`` or ``max`` along each axis): under a punch, say. :func:`zoned_lattice` builds the
structure (:func:`~morphogen.lattices.structure.lattice_structure`): a strut on the face
between two cells of different kinds has the mean of their radii where both hold its family,
else that of the cell that holds it; the cells of two kinds are joined at the nodes that they
have in common, and :func:`joined` counts these. :func:`strut_factors` gives to the struts the
joints fitted on each kind (:mod:`morphogen.lattices.jointfit`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from morphogen._utils import as_triplet
from morphogen.lattices.grading import axis_index
from morphogen.lattices.structure import LatticeStructure, family_spec, lattice_structure

#: The maps of zones that :func:`cell_zones` draws
PATTERNS = ("layers", "column", "core", "map")
#: The places of the inner blocks along an axis
PLACES = ("min", "center", "max")


@dataclass(frozen=True)
class CellKind:
    """A kind of cells: its ``families`` of struts (:func:`~morphogen.lattices.structure.
    family_spec`), a ``radius`` for each, the index of its ``material`` and its ``name``."""

    families: tuple
    radius: tuple
    material: int = 0
    name: str = ""

    def __post_init__(self):
        given = self.families
        given = given if isinstance(given, (list, tuple)) else [given]
        families = tuple(family_spec(f) for f in given)
        if not families or len(set(families)) != len(families):
            raise ValueError("kind: at least one family, each once")
        radius = np.asarray(self.radius, dtype=float)
        if radius.ndim == 0:
            radius = np.full(len(families), float(radius))
        if radius.shape != (len(families),) or np.any(radius < 0) or not np.any(radius > 0):
            raise ValueError("kind: a radius for each family, one of them above zero")
        object.__setattr__(self, "families", families)
        object.__setattr__(self, "radius", tuple(float(r) for r in radius))

    @property
    def mirrored(self) -> tuple:
        """The axes along which its cells repeat every two cells."""
        return tuple(sorted({a for f in self.families for a in f.mirrored}))

    def scaled(self, factor: float, name: str | None = None) -> CellKind:
        """The same cells, their radii times ``factor``."""
        radius = tuple(float(factor) * r for r in self.radius)
        return CellKind(self.families, radius, self.material, self.name if name is None else name)

    def cell(self, cell_size=1.0, materials=()) -> LatticeStructure:
        """Its periodic cell: one cell, or two along the axes where the next is its mirror
        image."""
        n = tuple(2 if a in self.mirrored else 1 for a in range(3))
        return lattice_structure(n, cell_size, self.families, self.radius,
                                 material=self.material, materials=materials)  # fmt: skip


def cell_kind(spec) -> CellKind:
    """A kind of cells from a :class:`CellKind` or the mapping of its fields (``families``,
    ``radius``, ``material``, ``name``), or from a tensegrity ``module`` (a name of
    :data:`~morphogen.lattices.tensegrity.MODULES`, with its ``orientation``, and, as
    :meth:`~morphogen.lattices.tensegrity.Tensegrity.families` takes them, the ``box`` of the
    cell, its ``offset`` and its ``links``), its ``radius`` the pair of its struts and
    cables."""
    if isinstance(spec, CellKind):
        return spec
    if not isinstance(spec, dict):
        raise ValueError("a kind of cells is a CellKind or a mapping of its fields")
    given = dict(spec)
    if "module" not in given:
        unknown = sorted(set(given) - set(CellKind.__dataclass_fields__))
        if unknown:
            raise ValueError(f"kind: unknown keys {unknown}")
        return CellKind(**given)
    from morphogen.lattices.tensegrity import MODULES, Tensegrity

    module = given.pop("module")
    if not isinstance(module, Tensegrity):
        if module not in MODULES:
            raise ValueError(f"module: one of {', '.join(MODULES)}")
        options = {"orientation": given.pop("orientation")} if "orientation" in given else {}
        module = MODULES[module](**options)
    place = {k: given.pop(k) for k in ("box", "offset", "links") if k in given}
    unknown = sorted(set(given) - {"radius", "material", "name"})
    if unknown:
        raise ValueError(f"kind: unknown keys {unknown}")
    given.setdefault("name", module.name)
    return CellKind(module.families(**place), **given)


def _blocks(inner, dimension: int, name: str) -> list:
    """The inner blocks (numbers of cells along each axis), from the smallest."""
    rows = np.atleast_2d(np.asarray(inner, dtype=np.int64))
    if rows.shape[1] != dimension or np.any(rows < 1):
        raise ValueError(f"{name}: blocks of {dimension} numbers of cells, one or several")
    if np.any(np.diff(rows, axis=0) < 0):
        raise ValueError(f"{name}: blocks one within another, from the smallest")
    return rows.tolist()


def cell_zones(
    cells,
    pattern: str = "layers",
    *,
    axis="z",
    order=None,
    inner=None,
    at="center",
    map=None,
) -> np.ndarray:
    """The rank of the kind of each of the ``cells`` of a structure (an array of their shape) by
    a ``pattern`` (see the module): ``layers`` (``axis``, ``order``: 0 and 1 in turn by
    default), ``column`` and ``core`` (``inner``: a block, or several from the smallest to the
    largest; ``at``: their place, one for all the axes, one per axis or a mapping by axis), or
    ``map``."""
    n = as_triplet(cells, "cells", positive=True, integer=True)
    if pattern not in PATTERNS:
        raise ValueError(f"zones: a pattern among {', '.join(PATTERNS)}")
    if pattern == "map":
        given = np.asarray(map, dtype=np.int64)
        if given.ndim != 3 or not given.size or given.min() < 0:
            raise ValueError("zones.map: the rank of the kind of each cell, [x][y][z]")
        if any(a % b for a, b in zip(n, given.shape, strict=True)):
            raise ValueError("zones.map: a whole number of maps along each axis")
        return np.tile(given, [a // b for a, b in zip(n, given.shape, strict=True)])
    a = axis_index(axis)
    if pattern == "layers":
        ranks = np.asarray([0, 1] if order is None else order, dtype=np.int64).reshape(-1)
        if not len(ranks) or ranks.min() < 0:
            raise ValueError("zones.order: the ranks of the kinds of the layers")
        shape = [1, 1, 1]
        shape[a] = n[a]
        return np.broadcast_to(ranks[np.arange(n[a]) % len(ranks)].reshape(shape), n).copy()
    if inner is None:
        raise ValueError(f"zones.inner: the cells of the inner blocks of a {pattern}")
    if isinstance(at, str):
        places = [at] * 3
    elif isinstance(at, dict):
        places = ["center"] * 3
        for key, value in at.items():
            places[axis_index(key)] = value
    else:
        places = list(at)
    if len(places) != 3 or any(p not in PLACES for p in places):
        raise ValueError(f"zones.at: {', '.join(PLACES)}, one or one per axis")
    across = [c for c in range(3) if c != a]
    blocks = _blocks(inner, 3 if pattern == "core" else 2, "zones.inner")
    out = np.full(n, len(blocks), dtype=np.int64)
    for rank in reversed(range(len(blocks))):
        size = list(n)
        for c, value in zip(range(3) if pattern == "core" else across, blocks[rank], strict=True):
            size[c] = value
        window = []
        for c in range(3):
            gap = n[c] - size[c]
            if gap < 0:
                raise ValueError("zones.inner: blocks within the structure")
            if places[c] == "center" and gap % 2:
                raise ValueError(
                    f"zones.inner: a centred block of {size[c]} cells among {n[c]} along "
                    f"{'xyz'[c]}: both even or both odd"
                )
            start = {"min": 0, "center": gap // 2, "max": gap}[places[c]]
            window.append(slice(start, start + size[c]))
        out[tuple(window)] = rank
    return out


def zoned_lattice(
    cells,
    cell_size,
    kinds,
    zones=None,
    *,
    origin=(0.0, 0.0, 0.0),
    gradients=None,
    materials=(),
) -> LatticeStructure:
    """A lattice structure of ``cells`` cells of ``cell_size``, each of one of the ``kinds``
    (:func:`cell_kind`), as the map ``zones`` says: an array of ranks, the settings of
    :func:`cell_zones` (``pattern`` and its own), or a function of the centres of the cells
    (None for a single kind).
    The ``gradients`` of the radii multiply those of the kinds. The kinds of the cells are kept
    in its ``metadata`` (:func:`zones_of`)."""
    n = as_triplet(cells, "cells", positive=True, integer=True)
    kinds = [cell_kind(k) for k in (kinds if isinstance(kinds, (list, tuple)) else [kinds])]
    count = int(np.prod(n))
    if zones is None:
        if len(kinds) > 1:
            raise ValueError("zoned_lattice: the zones of its kinds of cells")
        zones = np.zeros(n, dtype=np.int64)
    if isinstance(zones, dict):
        zones = cell_zones(n, **zones)
    elif callable(zones):
        base = lattice_structure(n, cell_size, kinds[0].families, kinds[0].radius, origin=origin,
                                 gradients=_of_sizes(gradients))  # fmt: skip
        zones = zones(base.cell_centres())
    rank = np.asarray(zones, dtype=np.int64)
    if rank.shape != tuple(n) and rank.shape != (count,):
        raise ValueError(f"zones: the rank of the kind of each cell, an array of shape {n}")
    rank = rank.reshape(-1)
    if rank.min() < 0 or rank.max() >= len(kinds):
        raise ValueError(f"zones: ranks from 0 to {len(kinds) - 1}")
    families = []
    for k in kinds:
        families += [f for f in k.families if f not in families]
    radii = np.zeros((count, len(families)))
    material = np.zeros(count, dtype=np.int64)
    for r, kind in enumerate(kinds):
        mine = rank == r
        material[mine] = kind.material
        for f, value in zip(kind.families, kind.radius, strict=True):
            radii[mine, families.index(f)] = value
    out = lattice_structure(n, cell_size, families, radii, origin=origin, gradients=gradients,
                            material=material, materials=materials)  # fmt: skip
    names = [k.name or f"kind {r}" for r, k in enumerate(kinds)]
    out.metadata["kinds"] = names
    out.metadata["zones"] = rank.tolist()
    return out


def _of_sizes(gradients):
    """The gradients of the sizes of the cells alone."""
    from morphogen.lattices.grading import gradients_of

    return [g for g in gradients_of(gradients) if g.property == "cell_size"]


def zones_of(structure) -> np.ndarray:
    """The rank of the kind of each cell of a zoned structure (one value per cell)."""
    if "zones" not in structure.metadata:
        raise ValueError("zones_of: a structure of zoned_lattice")
    return np.asarray(structure.metadata["zones"], dtype=np.int64)


def kind_cells(structure) -> list[LatticeStructure]:
    """The periodic cell of each kind of cells of a structure: its first cell of that kind (the
    first one, for a structure of :func:`~morphogen.lattices.structure.lattice_structure`),
    or the two along the axes where the next is its mirror image."""
    rank = np.zeros(structure.n_cells, dtype=np.int64)
    if "zones" in structure.metadata:
        rank = zones_of(structure)
    out = []
    for r in range(int(rank.max()) + 1):
        mine = np.flatnonzero((rank == r) & structure.present)
        if not len(mine):
            raise ValueError(f"kind_cells: no cell of the kind {r}")
        first = int(mine[0])
        ijk = structure.cell_indices()[first]
        size = [float(np.diff(e)[k]) for e, k in zip(structure.edges, ijk, strict=True)]
        radii = structure.cell_radii[first]
        held = [f for f, v in zip(structure.families, radii, strict=True) if v > 0]
        kind = CellKind(tuple(held), tuple(radii[radii > 0]), int(structure.cell_material[first]))
        out.append(kind.cell(tuple(size), structure.materials))
    return out


def strut_factors(structure, values) -> np.ndarray:
    """One value per strut from one ``value`` per kind of cells of a zoned structure: the mean
    of those of the cells that share the strut (the factors of the joints fitted on each kind,
    for :func:`~morphogen.lattices.analysis.analyze` and the other analyses)."""
    values = np.asarray(values, dtype=float).reshape(-1)
    rank = zones_of(structure)
    if len(values) <= rank.max():
        raise ValueError("strut_factors: one value per kind of cells")
    s = structure._sharing_present()
    held = s >= 0
    own = values[rank[np.maximum(s, 0)]]
    return np.where(held, own, 0.0).sum(axis=1) / np.maximum(held.sum(axis=1), 1)


def joined(structure) -> dict:
    """How the cells of different kinds hold together: the number of nodes that struts of two
    kinds of cells share, by pair of ranks, and the number of connected parts of the
    structure."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    rank = zones_of(structure)
    s = structure._sharing_present()
    strut, column = np.nonzero(s >= 0)
    kind = rank[s[strut, column]]
    touch = np.zeros((structure.n_nodes, int(rank.max()) + 1), dtype=bool)
    for end in (0, 1):
        touch[structure.struts[strut, end], kind] = True
    pairs = {}
    for a in range(touch.shape[1]):
        for b in range(a + 1, touch.shape[1]):
            both = int((touch[:, a] & touch[:, b]).sum())
            if both:
                pairs[(a, b)] = both
    i, j = structure.struts.T
    n = structure.n_nodes
    graph = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    return {"nodes": pairs, "parts": int(connected_components(graph, directed=False)[0])}


__all__ = [
    "PATTERNS",
    "CellKind",
    "cell_kind",
    "cell_zones",
    "joined",
    "kind_cells",
    "strut_factors",
    "zoned_lattice",
    "zones_of",
]
