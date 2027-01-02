"""Arrangements of cells: blocks of cells in which each cell follows one of several models —
layers that alternate, a column or a core of other cells, or a map of the cells.

A lattice of one cell carries its load in one way. Blocks that mix two or three kinds of
cells — stiff and compliant layers, a dense core in a light one — are built to combine
theirs. An arrangement cuts the domain into cells of ``cell_size``, gives each of them one of
the ``models``, and blends the models where cells of different kinds meet, so that their
walls and struts merge into each other.

**Patterns** (``pattern``):

* ``layers``: the layers of cells across ``axis`` take the models in the ``order`` given,
  repeated (by default one layer of each in turn);
* ``column``: ``inner`` cells across ``axis``, at the centre of the section and through the
  whole length, of the first model, in a block of the second;
* ``core``: a box of ``inner`` cells at the centre of the block, of the first model, in the
  second;
* ``map``: the model of each cell, nested lists ``map[x][y][z]`` of their ranks, repeated
  over the domain if it holds a whole number of maps. Columns and cores of any shape, a
  checkerboard (``[[[0, 1], [1, 0]], [[1, 0], [0, 1]]]``) and arrangements of three models or
  more are maps.

The models are numbered from 0, the first of ``models``.

**The weights.** Along each axis, a cell ``c`` between the coordinates ``x_c`` and ``x_(c+1)``
has the profile::

    b_c(x) = S((x - x_c) / w) - S((x - x_(c+1)) / w),       S(t) = 1 / (1 + exp(-t)),

``w`` the ``width`` of the transitions: 1 in the cell, 0 beyond, one half on its faces. The
profiles of all the cells add up to 1 everywhere, those at the ends of a block that does not
repeat extending beyond it; in a periodic domain they repeat with it. The weight of a model is
the sum, over its cells, of the products of their profiles along the three axes::

    alpha_i(x, y, z) = sum_(cells c of i) b_(c_x)(x) b_(c_y)(y) b_(c_z)(z)

Two halves give the weight of the linear transition of a hybrid, and cells of one kind side by
side have no transition between them: the models run through them. The functions are then
blended, at the level that keeps the density of the mixture or not (``junction``), as
:mod:`morphogen.models.blending` explains.

Each model is realized once in the whole domain, and shows in its cells: a lattice whose cell
is that of the arrangement (or a whole part of it) has whole cells there. The arrangement is
periodic if all its models are. :func:`morphogen.morphology.junctions.junctions` measures what
the cells of two kinds have in common, and whether they hold together;
:func:`morphogen.homogenization.block_crushing.block_curves` estimates the curve of a crushed
block from those of its models.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.special import expit

from morphogen._utils import check_positive
from morphogen.domain import Domain, Grid
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.blending import BlendedStructure, blend_settings, check_blended, realize
from morphogen.seeding import SeedLike

PATTERNS = ("layers", "column", "core", "map")
#: The distance from a face, in widths, beyond which its transition is over (e^-40)
_REACH = 40.0


def _profiles(x: np.ndarray, first: np.ndarray, count: int, size: float, width: float,
              periodic: bool) -> np.ndarray:  # fmt: skip
    """The profiles along one axis, at the coordinates ``x`` (points) from the lower face of
    the domain, of the cells of ranks ``first`` (cells, points) — not wrapped in a periodic
    domain of ``count`` cells of edge ``size``, where each is one image of its cell."""
    lower = expit((x - first * size) / width)
    upper = expit((x - (first + 1) * size) / width)
    if not periodic:  # the cells at the ends go on beyond the block
        lower = np.where(first <= 0, 1.0, lower)
        upper = np.where(first >= count - 1, 0.0, upper)
        outside = (first < 0) | (first >= count)
        return np.where(outside, 0.0, lower - upper)
    return lower - upper


@register_kind
class CellArrangementStructure(BlendedStructure):
    """Realizations of several models in the cells of a ``map`` (x, y, z) of their ranks (see
    the module)."""

    kind = "cell_arrangement"

    def __init__(self, domain, parts, cells, width, scale, levels=None, **kw):
        super().__init__(domain, parts, width, scale, levels, **kw)
        self.cells = np.asarray(cells, dtype=np.int64)
        if self.cells.ndim != 3 or not self.cells.size:
            raise ValueError("cells: the model of each cell along x, y and z")
        if self.cells.min() < 0 or self.cells.max() >= len(self.parts):
            raise ValueError(f"cells: ranks from 0 to {len(self.parts) - 1}")

    @property
    def cell_size(self) -> np.ndarray:
        """The edges of a cell."""
        return self.domain.lengths / np.array(self.cells.shape)

    @property
    def shares(self) -> np.ndarray:
        """The share of the cells that each model has."""
        return np.bincount(self.cells.ravel(), minlength=len(self.parts)) / self.cells.size

    # -- the weights -------------------------------------------------------------------------

    def _around(self, axis: int) -> int:
        """How many cells on each side of that of a point its weights look at."""
        return math.ceil(_REACH * self.width / float(self.cell_size[axis]))

    def _axis_profiles(self, axis: int, x: np.ndarray) -> np.ndarray:
        """The profiles of all the cells along an axis at coordinates ``x`` of the domain:
        (cells, points)."""
        n, size = self.cells.shape[axis], float(self.cell_size[axis])
        x = np.asarray(x, dtype=float) - self.domain.lower[axis]
        ranks = np.arange(n)[:, None]
        if not self.domain.periodic:
            return _profiles(x, ranks, n, size, self.width, False)
        x = np.mod(x, n * size)
        images = self._around(axis) // n + 1
        return sum(
            _profiles(x, ranks + k * n, n, size, self.width, True)
            for k in range(-images, images + 1)
        )

    def weights(self, points) -> np.ndarray:
        """The weights of the models at the points: (models, points)."""
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        ranks, values = [], []
        for a in range(3):  # the cells near each point, those of a whole axis at most
            n, size = self.cells.shape[a], float(self.cell_size[a])
            m = self._around(a)
            if 2 * m + 1 >= n:
                ranks.append(np.broadcast_to(np.arange(n)[:, None], (n, len(p))))
                values.append(self._axis_profiles(a, p[:, a]))
                continue
            x = p[:, a] - self.domain.lower[a]
            if self.domain.periodic:
                x = np.mod(x, n * size)
            own = np.floor(x / size).astype(np.int64)
            if not self.domain.periodic:
                own = np.clip(own, 0, n - 1)
            near = own + np.arange(-m, m + 1)[:, None]
            values.append(_profiles(x, near, n, size, self.width, self.domain.periodic))
            ranks.append(np.mod(near, n) if self.domain.periodic else np.clip(near, 0, n - 1))
        out = np.zeros((len(self.parts), len(p)))
        at = np.arange(len(p))
        for i, bx in zip(ranks[0], values[0], strict=True):
            for j, by in zip(ranks[1], values[1], strict=True):
                both = bx * by
                for k, bz in zip(ranks[2], values[2], strict=True):
                    out[self.cells[i, j, k], at] += both * bz
        return out

    def _grid_weights(self, grid: Grid) -> np.ndarray:
        """The weights at the centres of the voxels, from the profiles along the axes."""
        axes = [
            np.asarray(grid.origin[a]) + (np.arange(n) + 0.5) * grid.spacing[a]
            for a, n in enumerate(grid.shape)
        ]
        bx, by, bz = (self._axis_profiles(a, x) for a, x in enumerate(axes))
        out = np.empty((len(self.parts), *grid.shape))
        for i in range(len(self.parts)):
            mine = (self.cells == i).astype(float)
            out[i] = np.einsum("ijk,ix,jy,kz->xyz", mine, bx, by, bz, optimize=True)
        return out

    def faces(self, axis: int) -> np.ndarray:
        """The cells whose neighbour above them along ``axis`` is of another kind (the
        first one is above the last one in a periodic domain): their ranks, (faces, 3)."""
        other = np.roll(self.cells, -1, axis=axis) != self.cells
        if not self.domain.periodic:
            last = [slice(None)] * 3
            last[axis] = -1
            other[tuple(last)] = False
        return np.argwhere(other)

    def _weight_slope(self) -> float:
        """``sum_i |grad alpha_i|``: along an axis, the profiles of two neighbours change by
        ``S'`` each at the face between them, those of the other faces added."""
        total = 0.0
        for a in range(3):
            if not len(self.faces(a)):
                continue
            t = np.arange(1, 2 + self._around(a)) * float(self.cell_size[a]) / self.width
            others = 2.0 * float(np.sum(expit(t) * expit(-t)))
            total += (2.0 * (0.25 + others) / self.width) ** 2
        return math.sqrt(total)

    # -- description -------------------------------------------------------------------------

    def summary(self) -> dict:
        out = {"cells": "x".join(str(n) for n in self.cells.shape)}
        for k, (part, share) in enumerate(zip(self.parts, self.shares, strict=True)):
            out[f"c{k}_share"] = float(share)
            out.update({f"c{k}_{key}": value for key, value in part.summary().items()})
        return out

    def _geometry(self) -> dict:
        return {**self._blend_geometry(), "cells": self.cells.tolist()}

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        parts = [Microstructure.from_dict(d) for d in geometry["parts"]]
        return cls(domain, parts, geometry["cells"], geometry["width"], geometry["scale"],
                   geometry.get("levels"), **kwargs)  # fmt: skip


def _inner_default(n: int) -> int:
    """The cells of a centred inner block: half of ``n``, and as even or odd as it."""
    half = n // 2
    return half if (n - half) % 2 == 0 else half + 1


@register
@dataclass(frozen=True)
class CellArrangement(Model):
    """Blocks of cells of several kinds: layers that alternate, a column or a core of one
    model in another, or the model of each cell, blended where cells of different kinds meet
    (see the module)."""

    name = "cell_arrangement"
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "solid"}

    models: tuple = param(
        (), doc="The models of the cells, two or more: mappings with a 'type' key and their "
        "parameters; numbered from 0", kind="models",
    )  # fmt: skip
    cell_size: tuple[float, ...] = param(
        (1.0,),
        doc="Edge of the cells of the arrangement, or its three edges; a whole number of them "
        "fills the domain",
        kind="floats",
        unit="length",
    )
    pattern: str = param(
        "layers",
        doc="layers (across axis, in the given order), column (inner cells of the first model "
        "through the block along axis, the second around), core (a box of inner cells of the "
        "first model in the second) or map (the model of each cell)",
        kind="str",
    )
    axis: int = param(2, doc="Axis across the layers, or along the column: 0, 1 or 2", kind="int")
    order: tuple[int, ...] | None = param(
        None,
        doc="Layers: the models of the successive layers, repeated (default: one layer of "
        "each in turn)",
        kind="ints",
    )
    inner: tuple[int, ...] | None = param(
        None,
        doc="Column: the two numbers of its cells across axis; core: its three numbers of "
        "cells, of the same parity as those of the block, which centres it (default: about "
        "half of the block)",
        kind="ints",
    )
    map: tuple | None = param(
        None,
        doc="Map: the model of each cell, nested lists [x][y][z], repeated over the domain",
        kind="json",
    )
    width: float = param(
        0.1,
        doc="Width w of the transition between cells of different kinds (90 % of the change "
        "within 4.4 w)",
        unit="length",
    )
    scale: float | None = param(
        None,
        doc="Length D that bounds the functions in the blend, D tanh(phi / D) (default: the "
        "largest median |phi| of the models over the domain)",
        unit="length",
    )
    junction: str = param(
        "density",
        doc="density: where models mix, the solid keeps their densities in proportion to "
        "their weights; blend: the bare blend of their functions, thinner",
        kind="str",
    )

    def _validate(self) -> None:
        if len(self.models) < 2:
            raise ValueError("models: at least two models")
        check_blended(self.models, self.junction)
        if self.pattern not in PATTERNS:
            raise ValueError(f"pattern: one of {', '.join(PATTERNS)}")
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        if len(self.cell_size) not in (1, 3):
            raise ValueError("cell_size: one edge, or three")
        for edge in self.cell_size:
            check_positive(edge, "cell_size")
        check_positive(self.width, "width")
        if self.scale is not None:
            check_positive(self.scale, "scale")
        for name, pattern in (("order", "layers"), ("map", "map")):
            if getattr(self, name) is not None and self.pattern != pattern:
                raise ValueError(f"{name}: for the pattern {pattern}")
        if self.inner is not None and self.pattern not in ("column", "core"):
            raise ValueError("inner: for the patterns column and core")
        if self.pattern in ("column", "core"):
            if len(self.models) != 2:
                raise ValueError(f"{self.pattern}: two models, the inner one and the outer one")
            wanted = 2 if self.pattern == "column" else 3
            if self.inner is not None and (len(self.inner) != wanted or min(self.inner) < 1):
                raise ValueError(f"inner: {wanted} numbers of cells for a {self.pattern}")
        if self.order is not None and not self.order:
            raise ValueError("order: at least one model")
        if self.pattern == "map":
            if self.map is None:
                raise ValueError("map: the model of each cell")
            self._map()
        used = self.order if self.order is not None else ()
        if any(not 0 <= int(k) < len(self.models) for k in used):
            raise ValueError(f"order: ranks of models from 0 to {len(self.models) - 1}")

    def _map(self) -> np.ndarray:
        try:
            cells = np.array(self.map)
        except ValueError:
            cells = np.empty(0, dtype=object)
        if cells.ndim != 3 or not cells.size or not np.issubdtype(cells.dtype, np.integer):
            raise ValueError("map: nested lists [x][y][z] of whole numbers, all as long")
        if cells.min() < 0 or cells.max() >= len(self.models):
            raise ValueError(f"map: ranks of models from 0 to {len(self.models) - 1}")
        return cells

    @property
    def supports_periodic(self) -> bool:  # type: ignore[override]
        return all(m.supports_periodic for m in self.models)

    def cells(self, domain: Domain) -> np.ndarray:
        """The rank of the model of each cell of ``domain``, along x, y and z."""
        size = np.broadcast_to(np.asarray(self.cell_size, dtype=float), 3)
        counts = domain.lengths / size
        shape = np.rint(counts).astype(int)
        if np.any(shape < 1) or np.any(np.abs(counts - shape) > 1e-6 * np.maximum(counts, 1.0)):
            raise ValueError(
                f"cell_size: a whole number of cells in the domain, not "
                f"{' x '.join(f'{c:.4g}' for c in counts)}"
            )
        shape = tuple(int(n) for n in shape)
        if self.pattern == "map":
            cells = self._map()
            if any(n % m for n, m in zip(shape, cells.shape, strict=True)):
                raise ValueError(
                    f"map: {' x '.join(map(str, cells.shape))} cells do not repeat a whole "
                    f"number of times in the {' x '.join(map(str, shape))} of the domain"
                )
            return np.tile(cells, [n // m for n, m in zip(shape, cells.shape, strict=True)])
        if self.pattern == "layers":
            order = self.order if self.order is not None else range(len(self.models))
            layers = np.resize(np.asarray(list(order), dtype=np.int64), shape[self.axis])
            view = [1, 1, 1]
            view[self.axis] = -1
            return np.broadcast_to(layers.reshape(view), shape).copy()
        across = [a for a in range(3) if self.pattern == "core" or a != self.axis]
        inner = self.inner or [_inner_default(shape[a]) for a in across]
        cells = np.ones(shape, dtype=np.int64)
        box = [slice(None)] * 3
        for a, n in zip(across, inner, strict=True):
            if n > shape[a] or (shape[a] - n) % 2:
                raise ValueError(
                    f"inner: {n} cells are not centred among {shape[a]} along {'xyz'[a]}"
                )
            box[a] = slice((shape[a] - n) // 2, (shape[a] + n) // 2)
        cells[tuple(box)] = 0
        return cells

    def generate(self, domain: Domain, seed: SeedLike = None) -> CellArrangementStructure:
        self._check_domain(domain)
        cells = self.cells(domain)
        parts, seed_info = realize(self.models, domain, seed)
        scale, levels = blend_settings(parts, domain, self.scale, self.width, self.junction)
        return CellArrangementStructure(
            domain, parts, cells, self.width, scale, levels, model=self, seed=seed_info
        )

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """None in closed form: the fraction is about the mean of those of the models over
        their cells (see the module)."""
        return {}
