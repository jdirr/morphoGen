"""Models blended into each other with weights that vary in space: what the hybrids
(:mod:`morphogen.models.hybrid`) and the arrangements of cells
(:mod:`morphogen.models.cell_arrangement`) share.

Each model ``i`` is a realization in the whole domain, the set where its function ``phi_i``
is negative; it has a weight ``alpha_i`` at every point, the weights adding up to 1. The
solid is the set where::

    sum_i alpha_i D tanh(phi_i / D)  <=  s(alpha)

``D`` (``scale``) bounds the functions, as the module of the hybrids explains.

**The level** ``s`` **that keeps the density.** With ``s = 0``, the bare blend of the
functions, the solid thins where two models mix: the walls of two sheets do not overlap, and
the mean of a function that is negative and of one that is positive is seldom negative. The
level ``s_ij(a)`` of a mixture of weights ``a`` and ``1 - a`` is that at which the blend of the
two models, taken over the whole domain at these constant weights, has the density that the
two have in these proportions, ``a rho_i + (1 - a) rho_j``: a quantile of the blended
functions over points of the domain. It is zero at both ends, so that each model is as it is
beyond the transitions. Where more than two models mix (an edge between cells), the levels of
the pairs are put together as the excess properties of ternary alloys are from those of the
binaries (Kohler's rule)::

    s(alpha) = sum_(i<j) (alpha_i + alpha_j)^2 s_ij(alpha_i / (alpha_i + alpha_j))

which is ``s_ij`` where two models alone mix.

The density is kept on average over the cells that the transition crosses, for models that
are alike throughout the domain; a transition thinner than a cell cuts each of them at one
place, where the section is what the two cells have there.
"""

from __future__ import annotations

import itertools

import numpy as np

from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure

#: What becomes of the solid where two models mix: ``density``, the level of the blend keeps
#: their densities in proportion to their weights; ``blend``, the bare blend, thinner
JUNCTIONS = ("density", "blend")
#: Points sampled over the domain for the default scale of the functions.
_SCALE_SAMPLES = 4096
#: Cells along its longest edge where a function is known on grids only.
_SCALE_CELLS = 64
#: Points of the domain for the levels that keep the density, and weights of their tables.
_LEVEL_SAMPLES = 32768
_LEVEL_WEIGHTS = 33


def median_scale(parts, domain: Domain) -> float:
    """The larger median ``|phi|`` of the realizations over points of the domain, or over a
    coarse grid of it for a function known on grids only (infinite where the structure has
    nothing in the domain: left out)."""
    rng = np.random.default_rng(0)
    pts = rng.uniform(domain.lower, domain.upper, (_SCALE_SAMPLES, 3))
    medians = []
    for part in parts:
        try:
            phi = part.level_set_at(pts, np.inf)
        except NotImplementedError:
            phi = part.level_set(_SCALE_CELLS).data
        medians.append(float(np.median(np.abs(phi))))
    return max((m for m in medians if np.isfinite(m)), default=0.0)


def _spread_points(domain: Domain, count: int) -> np.ndarray:
    """Points spread evenly over a domain: the additive sequence of the powers of the real
    root of ``x^4 = x + 1``, the golden ratio of three dimensions."""
    g = 1.0
    for _ in range(64):
        g = (1.0 + g) ** 0.25
    steps = np.array([1.0 / g, 1.0 / g**2, 1.0 / g**3])
    return domain.lower + np.mod(0.5 + np.arange(1, count + 1)[:, None] * steps, 1.0) * (
        domain.lengths
    )


def pair_levels(parts, scale: float, domain: Domain) -> np.ndarray:
    """The levels ``s_ij`` that keep the density of each pair of ``parts`` (see the module):
    an array (pairs, weights), the pairs ``(i, j)``, ``i < j``, in the order of
    ``itertools.combinations`` and the weights of the first of them evenly from 0 to 1."""
    pts = _spread_points(domain, _LEVEL_SAMPLES)
    try:
        raw = [np.asarray(p.level_set_at(pts, np.inf), dtype=float) for p in parts]
    except NotImplementedError:  # all on the same points: those of a grid
        raw = [np.asarray(p.level_set(_SCALE_CELLS).data, dtype=float).ravel() for p in parts]
    functions = [scale * np.tanh(f / scale) for f in raw]
    density = [float(np.mean(f <= 0.0)) for f in functions]
    weights = np.linspace(0.0, 1.0, _LEVEL_WEIGHTS)
    out = np.zeros((len(parts) * (len(parts) - 1) // 2, _LEVEL_WEIGHTS))
    for row, (i, j) in zip(out, itertools.combinations(range(len(parts)), 2), strict=True):
        for k, a in enumerate(weights[1:-1], start=1):
            mixed = a * functions[i] + (1.0 - a) * functions[j]
            row[k] = np.quantile(mixed, a * density[i] + (1.0 - a) * density[j])
    return out


class BlendedStructure(Microstructure):
    """Realizations blended with weights that vary in space (see the module): the
    subclasses give the :meth:`weights` at points and, if they can do it faster, on
    grids (:meth:`_grid_weights`)."""

    def __init__(self, domain, parts, width: float, scale: float, levels=None, **kw):
        super().__init__(domain, **kw)
        self.parts = list(parts)
        self.width = float(width)
        self.scale = float(scale)
        #: The levels that keep the density of each pair of models (None: the bare blend)
        self.levels = None if levels is None else np.asarray(levels, dtype=float)
        pairs = len(self.parts) * (len(self.parts) - 1) // 2
        if self.levels is not None and (self.levels.ndim != 2 or len(self.levels) != pairs):
            raise ValueError(f"levels: one row of values for each of the {pairs} pairs of models")

    # -- the weights -------------------------------------------------------------------------

    def weights(self, points) -> np.ndarray:
        """The weights of the models at the points: an array (models, points) whose columns
        add up to 1."""
        raise NotImplementedError

    def _grid_weights(self, grid: Grid) -> np.ndarray:
        """:meth:`weights` at the centres of the voxels of a grid, (models, *shape)."""
        return self.weights(grid.center_points()).reshape(len(self.parts), *grid.shape)

    def _weight_slope(self) -> float:
        """A bound of ``sum_i |grad alpha_i|``."""
        raise NotImplementedError

    def level_of(self, weights) -> np.ndarray:
        """``s``: the level of the blend at the ``weights`` (models, ...) of the models."""
        weights = np.asarray(weights, dtype=float)
        out = np.zeros(weights.shape[1:])
        if self.levels is None:
            return out
        at = np.linspace(0.0, 1.0, self.levels.shape[1])
        pairs = itertools.combinations(range(len(self.parts)), 2)
        for (i, j), row in zip(pairs, self.levels, strict=True):
            both = weights[i] + weights[j]
            share = np.divide(weights[i], both, out=np.zeros_like(both), where=both > 0)
            out += both**2 * np.interp(share, at, row)
        return out

    # -- the functions -----------------------------------------------------------------------

    def _bounded(self, f: np.ndarray) -> np.ndarray:
        return self.scale * np.tanh(np.asarray(f, dtype=float) / self.scale)

    def _functions_at(self, points) -> list[np.ndarray]:
        return [self._bounded(part.level_set_at(points, np.inf)) for part in self.parts]

    def _blend(self, weights: np.ndarray, functions) -> np.ndarray:
        out = -self.level_of(weights)
        for a, f in zip(weights, functions, strict=True):
            out += a * f
        return out

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """``sum_i alpha_i phi_i - s(alpha)`` at the points, the functions bounded."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        return self._blend(self.weights(pts), self._functions_at(pts))

    def _grid_functions(self, grid: Grid) -> list[np.ndarray]:
        pts = grid.center_points()
        out = []
        for part in self.parts:
            try:
                f = part.level_set_at(pts, np.inf).reshape(grid.shape)
            except NotImplementedError:
                f = part.level_set(grid=grid).data.astype(float)
            out.append(self._bounded(f))
        return out

    def grid_fields(self, grid: Grid) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
        """At the centres of the voxels of a grid: the weights of the models (an array
        of one grid for each), their bounded functions and the function of the blend."""
        weights, functions = self._grid_weights(grid), self._grid_functions(grid)
        return weights, functions, self._blend(weights, functions)

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The blend of the functions of the models at the voxel centres, less its level."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self.grid_fields(grid)[2]
        return VoxelImage.from_grid(
            data.astype(np.float32), grid, name="level_set", metadata=self.image_metadata()
        )

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = grid if ss == 1 else Grid(grid.domain, tuple(n * ss for n in grid.shape))
        inside = self.level_set(grid=fine).data <= 0.0
        if ss == 1:
            data = inside.astype(np.uint8)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        nx, ny, nz = grid.shape
        data = inside.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def contains(self, points) -> np.ndarray:
        return self.level_set_at(points) <= 0.0

    @property
    def lipschitz(self) -> float:
        """A bound of the slope of the blend: the largest slope of the bounded functions, and
        ``D`` and the slopes of the levels times those of the weights."""
        own = max(float(getattr(p, "lipschitz", 1.0) or 1.0) for p in self.parts)
        slope = self._weight_slope()
        bound = own + self.scale * slope
        if self.levels is not None and self.levels.size:
            steepest = np.abs(np.diff(self.levels, axis=1)).max() * (self.levels.shape[1] - 1)
            n = len(self.parts)
            if n == 2:  # the weight of one model alone moves the level
                bound += 0.5 * steepest * slope
            else:  # of (a + b)^2 s(a / (a + b)), for each pair that holds a model
                bound += (n - 1) * (steepest + 2.0 * np.abs(self.levels).max()) * slope
        return float(bound)

    # -- description -------------------------------------------------------------------------

    def _blend_geometry(self) -> dict:
        out = {
            "parts": [p.to_dict() for p in self.parts],
            "width": self.width,
            "scale": self.scale,
        }
        if self.levels is not None:
            out["levels"] = self.levels.tolist()
        return out


def check_blended(models, junction: str) -> None:
    """Refuses the models without a function of their phase 1, and an unknown junction."""
    for m in models:
        if not m.has_level_set:
            raise ValueError(
                f"models: {m.name} has no level set of its phase 1 (several phases); "
                "blend two-phase models"
            )
    if junction not in JUNCTIONS:
        raise ValueError(f"junction: one of {', '.join(JUNCTIONS)}")


def realize(models, domain: Domain, seed) -> tuple[list[Microstructure], dict | None]:
    """A realization of each of ``models`` in the domain, their seeds children of ``seed``,
    and the description of the latter."""
    from morphogen.seeding import make_rng, seed_from_description

    rng, seed_info = make_rng(seed)
    if seed_info is not None:  # children of the seed sequence: reproducible
        seeds = list(seed_from_description(seed_info).spawn(len(models)))
    else:
        seeds = list(rng.spawn(len(models)))
    return [m.generate(domain, s) for m, s in zip(models, seeds, strict=True)], seed_info


def blend_settings(parts, domain: Domain, scale: float | None, width: float, junction: str):
    """The scale and the levels of a blend of ``parts``: the default scale
    (:func:`median_scale`; the width where it is zero) and the levels that keep the density,
    or None for the bare blend."""
    if scale is None:
        scale = median_scale(parts, domain) or float(width)
    levels = pair_levels(parts, float(scale), domain) if junction == "density" else None
    return float(scale), levels
