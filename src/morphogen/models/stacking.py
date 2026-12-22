"""Accumulative stacking: particles in a hierarchy of walls, stacked stage after stage (the
three-dimensional counterpart of accumulative drawing and bundling,
:mod:`morphogen.models.coextrusion`).

A particle of the inclusion phase (a ball or a cube) sits in a cube of the matrix, the
element of stage 0, of width ``w_0``; ``m x m x m`` elements stacked into a cube and wrapped
in a wall of the matrix make an element of stage 1, of width ``w_1``; ``m^3`` of those, in a
new wall, an element of stage 2, and so on: ``n`` stages give ``m^(3 n)`` particles in a
hierarchy of walls, ``W-0`` between the particles, ``W-k`` between the stacks of stage ``k``
(the walls added at that stage), the last ``W-n`` the can of the sample. Drawing and bundling
shrink the section of a wire and keep its length free; no plastic deformation shrinks a body
in all three directions, so the stages are made at their own sizes (stacked, consolidated and
cut, or built by additive manufacturing or by the assembly of particles) and the hierarchy
keeps its scale ratios rather than reaching the nanometre.

**The geometry** is that of the stacking: the sample, a cube of side ``L``, holds the stack of
``m^3`` elements of the last stage in its can; each element of stage ``k`` holds the stack of
``m^3`` elements of stage ``k - 1`` at its centre, in its wall ``W-k``; each element of stage 0
holds a particle, a ball of diameter ``d_0`` or a cube of side ``a_0``, at its centre, in its
wall ``W-0``. The volume fractions ``f`` of the particles and of the walls ``W-0`` ...
``W-n`` fix the sizes:

    (m w_(n-1))^3 = F_n L^3,    w_(k-1) = w_k phi_k^(1/3) / m,
    d_0 = w_0 (6 phi_0 / pi)^(1/3)  (balls),    a_0 = w_0 phi_0^(1/3)  (cubes),

``phi_k = F_k / F_(k+1)`` the share of its inner stack (or particle) in an element of stage
``k`` (``F_k`` the fraction of the particles and of the walls inside, ``W-0`` to
``W-(k-1)``). Two neighbouring stacks of stage ``k`` are ``w_k (1 - phi_k^(1/3))`` apart (the
thickness of the walls ``W-k``), the can is ``(L - m w_(n-1)) / 2`` thick, the balls are
``w_0 - d_0`` apart at their closest (``phi_0 <= pi / 6``). Without a can (its fraction 0)
the stacks fill the cube: a sample filling a cubic box is periodic.

The elements are cubes stacked on a cubic lattice: a point lies in the stack of a stage when
each of its coordinates lies in it, and finds its element along each axis by itself; the
phase of a point is the wall of the highest stage it leaves along one of its axes, or, in an
element of stage 0 along all three, the particle or the wall ``W-0``. The implicit functions
of the phases are exact signed distances: the elements of a stage fill the product of the
stacks along the three axes, the nearest particle is the nearest along each axis, and a wall
is the elements of its stage less those of the stage below.

Phases: 0 outside the sample, 1 the particles, ``2 + k`` the walls ``W-k`` (``k = 0 ... n``,
the last the can).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen._utils import check_positive
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.planar import axis_centres
from morphogen.seeding import SeedLike, make_rng

OUTSIDE, PARTICLES = 0, 1
PARTICLE_SHAPES = ("ball", "cube")


@dataclass(frozen=True)
class StackSizes:
    """The sizes of a stacking (see the module): ``side`` the side ``L`` of the sample,
    ``elements`` the widths ``w_0 ... w_(n-1)`` of the elements of each stage, ``particle``
    the diameter ``d_0`` of the balls (or the side ``a_0`` of the cubes), ``walls`` the
    thicknesses of the walls ``W-0 ... W-n`` (the narrowest gap between two particles, between
    two stacks, the can), ``shares`` the shares ``phi_0 ... phi_(n-1)`` of their inner stack
    (or particle) in the elements."""

    side: float
    stack: int
    shape: str
    elements: tuple[float, ...]
    particle: float
    walls: tuple[float, ...]
    shares: tuple[float, ...]

    def to_dict(self) -> dict:
        return {"side": self.side, "stack": self.stack, "shape": self.shape,
                "elements": list(self.elements), "particle": self.particle,
                "walls": list(self.walls), "shares": list(self.shares)}  # fmt: skip

    @classmethod
    def from_dict(cls, data: dict) -> StackSizes:
        return cls(float(data["side"]), int(data["stack"]), str(data["shape"]),
                   tuple(float(x) for x in data["elements"]), float(data["particle"]),
                   tuple(float(x) for x in data["walls"]),
                   tuple(float(x) for x in data["shares"]))  # fmt: skip


def stack_sizes(side: float, stages: int, fractions, stack: int = 3,
                particle: str = "ball") -> StackSizes:  # fmt: skip
    """The sizes of a sample of side ``side`` of ``stages`` stages of stacking of
    ``stack x stack x stack`` elements, the volume fractions ``fractions`` of its particles
    and of its walls ``W-0 ... W-n`` (normalized; the last, the can, may be 0), its particles
    balls or cubes (see the module); ValueError if the balls overlap."""
    n, m = int(stages), int(stack)
    f = np.asarray(fractions, dtype=float)
    if n < 1:
        raise ValueError(f"stages: at least 1, got {stages!r}")
    if m < 1:
        raise ValueError(f"stack: at least 1 element along an edge, got {stack!r}")
    if particle not in PARTICLE_SHAPES:
        raise ValueError(f"particle: {' or '.join(PARTICLE_SHAPES)}, got {particle!r}")
    if (f.shape != (n + 2,) or not np.all(np.isfinite(f)) or np.any(f[:-1] <= 0.0)
            or f[-1] < 0.0):  # fmt: skip
        raise ValueError(f"fractions: {n + 2} values (the particles, then the walls W-0 to "
                         f"W-{n}), positive but the last (the can, 0: none)")  # fmt: skip
    f = f / f.sum()
    inner = np.concatenate([[f[0]], np.cumsum(f)[1:]])  # F_0 ... F_(n+1) = 1
    shares = inner[:-2] / inner[1:-1]  # phi_0 ... phi_(n-1)
    if particle == "ball" and shares[0] > math.pi / 6.0:
        raise ValueError(f"fractions: the walls W-0 too thin (the balls overlap): the balls at "
                         f"most {math.pi / 6.0:.4g} of their elements")  # fmt: skip
    side = float(side)
    check_positive(side, "side")
    widths = [0.0] * n
    widths[n - 1] = side * float(inner[-2]) ** (1.0 / 3.0) / m if f[-1] > 0.0 else side / m
    for k in range(n - 1, 0, -1):
        widths[k - 1] = widths[k] * float(shares[k]) ** (1.0 / 3.0) / m
    phi0 = float(shares[0])
    size = widths[0] * ((6.0 * phi0 / math.pi) ** (1.0 / 3.0) if particle == "ball"
                        else phi0 ** (1.0 / 3.0))  # fmt: skip
    walls = [widths[0] - size]
    walls += [widths[k] - m * widths[k - 1] for k in range(1, n)]
    walls.append(0.5 * (side - m * widths[n - 1]))
    return StackSizes(side, m, particle, tuple(widths), size,
                      tuple(max(float(w), 0.0) for w in walls),
                      tuple(float(x) for x in shares))  # fmt: skip


@register_kind
class StackedStructure(Microstructure):
    """A sample of accumulative stacking: its centre, its sizes (:class:`StackSizes`)."""

    kind = "accumulative_stacking"
    pointwise = True

    def __init__(self, domain, center, sizes, **kwargs):
        super().__init__(domain, **kwargs)
        self.center = np.asarray(center, dtype=float).reshape(3)
        self.sizes = sizes if isinstance(sizes, StackSizes) else StackSizes.from_dict(sizes)

    @property
    def stages(self) -> int:
        return len(self.sizes.elements)

    @property
    def n_particles(self) -> int:
        return self.sizes.stack ** (3 * self.stages)

    @property
    def phase_names(self) -> dict[int, str]:
        if self.model is not None:
            return self.model.active_phases()
        return {OUTSIDE: "outside", PARTICLES: "particles"}

    def _axis(self, x, axis: int | None = None, gaps: bool = False):
        """Along one axis, for coordinates ``x`` from the centre of the sample: the stage
        ``k`` of the wall ``W-k`` the coordinate falls in (``n + 1`` outside the sample,
        -1 in an element of stage 0) and the coordinate from the centre of its element of
        stage 0 (the nearest one). With ``gaps``, also the signed distances of the
        coordinates to the stacks of the elements of each stage along the axis, ``k = 0
        ... n - 1``, and to the sample, ``k = n`` (negative inside): the coordinate from
        the centre of its element of stage ``k + 1``, the edge one of its stack for the
        coordinates outside it, less half the stack. Along an ``axis`` where a sample fills
        its periodic box (:meth:`_spans`), the sample, and the stack of the last stage
        without a can, have no end."""
        s, n, m = self.sizes, self.stages, self.sizes.stack
        u = np.array(x, dtype=float).reshape(-1)
        level = np.where(np.abs(u) > 0.5 * s.side, n + 1, -1).astype(np.int16)
        ends = [np.abs(u) - 0.5 * s.side] if gaps else []
        for k in range(n - 1, -1, -1):  # the stack of the elements of stage k
            width = s.elements[k]
            # without a can, the stack of the last stage is the sample
            half = 0.5 * (m * width if k < n - 1 or s.walls[-1] > 0.0 else s.side)
            if gaps:
                ends.append(np.abs(u) - half)
            level[(level == -1) & (np.abs(u) > half)] = k + 1  # the wall of the stage above
            index = np.clip(np.floor((u + half) / width), 0, m - 1)
            u = u + half - (index + 0.5) * width
        if not gaps:
            return level, u
        ends = ends[::-1]
        if axis is not None and self._spans()[axis]:
            far = np.full_like(ends[n], -2.0 * float(self.domain.lengths.max()))
            ends[n] = far
            if s.walls[-1] <= 0.0:
                ends[n - 1] = far
        return level, u, ends

    def _spans(self) -> np.ndarray:
        """The axes along which the sample fills its periodic box (its faces meet those of
        its periodic images: nothing outside it along them)."""
        if not self.domain.periodic:
            return np.zeros(3, dtype=bool)
        return self.sizes.side >= self.domain.lengths * (1.0 - 1e-9)

    def _wrap(self, x, axis: int) -> np.ndarray:
        """Coordinates along an axis brought back into the box of a periodic domain."""
        x = np.asarray(x, dtype=float)
        if not self.domain.periodic:
            return x
        lo, length = self.domain.lower[axis], self.domain.lengths[axis]
        w = lo + np.mod(x - lo, length)
        return np.where(w >= lo + length, lo, w)

    def _grid_axes(self, grid: Grid, gaps: bool = False) -> list:
        """:meth:`_axis` along each axis of a grid, shaped to broadcast."""
        out = []
        for a in range(3):
            parts = self._axis(self._wrap(axis_centres(grid, a), a) - self.center[a], a, gaps)
            shape = [1, 1, 1]
            shape[a] = grid.shape[a]
            level, u = parts[0].reshape(shape), parts[1].reshape(shape)
            out.append((level, u, [e.reshape(shape) for e in parts[2]]) if gaps else (level, u))
        return out

    def _classify(self, levels, coords) -> np.ndarray:
        """The phases from the stages and coordinates of the three axes (broadcast)."""
        n = self.stages
        level = np.maximum(np.maximum(levels[0], levels[1]), levels[2])
        out = np.where(level > n, OUTSIDE, 2 + np.maximum(level, 0)).astype(np.uint8)
        half = 0.5 * self.sizes.particle
        if self.sizes.shape == "ball":
            inside = coords[0] ** 2 + coords[1] ** 2 + coords[2] ** 2 <= half * half
        else:
            inside = np.maximum(np.maximum(np.abs(coords[0]), np.abs(coords[1])),
                                np.abs(coords[2])) <= half  # fmt: skip
        out[(level < 0) & inside] = PARTICLES
        return out

    def _points_axes(self, points, gaps: bool = False) -> list:
        """:meth:`_axis` along each axis for points of space (rows of ``points``)."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        return [self._axis(self._wrap(pts[:, a], a) - self.center[a], a, gaps)
                for a in range(3)]  # fmt: skip

    def phases_at(self, points) -> np.ndarray:
        """The phase of each point of space (rows of ``points``)."""
        axes = self._points_axes(points)
        return self._classify([a[0] for a in axes], [a[1] for a in axes])

    def contains(self, points) -> np.ndarray:
        """Whether points lie in the particles (phase 1)."""
        return self.phases_at(points) == PARTICLES

    def _image(self, grid: Grid) -> np.ndarray:
        axes = self._grid_axes(grid)
        return self._classify([a[0] for a in axes], [a[1] for a in axes])

    # -- implicit functions ----------------------------------------------------------------

    def implicit_phases(self) -> list[int]:
        n = self.stages
        return [OUTSIDE, PARTICLES, *range(2, 2 + n)] + ([2 + n] if self.sizes.walls[-1] > 0.0
                                                            else [])  # fmt: skip

    @staticmethod
    def _box(ends) -> np.ndarray:
        """The signed distance to a product of three sets of the line from the signed
        distances to each along its axis (broadcast): the largest inside, the norm of the
        positive ones outside."""
        inner = np.maximum(np.maximum(ends[0], ends[1]), ends[2])
        outer = np.sqrt(sum(np.maximum(e, 0.0) ** 2 for e in ends))
        return np.where(inner > 0.0, outer, inner)

    def _functions(self, axes, phases) -> dict[int, np.ndarray]:
        """The implicit functions of ``phases`` from :meth:`_axis` along the three axes
        (with its ``gaps``; broadcast). The elements of a stage fill the products of the
        stacks of the stage along the three axes, whose signed distances follow from those
        along each (:meth:`_box`); the particles are the balls (or cubes) about the centres
        of the elements of stage 0, the nearest of which is the nearest along each axis;
        the walls ``W-k``, the elements of stage ``k`` (the sample, ``k = n``) less those
        of stage ``k - 1`` (less the particles, ``k = 0``): the larger of the functions
        of the two sets, the second turned over. Exact signed distances."""
        n = self.stages
        ends = [a[2] for a in axes]
        coords = [a[1] for a in axes]
        cache: dict = {}

        def stacks(k):  # the elements of stage k (k = n: the sample)
            if k not in cache:
                cache[k] = self._box([e[k] for e in ends])
            return cache[k]

        def particles():
            if "p" not in cache:
                half = 0.5 * self.sizes.particle
                if self.sizes.shape == "ball":
                    cache["p"] = np.sqrt(coords[0] ** 2 + coords[1] ** 2 + coords[2] ** 2) - half
                else:
                    cache["p"] = self._box([np.abs(c) - half for c in coords])
            return cache["p"]

        out = {}
        for phase in phases:
            if phase == OUTSIDE:
                out[phase] = -stacks(n)
            elif phase == PARTICLES:
                out[phase] = particles()
            elif phase == 2:
                out[phase] = np.maximum(stacks(0), -particles())
            else:
                out[phase] = np.maximum(stacks(phase - 2), -stacks(phase - 3))
        return out

    def _check_phase(self, phase) -> int:
        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases are {self.implicit_phases()}")
        return phase

    def phase_level_set(
        self, phase: int, shape=None, *, voxel_size=None, grid: Grid | None = None
    ) -> VoxelImage:
        """The implicit function of a phase (see :meth:`Microstructure.phase_level_set`):
        the exact signed distance to the phase (:meth:`_functions`), clipped to the band
        of the grid."""
        from morphogen.models.implicit import band_of

        phase = self._check_phase(phase)
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        field = self._functions(self._grid_axes(grid, gaps=True), [phase])[phase]
        band = band_of(grid)
        data = np.clip(np.broadcast_to(field, grid.shape), -band, band).astype(np.float32)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The implicit function of the particles (phase 1)."""
        return self.phase_level_set(PARTICLES, shape, voxel_size=voxel_size, grid=grid)

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The implicit functions of all the phases at points (:meth:`_functions`: exact
        signed distances), clipped to ``reach``."""
        out = self._functions(self._points_axes(points, gaps=True), self.implicit_phases())
        reach = float(reach)
        return {k: np.clip(v, -reach, reach) for k, v in out.items()}

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The signed distance to the particles (phase 1) at points."""
        return self.phase_level_sets_at(points, reach)[PARTICLES]

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            data = self._image(grid)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        ph = (self._image(fine) == PARTICLES).astype(np.float32)
        nx, ny, nz = grid.shape
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def summary(self) -> dict:
        s = self.sizes
        return {"n_particles": self.n_particles, "stages": self.stages,
                "particle_size": s.particle,
                **{f"element_width_{k}": w for k, w in enumerate(s.elements)},
                **{f"wall_thickness_{k}": w for k, w in enumerate(s.walls)}}  # fmt: skip

    def _geometry(self) -> dict:
        return {"center": self.center.tolist(), "sizes": self.sizes.to_dict()}

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(domain, geometry["center"], geometry["sizes"], **kwargs)


@register
@dataclass(frozen=True)
class AccumulativeStacking(Model):
    """A sample of ``stages`` stages of accumulative stacking of ``stack x stack x stack``
    elements (``stack^(3 stages)`` particles): its particles (balls or cubes) and walls at the
    volume fractions ``fractions`` (the particles, then the walls ``W-0`` to ``W-n``, the last
    the can), a cube of side ``size`` (deterministic: the seed does not matter)."""

    name = "accumulative_stacking"
    family = "Combinations and nested models"
    phases: ClassVar[dict[int, str]] = {
        OUTSIDE: "outside the sample",
        PARTICLES: "particles",
        2: "walls W-0 between the particles",
        3: "walls W-1 between the stacks of the first stage (or the can)",
    }
    has_level_set = False
    count_label = "particles"

    stages: int = param(2, doc="Stages of stacking n (stack^(3 n) particles)", kind="int")
    stack: int = param(3, doc="Elements along each edge of a stack (stack^3 a stage)", kind="int")
    fractions: tuple = param(
        (0.2, 0.45, 0.2, 0.15),
        doc="Volume fractions of the particles, then of the walls W-0 to W-n (the last the "
        "can; 0: none, the stacks fill the cube); normalized", kind="floats")  # fmt: skip
    particle: str = param("ball", doc="Shape of the particles: ball or cube", kind="str")
    size: float | None = param(
        None, doc="Side of the sample cube (default: the smallest side of the box)",
        unit="length")  # fmt: skip
    center: tuple | None = param(
        None, doc="Centre of the sample (default: that of the box)", kind="floats",
        unit="length")  # fmt: skip

    def _validate(self) -> None:
        if self.size is not None:
            check_positive(self.size, "size")
        if self.center is not None and len(self.center) != 3:
            raise ValueError("center: three coordinates")
        stack_sizes(1.0, self.stages, self.fractions, self.stack, self.particle)

    def active_phases(self) -> dict[int, str]:
        n = self.stages
        out = {OUTSIDE: "outside the sample", PARTICLES: f"particles ({self.particle}s)",
               2: "walls W-0 between the particles"}  # fmt: skip
        for k in range(1, n):
            out[2 + k] = f"walls W-{k} between the stacks of stage {k}"
        if self.fractions[-1] > 0.0:
            out[2 + n] = f"can W-{n}"
        return out

    def side(self, domain: Domain) -> float:
        """The side of the sample in ``domain``."""
        return float(self.size) if self.size is not None else float(domain.lengths.min())

    def sizes(self, domain: Domain) -> StackSizes:
        """The sizes of the stacking in ``domain`` (:func:`stack_sizes`)."""
        return stack_sizes(self.side(domain), self.stages, self.fractions, self.stack,
                           self.particle)  # fmt: skip

    def generate(self, domain: Domain, seed: SeedLike = None) -> StackedStructure:
        _, seed_info = make_rng(seed)
        sizes = self.sizes(domain)
        center = domain.center if self.center is None else np.asarray(self.center, dtype=float)
        half, tol = 0.5 * sizes.side, 1e-9 * sizes.side
        if np.any(center - half < domain.lower - tol) or np.any(center + half > domain.upper + tol):
            raise ValueError("accumulative_stacking: the sample does not fit in the box")
        return StackedStructure(domain, center, sizes, model=self, seed=seed_info)

    def expected_count(self, domain: Domain) -> float:
        """The number of particles of the sample."""
        return float(self.stack ** (3 * self.stages))

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        f = np.asarray(self.fractions, dtype=float)
        f = f / f.sum()
        share = 1.0
        if domain is not None:
            share = self.side(domain) ** 3 / float(domain.volume)
        out = {"particles": float(self.stack ** (3 * self.stages)),
               "volume_fraction_0": 1.0 - share}  # fmt: skip
        for k, value in enumerate(f):
            if k < len(f) - 1 or value > 0.0:
                out[f"volume_fraction_{1 + k}"] = share * float(value)
        return out
