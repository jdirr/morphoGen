"""Hybrid architectures: two models blended across a transition (multi-morphology).

The solid of each model is the set where its function ``phi_i`` (its level set: a signed
distance or a first-order distance, negative inside) is negative; the hybrid is the set
where

    phi = alpha phi_1 + (1 - alpha) phi_2,        alpha = 1 / (1 + exp(G / w)),

is negative, ``G`` the signed distance to the surface of the transition and ``w`` its
width: a plane across an axis (``linear``, ``G = x_a - position``), a cylinder about an
axis (``cylindrical``, ``G = r - radius``) or a sphere (``spherical``, ``G = |x - c| -
radius``). The first model lies below the plane, inside the cylinder or the sphere, the
second beyond; within a few widths of the surface the two functions mix and the two
architectures merge into each other continuously (the blending of level sets of Yang et
al. 2014). Blending distances rather than raw functions makes any two models with implicit
functions mix alike, a gyroid with a strut lattice as well as two TPMS.

Before they are blended, the functions are bounded, ``D tanh(phi_i / D)``: their zero
sets and their slopes at the surfaces are kept, while their values far from the surfaces,
where first-order distances grow without bound near the critical points of a function,
stay within ``D`` (``scale``: by default the larger median ``|phi_i|`` of the two models
over the domain; that of a function known on grids only, such as a hollow TPMS, is taken on
64 cells along its longest edge, approximate when it holds many cells of the structure). The
slope of the blend is then at most ``max(L_1, L_2) + D / 2w`` (the slope of ``alpha`` is
``1 / 4w`` at most). The blend is not periodic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.special import expit

from morphogen._utils import check_positive
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.seeding import SeedLike, make_rng, seed_from_description

TRANSITIONS = ("linear", "cylindrical", "spherical")
#: Points sampled over the domain for the default scale of the functions.
_SCALE_SAMPLES = 4096
#: Cells along its longest edge where a function is known on grids only.
_SCALE_CELLS = 64


def _median_scale(parts, domain: Domain) -> float:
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


@register_kind
class HybridStructure(Microstructure):
    """Two realizations blended across a transition (see the module)."""

    kind = "hybrid"

    def __init__(
        self, domain, parts, transition, axis, position, radius, center, width, scale, **kw
    ):
        super().__init__(domain, **kw)
        if transition not in TRANSITIONS:
            raise ValueError(f"transition: one of {', '.join(TRANSITIONS)}")
        self.parts = list(parts)
        self.transition = transition
        self.axis = int(axis)
        self.position = float(position)
        self.radius = float(radius)
        self.center = np.asarray(center, dtype=float)
        self.width = float(width)
        self.scale = float(scale)

    # -- the transition ----------------------------------------------------------------------

    def signed_distance(self, points) -> np.ndarray:
        """``G``: the signed distance of the points to the surface of the transition
        (negative on the side of the first model)."""
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        if self.transition == "linear":
            return p[:, self.axis] - self.position
        d = p - self.center
        if self.transition == "cylindrical":
            d[:, self.axis] = 0.0
        return np.linalg.norm(d, axis=1) - self.radius

    def weight(self, points) -> np.ndarray:
        """``alpha``: the weight of the first model at the points."""
        return expit(-self.signed_distance(points) / self.width)

    # -- the functions -----------------------------------------------------------------------

    def _bounded(self, f: np.ndarray) -> np.ndarray:
        return self.scale * np.tanh(np.asarray(f, dtype=float) / self.scale)

    def _functions_at(self, points) -> list[np.ndarray]:
        return [self._bounded(part.level_set_at(points, np.inf)) for part in self.parts]

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """``alpha phi_1 + (1 - alpha) phi_2`` at the points."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        f1, f2 = self._functions_at(pts)
        a = self.weight(pts)
        return a * f1 + (1.0 - a) * f2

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

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The blend of the functions of the two models at the voxel centres."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        f1, f2 = self._grid_functions(grid)
        a = self.weight(grid.center_points()).reshape(grid.shape)
        data = (a * f1 + (1.0 - a) * f2).astype(np.float32)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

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
        """``max(L_1, L_2) + D / 2w``: the slopes of the bounded functions and of the
        weight."""
        own = max(float(getattr(p, "lipschitz", 1.0) or 1.0) for p in self.parts)
        return own + self.scale / (2.0 * self.width)

    # -- description -------------------------------------------------------------------------

    def summary(self) -> dict:
        out = {"transition": self.transition}
        for k, part in enumerate(self.parts):
            out.update({f"c{k}_{key}": value for key, value in part.summary().items()})
        return out

    def _geometry(self) -> dict:
        return {
            "parts": [p.to_dict() for p in self.parts],
            "transition": self.transition,
            "axis": self.axis,
            "position": self.position,
            "radius": self.radius,
            "center": self.center.tolist(),
            "width": self.width,
            "scale": self.scale,
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        parts = [Microstructure.from_dict(d) for d in geometry["parts"]]
        return cls(
            domain,
            parts,
            geometry["transition"],
            geometry["axis"],
            geometry["position"],
            geometry["radius"],
            geometry["center"],
            geometry["width"],
            geometry["scale"],
            **kwargs,
        )


@register
@dataclass(frozen=True)
class Hybrid(Model):
    """Two models blended across a plane, a cylinder or a sphere (multi-morphology
    architectures, see the module): the first below the plane, inside the cylinder or the
    sphere, the second beyond, merging into each other within a few widths."""

    name = "hybrid"
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "solid"}
    supports_periodic: ClassVar[bool] = False

    models: tuple = param(
        (), doc="The two models blended: mappings with a 'type' key and their parameters",
        kind="models",
    )  # fmt: skip
    transition: str = param(
        "linear",
        doc="linear (a plane across axis), cylindrical (a cylinder about axis) or spherical "
        "(a sphere about center)",
        kind="str",
    )
    axis: int = param(2, doc="Axis across the plane, or of the cylinder: 0, 1 or 2", kind="int")
    position: float | None = param(
        None,
        doc="Linear: the coordinate of the plane along axis (default: the middle of the domain)",
        unit="length",
    )
    radius: float | None = param(
        None,
        doc="Cylindrical and spherical: the radius of the surface (default: a quarter of the "
        "smallest edge of the domain across the axis)",
        unit="length",
    )
    center: tuple[float, ...] | None = param(
        None,
        doc="Cylindrical and spherical: the centre (default: the centre of the domain)",
        kind="floats",
        unit="length",
    )
    width: float = param(
        0.1,
        doc="Width w of the transition: alpha = 1 / (1 + exp(G / w)), G the signed distance "
        "to the surface (90 % of the change within 4.4 w)",
        unit="length",
    )

    scale: float | None = param(
        None,
        doc="Length D that bounds the functions in the blend, D tanh(phi / D) (default: the "
        "larger median |phi| of the two models over the domain)",
        unit="length",
    )

    def _validate(self) -> None:
        if len(self.models) != 2:
            raise ValueError("models: exactly two models to blend")
        for m in self.models:
            if not m.has_level_set:
                raise ValueError(
                    f"models: {m.name} has no level set of its phase 1 (several phases); "
                    "blend two-phase models"
                )
        if self.transition not in TRANSITIONS:
            raise ValueError(f"transition: one of {', '.join(TRANSITIONS)}")
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        check_positive(self.width, "width")
        if self.scale is not None:
            check_positive(self.scale, "scale")
        if self.radius is not None:
            check_positive(self.radius, "radius")
        if self.center is not None and len(self.center) != 3:
            raise ValueError("center: three coordinates")

    def _surface(self, domain: Domain) -> tuple[float, float, np.ndarray]:
        """The position, radius and centre of the transition in a domain (their defaults)."""
        a = self.axis
        position = (
            float(domain.center[a]) if self.position is None else float(self.position)
        )  # fmt: skip
        center = domain.center if self.center is None else np.asarray(self.center, dtype=float)
        if self.radius is not None:
            radius = float(self.radius)
        else:
            edges = domain.lengths if self.transition == "spherical" else np.delete(
                domain.lengths, a
            )  # fmt: skip
            radius = 0.25 * float(np.min(edges))
        return position, radius, center

    def generate(self, domain: Domain, seed: SeedLike = None) -> HybridStructure:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        if seed_info is not None:  # children of the seed sequence: reproducible
            seeds = list(seed_from_description(seed_info).spawn(len(self.models)))
        else:
            seeds = list(rng.spawn(len(self.models)))
        parts = [m.generate(domain, s) for m, s in zip(self.models, seeds, strict=True)]
        position, radius, center = self._surface(domain)
        scale = self.scale if self.scale is not None else _median_scale(parts, domain)
        return HybridStructure(
            domain,
            parts,
            self.transition,
            self.axis,
            position,
            radius,
            center,
            self.width,
            scale if scale > 0.0 else self.width,
            model=self,
            seed=seed_info,
        )

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """None in closed form: the transition mixes the two solids (see the module)."""
        return {}
