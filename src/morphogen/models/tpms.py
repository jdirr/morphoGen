"""Triply periodic minimal surface (TPMS) architectures: ten surfaces (the nodal
approximations of :mod:`morphogen.kernels.implicit`), their networks on either side of a
level and their sheets, at a level, a volume fraction, a wall thickness or a gradient of the
volume fraction along an axis (graded TPMS)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import ClassVar

import numpy as np
from scipy.optimize import brentq

from morphogen._utils import as_triplet, check_fraction
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.kernels import implicit
from morphogen.models.affine import ANISOTROPY, Anisotropy, anisotropic
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.seeding import SeedLike, make_rng

#: Samples per unit-cell edge used to relate the level to the volume fraction.
_CALIBRATION_SAMPLES = 96
#: Levels of a graded TPMS per interval of its fractions (the table the kernels interpolate).
_GRADED_SAMPLES = 64
#: The surfaces of the model.
SURFACES = tuple(implicit.SURFACES)
#: The solids of a level: the network ``phi <= t``, the sheet ``|phi| <= t``, the other
#: network ``phi >= t``.
VARIANTS = tuple(implicit.MODES)


@lru_cache(maxsize=32)
def _unit_cell_values(code: int, n: int = _CALIBRATION_SAMPLES) -> np.ndarray:
    """phi at the centres of an n^3 grid of one unit cell (read-only)."""
    out = np.empty((n, n, n))
    implicit.tpms_cell_values(code, n, out)
    values = out.ravel()
    values.flags.writeable = False
    return values


def _side(values: np.ndarray, variant: str) -> np.ndarray:
    """The values whose lowest quantiles are the solid: ``phi``, ``|phi|`` or ``-phi``."""
    if variant == "sheet":
        return np.abs(values)
    if variant == "upper_network":
        return -values
    return values


def level_of_fraction(surface: str, variant: str, fraction, n: int = _CALIBRATION_SAMPLES):
    """The level ``t`` whose solid has the volume fraction ``fraction`` (a number or an
    array), on a fine sampling of the unit cell."""
    side = _side(_unit_cell_values(implicit.SURFACES[surface], n), variant)
    t = np.quantile(side, fraction)
    return -t if variant == "upper_network" else t


def fraction_of_level(surface: str, variant: str, level: float, n: int = 128) -> float:
    """The volume fraction of the solid at the level ``level`` (numerical)."""
    values = _unit_cell_values(implicit.SURFACES[surface], n)
    if variant == "sheet":
        return float(np.mean(np.abs(values) <= level))
    if variant == "upper_network":
        return float(np.mean(values >= level))
    return float(np.mean(values <= level))


@lru_cache(maxsize=16)
def _cell_distances(code: int, cell: tuple, n: int = _CALIBRATION_SAMPLES) -> np.ndarray:
    """The distance to the surface at the centres of an n^3 grid of one unit cell (sorted,
    read-only)."""
    out = np.empty((n, n, n))
    implicit.tpms_cell_distances(code, 2.0 * np.pi / np.array(cell, dtype=float), n, out)
    values = np.sort(out.ravel())
    values.flags.writeable = False
    return values


def wall_fraction(surface: str, thickness: float, cell_size=1.0) -> float:
    """The volume fraction of the walls of constant thickness ``thickness`` about a surface of
    unit cell ``cell_size`` (one edge or three), counted on a fine sampling of the cell.

    While the walls do not touch one another, it is ``S t + pi chi t^3 / 6`` per cell, with
    the area ``S`` and the Euler characteristic ``chi`` of the surface in the cell."""
    cell = tuple(float(c) for c in as_triplet(cell_size, "cell_size", positive=True))
    values = _cell_distances(implicit.SURFACES[surface], cell)
    # the samples within half a spacing of the boundary count by the part of it they cover
    h = float(np.mean(cell)) / _CALIBRATION_SAMPLES
    half = 0.5 * float(thickness)
    start, stop = np.searchsorted(values, (half - 0.5 * h, half + 0.5 * h))
    return float((start + np.sum((half - values[start:stop]) / h + 0.5)) / len(values))


def thickness_of_fraction(surface: str, fraction: float, cell_size=1.0) -> float:
    """The constant wall thickness whose sheet has the volume fraction ``fraction``: the
    inverse of :func:`wall_fraction`."""
    check_fraction(fraction, "fraction")
    cell = tuple(float(c) for c in as_triplet(cell_size, "cell_size", positive=True))
    widest = 2.0 * float(_cell_distances(implicit.SURFACES[surface], cell)[-1]) + min(cell) / 10
    return float(brentq(lambda t: wall_fraction(surface, t, cell) - fraction, 0.0, widest))


@register_kind
class TPMSStructure(Microstructure):
    """Solid ``{phi <= level}`` (network), ``{|phi| <= level}`` (sheet) or
    ``{phi >= level}`` (the other network); with ``levels``, the level varies along
    ``gradient_axis``, interpolated linearly in a table of levels at equally spaced
    positions from the lower to the upper face of the domain (a graded TPMS). With
    ``wall_thickness``, the points at half of it at most from the surface ``phi = 0``."""

    kind = "tpms"

    def __init__(
        self, domain, surface, variant, level, cell_size, *, levels=None, gradient_axis=0,
        cells_around=None, cylinder_axis=2, cylinder_center=None, wall_thickness=None, **kwargs,
    ):  # fmt: skip
        super().__init__(domain, **kwargs)
        self.surface = surface
        self.variant = variant
        self.level = float(level)
        self.cell_size = np.asarray(as_triplet(cell_size, "cell_size", positive=True))
        self.levels = None if levels is None else np.asarray(levels, dtype=float)
        self.gradient_axis = int(gradient_axis)
        self._code = implicit.SURFACES[surface]
        self._mode = implicit.MODES[variant]
        self._k = 2.0 * np.pi / self.cell_size
        self._table = np.array([self.level]) if self.levels is None else self.levels
        #: Thickness of the walls where it is constant (None: the solid of a level)
        self.wall_thickness = None if wall_thickness is None else float(wall_thickness)
        if self.wall_thickness is not None:
            self._mode = implicit.WALL
            self._table = np.array([0.5 * self.wall_thickness])
        #: Cylindrical coordinates: the number of cells around the axis (None: Cartesian)
        self.cells_around = None if cells_around is None else int(cells_around)
        self.cylinder_axis = int(cylinder_axis)
        self.cylinder_center = (
            domain.center if cylinder_center is None else np.asarray(cylinder_center, float)
        )
        self._frame = np.zeros(6)
        if self.cells_around is not None:
            self._frame[:] = [1.0, self.cells_around, self.cylinder_axis, *self.cylinder_center]

    def _args(self):
        axis = self.gradient_axis
        return (
            self._code,
            self._mode,
            self._table,
            axis,
            float(self.domain.lower[axis]),
            float(self.domain.lengths[axis]),
            self._k,
            self.domain.lower,
            self._frame,
        )

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        out = np.zeros(grid.shape, dtype=np.uint8)
        implicit.tpms_count(
            *self._args(), grid.origin, grid.spacing, np.array(grid.shape, dtype=np.int64), ss, out
        )
        if ss == 1:
            return VoxelImage.from_grid(out, grid, name="phase", metadata=self.image_metadata())
        data = out.astype(np.float32) / np.float32(ss**3)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """First-order signed distance ``f / |grad f|`` of the function of the solid
        (``phi - t``, ``|phi| - t`` or ``t - phi``; negative in the solid); the distance to
        the walls themselves where their thickness is constant."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        out = np.empty(grid.shape, dtype=np.float32)
        implicit.tpms_level_set(
            *self._args(), grid.origin, grid.spacing, np.array(grid.shape, dtype=np.int64), out
        )
        return VoxelImage.from_grid(out, grid, name="level_set", metadata=self.image_metadata())

    def contains(self, points) -> np.ndarray:
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        out = np.zeros(len(pts), dtype=np.bool_)
        implicit.tpms_points(*self._args(), pts, out)
        return out

    #: The first-order distance is a distance near the surface; margin for its curvature
    lipschitz = 1.5

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The distance of :meth:`level_set` at the points."""
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        out = np.empty(len(pts))
        implicit.tpms_level_points(*self._args(), pts, out)
        return out

    def summary(self) -> dict:
        cells = self.domain.lengths / self.cell_size
        out = {"surface": self.surface, "cells": "x".join(f"{c:g}" for c in cells)}
        if self.levels is not None:
            out["graded"] = "xyz"[self.gradient_axis]
        if self.cells_around is not None:
            out["around"] = self.cells_around
        if self.wall_thickness is not None:
            out["wall"] = f"{self.wall_thickness:g}"
        return out

    def _geometry(self) -> dict:
        out = {
            "surface": self.surface,
            "variant": self.variant,
            "level": self.level,
            "cell_size": self.cell_size.tolist(),
        }
        if self.levels is not None:
            out["levels"] = self.levels.tolist()
            out["gradient_axis"] = self.gradient_axis
        if self.cells_around is not None:
            out["cells_around"] = self.cells_around
            out["cylinder_axis"] = self.cylinder_axis
            out["cylinder_center"] = np.asarray(self.cylinder_center).tolist()
        if self.wall_thickness is not None:
            out["wall_thickness"] = self.wall_thickness
        return out

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(
            domain,
            geometry["surface"],
            geometry["variant"],
            geometry["level"],
            geometry["cell_size"],
            levels=geometry.get("levels"),
            gradient_axis=geometry.get("gradient_axis", 0),
            cells_around=geometry.get("cells_around"),
            cylinder_axis=geometry.get("cylinder_axis", 2),
            cylinder_center=geometry.get("cylinder_center"),
            wall_thickness=geometry.get("wall_thickness"),
            **kwargs,
        )


@register
@anisotropic
@dataclass(frozen=True)
class TPMS(Model):
    """TPMS lattice: gyroid, Schwarz P (primitive) and D (diamond), Neovius, Schoen's I-WP
    and F-RD, Fischer–Koch S, the lidinoid, split P or I2-Y (nodal approximations).

    ``network``: solid ``{phi <= level}``; ``sheet``: solid ``{|phi| <= level}`` (walls
    around the minimal surface); ``upper_network``: the network on the other side of the
    surface, ``{phi >= level}`` (the image of the network by a symmetry of the lattice for
    the balanced surfaces: gyroid, Schwarz P and D, Neovius, Fischer–Koch S). Give the
    level, the target volume fraction (solid fraction), from which the level is computed
    on a fine sampling of the unit cell, or the fractions of a graded TPMS:
    ``fraction_gradient`` lists the volume fractions at equally spaced positions from the
    lower to the upper face of the domain along ``gradient_axis`` (two values: a linear
    gradient), interpolated linearly, each position at the level of its fraction (in a
    non-periodic domain). With ``cells_around``, the cells wrap around ``cylinder_axis``
    (conformal TPMS of tubes and columns): ``X = 2 pi r / a_1``, ``Y = n theta``,
    ``Z = 2 pi s / a_3`` in the cylindrical coordinates about the axis.

    The walls of the sheet of a level are thicker where ``phi`` varies slowly.
    ``wall_thickness`` gives instead a sheet of constant thickness, the points at half of it
    at most from the surface, as a shell offset on both sides (:func:`thickness_of_fraction`
    gives the thickness of a volume fraction).
    """

    name = "tpms"
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "solid"}
    count_label = "unit cells"

    surface: str = param(
        "gyroid",
        doc="gyroid, schwarz_p, schwarz_d, neovius, schoen_iwp, schoen_frd, fischer_koch_s, "
        "lidinoid, split_p or i2_y",
        kind="str",
    )
    cell_size: float | tuple = param(
        1.0, doc="Edge of the unit cell (one value or three)", kind="vector", unit="length"
    )
    variant: str = param(
        "network",
        doc="'network' (solid skeleton, phi <= level), 'sheet' (walls, |phi| <= level) or "
        "'upper_network' (the other skeleton, phi >= level)",
        kind="str",
    )
    level: float | None = param(None, doc="Level t of the iso-surface")
    volume_fraction: float | None = param(None, doc="Target solid volume fraction", kind="fraction")
    fraction_gradient: tuple[float, ...] | None = param(
        None,
        doc="Solid volume fractions at equally spaced positions from the lower to the upper "
        "face of the domain along gradient_axis, interpolated linearly: a graded TPMS "
        "(non-periodic domains)",
        kind="floats",
    )
    gradient_axis: int = param(
        0, doc="Axis of the gradient of the volume fraction: 0, 1 or 2", kind="int"
    )
    cells_around: int | None = param(
        None,
        doc="Conformal TPMS: the number of cells around cylinder_axis (cylindrical "
        "coordinates r, theta, s: cell_size along r and s; non-periodic domains)",
        kind="int",
    )
    cylinder_axis: int = param(2, doc="Axis of the cylindrical coordinates: 0, 1 or 2", kind="int")
    cylinder_center: tuple[float, ...] | None = param(
        None,
        doc="A point of the axis of the cylindrical coordinates (default: the centre of the "
        "domain)",
        kind="floats",
        unit="length",
    )
    wall_thickness: float | None = param(
        None,
        doc="Constant thickness of the walls of a sheet, measured across them, in place of a "
        "level or a fraction",
        unit="length",
    )
    anisotropy: Anisotropy | None = param(None, doc=ANISOTROPY, kind="anisotropy", kw_only=True)

    def _validate(self) -> None:
        if self.surface not in implicit.SURFACES:
            raise ValueError(f"surface: expected one of {list(SURFACES)}, got {self.surface!r}")
        if self.variant not in implicit.MODES:
            raise ValueError(f"variant: expected one of {list(VARIANTS)}, got {self.variant!r}")
        cell = as_triplet(self.cell_size, "cell_size", positive=True)
        sizes = (self.level, self.volume_fraction, self.fraction_gradient, self.wall_thickness)
        if sum(v is not None for v in sizes) != 1:
            raise ValueError(
                "give exactly one of 'level', 'volume_fraction', 'fraction_gradient' and "
                "'wall_thickness'"
            )
        if self.wall_thickness is not None:
            if self.variant != "sheet":
                raise ValueError("wall_thickness: the thickness of a sheet (variant: sheet)")
            if not 0.0 < self.wall_thickness < min(cell):
                raise ValueError(
                    "wall_thickness: positive, below the edge of the unit cell, got "
                    f"{self.wall_thickness:g}"
                )
        if self.volume_fraction is not None:
            check_fraction(self.volume_fraction, "volume_fraction")
        if self.fraction_gradient is not None:
            if len(self.fraction_gradient) < 2:
                raise ValueError(
                    "fraction_gradient: the fractions at two positions at least (the lower "
                    "and upper faces)"
                )
            for f in self.fraction_gradient:
                check_fraction(f, "fraction_gradient")
        if self.gradient_axis not in (0, 1, 2):
            raise ValueError("gradient_axis: 0, 1 or 2")
        if self.variant == "sheet" and self.level is not None and self.level < 0:
            raise ValueError("level: must be non-negative for sheet TPMS")
        if self.cells_around is not None and self.cells_around < 1:
            raise ValueError("cells_around: at least one cell around the axis")
        if self.cylinder_axis not in (0, 1, 2):
            raise ValueError("cylinder_axis: 0, 1 or 2")
        if self.cylinder_center is not None and len(self.cylinder_center) != 3:
            raise ValueError("cylinder_center: three coordinates")

    @property
    def iso_level(self) -> float:
        """The level of the solid (of the mean fraction of a graded TPMS)."""
        if self.level is not None:
            return float(self.level)
        if self.wall_thickness is not None:
            raise ValueError("tpms: walls of constant thickness have no level")
        return float(level_of_fraction(self.surface, self.variant, self.mean_fraction()))

    def mean_fraction(self) -> float:
        """The target volume fraction, or the mean of the profile of a graded TPMS."""
        if self.fraction_gradient is not None:
            f = np.asarray(self.fraction_gradient, dtype=float)
            return float(np.mean(0.5 * (f[1:] + f[:-1])))
        if self.volume_fraction is not None:
            return float(self.volume_fraction)
        return self.solid_fraction()

    def graded_levels(self) -> np.ndarray | None:
        """The table of the levels of a graded TPMS, at ``_GRADED_SAMPLES`` positions per
        interval of its fractions (None for a constant level)."""
        if self.fraction_gradient is None:
            return None
        f = np.asarray(self.fraction_gradient, dtype=float)
        s = np.linspace(0.0, 1.0, _GRADED_SAMPLES * (len(f) - 1) + 1)
        fractions = np.interp(s, np.linspace(0.0, 1.0, len(f)), f)
        return np.asarray(level_of_fraction(self.surface, self.variant, fractions), dtype=float)

    def solid_fraction(self) -> float:
        """Volume fraction of the solid (numerical; the mean of a graded profile)."""
        if self.fraction_gradient is not None:
            return self.mean_fraction()
        if self.wall_thickness is not None:
            return wall_fraction(self.surface, self.wall_thickness, self.cell_size)
        return fraction_of_level(self.surface, self.variant, self.iso_level)

    def generate(self, domain: Domain, seed: SeedLike = None) -> TPMSStructure:
        _, seed_info = make_rng(seed)
        cell = np.array(as_triplet(self.cell_size, "cell_size", positive=True))
        levels = self.graded_levels()
        if levels is not None and domain.periodic:
            raise ValueError("tpms: a graded TPMS needs a non-periodic domain")
        if self.cells_around is not None and domain.periodic:
            raise ValueError("tpms: a conformal (cylindrical) TPMS needs a non-periodic domain")
        if domain.periodic:
            ratio = domain.lengths / cell
            if np.any(np.abs(ratio - np.rint(ratio)) > 1e-6 * np.maximum(ratio, 1.0)):
                raise ValueError(
                    "tpms: a periodic domain must contain a whole number of unit cells "
                    f"(domain {domain.size}, cell {tuple(cell)})"
                )
        if self.wall_thickness is not None:
            level = 0.0
        else:
            level = self.iso_level if levels is None else float(np.mean(levels))
        return TPMSStructure(
            domain,
            self.surface,
            self.variant,
            level,
            tuple(cell),
            levels=levels,
            gradient_axis=self.gradient_axis,
            cells_around=self.cells_around,
            cylinder_axis=self.cylinder_axis,
            cylinder_center=self.cylinder_center,
            wall_thickness=self.wall_thickness,
            model=self,
            seed=seed_info,
        )

    def expected_count(self, domain: Domain) -> float:
        """Number of unit cells in the domain."""
        return domain.volume / float(np.prod(np.broadcast_to(self.cell_size, 3)))

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        if self.fraction_gradient is not None:
            return {"volume_fraction": self.mean_fraction()}
        if self.wall_thickness is not None:
            # around a cylinder, the cells widen with the radius: no fraction of one cell
            around = self.cells_around is not None
            return {} if around else {"volume_fraction": self.solid_fraction()}
        return {"level": self.iso_level, "volume_fraction": self.solid_fraction()}


@register_kind
class TPMSLayersStructure(Microstructure):
    """Layers of a TPMS: the phase ``k`` (1 to ``n``) the band ``t_{k-1} < v <= t_k`` of
    the variable ``v`` of the variant (``phi``, ``|phi|`` or ``-phi``), the phase 0 beyond
    ``t_n`` (see :class:`TPMSLayers`)."""

    kind = "tpms_layers"

    def __init__(self, domain, surface, variant, bounds, cell_size, **kwargs):
        super().__init__(domain, **kwargs)
        self.surface = surface
        self.variant = variant
        self.bounds = np.asarray(bounds, dtype=float)
        self.cell_size = np.asarray(as_triplet(cell_size, "cell_size", positive=True))
        self._code = implicit.SURFACES[surface]
        self._k = 2.0 * np.pi / self.cell_size

    def _variable(self, phi, grad):
        v = np.abs(phi) if self.variant == "sheet" else (-phi if self.variant ==
                                                         "upper_network" else phi)  # fmt: skip
        return v, np.maximum(grad, 1e-12)

    def _on_grid(self, grid: Grid):
        phi = np.empty(grid.shape)
        grad = np.empty(grid.shape)
        shape = np.array(grid.shape, dtype=np.int64)
        implicit.tpms_fields(self._code, self._k, self.domain.lower, np.zeros(6), grid.origin,
                             grid.spacing, shape, phi, grad)  # fmt: skip
        return self._variable(phi, grad)

    def _at(self, points):
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        phi = np.empty(len(pts))
        grad = np.empty(len(pts))
        implicit.tpms_fields_points(self._code, self._k, self.domain.lower, np.zeros(6), pts,
                                    phi, grad)  # fmt: skip
        return self._variable(phi, grad)

    def _phases(self, v) -> np.ndarray:
        k = np.searchsorted(self.bounds, v, side="left") + 1
        return np.where(k > len(self.bounds), 0, k).astype(np.uint8)

    def _function(self, phase: int, v, g):
        if phase == 0:
            return (self.bounds[-1] - v) / g
        upper = v - self.bounds[phase - 1]
        if phase == 1:
            return upper / g
        return np.maximum(self.bounds[phase - 2] - v, upper) / g

    def implicit_phases(self) -> list[int]:
        return list(range(len(self.bounds) + 1))

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        if int(supersampling) != 1:
            raise ValueError("tpms_layers: one sample per voxel (several phases)")
        v, _ = self._on_grid(grid)
        return VoxelImage.from_grid(self._phases(v), grid, name="phase",
                                    metadata=self.image_metadata())  # fmt: skip

    def phase_level_set(self, phase, shape=None, *, voxel_size=None, grid: Grid | None = None):
        """The first-order distance of the band of a phase."""
        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases are {self.implicit_phases()}")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        v, g = self._on_grid(grid)
        data = self._function(phase, v, g).astype(np.float32)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        v, g = self._at(points)
        return {k: self._function(k, v, g) for k in self.implicit_phases()}

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        v, g = self._at(points)
        return self._function(1, v, g)

    def contains(self, points) -> np.ndarray:
        return self.level_set_at(points) <= 0.0

    def phases_at(self, points) -> np.ndarray:
        """The phase of each point."""
        v, _ = self._at(points)
        return self._phases(v)

    #: First-order distances: a margin for the curvature of the bands
    lipschitz = 1.5

    def summary(self) -> dict:
        return {"surface": self.surface, "layers": len(self.bounds)}

    def _geometry(self) -> dict:
        return {"surface": self.surface, "variant": self.variant,
                "bounds": self.bounds.tolist(), "cell_size": self.cell_size.tolist()}  # fmt: skip

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(domain, geometry["surface"], geometry["variant"], geometry["bounds"],
                   geometry["cell_size"], **kwargs)  # fmt: skip


@register
@dataclass(frozen=True)
class TPMSLayers(Model):
    """Layers of a TPMS for composites of several materials (interpenetrating phases):
    the phase ``k`` of ``fractions`` (1 to ``n``) the band of the levels of the variable of
    the variant whose volume fraction is ``fractions[k-1]``, nested from the surface
    (``sheet``: the sheet, then the layers on both of its sides) or from one side
    (``network``: the network, then the layers around it); the phase 0 the rest.
    Adjacent layers share their surfaces: their closed surfaces tile the box
    (:func:`morphogen.mesh.surface.phase_surfaces`)."""

    name = "tpms_layers"
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "layer 1"}
    has_level_set: ClassVar[bool] = False
    count_label = "unit cells"

    surface: str = param("gyroid", doc="The surface (as in tpms)", kind="str")
    cell_size: float | tuple = param(
        1.0, doc="Edge of the unit cell (one value or three)", kind="vector", unit="length"
    )
    variant: str = param(
        "sheet",
        doc="'sheet' (layers about the surface), 'network' or 'upper_network' (layers about a "
        "network)",
        kind="str",
    )
    fractions: tuple[float, ...] = param(
        (0.2, 0.2), doc="Volume fraction of each layer (phases 1, 2...); sum at most 1",
        kind="floats",
    )  # fmt: skip

    def _validate(self) -> None:
        if self.surface not in implicit.SURFACES:
            raise ValueError(f"surface: expected one of {list(SURFACES)}, got {self.surface!r}")
        if self.variant not in implicit.MODES:
            raise ValueError(f"variant: expected one of {list(VARIANTS)}, got {self.variant!r}")
        as_triplet(self.cell_size, "cell_size", positive=True)
        f = np.asarray(self.fractions, dtype=float)
        if len(f) < 1 or len(f) > 254:
            raise ValueError("fractions: between 1 and 254 layers")
        if np.any(f <= 0.0) or f.sum() > 1.0 + 1e-12:
            raise ValueError("fractions: positive, summing to at most 1")

    def active_phases(self) -> dict[int, str]:
        out = {k + 1: f"layer {k + 1}" for k in range(len(self.fractions))}
        if sum(self.fractions) < 1.0 - 1e-12:
            out[0] = "matrix"
        return out

    def bounds(self) -> np.ndarray:
        """The upper level of each layer: the quantiles of the variable at the cumulated
        fractions."""
        cumulated = np.minimum(np.cumsum(np.asarray(self.fractions, dtype=float)), 1.0)
        values = _side(_unit_cell_values(implicit.SURFACES[self.surface]), self.variant)
        out = np.quantile(values, cumulated)
        if cumulated[-1] >= 1.0 - 1e-12:
            out[-1] = np.inf
        return out

    def generate(self, domain: Domain, seed: SeedLike = None) -> TPMSLayersStructure:
        _, seed_info = make_rng(seed)
        cell = np.array(as_triplet(self.cell_size, "cell_size", positive=True))
        if domain.periodic:
            ratio = domain.lengths / cell
            if np.any(np.abs(ratio - np.rint(ratio)) > 1e-6 * np.maximum(ratio, 1.0)):
                raise ValueError(
                    "tpms_layers: a periodic domain must contain a whole number of unit cells"
                )
        return TPMSLayersStructure(domain, self.surface, self.variant, self.bounds(),
                                   tuple(cell), model=self, seed=seed_info)  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        return domain.volume / float(np.prod(np.broadcast_to(self.cell_size, 3)))

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        out = {f"volume_fraction_{k + 1}": float(f) for k, f in enumerate(self.fractions)}
        out["volume_fraction_0"] = float(max(0.0, 1.0 - sum(self.fractions)))
        out["volume_fraction"] = out["volume_fraction_1"]
        return out
