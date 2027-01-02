"""Folded and crossed lattices: plane lattices of walls made three-dimensional by folding
them along their axis, or by crossing two families of their strips.

An extruded honeycomb crushed in its plane has walls as long as the panel, that buckle in
one mode along their whole length. Two ways of breaking them up keep its cell:

* **folded** (:class:`FoldedLattice`, ``folded_lattice``): the section moves along
  ``direction`` by a zigzag of the abscissa along the axis, ``± tan(angle)`` from one fold to
  the next, ``length`` apart: each wall becomes a pleated sheet, as in an origami
  honeycomb. The map is a shear between two folds: it keeps volumes, so the folded lattice has
  the density of the lattice itself, and the walls keep their width in the sections normal to
  the axis (across a wall whose normal makes the angle ``φ`` with ``direction`` in its section,
  the true thickness is ``w / sqrt(1 + tan²(angle) cos² φ)``). Walls along ``direction`` stay
  flat, in their plane.
* **crossed** (:class:`CrossedLattice`, ``crossed_lattice``): strips of the lattice, ``width``
  wide along its axis and ``pitch`` apart, and as many strips of the same lattice turned by a
  quarter about ``normal``, the two families through one another: the cells of a re-entrant
  honeycomb in two orthogonal planes.

The lattice is any model of prisms (:class:`~morphogen.models.auxetics.AuxeticLattice` and the
other cells of the plane, with an ``axis``). A periodic box holds whole cells of it, and whole
folds (twice ``length`` along the axis) or whole pitches. Both answer point queries, exactly;
their level set is that of the lattice at the point brought back (times at most ``sqrt(1 +
tan² angle)`` in slope), cut by the signed distances to the sides of the strips. The walls of
both are meshed as shells by :func:`morphogen.dynamics.shell_mesh`.

Zou et al. (2027) compare the three cores, of re-entrant cells, in panels under blasts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.auxetics import AuxeticLattice
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.shapes import ShapeStructure
from morphogen.seeding import SeedLike, make_rng, seed_from_description

#: Points per evaluation (bounds the memory of large grids)
_CHUNK = 1 << 20


class _ByPoints(Microstructure):
    """A structure of two phases voxelized by its point queries."""

    def _values(self, grid: Grid, evaluate, dtype) -> np.ndarray:
        nx, ny, nz = grid.shape
        out = np.empty(grid.shape, dtype=dtype)
        step = max(1, _CHUNK // (nx * ny))
        for k0 in range(0, nz, step):
            k1 = min(nz, k0 + step)
            values = evaluate(grid.center_points(k0, k1))
            out[:, :, k0:k1] = np.asarray(values).reshape(nx, ny, k1 - k0)
        return out

    def voxelize(
        self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling: int = 1
    ) -> VoxelImage:
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = grid if ss == 1 else Grid(grid.domain, tuple(n * ss for n in grid.shape))
        inside = self._values(fine, self.contains, bool)
        if ss == 1:
            data, name = inside.astype(np.uint8), "phase"
        else:
            n = grid.shape
            data = inside.reshape(n[0], ss, n[1], ss, n[2], ss).mean(
                axis=(1, 3, 5), dtype=np.float32
            )
            name = "fraction"
        return VoxelImage.from_grid(data, grid, name=name, metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """:meth:`level_set_at` at the centres of the voxels, within 4 voxels of the boundary."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        band = 4.0 * float(np.max(grid.spacing))
        data = self._values(grid, lambda p: self.level_set_at(p, band), np.float32)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def summary(self) -> dict:
        return self.inner.summary()


@register_kind
class FoldedStructure(_ByPoints):
    """The realization ``inner`` of a plane lattice folded along its axis (see the module):
    moved along ``direction`` by :meth:`shift`, the slopes ``± slope`` over strips ``length``
    long from the lower face of the box."""

    kind = "folded"

    def __init__(self, domain: Domain, inner: ShapeStructure, direction: int, slope: float,
                 length: float, **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.inner = inner
        self.axis = int(inner.axis)
        self.direction = int(direction)
        self.slope = float(slope)
        self.length = float(length)
        self.lipschitz = float(inner.lipschitz) * math.sqrt(1.0 + self.slope**2)

    def folds(self) -> np.ndarray:
        """The abscissae of the folds along the axis, inside the box."""
        lo, size = float(self.domain.lower[self.axis]), float(self.domain.lengths[self.axis])
        n = math.ceil(size / self.length - 1e-9)
        return lo + self.length * np.arange(1, n)

    def shift(self, along) -> np.ndarray:
        """The displacement along ``direction`` of the section at the abscissa ``along``: a
        zigzag from ``-slope length / 2`` on the lower face to ``+slope length / 2`` at the
        first fold."""
        x = (np.asarray(along, dtype=float) - self.domain.lower[self.axis]) / self.length
        return self.slope * self.length * (0.5 - np.abs(np.mod(x, 2.0) - 1.0))

    def fold(self, points) -> np.ndarray:
        """The points of the lattice, moved by the folds."""
        out = np.array(points, dtype=float).reshape(-1, 3)
        out[:, self.direction] += self.shift(out[:, self.axis])
        return out

    def unfold(self, points) -> np.ndarray:
        """The points of the lattice that the folds bring to ``points``."""
        out = np.array(points, dtype=float).reshape(-1, 3)
        out[:, self.direction] -= self.shift(out[:, self.axis])
        return out

    def contains(self, points) -> np.ndarray:
        return self.inner.contains(self.unfold(points))

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The function of the lattice at the points unfolded: its zero set is the boundary,
        its values the distances in the sections, at most ``sqrt(1 + slope²)`` times those in
        space."""
        return self.inner.level_set_at(self.unfold(points), reach)

    def _geometry(self) -> dict:
        return {"inner": self.inner.to_dict(), "direction": self.direction, "slope": self.slope,
                "length": self.length}  # fmt: skip

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        inner = Microstructure.from_dict(geometry["inner"])
        return cls(domain, inner, geometry["direction"], geometry["slope"], geometry["length"],
                   **kwargs)  # fmt: skip


@register_kind
class CrossedStructure(_ByPoints):
    """Strips of the realization ``inner`` of a plane lattice, ``width`` wide along its axis and
    ``pitch`` apart (their centres ``offset`` pitches from the lower face of the box), and the
    same strips with the axis and the direction ``across`` exchanged."""

    kind = "crossed"

    def __init__(self, domain: Domain, inner: ShapeStructure, across: int, width: float,
                 pitch: float, offset: float = 0.25, **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.inner = inner
        self.axis = int(inner.axis)
        self.across = int(across)
        self.normal = 3 - self.axis - self.across
        self.width, self.pitch, self.offset = float(width), float(pitch), float(offset)
        self.lipschitz = float(inner.lipschitz)

    def exchanged(self, points) -> np.ndarray:
        """The points with their abscissae along the axis and across it exchanged, from the
        lower corner of the box: where the lattice is that of the turned strips."""
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        out, lower = p.copy(), self.domain.lower
        out[:, self.axis] = lower[self.axis] + p[:, self.across] - lower[self.across]
        out[:, self.across] = lower[self.across] + p[:, self.axis] - lower[self.axis]
        return out

    def strips(self, axis: int) -> np.ndarray:
        """The strips whose width lies along ``axis`` (the axis of the lattice, or the
        direction across it): their two sides, cut by the box."""
        lo, hi = float(self.domain.lower[axis]), float(self.domain.upper[axis])
        k = np.arange(-1, math.ceil((hi - lo) / self.pitch) + 2)
        centres = lo + (k + self.offset) * self.pitch
        sides = np.column_stack([centres - 0.5 * self.width, centres + 0.5 * self.width])
        sides = np.clip(sides, lo, hi)
        return sides[sides[:, 1] - sides[:, 0] > 1e-9 * (hi - lo)]

    def _beside(self, points: np.ndarray, axis: int) -> np.ndarray:
        """The signed distance to the sides of the strips whose width lies along ``axis``."""
        x = (points[:, axis] - self.domain.lower[axis]) / self.pitch - self.offset
        return self.pitch * np.abs(x - np.rint(x)) - 0.5 * self.width

    def contains(self, points) -> np.ndarray:
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        first = self.inner.contains(p) & (self._beside(p, self.axis) < 0.0)
        turned = self.inner.contains(self.exchanged(p)) & (self._beside(p, self.across) < 0.0)
        return first | turned

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The smaller of the functions of the two families, each the larger of that of the
        lattice and of the distance to the sides of its strips."""
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        first = np.maximum(self.inner.level_set_at(p, reach), self._beside(p, self.axis))
        turned = np.maximum(self.inner.level_set_at(self.exchanged(p), reach),
                            self._beside(p, self.across))  # fmt: skip
        return np.minimum(first, turned)

    def _geometry(self) -> dict:
        return {"inner": self.inner.to_dict(), "across": self.across, "width": self.width,
                "pitch": self.pitch, "offset": self.offset}  # fmt: skip

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        inner = Microstructure.from_dict(geometry["inner"])
        return cls(domain, inner, geometry["across"], geometry["width"], geometry["pitch"],
                   geometry["offset"], **kwargs)  # fmt: skip


class _OfLattice:
    """What the two models share: the lattice that they transform."""

    name: ClassVar[str] = ""

    def _plane(self) -> tuple[int, tuple[int, int]]:
        """The axis of the prisms of the lattice, and the axes of its plane."""
        lattice = self.model
        axis = getattr(lattice, "axis", None)
        if not isinstance(lattice, Model) or axis not in (0, 1, 2):
            raise ValueError("model: a lattice of the plane extruded along its axis "
                             "(auxetic_lattice...)")  # fmt: skip
        if getattr(lattice, "dimension", 2) != 2:
            raise ValueError("model: a cell of the plane, extruded along its axis, not a cell of "
                             "space")  # fmt: skip
        u, v = (a for a in range(3) if a != axis)
        return int(axis), (u, v)

    def _realize(self, domain: Domain, seed: SeedLike):
        """The realization of the lattice in the box."""
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        child = seed_from_description(seed_info).spawn(1)[0] if seed_info else rng.spawn(1)[0]
        inner = self.model.generate(domain, child)
        if not isinstance(inner, ShapeStructure) or inner.dimension != 2:
            raise ValueError(f"{self.name}: a lattice of prisms (auxetic_lattice, rotating_units, "
                             f"perforated_auxetic...), not {self.model.name}")  # fmt: skip
        return inner, seed_info

    def _whole(self, domain: Domain, axis: int, period: float, what: str) -> None:
        if not domain.periodic:
            return
        ratio = float(domain.lengths[axis]) / period
        if abs(ratio - round(ratio)) > 1e-6 * max(ratio, 1.0) or round(ratio) < 1:
            raise ValueError(
                f"{self.name}: a periodic domain holds whole {what} along {'xyz'[axis]}, "
                f"{period:.6g} long (cell_domain gives one)"
            )

    def _periods(self) -> np.ndarray:
        """The periods of the structure along x, y and z."""
        raise NotImplementedError  # pragma: no cover (each model)

    def cell_domain(self, cells=1, periodic: bool = True, origin=(0.0, 0.0, 0.0)) -> Domain:
        """A domain of ``cells`` whole periods along x, y and z (one number or three)."""
        n = np.broadcast_to(np.asarray(cells, dtype=int), (3,))
        return Domain(tuple(n * self._periods()), origin=origin, periodic=periodic)

    def expected_count(self, domain: Domain) -> float:
        """The number of periods in the domain."""
        return float(np.prod(np.asarray(domain.lengths, dtype=float) / self._periods()))


@register
@dataclass(frozen=True)
class FoldedLattice(_OfLattice, Model):
    """A lattice of the plane folded along its axis, as an origami honeycomb: its sections move
    along ``direction`` by ``tan(angle)`` per unit length along the axis, back and forth over
    strips ``length`` long (see the module)."""

    name = "folded_lattice"
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "solid"}
    count_label = "cells"

    model: Model = param(
        AuxeticLattice(axis=0), doc="The lattice: a cell of the plane extruded along its axis "
        "(a mapping with its type: auxetic_lattice, rotating_units...)", kind="model",
    )  # fmt: skip
    angle: float = param(20.0, doc="Angle of the folded strips with the axis (degrees, from 0, "
                         "the lattice itself, to 80)")  # fmt: skip
    length: float = param(1.0, doc="Length of a strip along the axis, from a fold to the next "
                          "(half the period)", unit="length")  # fmt: skip
    direction: int | None = param(None, doc="Axis along which the sections move: 0, 1 or 2, one "
                                  "of the two of the plane of the lattice (default: the "
                                  "last, that of the long ribs of the re-entrant cells)",
                                  kind="int")  # fmt: skip

    def _validate(self) -> None:
        axis, plane = self._plane()
        if not 0.0 <= float(self.angle) <= 80.0:
            raise ValueError("angle: from 0 to 80 degrees")
        if not (math.isfinite(self.length) and self.length > 0.0):
            raise ValueError("length: positive")
        if self.direction is not None and self.direction not in plane:
            raise ValueError(f"direction: an axis of the plane of the lattice, {plane[0]} or "
                             f"{plane[1]} (its prisms are along {axis})")  # fmt: skip

    def _periods(self) -> np.ndarray:
        axis, plane = self._plane()
        out = np.empty(3)
        out[axis] = 2.0 * self.length
        out[list(plane)] = self.model.period
        return out

    def generate(self, domain: Domain, seed: SeedLike = None) -> FoldedStructure:
        axis, plane = self._plane()
        self._whole(domain, axis, 2.0 * self.length, "pairs of folds")
        inner, seed_info = self._realize(domain, seed)
        direction = plane[1] if self.direction is None else self.direction
        return FoldedStructure(domain, inner, direction, math.tan(math.radians(self.angle)),
                               self.length, model=self, seed=seed_info)  # fmt: skip

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The volume fraction of the lattice (``volume_fraction``, or that of thin ribs to
        first order, ``volume_fraction_first_order``), which the folds keep."""
        values = self.model.theory(None)
        return {k: v for k, v in values.items() if k.startswith("volume_fraction")}


@register
@dataclass(frozen=True)
class CrossedLattice(_OfLattice, Model):
    """Strips of a lattice of the plane and the same strips turned by a quarter about
    ``normal``, crossing one another (see the module)."""

    name = "crossed_lattice"
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "solid"}
    count_label = "cells"

    model: Model = param(
        AuxeticLattice(axis=0), doc="The lattice: a cell of the plane extruded along its axis "
        "(a mapping with its type: auxetic_lattice, rotating_units...)", kind="model",
    )  # fmt: skip
    width: float = param(0.3, doc="Width of the strips", unit="length")
    pitch: float | None = param(None, doc="Distance between the strips (default: the period of "
                                "the lattice across its axis)", unit="length")  # fmt: skip
    normal: int | None = param(None, doc="Axis about which the second family is turned: 0, 1 or "
                               "2, one of the two of the plane of the lattice (default: the "
                               "first, across the long ribs of the re-entrant cells)",
                               kind="int")  # fmt: skip
    offset: float = param(0.25, doc="Place of the strips in their pitch, from 0 to 1 (0.25: the "
                          "middle of a long rib of the re-entrant cells, for a pitch of one "
                          "period; 0.5 for half a period)")  # fmt: skip

    def _validate(self) -> None:
        axis, plane = self._plane()
        if self.normal is not None and self.normal not in plane:
            raise ValueError(f"normal: an axis of the plane of the lattice, {plane[0]} or "
                             f"{plane[1]} (its prisms are along {axis})")  # fmt: skip
        if self.pitch is not None and not (math.isfinite(self.pitch) and self.pitch > 0.0):
            raise ValueError("pitch: positive")
        if not (math.isfinite(self.width) and self.width > 0.0):
            raise ValueError("width: positive")
        if self.pitch is not None and self.width > self.pitch:
            raise ValueError("width: at most the pitch of the strips")
        if not 0.0 <= float(self.offset) <= 1.0:
            raise ValueError("offset: from 0 to 1")

    def _layout(self) -> tuple[int, int, int, float, float]:
        """The axis of the lattice, the direction across, the normal, the period of the lattice
        across and the pitch."""
        axis, plane = self._plane()
        normal = plane[0] if self.normal is None else int(self.normal)
        across = 3 - axis - normal
        period = float(self.model.period[plane.index(across)])
        return axis, across, normal, period, float(self.pitch or period)

    def _periods(self) -> np.ndarray:
        _, _, normal, period, pitch = self._layout()
        ratio = max(period, pitch) / min(period, pitch)
        if abs(ratio - round(ratio)) > 1e-9 * ratio:
            raise ValueError(f"{self.name}: no small period: a pitch that is a multiple or a "
                             "divisor of the period of the lattice")  # fmt: skip
        out = np.full(3, max(period, pitch))
        out[normal] = float(self.model.period[self._plane()[1].index(normal)])
        return out

    def generate(self, domain: Domain, seed: SeedLike = None) -> CrossedStructure:
        axis, across, _, period, pitch = self._layout()
        if self.width > pitch:
            raise ValueError(f"{self.name}: width: at most the pitch of the strips, {pitch:.6g}")
        for side in (axis, across):
            self._whole(domain, side, period, "cells of the lattice")
            self._whole(domain, side, pitch, "pitches of the strips")
        inner, seed_info = self._realize(domain, seed)
        return CrossedStructure(domain, inner, across, self.width, pitch, self.offset, model=self,
                                seed=seed_info)  # fmt: skip


__all__ = ["CrossedLattice", "CrossedStructure", "FoldedLattice", "FoldedStructure"]
