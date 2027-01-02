"""Graded families: one periodic cell thickened or thinned to any density, and the laws of its
properties with the density.

**The family.** The solid of a cell (an optimized design, a realization of any model, any
periodic image) is moved along its distance to the interface. With ``φ`` that distance,
positive in the solid and periodic, the member of offset ``t`` is ``{φ > t}``: thinned for
``t > 0``, the cell itself at ``t = 0``, thickened for ``t < 0``, solid at the end. The members
are nested, so that two neighbours of different densities always share the section of the
thinner one across their common face, and their conductivities and stiffnesses grow with the
density (in the order of the quadratic forms).

**The skeleton.** Offsets alone cut a cell across its thinnest member, far above zero density.
The family therefore keeps, in all its members, the skeleton of the solid
(:func:`~morphogen.analysis.thinning.periodic_skeleton`: its loops, sheets and closed voids, on
the torus, without its dead ends), ``width`` voxels thick. Below the density of this skeleton
alone the family has no member: :attr:`CellFamily.min_density`. The parts of the solid that no
path joins to the skeleton are islands: no member holds them.

**The densities.** Voxels crossed by the interface are covered in part, ``clip(1/2 + ψ/h, 0,
1)`` with ``ψ`` the level of the member and ``h`` the voxel: the density varies continuously
with the offset, and the offset of a density is found by bisection.

**The laws.** :class:`DensityLaw` holds the conductivity and the stiffness homogenized
(:class:`~morphogen.optimization.cell.PeriodicCell`) at some densities, and interpolates them
between by monotone cubics (Fritsch & Carlson 1980) with their derivatives, which the design of
parts needs (:mod:`morphogen.optimization.heat`). :meth:`DensityLaw.check` gives the error of
the interpolation, each sample left out in turn, and tells whether the samples lie inside the
bounds of the composites of two phases. :func:`model_law` gives the law of a model of the
registry over its volume fraction (triply periodic surfaces, lattices...), which needs no
offset.
"""

from __future__ import annotations

import heapq
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numba import njit
from scipy import ndimage
from scipy.interpolate import PchipInterpolator

from morphogen.analysis.connectivity import connected_components, wrapping
from morphogen.analysis.thinning import periodic_distance, periodic_skeleton
from morphogen.homogenization.materials import Material
from morphogen.optimization.cell import PeriodicCell
from morphogen.optimization.topology import CellDesign, conductivity_bounds

__all__ = ["CellFamily", "DensityLaw", "cell_frame", "family_from_config", "model_law",
           "sample_law"]  # fmt: skip

PHYSICS = ("thermal", "elastic")
#: The kinds of frames of a cell (:func:`cell_frame`)
FRAMES = ("faces", "edges")
#: The densities at which the cells of a family are drawn, the others interpolated
SHADES = 101
#: The keys of a family in a configuration, and the sources of its cell (one of them)
SOURCES = ("design", "model", "start", "law")
FAMILY = (*SOURCES, "seed", "voxels", "refinement", "phase", "width", "skeleton", "frame",
          "samples")  # fmt: skip


@njit(cache=True)
def _reach(level, marker):
    """The largest, over the paths through the faces of a periodic image from a voxel to the
    ``marker``, of the least ``level`` along the path."""
    nx, ny, nz = level.shape
    out = np.full(level.shape, -np.inf)
    heap = [(0.0, 0)]
    heap.pop()
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if marker[i, j, k]:
                    out[i, j, k] = level[i, j, k]
                    heap.append((-level[i, j, k], (i * ny + j) * nz + k))
    heapq.heapify(heap)
    while len(heap):
        value, p = heapq.heappop(heap)
        k = p % nz
        j = (p // nz) % ny
        i = p // (ny * nz)
        if -value < out[i, j, k]:
            continue
        for a in range(6):
            u, v, w = i, j, k
            step = 1 if a % 2 else -1
            if a < 2:
                u = (i + step) % nx
            elif a < 4:
                v = (j + step) % ny
            else:
                w = (k + step) % nz
            reached = min(-value, level[u, v, w])
            if reached > out[u, v, w]:
                out[u, v, w] = reached
                heapq.heappush(heap, (-reached, (u * ny + v) * nz + w))
    return out


def _voxels(mask) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.ndim == 2:
        mask = mask[:, :, None]
    if mask.ndim != 3:
        raise ValueError("solid: a periodic image (nx, ny, nz), nz = 1 for a planar cell")
    return mask > 0


def cell_frame(shape, width: int = 1, kind: str = "faces") -> np.ndarray:
    """The frame of a periodic cell of ``shape`` voxels: ``faces``, a wall on each of its faces
    (each side, for a planar cell), ``edges``, a strut along each of its edges (each corner,
    for a planar cell), ``width`` voxels thick on each side of the face. Two cells that hold
    the same frame meet over the whole of it, whatever they are inside."""
    shape = tuple(int(n) for n in shape)
    if len(shape) != 3 or min(shape) < 1:
        raise ValueError("shape: three positive numbers of voxels (nz = 1: a planar cell)")
    if kind not in FRAMES:
        raise ValueError(f"frame: one of {', '.join(FRAMES)}, got {kind!r}")
    if int(width) != width or width < 1:
        raise ValueError("width: a positive number of voxels")
    axes = [a for a in range(3) if not (a == 2 and shape[2] == 1)]
    if 2 * int(width) >= min(shape[a] for a in axes):
        raise ValueError("width: a frame that leaves room in the cell")
    near = np.zeros(shape, dtype=np.int64)  # the axes along which a voxel is next to a face
    for a in axes:
        x = np.arange(shape[a])
        on = (x < width) | (x >= shape[a] - width)
        near += on.reshape([-1 if b == a else 1 for b in range(3)])
    return near >= (1 if kind == "faces" else 2)


class CellFamily:
    """The family of a periodic cell (see the module).

    ``solid``: its image, ``(nx, ny, nz)`` cubic voxels of edge ``voxel_size`` (``nz = 1``: a
    planar cell); ``width``: the thickness of the skeleton kept in every member, in voxels
    (``skeleton=False``: none kept, plain offsets, which come apart as they thin);
    ``held``: voxels solid in every member, such as a frame (:func:`cell_frame`).
    :meth:`from_design` and :meth:`from_microstructure` build it from a design or from a
    realization, on a finer grid if asked."""

    def __init__(self, solid, *, voxel_size: float = 1.0, width: float = 2.0,
                 skeleton: bool = True, held=None, name: str = "cell"):  # fmt: skip
        solid = _voxels(solid)
        if held is None:
            self.held = np.zeros(solid.shape, dtype=bool)
        else:
            self.held = _voxels(held)
            if self.held.shape != solid.shape:
                raise ValueError("held: an image of the shape of the solid")
        solid = solid | self.held
        if not solid.any() or solid.all():
            raise ValueError("solid: a cell with solid and void")
        if not float(voxel_size) > 0:
            raise ValueError("voxel_size: positive")
        if not float(width) >= 1.0:
            raise ValueError("width: the thickness of the skeleton, one voxel at least")
        self.shape = solid.shape
        self.voxel_size = float(voxel_size)
        self.width = float(width)
        self.name = str(name)
        level = periodic_distance(solid)
        kept = np.full(self.shape, -np.inf)
        self.skeleton = None
        if skeleton:
            self.skeleton = self._skeleton(solid, level)
            # `width` voxels about the skeleton, within the solid of the cell
            kept = np.minimum(0.5 * self.width - _distance_to(self.skeleton), level)
            level = _reach(level, self.skeleton | self.held)
        kept[self.held] = 0.5
        #: The distance to the interface (voxels; positive in the solid), and the level of what
        #: every member keeps
        self.level, self.kept = level, kept
        #: The solid of the cell itself, its islands removed
        self.solid = np.maximum(level, kept) > 0
        self._shades: dict[int, np.ndarray] = {}  # the members at SHADES densities, by voxels

    def _skeleton(self, solid, level) -> np.ndarray:
        """The skeleton of the solid without its islands, with the mirror planes of the solid."""
        thin = periodic_skeleton(solid, level)
        found = connected_components(thin.astype(np.uint8), connectivity=6, periodic=True,
                                     return_labels=True)  # fmt: skip
        axes = [a for a in range(3) if not (a == 2 and self.shape[2] == 1)]
        least = min(self.shape[a] for a in axes)
        out = np.zeros(self.shape, dtype=bool)
        for k, size in enumerate(found.sizes, start=1):
            if size < least:  # too short to go around the cell
                continue
            part = found.labels == k
            wraps = wrapping(part.astype(np.uint8))
            if any(wraps["xyz"[a]] for a in axes):
                out |= part
        if not out.any() and not self.held.any():
            raise ValueError(
                "solid: no part of it goes around the periodic cell, there is no skeleton that "
                "joins its neighbours (skeleton=False: plain offsets)"
            )
        for a in axes:  # the thinning breaks the ties of even thicknesses to one side
            if np.array_equal(solid, np.flip(solid, axis=a)):
                out |= np.flip(out, axis=a)
        return out

    # -- constructors ----------------------------------------------------------------------

    @classmethod
    def from_design(cls, design: CellDesign, *, refinement: int = 2, **options) -> CellFamily:
        """The family of an optimized cell, on a grid ``refinement`` times as fine as its own
        (the level set of its densities)."""
        f = int(refinement)
        if f < 1:
            raise ValueError("refinement: a positive integer")
        shape = tuple(n * f if n > 1 else 1 for n in design.density.shape)
        image = design.to_microstructure().voxelize(shape=shape).data if f > 1 else design.binary
        size = float(design.settings.get("voxel_size", 1.0)) / f
        return cls(image, voxel_size=size, **options)

    @classmethod
    def from_microstructure(cls, micro, voxels: int = 64, *, phase: int = 1,
                            **options) -> CellFamily:  # fmt: skip
        """The family of the ``phase`` of a realization in a periodic box, ``voxels`` along its
        longest edge (a box one voxel thick: a planar cell)."""
        if not micro.domain.periodic:
            raise ValueError("microstructure: in a periodic domain")
        lengths = np.asarray(micro.domain.lengths, dtype=float)
        h = float(lengths.max()) / int(voxels)
        shape = np.maximum(np.rint(lengths / h).astype(int), 1)
        if np.any(np.abs(shape * h - lengths) > 1e-6 * lengths.max()):
            raise ValueError("microstructure: a box whose edges are whole numbers of voxels")
        image = micro.voxelize(shape=tuple(int(n) for n in shape)).data
        return cls(np.asarray(image) == phase, voxel_size=h, **options)

    def framed(self, width: int = 1, kind: str = "faces") -> CellFamily:
        """This family with a frame (:func:`cell_frame`) solid in every member: its members
        meet those of any other family with the same frame over the whole of it."""
        frame = cell_frame(self.shape, width, kind)
        return CellFamily(self.solid, voxel_size=self.voxel_size, width=self.width,
                          skeleton=self.skeleton is not None, held=self.held | frame,
                          name=self.name)  # fmt: skip

    # -- members ---------------------------------------------------------------------------

    @property
    def planar(self) -> bool:
        return self.shape[2] == 1

    def _cover(self, offset: float) -> np.ndarray:
        return np.clip(0.5 + np.maximum(self.level - offset, self.kept), 0.0, 1.0)

    @property
    def min_density(self) -> float:
        """The least density of the family: that of its skeleton and of what it holds."""
        return float(np.clip(0.5 + self.kept, 0.0, 1.0).mean())

    @property
    def density(self) -> float:
        """The density of the cell itself (offset 0)."""
        return float(self._cover(0.0).mean())

    def offset(self, density: float) -> float:
        """The offset (voxels, positive inwards) of the member of a ``density`` between
        :attr:`min_density` and 1."""
        density = float(density)
        least = self.min_density
        if not least - 1e-9 <= density <= 1.0 + 1e-9:
            raise ValueError(f"density: from {least:.4g} (the skeleton of the family) to 1, "
                             f"got {density:.4g}")  # fmt: skip
        finite = self.level[np.isfinite(self.level)]
        low, high = float(finite.min()) - 0.5, float(finite.max()) + 0.5  # full, bare
        if density >= 1.0 - 1e-12:
            return low
        if density <= least + 1e-12:
            return high
        for _ in range(100):
            middle = 0.5 * (low + high)
            if self._cover(middle).mean() > density:
                low = middle
            else:
                high = middle
            if high - low < 1e-10 * max(1.0, abs(low)):
                break
        return 0.5 * (low + high)

    def member(self, density: float) -> np.ndarray:
        """The member of a density: the solid fraction of each voxel."""
        return self._cover(self.offset(density))

    def image(self, density: float) -> np.ndarray:
        """The member of a density, its voxels solid or void (those covered by half or
        more); its own density differs from the one asked by the voxels on the interface."""
        offset = self.offset(density)
        return np.maximum(self.level - offset, self.kept) > 0

    def microstructure(self, density: float, domain=None):
        """The member of a density as a microstructure of the periodic cell (a
        :class:`~morphogen.models.lattice_field.LatticeField`, its interface the level set
        interpolated between the voxels: for meshes and finer images)."""
        from morphogen.domain import Domain
        from morphogen.models.lattice_field import LatticeField

        level = np.maximum(self.level - self.offset(density), self.kept)
        low = float(level[np.isfinite(level)].min(initial=-0.5))
        level = np.where(np.isfinite(level), level, min(low, -0.5))
        if domain is None:
            domain = Domain(size=tuple(n * self.voxel_size for n in self.shape), periodic=True)
        return LatticeField(domain, (level > 0).astype(np.uint8), field=level.astype(np.float32),
                            threshold=0.0, attributes={"family": self.name,
                                                       "density": float(density)})  # fmt: skip

    def drawn(self, density, voxels: int) -> np.ndarray:
        """The cells side by side on a grid of voxels, ``voxels`` along their edges, from the corner
        of one of them: the solid fraction of each voxel, that of the member of its own ``density``
        (an array nx x ny x nz), so that the walls run on from one density to the next. The edges
        of the cells of the family are a multiple of ``voxels``."""
        rho, m, fine = np.asarray(density, dtype=float), int(voxels), self.shape[0]
        if m < 1 or any(n not in (1, fine) for n in self.shape) or fine % m:
            raise ValueError(f"draw: cells of a cubic box (square for a planar cell) whose "
                             f"{fine} voxels are a multiple of those drawn ({m})")  # fmt: skip
        # the cover of each voxel of the cell at some densities, linear between them
        densities = np.linspace(self.min_density, 1.0, SHADES)
        f, deep = fine // m, 1 if self.planar else m
        if m not in self._shades:
            self._shades[m] = table = np.empty((SHADES, m, m, deep))
            for k, value in enumerate(densities):
                cover = self.member(value)
                blocks = cover.reshape(m, f, m, f, deep, cover.shape[2] // deep)
                table[k] = blocks.mean(axis=(1, 3, 5))
        table = self._shades[m]
        index = np.ix_(*[np.arange(n) % size for n, size in zip(rho.shape, (m, m, deep),
                                                                strict=True)])  # fmt: skip
        place = np.clip((rho - densities[0]) / (densities[1] - densities[0]), 0, SHADES - 1)
        k = np.minimum(place.astype(np.int64), SHADES - 2)
        t = place - k
        return (1.0 - t) * table[(k, *index)] + t * table[(k + 1, *index)]

    # -- the law ---------------------------------------------------------------------------

    def densities(self, count: int = 9) -> np.ndarray:
        """``count`` densities from the least of the family to 1, the cell itself among
        them."""
        if int(count) < 3:
            raise ValueError("count: three densities at least")
        out = np.linspace(self.min_density, 1.0, int(count))
        if self.min_density + 1e-6 < self.density:
            out[1 + int(np.argmin(np.abs(out[1:-1] - self.density)))] = self.density
        return np.sort(out)

    def law(self, densities=None, **options) -> DensityLaw:
        """The law of the family (:func:`sample_law`), homogenized at ``densities`` (a number
        of them, 9 by default, or a list)."""
        if densities is None or np.ndim(densities) == 0:
            densities = self.densities(9 if densities is None else int(densities))
        options.setdefault("name", self.name)
        return sample_law(self.member, densities, **options)


def _distance_to(points: np.ndarray) -> np.ndarray:
    """The periodic distance (voxels) of the centre of each voxel to the nearest of the voxels
    of a mask."""
    if not points.any():
        return np.full(points.shape, np.inf)
    pad = [(0, 0) if n == 1 else (n // 2 + 1, n // 2 + 1) for n in points.shape]
    inner = tuple(slice(p[0], p[0] + n) for p, n in zip(pad, points.shape, strict=True))
    return ndimage.distance_transform_edt(~np.pad(points, pad, mode="wrap"))[inner]


def filled(values, known) -> np.ndarray:
    """A field on a grid whose places not ``known`` take the value of the nearest that is."""
    values, known = np.asarray(values), np.asarray(known, dtype=bool)
    if known.all() or not known.any():
        return values
    index = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
    return values[tuple(index)]


@dataclass
class DensityLaw:
    """The properties of a family of cells against their density: the ``conductivity``
    (m x 3 x 3) and the ``stiffness`` (m x 6 x 6, Voigt order 11, 22, 33, 23, 31, 12 with
    engineering shears) at the ``densities`` sampled, each None when not homogenized.

    ``solid_conductivity`` is that of the solid and ``void`` the ratio of the properties of the
    void to those of the solid; ``planar`` tells a prismatic cell, invariant along z."""

    densities: np.ndarray
    conductivity: np.ndarray | None = None
    stiffness: np.ndarray | None = None
    solid_conductivity: float | None = None
    void: float = 0.0
    planar: bool = False
    name: str = "cell"
    _curves: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self):
        rho = np.asarray(self.densities, dtype=float).ravel()
        if rho.size < 2 or np.any(np.diff(rho) <= 0) or rho[0] < 0 or rho[-1] > 1 + 1e-12:
            raise ValueError("densities: two at least, increasing, between 0 and 1")
        self.densities = rho
        if self.conductivity is None and self.stiffness is None:
            raise ValueError("a law needs a conductivity or a stiffness")
        for key, size in (("conductivity", 3), ("stiffness", 6)):
            value = getattr(self, key)
            if value is None:
                continue
            value = np.asarray(value, dtype=float)
            if value.shape != (rho.size, size, size) or not np.all(np.isfinite(value)):
                raise ValueError(f"{key}: a finite {size} x {size} tensor per density")
            value = 0.5 * (value + value.transpose(0, 2, 1))
            setattr(self, key, value)
            curve = PchipInterpolator(rho, value.reshape(rho.size, -1), axis=0)
            self._curves[key] = (curve, curve.derivative())

    @property
    def min_density(self) -> float:
        return float(self.densities[0])

    @property
    def max_density(self) -> float:
        return float(self.densities[-1])

    def _at(self, key: str, density, slope: bool) -> np.ndarray:
        if key not in self._curves:
            raise ValueError(f"the law of {self.name!r} has no {key}")
        rho = np.asarray(density, dtype=float)
        low, high = self.min_density, self.max_density
        if np.any(rho < low - 1e-9) or np.any(rho > high + 1e-9):
            raise ValueError(f"density: between {low:.4g} and {high:.4g}, those of the law")
        values = self._curves[key][int(slope)](np.clip(rho, low, high))
        size = 3 if key == "conductivity" else 6
        return values.reshape((*rho.shape, size, size))

    def conductivity_at(self, density, *, slope: bool = False) -> np.ndarray:
        """The conductivity at a density or at each of an array (``slope``: its derivative
        with respect to the density)."""
        return self._at("conductivity", density, slope)

    def stiffness_at(self, density, *, slope: bool = False) -> np.ndarray:
        """The stiffness at a density or at each of an array (``slope``: its derivative)."""
        return self._at("stiffness", density, slope)

    def material(self, density: float, *, rotation=None, solid_density: float | None = None):
        """The behaviour of the cell of a density for the analysis of parts
        (:class:`~morphogen.structures.material.EffectiveMaterial`), its axes turned by
        ``rotation``; ``solid_density``: the mass density of the solid."""
        from morphogen.structures.material import EffectiveMaterial, rotation_matrix

        if self.stiffness is None:
            raise ValueError("a material needs the stiffness of the law")
        return EffectiveMaterial(
            self.stiffness_at(density),
            rotation=rotation_matrix(rotation),
            density=None if solid_density is None else float(density) * float(solid_density),
            relative_density=float(density),
            conductivity=None if self.conductivity is None else self.conductivity_at(density),
            method="law",
            name=self.name,
        )

    # -- checks ----------------------------------------------------------------------------

    def leave_one_out(self, key: str = "conductivity") -> np.ndarray:
        """The relative error of the interpolation at each sample but the first and the last,
        from the other samples (the largest entry of the error over that of the tensor):
        above that of the law itself, whose samples are twice as close."""
        values = getattr(self, key)
        if values is None:
            raise ValueError(f"the law of {self.name!r} has no {key}")
        out = []
        for k in range(1, self.densities.size - 1):
            keep = np.arange(self.densities.size) != k
            flat = values.reshape(self.densities.size, -1)
            guess = PchipInterpolator(self.densities[keep], flat[keep], axis=0)(self.densities[k])
            out.append(np.abs(guess - flat[k]).max() / max(np.abs(flat[k]).max(), 1e-300))
        return np.array(out)

    def check(self) -> dict:
        """What can be checked of the law without any reference: the largest error of the
        interpolation, each sample left out in turn (``interpolation_error``); the least
        eigenvalue of the increments of the tensors between samples, over that of the solid
        (``increase``: not negative for a nested family, to the tolerance of the solver); and,
        for the conductivity, whether the samples lie inside the bounds of the composites of
        the two phases (``inside_bounds``, :func:`~morphogen.optimization.topology.
        conductivity_bounds`)."""
        out = {}
        for key in ("conductivity", "stiffness"):
            values = getattr(self, key)
            if values is None:
                continue
            steps = np.linalg.eigvalsh(np.diff(values, axis=0))
            scale = float(np.abs(values[-1]).max())
            errors = self.leave_one_out(key)
            out[key] = {
                "interpolation_error": float(errors.max()) if errors.size else None,
                "increase": float(steps.min() / scale),
            }
        if self.conductivity is not None and self.solid_conductivity is not None:
            high = float(self.solid_conductivity)
            low = max(self.void, 1e-9) * high
            d = 2 if self.planar else 3
            inside = []
            for rho, k in zip(self.densities, self.conductivity, strict=True):
                if not 1e-6 < rho < 1.0 - 1e-6:
                    continue
                principal = np.linalg.eigvalsh(k[:d, :d])
                harmonic = 1.0 / (rho / high + (1.0 - rho) / low)
                _, upper = conductivity_bounds(np.maximum(principal, harmonic), rho, low, high)
                inside.append(bool(upper <= 1e-6 / high))
            out["conductivity"]["inside_bounds"] = all(inside)
        return out

    # -- files -----------------------------------------------------------------------------

    def to_dict(self) -> dict:
        out = {"name": self.name, "planar": self.planar, "void": self.void,
               "solid_conductivity": self.solid_conductivity,
               "densities": self.densities.tolist()}  # fmt: skip
        for key in ("conductivity", "stiffness"):
            value = getattr(self, key)
            out[key] = None if value is None else value.tolist()
        return out

    @classmethod
    def from_dict(cls, data: dict) -> DensityLaw:
        """The law of a mapping written by :meth:`to_dict`."""
        known = {"name", "planar", "void", "solid_conductivity", "densities", "conductivity",
                 "stiffness"}  # fmt: skip
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"law: unknown keys {unknown}")
        return cls(**data)

    def save(self, path) -> Path:
        """Write the law as a JSON file."""
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path) -> DensityLaw:
        """The law of a JSON file (:meth:`save`)."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def sample_law(cells, densities, *, physics=("thermal",), material=None, void: float = 0.0,
               tol: float = 1e-5, name: str = "cell") -> DensityLaw:  # fmt: skip
    """The law of a family of periodic cells: ``cells(density)`` gives the solid fraction of
    each voxel (cubic voxels) of the cell of a density; its density is measured on them.
    ``physics``: ``thermal`` (the conductivity), ``elastic`` (the stiffness) or both, with the
    :class:`~morphogen.homogenization.Material` of the solid (conductivity 1, Young's modulus 1
    and Poisson's ratio 0.3 by default). ``void``: the properties of the void over those of the
    solid; the voxels covered in part have the mean of the two. ``tol``: that of the solver."""
    physics = (physics,) if isinstance(physics, str) else tuple(physics)
    if not physics or any(p not in PHYSICS for p in physics):
        raise ValueError(f"physics: among {', '.join(PHYSICS)}")
    if not 0.0 <= float(void) < 1.0:
        raise ValueError("void: the ratio of its properties to those of the solid, in [0, 1)")
    material = material or Material(young=1.0, poisson=0.3, conductivity=1.0)
    if not isinstance(material, Material):
        material = Material.from_config(material)
    wanted = np.unique(np.asarray(densities, dtype=float))
    found: dict[str, list] = {p: [] for p in physics}
    measured, solvers = [], {}
    for rho in wanted:
        cover = np.asarray(cells(float(rho)), dtype=float)
        if cover.ndim != 3 or cover.min() < 0 or cover.max() > 1:
            raise ValueError("cells: the solid fraction of each voxel, (nx, ny, nz)")
        mean = float(cover.mean())
        if measured and mean <= measured[-1] + 1e-9:
            continue  # the same cell again (a family that ends before the density asked)
        measured.append(mean)
        for p in physics:
            if p not in solvers:
                solvers[p] = PeriodicCell(cover.shape, physics=p, material=material, tol=tol)
            tensor, _ = solvers[p].solve(void + (1.0 - void) * cover)
            found[p].append(tensor)
    planar = cover.shape[2] == 1
    k = material.conductivity
    return DensityLaw(
        np.array(measured),
        conductivity=np.array(found["thermal"]) if "thermal" in physics else None,
        stiffness=np.array(found["elastic"]) if "elastic" in physics else None,
        solid_conductivity=None if k is None else float(k),
        void=float(void),
        planar=planar,
        name=name,
    )


def model_law(model: dict, densities, *, voxels: int = 48, parameter: str = "volume_fraction",
              cell_size=1.0, seed: int = 0, phase: int = 1, supersampling: int = 1,
              **options) -> DensityLaw:  # fmt: skip
    """The law of a model of the registry, its ``parameter`` (its volume fraction) set to each
    density: ``model`` its configuration, realized in the periodic box of edges ``cell_size``
    on ``voxels`` voxels along the longest (``supersampling**3`` samples in each voxel: the
    fractions of the phases). The solid is added as the last sample, at the density 1. The
    other ``options`` are those of :func:`sample_law`."""
    from morphogen.domain import Domain
    from morphogen.models.base import model_from_config

    size = tuple(float(v) for v in np.broadcast_to(cell_size, (3,)))
    h = max(size) / int(voxels)
    shape = tuple(max(round(v / h), 1) for v in size)
    domain = Domain(size=size, periodic=True)

    def cells(rho):
        if rho >= 1.0:
            return np.ones(shape)
        micro = model_from_config({**model, parameter: float(rho)}).generate(domain, seed)
        data = np.asarray(micro.voxelize(shape=shape, supersampling=supersampling).data)
        if data.dtype.kind == "f":  # the fraction of phase 1 in each voxel
            return data.astype(float) if phase == 1 else 1.0 - data.astype(float)
        return (data == phase).astype(float)

    densities = np.append(np.atleast_1d(np.asarray(densities, dtype=float)), 1.0)
    options.setdefault("name", str(model.get("type", "model")))
    return sample_law(cells, densities, **options)


# -- configurations ------------------------------------------------------------------------


def check_family_config(where: str, spec, extra=()) -> dict:
    """The mapping of a family in a configuration (:func:`family_from_config`), its keys checked;
    ``extra``: those that it may have besides."""
    from morphogen.config import ConfigError, _check_keys

    if not isinstance(spec, dict):
        raise ConfigError(f"{where}: a mapping")
    _check_keys(where, spec, {*FAMILY, *extra})
    if sum(k in spec for k in SOURCES) != 1:
        raise ConfigError(f"{where}: one of {', '.join(SOURCES)}")
    frame = spec.get("frame")
    if frame is not None:
        if not isinstance(frame, dict):
            raise ConfigError(f"{where}.frame: a mapping")
        _check_keys(f"{where}.frame", frame, {"width", "kind"})
    return dict(spec)


def family_from_config(spec: dict, base=None, name: str = "cell") -> CellFamily | DensityLaw:
    """The family of a configuration, its files read from the folder ``base``: one of ``design``, an
    ``optimization`` of a cell (the settings of :mod:`morphogen.optimization.run`), ``model``, a
    model of the registry in a periodic cell, ``start``, the file of a realization, or ``law``, that
    of a law (:meth:`DensityLaw.save`: then the law alone); with ``seed``, ``voxels`` of the cell
    (for a design its ``refinement``), ``phase``, ``width`` and ``skeleton``
    (:class:`CellFamily`), and a ``frame`` (``{width, kind}``: :func:`cell_frame`)."""
    spec, base = dict(spec), Path.cwd() if base is None else Path(base)
    kind = next(k for k in SOURCES if k in spec)
    given = spec.pop(kind)

    def located(path) -> Path:
        path = Path(path)
        return path if path.is_absolute() else base / path

    if kind == "law":
        return DensityLaw.load(located(given))
    options = {k: spec[k] for k in ("width", "skeleton") if k in spec}
    seed = spec.get("seed", 0)
    if kind == "design":
        from morphogen.optimization.run import load_optimization_config

        cfg = load_optimization_config({"optimization": given, "seed": seed}, base_dir=base)
        design = cfg.optimization.run(np.random.default_rng(seed))
        family = CellFamily.from_design(design, refinement=spec.get("refinement", 2), name=name,
                                        **options)  # fmt: skip
    else:
        from morphogen import io
        from morphogen.domain import Domain
        from morphogen.models.base import model_from_config

        if kind == "start":
            micro = io.load_microstructure(located(given))
        else:
            box = Domain(size=(1.0,) * 3, periodic=True)
            micro = model_from_config(given).generate(box, seed)
        family = CellFamily.from_microstructure(micro, spec.get("voxels", 64),
                                                phase=spec.get("phase", 1), name=kind,
                                                **options)  # fmt: skip
    frame = spec.get("frame")
    return family if frame is None else family.framed(**frame)
