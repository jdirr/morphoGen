"""Simulation domains (boxes) and the voxel grids that discretize them.

Conventions used throughout morphoGen:

* a domain is the axis-aligned box ``[origin, origin + size)``;
* a voxel grid of shape ``(nx, ny, nz)`` splits the domain into equal voxels,
  voxel ``(i, j, k)`` being centred at ``origin + (i + 1/2, j + 1/2, k + 1/2) * spacing``;
* arrays are indexed ``[i, j, k]`` along ``(x, y, z)``; file writers convert to the
  x-fastest order used by VTK, MetaImage and FFT codes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from morphogen._utils import as_switch, as_triplet, check_keys


@dataclass(frozen=True)
class Domain:
    """Axis-aligned box in which microstructures are generated.

    Parameters
    ----------
    size
        Edge lengths (a single value for a cube), in the length unit of the study.
    origin
        Lower corner of the box.
    periodic
        If true the box is a torus: grains, fibres and cells wrap around the faces so
        that the sample tiles space (periodic boundary conditions, FFT solvers).
        If false the sample is an unbiased window cut from the infinite random medium.
    unit
        Name of the unit of the lengths (``"mm"``, ``"um"``...: :mod:`morphogen.units`). The
        geometry does not depend on it; what needs the metres of a length takes them from
        it by default: the files of parts (3MF, STEP and 3DM, in millimetres without it),
        the limits of a process, the laws in SI units.
    """

    size: tuple[float, float, float]
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    periodic: bool = True
    unit: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "size", as_triplet(self.size, "domain.size", positive=True))
        object.__setattr__(self, "origin", as_triplet(self.origin, "domain.origin"))
        object.__setattr__(self, "periodic", bool(self.periodic))
        object.__setattr__(self, "unit", "" if self.unit is None else str(self.unit))

    @classmethod
    def cube(cls, length: float, *, periodic: bool = True, origin=(0.0, 0.0, 0.0), unit: str = ""):
        """Cubic domain of edge ``length``."""
        return cls(size=(length, length, length), origin=origin, periodic=periodic, unit=unit)

    @property
    def lower(self) -> np.ndarray:
        return np.array(self.origin, dtype=float)

    @property
    def upper(self) -> np.ndarray:
        return self.lower + np.array(self.size, dtype=float)

    @property
    def center(self) -> np.ndarray:
        return self.lower + 0.5 * np.array(self.size, dtype=float)

    @property
    def lengths(self) -> np.ndarray:
        return np.array(self.size, dtype=float)

    @property
    def volume(self) -> float:
        return float(np.prod(self.size))

    @property
    def surface_area(self) -> float:
        lx, ly, lz = self.size
        return 2.0 * (lx * ly + ly * lz + lz * lx)

    @property
    def diagonal(self) -> float:
        return float(np.linalg.norm(self.size))

    def dilated(self, margin: float) -> Domain:
        """Non-periodic box enlarged by ``margin`` on every side."""
        m = float(margin)
        return Domain(
            size=tuple(s + 2 * m for s in self.size),
            origin=tuple(o - m for o in self.origin),
            periodic=False,
            unit=self.unit,
        )

    def contains(self, points) -> np.ndarray:
        """Boolean mask of the points lying in ``[lower, upper)``."""
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        return np.all((p >= self.lower) & (p < self.upper), axis=1)

    def wrap(self, points) -> np.ndarray:
        """Bring points back into the box by periodicity."""
        p = np.asarray(points, dtype=float)
        lo, ln = self.lower, self.lengths
        w = lo + np.mod(p - lo, ln)
        # np.mod can return the period itself for tiny negative inputs
        return np.where(w >= lo + ln, lo, w)

    def distance_to_box(self, points) -> np.ndarray:
        """Euclidean distance from points to the box (0 inside)."""
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        d = np.maximum(np.maximum(self.lower - p, p - self.upper), 0.0)
        return np.sqrt(np.sum(d * d, axis=1))

    def grid(self, shape=None, *, voxel_size=None) -> Grid:
        """Voxel grid covering the domain.

        Give either ``shape`` (an integer is the number of voxels along the longest edge,
        voxels being as cubic as possible; or three integers) or ``voxel_size``.
        """
        return Grid.for_domain(self, shape=shape, voxel_size=voxel_size)

    def to_dict(self) -> dict:
        return {
            "size": list(self.size),
            "origin": list(self.origin),
            "periodic": self.periodic,
            "unit": self.unit,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Domain:
        check_keys("domain", data, {"size", "origin", "periodic", "unit"})
        data = {k: v for k, v in data.items() if v is not None}  # (left empty: not given)
        if "size" not in data:
            raise ValueError("domain: 'size' is required")
        return cls(
            size=data["size"],
            origin=data.get("origin", (0.0, 0.0, 0.0)),
            periodic=as_switch(data.get("periodic", True), "domain.periodic"),
            unit=data.get("unit", ""),
        )


@dataclass(frozen=True)
class Grid:
    """Regular voxel grid over a domain (see the module docstring for conventions). A block of
    another grid (:meth:`part`) knows it (:attr:`whole`): its voxels are some of those of the
    whole, to the last digit of their size and of their centres."""

    domain: Domain
    shape: tuple[int, int, int]
    #: The indices, in the :attr:`whole` grid, of the first voxel of this one
    first: tuple[int, int, int] = field(default=(0, 0, 0), init=False, compare=False, repr=False)
    _whole: Grid | None = field(default=None, init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        shape = as_triplet(self.shape, "grid.shape", positive=True, integer=True)
        object.__setattr__(self, "shape", shape)

    @classmethod
    def for_domain(cls, domain: Domain, shape=None, voxel_size=None) -> Grid:
        if (shape is None) == (voxel_size is None):
            raise ValueError("give exactly one of 'shape' and 'voxel_size'")
        lengths = domain.lengths
        if voxel_size is not None:
            h = as_triplet(voxel_size, "voxel_size", positive=True)
            n = np.maximum(1, np.rint(lengths / np.array(h))).astype(int)
        elif np.ndim(shape) == 0:
            n_long = int(shape)
            if n_long < 1 or n_long != shape:
                raise ValueError(f"shape: expected a positive integer, got {shape!r}")
            h = lengths.max() / n_long
            n = np.maximum(1, np.rint(lengths / h)).astype(int)
        else:
            n = np.array(as_triplet(shape, "shape", positive=True, integer=True))
        return cls(domain=domain, shape=tuple(int(v) for v in n))

    @property
    def whole(self) -> Grid:
        """The grid that this one is a block of: itself, if it was made as a block of none."""
        return self if self._whole is None else self._whole

    @property
    def spacing(self) -> np.ndarray:
        if self._whole is not None:
            return self._whole.spacing
        return self.domain.lengths / np.array(self.shape, dtype=float)

    @property
    def origin(self) -> np.ndarray:
        return self.domain.lower

    def part(self, first, end) -> Grid:
        """The voxels of a block of the grid, from the indices ``first`` to ``end`` (not included)
        along the axes, as a grid of their own, in a box that is not periodic (indices beyond the
        faces: voxels of the same size around the grid). Their size and their :meth:`centers`
        are those of the grid, bit for bit."""
        whole = self.whole
        first, n = np.add(self.first, first).astype(int), np.subtract(end, first).astype(int)
        h = whole.spacing
        size, lower = n * h, whole.origin + first * h
        for a in np.flatnonzero(n == 1):  # (a plane: so is what is computed from its corner)
            centre, half = whole.origin[a] + (first[a] + 0.5) * h[a], 0.5 * size[a]
            lower[a] = centre - half
            for _ in range(8):
                if lower[a] + half == centre:
                    break
                lower[a] = np.nextafter(lower[a], np.inf if lower[a] + half < centre else -np.inf)
        box = Domain(tuple(size), origin=tuple(lower), periodic=False, unit=self.domain.unit)
        part = Grid(box, tuple(int(k) for k in n))
        object.__setattr__(part, "first", tuple(int(k) for k in first))
        object.__setattr__(part, "_whole", whole)
        return part

    def plane(self, axis: int, index: int) -> Grid:
        """The voxels of ``index`` along ``axis``, as a grid one voxel thick (:meth:`part`)."""
        if self.shape[axis] == 1:
            return self
        at = np.arange(3) == axis
        return self.part(np.where(at, index, 0), np.where(at, index + 1, self.shape))

    def finer(self, times) -> Grid:
        """The grid of the voxels cut in ``times`` along each axis (one number, or three)."""
        times = np.broadcast_to(np.asarray(times, dtype=int), 3)
        if self._whole is None:
            return Grid(self.domain, tuple(int(n) for n in self.shape * times))
        first = self.first * times
        return self._whole.finer(times).part(first, first + self.shape * times)

    @property
    def n_voxels(self) -> int:
        return int(np.prod(self.shape))

    @property
    def voxel_volume(self) -> float:
        return float(np.prod(self.spacing))

    def centers(self, axis: int) -> np.ndarray:
        """Coordinates of the voxel centres along ``axis``."""
        index = self.first[axis] + np.arange(self.shape[axis])
        whole = self.whole
        return whole.origin[axis] + (index + 0.5) * whole.spacing[axis]

    def center_points(self, k_start: int = 0, k_stop: int | None = None) -> np.ndarray:
        """Voxel centres of the slab ``k_start <= k < k_stop`` as an (n, 3) array.

        Points are ordered like ``array[:, :, k_start:k_stop].ravel()`` (C order).
        """
        k_stop = self.shape[2] if k_stop is None else k_stop
        x, y = self.centers(0), self.centers(1)
        z = self.centers(2)[k_start:k_stop]
        gx, gy, gz = np.meshgrid(x, y, z, indexing="ij")
        return np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
