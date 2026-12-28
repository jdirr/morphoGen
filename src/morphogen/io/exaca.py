"""Grain structures of ExaCA, the cellular automaton of solidification of Oak Ridge National
Laboratory (Rolchigo et al. 2022), read as polycrystals.

ExaCA computes the grains of a part printed layer by layer from its thermal history. Its
result is an image of numbers of grains, ``GrainID``, in a legacy ``.vtk`` file, or in the
``.vti`` files of the workflow Myna (Knapp et al. 2025), which call it ``Grain ID``; the
lengths of both are in metres and the third axis is the build direction.

**Orientations.** The orientations are not in the image. They are those of a table (a
``.csv`` file: the number of orientations, then one per line), taken in turn by the
numbers of the grains: the grain ``i`` has the line ``(|i| - 1) mod n`` of the ``n`` lines,
from 0. A line holds the three ⟨100⟩ directions of the crystal in the axes of the sample
(nine numbers), which are the rows of morphoGen's matrix ``g`` (a direction of the sample
in the axes of the crystal, :mod:`morphogen.orientations`), or three Bunge angles in
degrees. Two grains whose numbers differ by a multiple of ``n`` share an orientation and
stay two grains.

**Numbers.** A grain of positive number comes from the substrate or from the powder, one of
negative number was nucleated in the liquid; 0 marks the cells without material.

:func:`read_exaca` gives a :class:`GrainVolume`: the label of each voxel, the number, the
orientation and the size of each grain. The bottom of a volume keeps the memory of its
substrate, its last layers were not remelted and its sides feel the edge of the
computation: :meth:`GrainVolume.trim` and :meth:`GrainVolume.crop` keep the part to
measure, :meth:`GrainVolume.profile` shows how the grains change with the height.
:meth:`GrainVolume.section` gives the grains of a horizontal section as those of an EBSD
map (:class:`morphogen.io.ebsd.Grains`), to compare it with a measured one, and
:meth:`GrainVolume.microstructure` the polycrystal for the solvers of the homogenization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

from morphogen.domain import Domain
from morphogen.io.ebsd import Grains, Phase
from morphogen.io.vtk import read_vti, read_vtk
from morphogen.orientations import matrix_to_euler
from morphogen.texture import pole_figure

#: The names that ExaCA, then Myna, give to the array of the numbers of the grains
GRAIN_ARRAYS = ("GrainID", "Grain ID")
#: The number of each unit of length in a metre
UNITS = {"m": 1.0, "mm": 1e3, "um": 1e6}


def read_orientations(path) -> np.ndarray:
    """The orientations of a table of ExaCA (Bunge Euler angles, degrees, ``(n, 3)``):
    ``CrystalOrientationVectors.csv`` (called ``GrainOrientationVectors.csv`` before), the
    three ⟨100⟩ directions of each crystal, or its Bunge angles in degrees."""
    with open(path, encoding="ascii") as file:
        first = file.readline().strip()
        try:
            count = int(first)
            values = np.loadtxt(file, delimiter=",", ndmin=2)
        except ValueError as exc:
            raise ValueError(f"{path}: not a table of orientations of ExaCA ({exc})") from exc
    if len(values) != count or count == 0:
        raise ValueError(f"{path}: {count} orientations announced, {len(values)} read")
    if values.shape[1] == 9:
        g = values.reshape(-1, 3, 3)
        off = np.abs(np.einsum("nij,nkj->nik", g, g) - np.eye(3)).max()
        if off > 1e-3 or np.linalg.det(g).min() < 0:
            raise ValueError(f"{path}: directions that are not those of right-handed crystals")
        return matrix_to_euler(g)
    if values.shape[1] == 3:
        if values.min() >= 0 and values.max() <= 1:
            raise ValueError(f"{path}: colours between 0 and 1, not orientations")
        return values
    raise ValueError(f"{path}: 9 (directions) or 3 (Bunge angles) numbers per line expected, "
                     f"got {values.shape[1]}")  # fmt: skip


@njit(cache=True)
def _count(flat, low, counts):
    for i in range(flat.size):
        counts[flat[i] - low] += 1


@njit(cache=True)
def _look_up(flat, low, table, out):
    for i in range(flat.size):
        out[i] = table[flat[i] - low]


def _relabel(ids: np.ndarray):
    """The labels from 0 of the voxels of an array of integers (-1: the number 0), the
    numbers that they stand for, in increasing order, and the voxels of each."""
    flat = np.ascontiguousarray(ids).reshape(-1)
    low, high = int(flat.min()), int(flat.max())
    out = np.empty(flat.size, dtype=np.int32)
    if high - low < 4 * flat.size:
        # the numbers of a whole volume are spread over some 10⁸: a table of them all takes
        # less time and memory than sorting its voxels
        counts = np.zeros(high - low + 1, dtype=np.int64)
        _count(flat, low, counts)
        if low <= 0 <= high:
            counts[-low] = 0
        at = np.flatnonzero(counts)
        numbers, sizes = at + low, counts[at]
        del counts
        table = np.full(high - low + 1, -1, dtype=np.int32)
        table[at] = np.arange(len(at), dtype=np.int32)
        _look_up(flat, low, table, out)
    else:
        numbers, inverse, sizes = np.unique(flat, return_inverse=True, return_counts=True)
        labels = np.cumsum(numbers != 0) - 1
        out[:] = np.where(numbers == 0, -1, labels)[inverse.reshape(-1)]
        numbers, sizes = numbers[numbers != 0], sizes[numbers != 0]
    return out.reshape(ids.shape), numbers.astype(np.int64), sizes.astype(np.int64)


@njit(cache=True)
def _profile(labels, nucleated, count):
    """The grains, the voxels with a grain and those of nucleated grains, layer by layer."""
    nx, ny, nz = labels.shape
    out = np.zeros((nz, 3), dtype=np.int64)
    last = np.full(count, -1, dtype=np.int32)
    for k in range(nz):
        for i in range(nx):
            for j in range(ny):
                g = labels[i, j, k]
                if g < 0:
                    continue
                if last[g] != k:
                    last[g] = k
                    out[k, 0] += 1
                out[k, 1] += 1
                out[k, 2] += nucleated[g]
    return out


@dataclass(frozen=True)
class GrainVolume:
    """The grains of a volume computed by ExaCA (:func:`read_exaca`). A part of a volume
    (:meth:`crop`, :meth:`trim`) is a volume again: the sizes of its grains are those of
    their parts inside it."""

    #: The grain of each voxel, ``(nx, ny, nz)``; -1: no material
    labels: np.ndarray
    #: The number of each grain in the file (negative: nucleated in the liquid), ``(n,)``
    numbers: np.ndarray
    #: The orientation of each grain (Bunge Euler angles, degrees), ``(n, 3)``
    orientations: np.ndarray
    #: The number of voxels of each grain
    size: np.ndarray
    #: The edges of the voxels, and the lower corner of the first one
    spacing: tuple[float, float, float]
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    unit: str = "um"

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(n) for n in self.labels.shape)

    @property
    def extent(self) -> tuple[float, float, float]:
        """The edges of the volume."""
        return tuple(n * h for n, h in zip(self.shape, self.spacing, strict=True))

    @property
    def count(self) -> int:
        return len(self.size)

    @property
    def nucleated(self) -> np.ndarray:
        """Whether each grain was nucleated in the liquid (or comes from the substrate or
        the powder)."""
        return self.numbers < 0

    @property
    def nucleated_fraction(self) -> float:
        """The share of the volume of the grains that nucleated grains hold."""
        return float(self.size[self.nucleated].sum() / self.size.sum()) if self.count else 0.0

    @property
    def volumes(self) -> np.ndarray:
        """The volume of each grain."""
        return self.size * float(np.prod(self.spacing))

    @property
    def diameters(self) -> np.ndarray:
        """The diameter of the ball of the volume of each grain."""
        return np.cbrt(6.0 * self.volumes / math.pi)

    @property
    def heights(self) -> np.ndarray:
        """The heights of the centres of the layers of voxels."""
        return self.origin[2] + self.spacing[2] * (np.arange(self.shape[2]) + 0.5)

    # -- parts -------------------------------------------------------------------------

    def _part(self, start, stop) -> GrainVolume:
        window = tuple(slice(a, b) for a, b in zip(start, stop, strict=True))
        # (the labels from 1, for the 0 that _relabel leaves out)
        labels, kept, size = _relabel(self.labels[window] + 1)
        origin = tuple(o + a * h for o, a, h in zip(self.origin, start, self.spacing, strict=True))
        return GrainVolume(labels, self.numbers[kept - 1], self.orientations[kept - 1], size,
                           self.spacing, origin, self.unit)  # fmt: skip

    def crop(self, x=None, y=None, z=None) -> GrainVolume:
        """The part of the volume between two positions along each axis, ``(low, high)`` in
        the coordinates of the file and the unit of the volume (none: all of it): the
        voxels whose centres are inside."""
        start, stop = [], []
        for name, bounds, n, h, o in zip("xyz", (x, y, z), self.shape, self.spacing, self.origin,
                                         strict=True):  # fmt: skip
            low, high = (-math.inf, math.inf) if bounds is None else map(float, bounds)
            centres = o + h * (np.arange(n) + 0.5)
            # (a millionth of a voxel: a centre on a bound is inside, whatever the rounding)
            inside = np.flatnonzero((centres >= low - 1e-6 * h) & (centres <= high + 1e-6 * h))
            if len(inside) == 0:
                raise ValueError(f"crop: no voxel for {name} from {low:g} to {high:g} {self.unit}; "
                                 f"the volume goes from {o:g} to {o + n * h:g}")  # fmt: skip
            start.append(int(inside[0]))
            stop.append(int(inside[-1]) + 1)
        return self._part(start, stop)

    def trim(self, sides: float = 0.0, bottom: float = 0.0, top: float = 0.0) -> GrainVolume:
        """The volume without the widths ``sides`` along its four vertical faces, ``bottom``
        at its foot and ``top`` below its last layer (to the nearest voxel). Knapp et al.
        (2025) measure the central 750 um of a volume 1 mm wide, without some 300 um of its
        top, and take the first 250 um above the substrate for unphysical."""
        if min(sides, bottom, top) < 0:
            raise ValueError("trim: widths of zero or more")
        lows, highs = (sides, sides, bottom), (sides, sides, top)
        start = [round(w / h) for w, h in zip(lows, self.spacing, strict=True)]
        cut = [round(w / h) for w, h in zip(highs, self.spacing, strict=True)]
        stop = [n - k for n, k in zip(self.shape, cut, strict=True)]
        if any(b <= a for a, b in zip(start, stop, strict=True)):
            size = " x ".join(f"{v:g}" for v in self.extent)
            raise ValueError(f"trim: nothing left of a volume of {size} {self.unit}")
        return self._part(start, stop)

    # -- statistics --------------------------------------------------------------------

    def table(self) -> dict:
        """The grains as the columns of a table (:func:`morphogen.io.write_table`): the
        number of each grain in the file, whether it nucleated (1) or not (0), its Bunge
        angles (degrees), its number of voxels, its volume and its diameter."""
        return {
            "number": self.numbers,
            "nucleated": self.nucleated.astype(np.int64),
            "phi1": self.orientations[:, 0],
            "Phi": self.orientations[:, 1],
            "phi2": self.orientations[:, 2],
            "voxels": self.size,
            "volume": self.volumes,
            "diameter": self.diameters,
        }

    def profile(self) -> dict:
        """How the grains change with the height, as the columns of a table: the height of
        the centre of each layer of voxels, the grains that its section cuts, their mean
        area and the share of the area of nucleated grains (none where no voxel of the
        layer has a grain)."""
        found = _profile(self.labels, self.nucleated.astype(np.int64), self.count)
        grains, filled, nucleated = found.T.astype(float)
        cell = self.spacing[0] * self.spacing[1]
        with np.errstate(invalid="ignore", divide="ignore"):
            return {
                "z": self.heights,
                "grains": found[:, 0],
                "mean_area": filled * cell / grains,
                "nucleated": nucleated / filled,
            }

    def summary(self, *, poles=((1, 0, 0), (1, 1, 0), (1, 1, 1)), halfwidth: float = 10.0) -> dict:
        """The numbers of the grains of the volume: how many, their mean diameter (by number
        and by volume), the shares of the grains and of the volume that nucleated, and the
        largest density of the pole figures of the families ``poles``, the grains weighted
        by their volumes, in multiples of a random texture."""
        if not self.count:
            raise ValueError("summary: a volume without grains")
        d = self.diameters
        # (the grains outnumber by far the orientations of the table, which they share)
        shared, of = np.unique(self.orientations, axis=0, return_inverse=True)
        weights = np.bincount(of.reshape(-1), weights=self.volumes)
        figures = {}
        for indices in poles:
            figure = pole_figure(shared, indices, "cubic", weights=weights,
                                 halfwidth=halfwidth)  # fmt: skip
            figures["".join(str(int(v)) for v in indices)] = figure.maximum
        return {
            "grains": self.count,
            "unit": self.unit,
            "extent": self.extent,
            "mean_diameter": float(d.mean()),
            "mean_diameter_by_volume": float(np.sum(self.size * d) / self.size.sum()),
            "nucleated_grains": float(self.nucleated.mean()),
            "nucleated_fraction": self.nucleated_fraction,
            "pole_figures": figures,
        }

    def section(self, z: float) -> Grains:
        """The grains of the horizontal section at the height ``z`` (the layer of voxels that
        holds it), seen from above, the first axis to the right and the second upwards: the
        grains of an EBSD map of that section, with their areas, boundaries and textures. A
        grain is the set of the voxels of one number, connected in the section or not."""
        h, o, n = self.spacing[2], self.origin[2], self.shape[2]
        if not o <= z <= o + n * h:
            raise ValueError(
                f"section: a height from {o:g} to {o + n * h:g} {self.unit}, got {z:g}"
            )
        layer = self.labels[:, :, min(int((z - o) / h), n - 1)]
        labels, kept, size = _relabel(layer.T[::-1] + 1)
        ones = np.ones(len(kept), dtype=np.int64)
        return Grains(labels, self.orientations[kept - 1], ones, size, np.zeros(len(kept)),
                      self.spacing[:2], (Phase("grains", "cubic"),), self.unit)  # fmt: skip

    def microstructure(self, *, periodic: bool = False):
        """The polycrystal of the volume, each voxel with the label and the orientation of its
        grain (:class:`~morphogen.models.lattice_field.LatticeField`; phase 1, or 0 where
        there is no material). ``microstructure().labels(shape)`` samples it on fewer
        voxels for a solver."""
        from morphogen.models.lattice_field import LatticeField

        domain = Domain(self.extent, origin=self.origin, periodic=periodic, unit=self.unit)
        phases = (self.labels >= 0).astype(np.uint8)
        return LatticeField(domain, phases, labels=self.labels, orientations=self.orientations)


def read_exaca(path, orientations, *, name: str | None = None, unit: str = "um") -> GrainVolume:
    """The grains of a volume of ExaCA: its image (``.vtk``, or ``.vti`` as Myna writes it),
    whose lengths are in metres, brought to ``unit`` (one of :data:`UNITS`).

    ``orientations`` is the file of the table of the orientations that the computation used
    (:func:`read_orientations`), or that table itself (Bunge Euler angles, degrees, ``(n,
    3)``); ``name`` the array of the numbers of the grains (by default the first of
    :data:`GRAIN_ARRAYS` that the file holds)."""
    path = Path(path)
    if unit not in UNITS:
        raise ValueError(f"unit: one of {tuple(UNITS)}, got {unit!r}")
    if isinstance(orientations, (str, Path)):
        table = read_orientations(orientations)
    else:
        table = np.asarray(orientations, dtype=float)
    if table.ndim != 2 or table.shape[1] != 3 or len(table) == 0:
        raise ValueError("orientations: Bunge angles (n, 3), or the file of a table of ExaCA")
    wanted = GRAIN_ARRAYS if name is None else (name,)
    suffix = path.suffix.lower()
    if suffix == ".vti":
        images = read_vti(path, names=wanted)
    elif suffix == ".vtk":
        images = read_vtk(path)
    else:
        raise ValueError(f"{path}: a .vtk or .vti file expected")
    found = {image.name: image for image in images}
    image = next((found[n] for n in wanted if n in found), None)
    if image is None:
        raise ValueError(f"{path}: no array {' or '.join(repr(n) for n in wanted)}")
    if image.data.dtype.kind not in "iu":
        raise ValueError(f"{path}: the array {image.name!r} does not hold numbers of grains")
    labels, numbers, size = _relabel(image.data.astype(np.int64, copy=False)
                                     if image.data.dtype.kind == "u" else image.data)  # fmt: skip
    scale = UNITS[unit]
    return GrainVolume(
        labels,
        numbers,
        table[(np.abs(numbers) - 1) % len(table)],
        size,
        tuple(float(v) * scale for v in image.spacing),
        tuple(float(v) * scale for v in image.origin),
        unit,
    )
