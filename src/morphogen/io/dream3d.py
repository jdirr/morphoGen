"""Measured polycrystals in three dimensions: the orientation volumes of serial sectioning in
the files of DREAM.3D (``.dream3d``), and their grains.

A ``.dream3d`` file (version 6 and its file version 7.0) is an HDF5 file: the containers of
``DataContainers``, each with its geometry (``_SIMPL_GEOMETRY``: the dimensions, the spacing
and the origin of a grid of voxels) and its groups of arrays, those of the voxels stored with z
first. :func:`read_dream3d` reads the Euler angles (Bunge, radians), the phases, the mask of the
sample and, when the file has them, the numbers of the grains, the whole or a box of the volume,
every voxel or every few ones. h5py reads the file (``python -m pip install h5py``).

The arrays of an :class:`OrientationVolume` have the axes of morphoGen, ``(nx, ny, nz)``, and its
angles are in degrees, in the axes of the volume. :meth:`OrientationVolume.grains` finds the
grains as those of an orientation map (:mod:`morphogen.io.ebsd`), over the six neighbours of
each voxel; :class:`VolumeGrains` gives their volumes, their mean linear intercepts and the
polycrystal for the solvers of the homogenization (:meth:`VolumeGrains.microstructure`, or its
labels and orientations for the FFT solvers).

The crystals of DREAM.3D are described in the axes of the ``.ang`` files (the first axis of a
hexagonal lattice along ``a = [2 -1 -1 0]``), those of morphoGen, as its importer writes them;
the axes of the sample are those that its pipeline has left.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from morphogen.domain import Domain
from morphogen.io.ebsd import Phase, _find_grains, mean_intercepts

#: The crystal structures of DREAM.3D as Laue classes
CRYSTAL_STRUCTURES = {0: "hexagonal", 1: "cubic", 2: "6/m", 3: "m-3", 4: "triclinic",
                      5: "monoclinic", 6: "orthorhombic", 7: "4/m", 8: "tetragonal",
                      9: "-3", 10: "trigonal"}  # fmt: skip


@dataclass(frozen=True)
class VolumeGrains:
    """The grains of an orientation volume (:meth:`OrientationVolume.grains`)."""

    #: The grain of each voxel, ``(nx, ny, nz)``; -1: none
    labels: np.ndarray
    #: The mean orientation of each grain (Bunge Euler angles, degrees), ``(n, 3)``
    orientations: np.ndarray
    #: The phase of each grain (from 1: ``phases[phase - 1]``)
    phase: np.ndarray
    #: The number of voxels of each grain
    size: np.ndarray
    #: The mean disorientation (degrees) of the voxels of each grain from its mean
    spread: np.ndarray
    spacing: tuple[float, float, float]
    phases: tuple[Phase, ...] = ()
    unit: str = "um"

    @property
    def count(self) -> int:
        return len(self.size)

    @property
    def volumes(self) -> np.ndarray:
        """The volume of each grain."""
        return self.size * math.prod(self.spacing)

    @property
    def diameters(self) -> np.ndarray:
        """The diameter of the ball of the volume of each grain."""
        return np.cbrt(6.0 * self.volumes / math.pi)

    @property
    def intercepts(self) -> tuple[float, float, float]:
        """The mean linear intercepts along x, y and z
        (:func:`~morphogen.io.ebsd.mean_intercepts`)."""
        return mean_intercepts(self.labels, self.spacing)

    def table(self) -> dict:
        """The grains as the columns of a table (:func:`morphogen.io.write_table`)."""
        return {"grain": np.arange(self.count), "phase": self.phase,
                "phi1": self.orientations[:, 0], "Phi": self.orientations[:, 1],
                "phi2": self.orientations[:, 2], "voxels": self.size, "volume": self.volumes,
                "diameter": self.diameters, "spread": self.spread}  # fmt: skip

    def microstructure(self, *, periodic: bool = False):
        """The polycrystal of the volume (:class:`~morphogen.models.lattice_field.
        LatticeField`): each voxel with the phase, the label and the orientation of its grain,
        of phase 0 without one."""
        from morphogen.models.lattice_field import LatticeField

        size = tuple(n * s for n, s in zip(self.labels.shape, self.spacing, strict=True))
        phases = np.where(self.labels >= 0, self.phase[np.maximum(self.labels, 0)], 0)
        return LatticeField(Domain(size, periodic=periodic, unit=self.unit),
                            phases.astype(np.uint8), labels=self.labels,
                            orientations=self.orientations)  # fmt: skip


class OrientationVolume:
    """The orientations of the voxels of a volume.

    ``euler``: Bunge Euler angles (degrees), ``(nx, ny, nz, 3)``; ``phase``: the phase of each
    voxel, ``(nx, ny, nz)``, 0 where none was indexed or out of the sample; ``spacing`` and
    ``origin`` along x, y, z; ``phases``: one cubic phase by default; ``labels``: the numbers
    of the grains of the file (-1: none), when it has them."""

    def __init__(self, euler, phase, spacing=(1.0, 1.0, 1.0), phases=None, *,
                 origin=(0.0, 0.0, 0.0), labels=None, unit: str = "um") -> None:  # fmt: skip
        self.euler = np.ascontiguousarray(euler, dtype=np.float32)
        self.phase = np.ascontiguousarray(phase, dtype=np.int32)
        if self.euler.ndim != 4 or self.euler.shape != (*self.phase.shape, 3):
            raise ValueError("euler: an array (nx, ny, nz, 3), phase: an array (nx, ny, nz)")
        self.spacing = tuple(float(v) for v in spacing)
        self.origin = tuple(float(v) for v in origin)
        if len(self.spacing) != 3 or len(self.origin) != 3 or not min(self.spacing) > 0:
            raise ValueError("spacing: three positive lengths, origin: three lengths")
        self.phases = tuple(phases) if phases else (Phase(),)
        if self.phase.max(initial=0) > len(self.phases) or self.phase.min(initial=0) < 0:
            raise ValueError("phase: from 0 (none) to the number of phases")
        self.labels = None if labels is None else np.ascontiguousarray(labels, dtype=np.int32)
        if self.labels is not None and self.labels.shape != self.phase.shape:
            raise ValueError("labels: an array (nx, ny, nz)")
        self.unit = str(unit)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.phase.shape

    @property
    def indexed(self) -> np.ndarray:
        """The voxels that have an orientation."""
        return self.phase > 0

    def box(self, x=slice(None), y=slice(None), z=slice(None)) -> OrientationVolume:
        """The voxels of slices along x, y and z."""
        at = (x, y, z)
        ranges = [range(n)[s] for n, s in zip(self.shape, at, strict=True)]
        if any(len(r) == 0 or r.step < 0 for r in ranges):
            raise ValueError("box: increasing slices that keep a voxel at least")
        start, step = (np.array([getattr(r, k) for r in ranges]) for k in ("start", "step"))
        origin, spacing = self.origin + start * self.spacing, step * self.spacing
        labels = None if self.labels is None else self.labels[at]
        return OrientationVolume(self.euler[at], self.phase[at], spacing, self.phases,
                                 origin=origin, labels=labels, unit=self.unit)  # fmt: skip

    def grains(self, threshold: float = 5.0, *, min_size: int = 1,
               fill: bool = False) -> VolumeGrains:  # fmt: skip
        """The grains: connected sets of voxels of one phase, neighbours by a face, whose
        disorientation is below ``threshold`` degrees, those of fewer than ``min_size`` voxels
        dropped; with ``fill`` the voxels without a grain take that of the nearest one (those
        out of the sample too). About 100 bytes of memory per voxel."""
        labels, orientations, phase, size, spread = _find_grains(
            self.euler, self.phase, self.phases, threshold, min_size, fill, self.spacing
        )
        return VolumeGrains(labels, orientations, phase, size, spread, self.spacing, self.phases,
                            self.unit)  # fmt: skip


def _steps(step) -> tuple[int, int, int]:
    values = (step,) * 3 if np.ndim(step) == 0 else tuple(step)
    if len(values) != 3 or any(int(v) != v or v < 1 for v in values):
        raise ValueError("step: a whole number of voxels, or three, 1 at least")
    return tuple(int(v) for v in values)


def read_dream3d(path, *, container: str | None = None, box=None, step=1) -> OrientationVolume:
    """The orientations of a ``.dream3d`` file: ``path``, or an open binary file that can be
    read at any place. ``container``: the data container (the only one that has Euler angles
    by default); ``box``: the voxels read, ``((x0, x1), (y0, y1), (z0, z1))``, ``None`` for a
    whole axis; ``step``: one voxel out of so many, for all the axes or for each. Only the
    planes needed are read. The voxels out of the mask of the sample (``SampleVoxels`` or
    ``Mask``) have no phase."""
    try:
        import h5py
    except ImportError as error:
        raise ImportError("the .dream3d files need h5py (python -m pip install h5py)") from error
    with h5py.File(path, "r") as file:
        if "DataContainers" not in file:
            raise ValueError("no DataContainers: not a file of DREAM.3D 6")
        found = {
            name: group
            for name, group in file["DataContainers"].items()
            if _cells(group) is not None and (container is None or name == container)
        }
        if len(found) != 1:
            raise ValueError(
                f"container: one with Euler angles among {sorted(file['DataContainers'])}, "
                f"{len(found)} found"
            )
        ((_, group),) = found.items()
        cells, geometry = _cells(group), group["_SIMPL_GEOMETRY"]
        shape = [int(v) for v in geometry["DIMENSIONS"][:]]
        ranges = []
        for n, limits, every in zip(shape, box or (None,) * 3, _steps(step), strict=True):
            first, last = limits or (0, n)
            if not 0 <= first < last <= n:
                raise ValueError(f"box: ({first}, {last}) out of the {n} voxels of an axis")
            ranges.append(slice(int(first), int(last), every))

        def read(name: str):
            data = cells[name]
            x, y, z = ranges
            # one plane at a time: the skipped ones are not read, nor held in memory
            planes = [data[k, y.start : y.stop, x.start : x.stop][:: y.step, :: x.step]
                      for k in range(z.start, z.stop, z.step)]  # fmt: skip
            return np.stack(planes).swapaxes(0, 2)

        euler = np.degrees(read("EulerAngles"))
        phase = read("Phases")[..., 0] if "Phases" in cells else np.ones(euler.shape[:3], int)
        for mask in ("SampleVoxels", "Mask"):
            if mask in cells:
                phase = np.where(read(mask)[..., 0] > 0, phase, 0)
        labels = read("FeatureIds")[..., 0].astype(np.int64) - 1 if "FeatureIds" in cells else None
        start, every = (np.array([getattr(r, k) for r in ranges]) for k in ("start", "step"))
        fine = geometry["SPACING"][:].astype(float)
        origin = geometry["ORIGIN"][:].astype(float) + start * fine
        spacing = every * fine
        phases = _phases(group)
    return OrientationVolume(np.where(phase[..., None] > 0, euler, 0.0), phase, spacing,
                             phases, origin=origin, labels=labels)  # fmt: skip


def _cells(group):
    """The group of the arrays of the voxels of a data container (none without angles)."""
    if "_SIMPL_GEOMETRY" not in group or "DIMENSIONS" not in group["_SIMPL_GEOMETRY"]:
        return None
    return next((g for g in group.values() if hasattr(g, "keys") and "EulerAngles" in g), None)


def _phases(group) -> list[Phase]:
    """The phases of the ensemble arrays, the first of which (number 0) is no phase."""
    for ensemble in group.values():
        if not hasattr(ensemble, "keys") or "CrystalStructures" not in ensemble:
            continue
        structures = np.ravel(ensemble["CrystalStructures"][:])[1:]
        names = [""] * len(structures)
        if "MaterialName" in ensemble:
            names = [n.decode() if isinstance(n, bytes) else str(n)
                     for n in np.ravel(ensemble["MaterialName"][:])[1:]]  # fmt: skip
        cells = [(1.0, 1.0, 1.0, 90.0, 90.0, 90.0)] * len(structures)
        if "LatticeConstants" in ensemble:
            cells = [tuple(map(float, c)) for c in ensemble["LatticeConstants"][1:]]
        return [Phase(n.strip("\x00 "), CRYSTAL_STRUCTURES.get(int(s)), c)
                for s, n, c in zip(structures, names, cells, strict=True)]  # fmt: skip
    return [Phase()]
