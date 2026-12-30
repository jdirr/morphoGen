"""The printed legs of AM Bench measured grain by grain in three dimensions, IN625 and IN718 by
laser powder bed fusion: the FFT solver on the measured grains, against the tests.

**The data.** NIST cut a corner of a leg 2.5 mm wide of a bridge of each alloy, layer by layer,
with an orientation map of each layer (AMB2018-01, doi:10.18434/mds2-2765, IN625; AMB2022-01,
doi:10.18434/mds2-2767, IN718): about half a millimetre of the leg each way and a part of the
plate under it, in the axes of the machine, Z the build direction and 0 the top of the plate.
:func:`fetch` reads the volumes put back together at 2 µm, files of DREAM.3D of 1.8 and 2.0 GB, by
ranges of bytes, and keeps every other voxel (:data:`VOLUMES`); :func:`leg` is the largest square
block of the leg that is all metal.

The tests of AMB2025-02 (doi:10.18434/mds2-3735) pulled, along Z, eight small specimens cut from
the legs of the same width of another IN718 bridge, as built (:data:`TENSION`); :func:`curves`
fetches their records and :func:`slopes` gives the slopes of a curve between stresses.

:func:`moduli` gives Young's moduli of the measured grains from the constants of the crystal
alone, and :func:`~morphogen.validation.ambench_anisotropy.pull` their yield from one resistance
of slip (theory notes §354).
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from morphogen.io.dream3d import OrientationVolume, VolumeGrains, read_dream3d
from morphogen.validation import _remote
from morphogen.validation.ambench_anisotropy import STIFFNESS


@dataclass(frozen=True)
class Record:
    """A volume of the NIST repository: its data set, its file and the constants C11, C12 and
    C44 (GPa) of the crystal."""

    doi: str
    url: str
    stiffness: tuple[float, float, float]


_NIST = "https://data.nist.gov/od/ds/"
#: The volumes at 2 µm. The constants are those of :mod:`~morphogen.validation.
#: ambench_anisotropy` for IN625, and for IN718 those that Haldipur et al. (2004) measured by
#: ultrasound on wrought metal
VOLUMES = {
    "IN625": Record(
        "10.18434/mds2-2765",
        _NIST + "mds2-2765/Serial%20Sectioning%2FReconstructed%20Data%2F"
        "AlignedEBSDStack%202um.dream3d",
        STIFFNESS,
    ),
    "IN718": Record(
        "10.18434/mds2-2767",
        _NIST + "mds2-2767/Reconstructed%20Data%2F8%20-%20EBSD_2um_BuildCoords.dream3d",
        (242.35, 139.73, 104.44),
    ),
}
#: The DOI of the record of the answers of AMB2025-02
TENSION_DOI = "10.18434/mds2-3735"
#: The answers of AMB2025-02 (IN718 along Z), mean and standard deviation of eight specimens:
#: Young's modulus (GPa), 0.2 % yield and tensile strengths (MPa), strain at the strength
TENSION = {"modulus": (123.6, 5.9), "yield": (690.7, 3.1), "strength": (951.6, 9.2),
           "strain": (0.247, 0.020)}  # fmt: skip
CURVES = _NIST + "mds2-3735/answers-raw%20tensile%20data.zip"
#: The gauge length of the extensometer of these tests, mm
GAUGE = 3.0


def fetch(directory, alloy: str, *, every: int = 2) -> Path:
    """The volume of an alloy (``"IN625"`` or ``"IN718"``), one voxel out of ``every`` along
    each axis, in ``directory``; taken from NIST where it is missing (a minute and a half)."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{alloy.lower()}_volume_{every}.npz"
    if not target.is_file():
        remote = _remote.RemoteFile(VOLUMES[alloy].url)
        with io.BufferedReader(remote, 1 << 24) as stream:
            volume = read_dream3d(stream, step=every)
        part = target.with_name(f".{target.name}")
        # the phases of the files are six copies of one: nickel
        np.savez(part, euler=volume.euler, metal=volume.indexed, spacing=volume.spacing,
                 origin=volume.origin)  # fmt: skip
        part.replace(target)
    return target


def read_volume(path) -> OrientationVolume:
    """A volume kept by :func:`fetch`."""
    with np.load(path) as kept:
        return OrientationVolume(kept["euler"], kept["metal"], kept["spacing"],
                                 origin=kept["origin"])  # fmt: skip


def leg(volume: OrientationVolume, heights: tuple[float, float] = (60.0, 560.0)):
    """The block of ``volume`` between two heights Z (µm) over its largest square of columns
    that have an orientation all along."""
    z = volume.origin[2] + volume.spacing[2] * np.arange(volume.shape[2])
    inside = np.flatnonzero((z >= heights[0]) & (z <= heights[1]))
    if len(inside) == 0:
        raise ValueError("heights: no plane of the volume between them")
    tall = slice(int(inside[0]), int(inside[-1]) + 1)
    full = volume.indexed[:, :, tall].all(axis=2)
    # the side of the largest square that ends at each column
    side = np.zeros((full.shape[0] + 1, full.shape[1] + 1), dtype=int)
    for i, j in np.argwhere(full):
        side[i + 1, j + 1] = 1 + min(side[i, j], side[i, j + 1], side[i + 1, j])
    if not side.any():
        raise ValueError("leg: no column of the volume is all metal between these heights")
    i, j = np.unravel_index(int(side.argmax()), side.shape)
    n = int(side[i, j])
    return volume.box(slice(int(i) - n, int(i)), slice(int(j) - n, int(j)), tall)


def moduli(grains: VolumeGrains, stiffness, axes: str = "XYZ") -> tuple[float, ...]:
    """Young's moduli along ``axes`` of the grains of a block, taken as the cell of a periodic
    medium, from the constants C11, C12 and C44 of their crystals (in the same unit)."""
    from morphogen.homogenization import FFTElasticProblem, Loading, Material
    from morphogen.image import VoxelImage

    if np.any(grains.labels < 0):
        raise ValueError("grains: a grain for each voxel (OrientationVolume.grains, fill=True)")
    image = VoxelImage(np.zeros(grains.labels.shape, dtype=np.uint8), spacing=grains.spacing)
    problem = FFTElasticProblem(image, {0: Material.from_config({"cubic": list(stiffness)})},
                                grains=grains.labels, orientations=grains.orientations,
                                tol=1e-4)  # fmt: skip
    found = []
    for axis in axes:
        k = "XYZ".index(axis)
        solved = problem.solve(Loading.uniaxial(k, strain=1.0))
        found.append(float(solved.stress[k, k] / solved.strain[k, k]))
    return tuple(found)


def curves(directory) -> list[tuple[np.ndarray, np.ndarray]]:
    """The engineering strains and stresses (MPa) of the eight specimens of AMB2025-02, from
    their records (1.1 MB) kept in ``directory``."""
    target = Path(directory) / "ambench_2025_02.zip"
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        with _remote.request(CURVES) as answer:
            data = answer.read()
        part = target.with_name(f".{target.name}")
        part.write_bytes(data)
        part.replace(target)
    found = []
    with zipfile.ZipFile(target) as archive:
        for name in sorted(n for n in archive.namelist() if n.endswith("specimen.dat")):
            text = archive.read(name).decode("latin-1")
            width, thickness = (
                float(re.search(rf"^Specimen {side}\t([\d.]+)", text, re.MULTILINE)[1])
                for side in ("Width", "Thickness")
            )
            # time, displacement, extension (mm) and force (N), after a line of units
            table = text[text.index("Sec\tmm\tmm\tN") :].splitlines()[1:]
            rows = np.array([[float(v) for v in line.split("\t")] for line in table if line])
            found.append((rows[:, 2] / GAUGE, rows[:, 3] / (width * thickness)))
    return found


def slopes(strain, stress, bands) -> np.ndarray:
    """The slopes of a curve, before its largest stress, by least squares between the two
    stresses of each of ``bands``."""
    top = int(np.argmax(stress)) + 1
    e, s = np.asarray(strain)[:top], np.asarray(stress)[:top]
    inside = [(s >= low) & (s <= high) for low, high in bands]
    return np.array([np.polyfit(e[k], s[k], 1)[0] for k in inside])
