"""The tensile anisotropy of IN625 built by laser powder bed fusion (AM Bench 2022,
AMB2022-04-MaTTO): its orientation maps fetched at run time from the NIST Public Data
Repository, its yield stresses by direction, and what texture and the size of the grains
along the slip directions explain of them.

**The data** (doi:10.18434/mds2-2588; Moser et al. 2024, doi:10.1007/s40192-023-00333-3). Two
blocks were printed alike but for the scan: layers scanned along X alone (``"X"``), or along X
and Y in turn (``"XY"``). Flat specimens cut at 0 to 90° from the build direction Z were pulled
as built (:data:`TENSION`). NIST gave the entrants of its challenge one curve, ``"XY"`` at 0°,
and the orientations of the grains of each block on three planes. A second record
(doi:10.18434/mds2-2681) gives the compression of the same alloy from another build of the same
machine, along Z and across it, one specimen each (:data:`COMPRESSION`).

:func:`fetch` reads the six stitched maps, 2.3 GB of an archive of 8.8 GB, streamed by ranges
of bytes, and keeps every fourth point of every fourth row (2 µm apart), 17 MB a map.
:func:`texture` gives the orientations of the grains of a block, their areas and their mean
linear intercepts along X, Y and Z; :func:`bounds` the bounds of Sachs and Taylor on the yield
stress at an angle, :func:`tension` that of a polycrystal computed by the FFT solver along Z or
X, both with the resistances of
:class:`~morphogen.homogenization.crystal.HallPetch` (theory notes §353).
"""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from morphogen.homogenization.crystal import CrystalPlasticity, HallPetch
from morphogen.homogenization.polycrystal_yield import (
    sachs_yield,
    slip_resistances,
    taylor_yield,
)
from morphogen.io.ebsd import EBSDMap, Phase
from morphogen.orientations import euler_to_matrix, matrix_to_euler
from morphogen.validation import _remote

#: The records of the tension with the maps, and of the compression; the paper of the first
DOI = "10.18434/mds2-2588"
COMPRESSION_DOI = "10.18434/mds2-2681"
PAPER_DOI = "10.1007/s40192-023-00333-3"
#: The archive of the record, and the archive of the maps of each block in it
ARCHIVE = "https://data.nist.gov/od/ds/ark:/88434/mds2-2588/Macroscale_CHAL-AMB2022-04-MaTTO.zip"
BLOCKS = {
    "X": "Macroscale_CHAL-AMB2022-04-MaTTO/EBSD/625.X.10.zip",
    "XY": "Macroscale_CHAL-AMB2022-04-MaTTO/EBSD/625.XY.11.zip",
}
#: The planes of the maps: the axes X, Y, Z of the block along the columns of a map to the
#: right, its rows upwards and its normal
PLANES = {
    "XY": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "XZ": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
    "YZ": ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
}
#: The tests in tension by block and angle from Z (degrees): the 0.2 % yield stress (MPa), its
#: standard deviation and Young's modulus (GPa). The tests of ``"X"`` at 30 and 45° are invalid
TENSION = {
    "X": {0: (620.7, 10.1, 164.7), 60: (692.9, 8.9, 172.2), 90: (701.5, 4.7, 127.4)},
    "XY": {
        0: (653.8, 9.3, 149.5),
        30: (715.9, 20.1, 180.8),
        45: (721.1, 8.0, 186.0),
        60: (719.0, 8.1, 168.3),
        90: (746.8, 7.3, 160.5),
    },
}
#: The compression at 298 K along Z (0) and across it (90): the 0.2 % yield stress (MPa) and
#: the true stresses at true strains of 5, 10 and 20 %; those of the tension of ``"XY"`` there
COMPRESSION = {0: (750.0, 897.0, 1042.0, 1290.0), 90: (740.0, 865.0, 960.0, 1165.0)}
TENSION_FLOW = {0: (653.8, 789.2, 865.0, 1014.7), 90: (746.8, 901.8, 1010.0, 1184.5)}
#: The elastic constants of the crystal that NIST gives (C11, C12, C44, GPa)
STIFFNESS = (243.3, 156.7, 117.8)
#: Hall and Petch's constant in shear (MPa µm^1/2): 750 in tension for nickel superalloys
#: (Kozar et al. 2009, as Preis et al. 2024 use it for IN625) over Taylor's factor
K_SHEAR = 750.0 / 3.07


def thin(stream, every: int) -> tuple[np.ndarray, tuple[float, float]]:
    """Every ``every``-th point of every ``every``-th row of an ``.ang`` file of a square grid,
    read as it comes (a map of some gigabytes): rows x columns x (three Bunge angles in
    radians, the confidence index), and the steps between the points kept."""
    keys, line = {}, stream.readline()
    while line.startswith(b"#"):
        found = re.match(rb"#\s*(GRID|XSTEP|YSTEP|NCOLS_ODD|NROWS)\s*:\s*(\S+)", line)
        if found:
            keys[found[1].decode()] = found[2].decode()
        line = stream.readline()
    if keys.get("GRID", "SqrGrid").lower().startswith("hex"):
        raise ValueError("thin: a square grid")
    columns, rows = int(keys["NCOLS_ODD"]), int(keys["NROWS"])
    kept, count, rest = [], 0, line
    while piece := stream.read(1 << 25):
        rest += piece
        # the starts of the whole lines
        ends = np.flatnonzero(np.frombuffer(rest, np.uint8) == ord("\n"))
        starts = np.concatenate([[0], ends[:-1] + 1])
        row, column = np.divmod(np.arange(count, count + len(ends)), columns)
        for k in np.flatnonzero((row % every == 0) & (column % every == 0)):
            values = rest[starts[k] : ends[k]].split(maxsplit=7)
            kept.append([float(values[i]) for i in (0, 1, 2, 6)])
        count += len(ends)
        rest = rest[ends[-1] + 1 :] if len(ends) else rest
    if count + bool(rest.strip()) != rows * columns:
        raise ValueError(f"thin: {count} points, {rows} x {columns} announced")
    shape = (-(-rows // every), -(-columns // every), 4)
    steps = (every * float(keys["XSTEP"]), every * float(keys["YSTEP"]))
    return np.array(kept).reshape(shape), steps


def fetch(directory, *, every: int = 4) -> dict[tuple[str, str], Path]:
    """The six maps, thinned, in ``directory``, taken from NIST where they are missing (three
    to four minutes): their paths by block and plane."""
    folder, found = Path(directory), {}
    folder.mkdir(parents=True, exist_ok=True)
    for block, member in BLOCKS.items():
        archive = None
        for plane in PLANES:
            target = folder / f"in625_{block.lower()}_{plane.lower()}_{every}.npz"
            found[block, plane] = target
            if target.is_file():
                continue
            archive = archive or _remote.nested(ARCHIVE, member, block=1 << 24)
            (name,) = (
                n for n in archive.namelist() if f"/{plane}/stitched/" in n and n.endswith(".ang")
            )
            with archive.open(name) as stream:  # (its CRC-32 sum is checked at its end)
                points, steps = thin(stream, every)
            part = target.with_name(f".{target.name}")
            np.savez_compressed(part, points=points.astype(np.float32), steps=steps)
            part.replace(target)
    return found


def read_map(path) -> EBSDMap:
    """A map of :func:`fetch`, its orientations in the axes of its image."""
    with np.load(path) as file:
        points, steps = file["points"].astype(float), tuple(file["steps"])
    phase = np.where(points[..., 3] >= 0, 1, 0)
    return EBSDMap(np.degrees(points[..., :3]), phase, steps, [Phase("Ni", "cubic")])._about_normal(
        90.0
    )


@dataclass(frozen=True)
class Texture:
    """The grains of a block: their orientations (``crystal = g @ block``), their shares and
    the mean linear intercepts along X, Y and Z (µm)."""

    rotations: np.ndarray
    weights: np.ndarray
    lengths: tuple[float, float, float]

    def draw(self, count: int, rng) -> np.ndarray:
        """``count`` orientations drawn by their shares."""
        return self.rotations[rng.choice(len(self.weights), count, p=self.weights)]


def intercepts(labels, steps) -> tuple[float, float]:
    """The mean linear intercepts of the grains of a labelled map along its columns to the
    right and along its rows: the length of the test lines over the boundaries they cross."""
    lab = np.asarray(labels)
    along = steps[0] / np.mean(lab[:, 1:] != lab[:, :-1])
    across = steps[1] / np.mean(lab[1:] != lab[:-1])
    return float(along), float(across)


def texture(directory, block: str, *, threshold: float = 10.0) -> Texture:
    """The texture of a block from its three maps (:func:`fetch`), each of the same share, the
    grains parted at ``threshold`` degrees; an axis on two planes takes the mean of both."""
    return _texture(str(Path(directory).resolve()), block, threshold)


@functools.lru_cache(maxsize=8)
def _texture(directory: str, block: str, threshold: float) -> Texture:
    paths = fetch(directory)
    rotations, weights, lengths = [], [], {"X": [], "Y": [], "Z": []}
    for plane, axes in PLANES.items():
        grains = read_map(paths[block, plane]).grains(threshold, min_size=10)
        rotations.append(euler_to_matrix(grains.orientations) @ np.array(axes, dtype=float))
        weights.append(grains.areas / grains.areas.sum() / len(PLANES))
        for axis, value in zip(plane, intercepts(grains.labels, grains.step), strict=True):
            lengths[axis].append(value)
    means = tuple(float(np.mean(v)) for v in lengths.values())
    return Texture(np.concatenate(rotations), np.concatenate(weights), means)


def bounds(grains: Texture, angle: float, tau0: float, hall_petch: HallPetch | None = None, *,
           count: int = 450, seed: int = 0) -> tuple[float, float]:  # fmt: skip
    """The yield stress in tension at ``angle`` degrees from Z towards X by Sachs and by Taylor
    (:mod:`morphogen.homogenization.polycrystal_yield`), over ``count`` drawn grains."""
    g = grains.draw(count, np.random.default_rng(seed))
    tau = slip_resistances(g, tau0, hall_petch)
    along = (math.sin(math.radians(angle)), 0.0, math.cos(math.radians(angle)))
    return sachs_yield(g, tau, along), taylor_yield(g, tau, along)


def tension(grains: Texture, axis: str, tau0: float, hall_petch: HallPetch | None = None, *,
            count: int = 100, side: int = 12, seed: int = 0) -> tuple[float, float]:  # fmt: skip
    """Young's modulus (GPa) and the 0.2 % yield stress (MPa) along ``axis`` (``"X"`` or
    ``"Z"``) of a periodic polycrystal of ``side``³ voxels: ``count`` drawn grains, the cells of
    random points under a distance divided along X, Y and Z by the intercepts of the block;
    slip at 0.001 /s without hardening, by the FFT solver in small strains."""
    rng = np.random.default_rng(seed)
    g = grains.draw(count, rng)
    centres = (np.indices((side,) * 3).reshape(3, -1).T + 0.5) / side
    apart = centres[:, None] - rng.random((count, 3))[None]
    apart -= np.round(apart)
    labels = np.sum((apart / np.array(grains.lengths)) ** 2, axis=2).argmin(axis=1)
    law = CrystalPlasticity.from_config(
        {"tau0": tau0, "K": 10.0, "n": 15.0, "hall_petch": hall_petch}
    )
    strain, stress = pull(labels.reshape((side,) * 3), matrix_to_euler(g), (1.0 / side,) * 3,
                          axis, law, STIFFNESS)  # fmt: skip
    return stress[1] / strain[1] / 1e3, proof_stress(strain, stress)


def pull(labels, orientations, spacing, axis: str, law: CrystalPlasticity, stiffness, *,
         strain: float = 0.007, increments: int = 14) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The strains and the stresses (MPa) of a tension at 0.001 /s along ``axis`` (``"X"``,
    ``"Y"`` or ``"Z"``) of the periodic cell of the grains ``labels`` (voxels of ``spacing``;
    ``orientations``: Bunge angles, degrees; ``stiffness``: C11, C12 and C44 in GPa), by the
    FFT solver in small strains."""
    from morphogen.homogenization import Material, NonlinearFFTProblem
    from morphogen.image import VoxelImage

    alloy = Material.from_config({"cubic": [1e3 * c for c in stiffness], "crystal_plasticity": law})
    image = VoxelImage(np.zeros(labels.shape, dtype=np.uint8), spacing=tuple(spacing))
    problem = NonlinearFFTProblem(image, {0: alloy}, grains=labels, orientations=orientations)
    k = "XYZ".index(axis)
    path = {"times": [0.0, 1e3 * strain], "increments": increments,
            "strain": {f"{k + 1}{k + 1}": strain}}  # fmt: skip
    found = problem.run(path)
    return found.strain[:, k], found.stress[:, k]


def proof_stress(strain, stress, offset: float = 0.002) -> float:
    """The stress where a curve that starts from rest leaves by ``offset`` the line of its first
    increment."""
    over = stress - stress[1] / strain[1] * (strain - offset)
    k = int(np.flatnonzero(over < 0)[0])
    share = over[k - 1] / (over[k - 1] - over[k])
    return float(stress[k - 1] + share * (stress[k] - stress[k - 1]))


def asymmetry() -> Iterator[tuple[float, float, float]]:
    """The ratio across Z over along Z of the stresses in tension, in compression and of the
    mean of the two, at the 0.2 % yield, then at true strains of 5, 10 and 20 %: a
    difference of sign between tension and compression, such as that of internal stresses,
    leaves the last."""
    for tz, tx, cz, cx in zip(
        TENSION_FLOW[0], TENSION_FLOW[90], COMPRESSION[0], COMPRESSION[90], strict=True
    ):
        yield tx / tz, cx / cz, (tx + cx) / (tz + cz)
