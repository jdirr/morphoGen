"""The micro-tensile test of printed IN625 (AM Bench 2022, CHAL-AMB2022-04-MeTT): a specimen
of a fifth of a millimetre, a few grains across, its shape and grains fetched at run time from
the NIST Public Data Repository, and what the law of large bars of the same metal predicts of
its strength, its neck and its fracture.

**The data** (doi:10.18434/mds2-2587; Kafka et al. 2023, doi:10.1007/s40192-023-00307-5). The
specimen, 193 µm wide (along the build direction Z) and 255 µm thick, was pulled along X, the
direction of the laser's tracks, to its fracture. NIST scanned it before the test by X-ray
tomography, voxels of 1 µm, and mapped the orientations of the grains of its polished face, and
gave both to the entrants of its challenge; :data:`MEASURED` and :data:`CURVE` are the answers.
Twelve flat bars of the same build, 2.54 mm wide and 1.51 mm thick, were pulled alike
(AMB2022-04-MaTTO; :data:`BAR_CURVE` the mean of the eleven whose extensometer held).

**The question.** The small specimen necked at 19 % of elongation, the bars at 26 %. The model
answers with the law of the bars alone:

1. :data:`ALLOY`, the hardening of the metal, is fitted on the bars (:func:`bar`), and so is
   :data:`FRACTURE`, the logarithmic reduction of the area of their neck where they broke;
2. the specimen is meshed from its scan (:func:`specimen`), section by section;
3. each point takes the strength of its grain, its Taylor factor over that of the metal
   (:func:`strengths`, :func:`~morphogen.homogenization.polycrystal_yield.taylor_factors`), from
   the map of the polished face. What lies below is not known: the face is carried through the
   thickness, or layers of the same grains, shifted at random, are laid under it
   (:func:`interior`);
4. :func:`pull` follows the neck, in finite strains, to the area at which the bars broke, or,
   with a nonlocal :class:`~morphogen.homogenization.laws.DuctileDamage` and an
   :class:`~morphogen.homogenization.nonlinear.ArcLength`, through the fracture.

Lengths in µm and stresses in MPa, those of the bars included (theory notes §396).
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from morphogen.mesh.tetra import TetMesh, tet_volumes
from morphogen.validation import _remote
from morphogen.validation.ambench_anisotropy import read_map, thin

#: The record of the data, and its paper
DOI = "10.18434/mds2-2587"
PAPER_DOI = "10.1007/s40192-023-00307-5"
#: The archive of the record, and the archives of the scan and of the map in it
ARCHIVE = "https://data.nist.gov/od/ds/mds2-2587/Subcontinuum_CHAL-AMB2022-04-MeTT.zip"
_FOLDER = "Subcontinuum_CHAL-AMB2022-04-MeTT/"
SCAN = _FOLDER + ("XrayCT/TH1_F_Before_Tensile_Test/AMB2022-04-MeTT-TH1_F_Segmented_XCT_Images.zip")
MAP = _FOLDER + "SEM/TH1F meso tensile specimen_XZ plane/EBSD data.zip"
#: The side of a voxel of the scan (µm) and its images along the gauge, fillets included
VOXEL = 1.0001
GAUGE = (100, 2071)
#: What NIST measured: the 0.2 % yield stress and the largest engineering stress (MPa), the
#: elongations at that stress and at the fracture, the neck and the fracture along the map from
#: its left edge (µm), the reduction of the width there on the images of the scanning electron
#: microscope and on the scan
MEASURED = {
    "yield": 689.0,
    "strength": 902.0,
    "uniform": 0.189,
    "fracture": 0.2416,
    "neck": (980.0, 1141.0),
    "place": 1058.0,
    "width": (0.646, 0.549),
}
#: The engineering strain and stress (MPa) of the specimen: over its mean area, 46,453 µm²,
#: between two points 1,680 µm apart
CURVE = np.array([
    (0.0142, 731), (0.0226, 755), (0.0308, 770), (0.0388, 785), (0.0541, 805), (0.0716, 826),
    (0.0920, 846), (0.1154, 867), (0.1355, 881), (0.1562, 893), (0.1806, 901), (0.1927, 901),
    (0.2061, 881), (0.2210, 818), (0.2368, 690), (0.2416, 646),
])  # fmt: skip
#: The mean area of the specimen (µm²) and the length between the points of its extensometer
AREA, LENGTH = 46453.0, 1680.0
#: The mean engineering curve of eleven large bars along X, up to 0.55
BAR_CURVE = np.array([
    (0.01, 717.3), (0.02, 753.3), (0.03, 775.3), (0.05, 808.8), (0.08, 848.4), (0.10, 871.1),
    (0.14, 906.8), (0.18, 930.3), (0.22, 943.1), (0.26, 947.5), (0.30, 945.1), (0.34, 937.0),
    (0.38, 920.9), (0.42, 897.2), (0.46, 863.7), (0.50, 819.4), (0.53, 775.0), (0.55, 740.2),
])  # fmt: skip
#: Their elongation at the fracture over the 3 mm of the extensometer, and its standard deviation
BAR_FRACTURE = (0.567, 0.011)
#: The law fitted on them: Young's modulus and Poisson's ratio, the yield stress, and the two
#: terms ``Q (1 - exp(-b p))`` of the hardening
ALLOY = {
    "young": 127.4e3,
    "poisson": 0.3,
    "yield": 637.62,
    "hardening": ((87.37, 476.73), (812.85, 3.9)),
}
#: The length along the axis over which the area of a neck is averaged, over the square root of
#: the area of the specimen: that of one layer of the meshes used
REACH = 0.2
#: The logarithmic reduction of the area of the neck of the bars at their fracture, over that
#: length, by :func:`bar` (theory notes §396)
FRACTURE = 0.85
#: Taylor's factor of the metal along X: the mean over the grains of the maps of the large
#: bars (:func:`~morphogen.validation.ambench_anisotropy.texture`, block ``"X"``)
BULK_FACTOR = 2.567
#: The depth over which the factors of two points of the wafer are alike (µm): twice the
#: distance at which their correlation is integrated
LAYER = 64.0


def fetch(directory) -> dict[str, Path]:
    """The scan of the gauge and the map of the polished face (a point per µm) in ``directory``,
    taken from NIST where they are missing (160 MB read, about a minute): ``scan`` and
    ``map``."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    found = {"scan": folder / "in625_mett_scan.npz", "map": folder / "in625_mett_map.npz"}
    if not found["scan"].is_file():
        with _remote.nested(ARCHIVE, SCAN) as images:
            solid = _gauge(images)
        _save(found["scan"], shape=solid.shape, solid=np.packbits(solid))
    if not found["map"].is_file():
        with _remote.nested(ARCHIVE, MAP, block=1 << 24) as archive:
            (name,) = (n for n in archive.namelist() if n.endswith(".ang"))
            with archive.open(name) as stream:
                points, steps = thin(stream, 4)
        _save(found["map"], points=points.astype(np.float32), steps=steps)
    return found


def _save(target: Path, **arrays) -> None:
    part = target.with_name(f".{target.name}")
    np.savez_compressed(part, **arrays)
    part.replace(target)


def _gauge(images) -> np.ndarray:
    """The metal of the images of the gauge, cut to its box: from the end that carries the
    scratch (the left edge of the map), then along the depth below the polished face, then
    across the width."""
    from PIL import Image

    names = sorted(n for n in images.namelist() if n.lower().endswith((".tif", ".tiff")))
    solid = np.stack([np.asarray(Image.open(io.BytesIO(images.read(n)))) > 0
                      for n in names[GAUGE[0] : GAUGE[1]]])[::-1]  # fmt: skip
    rows, columns = (np.flatnonzero(solid.any(axis=axes)) for axes in ((0, 2), (0, 1)))
    return solid[:, rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]


def read_scan(path) -> np.ndarray:
    """The metal of the gauge (:func:`fetch`): along X, the depth and the width."""
    with np.load(path) as file:
        shape = tuple(file["shape"])
        return np.unpackbits(file["solid"], count=math.prod(shape)).reshape(shape).astype(bool)


@dataclass(frozen=True)
class Specimen:
    """A specimen meshed section by section: the nodes of a grid of ``cells`` along its axis,
    its depth and its width, the first ones of the ``mesh`` (quadratic, in a box wider than
    itself, whose faces across the axis hold its ends), and their places on the grid (``grid``);
    ``stations`` the places of the sections and ``areas`` their areas; ``ends`` the places of
    the two points of the extensometer and ``area`` that of the engineering stress;
    ``mirrored``: whether it is an eighth of a specimen, its first section and two of its sides
    planes of symmetry."""

    mesh: TetMesh
    cells: tuple[int, int, int]
    grid: np.ndarray
    stations: np.ndarray
    areas: np.ndarray
    ends: tuple[float, float]
    area: float
    mirrored: bool = False

    def sections(self, positions) -> np.ndarray:
        """The positions (or any values) of the nodes, set on the grid."""
        out = np.empty((*(n + 1 for n in self.cells), 3))
        i, j, k = self.grid.T
        out[i, j, k] = positions[: len(self.grid)]
        return out

    def measure(self, displacement) -> tuple[float, np.ndarray, np.ndarray]:
        """Under the ``displacement`` of the nodes: the elongation between the points of the
        extensometer and, at each of the :attr:`places`, the logarithmic stretch over
        the length :attr:`reach` along the axis, and the width over its first one. The metal
        keeps its volume (but for its elastic strain): the mean area over that length falls as
        it stretches. The sections of the mesh alone would miss a neck that opens between two
        of them, and what a layer of cells gives would depend on its thickness."""
        x, moves = self.stations, self.sections(displacement)[..., 0].mean(axis=(1, 2))
        a, b = np.interp(self.ends, x, moves)
        half = 0.5 * self.reach
        at, low, high = self.places, self.places - half, self.places + half
        if self.mirrored:
            x, moves = np.append(-x[:0:-1], x), np.append(-moves[:0:-1], moves)
        stretch = np.log1p((np.interp(high, x, moves) - np.interp(low, x, moves)) / (2 * half))
        rest = self.mesh.nodes
        wide = [
            np.abs(points[:, :, -1, 2] - points[:, :, 0, 2]).mean(axis=1)
            for points in (self.sections(rest), self.sections(rest + displacement))
        ]
        widths = np.interp(at, self.stations, wide[1] / wide[0])
        return (b - a) / (self.ends[1] - self.ends[0]), stretch, widths

    @property
    def reach(self) -> float:
        """The length over which the area of a neck is averaged: :data:`REACH` times the
        square root of the area of the specimen (four times that of a mirrored one)."""
        return REACH * math.sqrt(self.area) * (2.0 if self.mirrored else 1.0)

    @property
    def places(self) -> np.ndarray:
        """Where the neck is looked for: four places per layer of cells, half the
        :attr:`reach` from the ends (or on the plane of symmetry of a mirrored one)."""
        half = 0.5 * self.reach
        first = 0.0 if self.mirrored else self.stations[0] + half
        return np.linspace(first, self.stations[-1] - half, 4 * self.cells[0] + 1)

    def section_areas(self) -> np.ndarray:
        """The areas of the sections of the mesh at rest."""
        points = self.sections(self.mesh.nodes)
        u, v = points[:, 1:, 1:] - points[:, :-1, :-1], points[:, 1:, :-1] - points[:, :-1, 1:]
        return 0.5 * np.abs(u[..., 1] * v[..., 2] - u[..., 2] * v[..., 1]).sum(axis=(1, 2))


def _specimen(cells, place, room, ends, area, mirrored=False) -> Specimen:
    """The mesh of the grid of ``cells`` whose nodes ``place`` sets, in a box that leaves the
    sides of the specimen free (``room``: its lower and upper corners across the axis)."""
    from morphogen.mesh.conforming import background_mesh

    nodes, tets, _, _ = background_mesh(cells, (0, 0, 0), cells)
    grid = np.rint(nodes).astype(int)
    points = place(grid)
    if tet_volumes(points, tets).min() <= 0:
        raise ValueError("specimen: elements turned inside out (fewer cells across)")
    stations = np.unique(points[:, 0])
    lower = np.array([stations[0], *room[0]])
    upper = np.array([stations[-1], *room[1]])
    mesh = TetMesh(points, tets, np.zeros(len(tets), dtype=int), lower, upper).quadratic()
    made = Specimen(mesh, tuple(cells), grid, stations, np.zeros(1), ends, area, mirrored)
    return replace(made, areas=made.section_areas())


def specimen(solid, cells=(48, 6, 5), *, voxel: float = VOXEL) -> Specimen:
    """The mesh of the scanned gauge ``solid`` (:func:`read_scan`; along the axis, the depth and
    the width): at each station the depths of its first and last rows and the left and right
    edges of its rows, each the mean over the voxels around it, set to its area. The surface
    is that of the scan at the size of the cells: its asperities, 10 µm at most, are gone."""
    solid = np.asarray(solid, dtype=bool)
    nx, nj, _ = cells
    count, depth, width = solid.shape
    centres = np.linspace(0, count - 1, nx + 1)
    half, rows = 0.5 * (count - 1) / nx, np.arange(depth)
    edges = np.empty((nx + 1, nj + 1, 3))  # the depth, the left and the right edge
    for a, c in enumerate(centres):
        part = solid[max(0, round(c - half)) : min(count, round(c + half) + 1)].mean(axis=0)
        chord = part.sum(axis=1)  # the width of each row
        middle = (part @ np.arange(width)) / np.maximum(chord, 1e-9)
        full = chord.max()
        first = np.interp(0.35 * full, np.maximum.accumulate(chord[: depth // 4]),
                          rows[: depth // 4])  # fmt: skip
        last = depth - 1 - np.interp(0.5 * full, np.maximum.accumulate(chord[::-1][: depth // 3]),
                                     rows[: depth // 3])  # fmt: skip
        places, step = np.linspace(first, last, nj + 1), (last - first) / nj
        for b, place in enumerate(places):
            reach = step if 0 < b < nj else 0.5 * step
            weight = np.clip(1 - np.abs(rows - place) / reach, 0, None) * (chord > 0.05 * full)
            weight /= weight.sum()
            wide, at = weight @ chord, weight @ middle
            edges[a, b] = place, at - 0.5 * wide, at + 0.5 * wide
        area = np.trapezoid(edges[a, :, 2] - edges[a, :, 1], places)
        wide = (edges[a, :, 2] - edges[a, :, 1]) * chord.sum() / area
        at = 0.5 * (edges[a, :, 1] + edges[a, :, 2])
        edges[a, :, 1], edges[a, :, 2] = at - 0.5 * wide, at + 0.5 * wide
    edges *= voxel
    edges[..., 0] -= edges[..., 0].mean()
    edges[..., 1:] -= edges[..., 1:].mean()

    def place(grid):
        row = edges[grid[:, 0], grid[:, 1]]
        across = row[:, 1] + (row[:, 2] - row[:, 1]) * grid[:, 2] / cells[2]
        return np.column_stack([centres[grid[:, 0]] * voxel, row[:, 0], across])

    middle = 0.5 * (count - 1) * voxel
    reach = 0.6 * max(depth, width) * voxel
    ends = (middle - 0.5 * LENGTH, middle + 0.5 * LENGTH)
    return _specimen(cells, place, ((-reach, -reach), (reach, reach)), ends, AREA)


def bar(cells=(14, 5, 4)) -> Specimen:
    """An eighth of a large bar (µm): a gauge of 5.08 mm by 2.54 by 1.51, and its fillets of a
    radius of 2.25 mm up to 0.05 mm from the grips; the extensometer over 3 mm."""
    half, radius, length = 2540.0, 2250.0, 2540.0 + 2200.0

    def place(grid):
        s, y, z = (grid / np.array(cells)).T
        x = length * (0.45 * s + 0.55 * s**2)  # finer at the neck
        out = np.clip(x - half, 0.0, None)
        wide = 1270.0 + radius - np.sqrt(radius**2 - out**2)
        return np.column_stack([x, y * wide, z * 755.0])

    room = ((0.0, 0.0), (4000.0, 2000.0))
    return _specimen(cells, place, room, (0.0, 1500.0), 1270.0 * 755.0, mirrored=True)


def strengths(path, *, count: int = 40, threshold: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """The strength of the grains of the polished face over that of the metal, from its map
    (:func:`fetch`): Taylor's factor along X of each grain over :data:`BULK_FACTOR`. Every 2 µm
    along the axis of the scan, and at ``count`` points across the width: the places and the
    values.

    The outline of the map is that of the points indexed, its largest part; the frames of
    the map and of the scan are set on each other by their fillets, to about 40 µm."""
    from scipy import ndimage

    from morphogen.homogenization.polycrystal_yield import taylor_factors
    from morphogen.orientations import euler_to_matrix

    with np.load(path) as file:
        confidence = file["points"][..., 3]
    face = ndimage.uniform_filter((confidence > 0.1).astype(float), 5) > 0.5
    parts, _ = ndimage.label(face)
    face = ndimage.binary_fill_holes(parts == 1 + np.argmax(np.bincount(parts.ravel())[1:]))
    grains = read_map(path).grains(threshold, min_size=10)
    factors = taylor_factors(euler_to_matrix(grains.orientations), (1.0, 0.0, 0.0))
    values = factors[grains.labels] / BULK_FACTOR
    places = np.arange(1.0, (GAUGE[1] - GAUGE[0]) * VOXEL, 2.0)
    out = np.empty((len(places), count))
    for row, column in zip(out, np.rint(on_map(places) / grains.step[0]).astype(int), strict=True):
        inside = np.flatnonzero(face[:, column])
        row[:] = values[np.linspace(inside[0], inside[-1], count).round().astype(int), column]
    return places, out


def on_map(places):
    """The places of the scan (µm from its scratched end) along the map: the fillets, where the
    width has grown by 20 µm, are at 59 and 1,914 µm on the first, 135 and 1,940 on the other."""
    return 76.0 + 0.973 * (np.asarray(places, dtype=float) - 59.0)


def interior(face, cells: int, seed: int | None = None, *, thickness: float = 255.0,
             layer: float = LAYER) -> np.ndarray:  # fmt: skip
    """The strengths of ``cells`` layers of elements under the polished ``face`` (their first
    axis; :func:`strengths`): the face itself carried through (without ``seed``), or, below
    half a ``layer`` of it, layers of the same grains, each the face shifted along the axis and
    turned over at random, averaged over the depth of each element."""
    face = np.asarray(face, dtype=float)
    if seed is None:
        return np.repeat(face[None], cells, axis=0)
    rng = np.random.default_rng(seed)
    count = 1 + math.ceil(max(thickness / layer - 0.5, 0.0))
    stack = [face]
    while len(stack) < count:
        other = np.roll(face, rng.integers(len(face)), axis=0)
        other = other[::-1] if rng.random() < 0.5 else other
        stack.append(other[:, ::-1] if rng.random() < 0.5 else other)
    depths = thickness * (np.arange(32 * cells) + 0.5) / (32 * cells)
    at = np.where(depths < 0.5 * layer, 0, 1 + np.floor(depths / layer - 0.5)).astype(int)
    return np.stack([np.mean([stack[k] for k in row], axis=0) for row in at.reshape(cells, 32)])


def on_elements(made: Specimen, places, layers) -> np.ndarray:
    """The means of the ``layers`` of strengths (:func:`interior`; along the depth, the
    ``places`` along the axis and the width) over the cells of a specimen, by element."""
    nx, nj, nk = made.cells
    values = np.empty((nx, nj, nk))
    along = np.searchsorted(places, made.stations)
    across = np.rint(np.linspace(0, layers.shape[2], nk + 1)).astype(int)
    for i in range(nx):
        for k in range(nk):
            part = layers[:, along[i] : max(along[i + 1], along[i] + 1),
                          across[k] : across[k + 1]]  # fmt: skip
            values[i, :, k] = part.mean(axis=(1, 2))
    i, j, k = np.floor(made.grid[made.mesh.elements[:, :4]].mean(axis=1)).astype(int).T
    return values[i, j, k]


def alloy(strength: float = 1.0, damage=None):
    """The metal of the bars (:data:`ALLOY`), its slips ``strength`` times as costly: a stress
    ``s σ(s p)`` under a plastic strain ``p``, as for a grain whose Taylor factor is ``s``
    times the mean one."""
    from morphogen.homogenization import Material, Plasticity

    terms = tuple((q * strength, b * strength) for q, b in ALLOY["hardening"])
    plastic = Plasticity(yield_stress=ALLOY["yield"] * strength, isotropic=terms)
    return Material(young=ALLOY["young"], poisson=ALLOY["poisson"], plasticity=plastic,
                    damage=damage)  # fmt: skip


@dataclass(frozen=True)
class Pull:
    """A tension, step by step from rest: the ``elongation`` between the points of the
    extensometer, the engineering ``stress`` (MPa), and, at the places ``stations`` along the
    axis, the logarithmic reduction of the area (``necking``, steps x places) and the width
    over its first one (``widths``; :meth:`Specimen.measure`)."""

    stations: np.ndarray
    elongation: np.ndarray
    stress: np.ndarray
    necking: np.ndarray
    widths: np.ndarray
    info: dict

    @property
    def peak(self) -> tuple[float, float]:
        """The elongation at the largest stress, and that stress."""
        k = int(np.argmax(self.stress))
        return float(self.elongation[k]), float(self.stress[k])

    @property
    def neck(self) -> float:
        """The place that has lost the most of its area at the end."""
        return float(self.stations[np.argmax(self.necking[-1])])

    def at_necking(self, reduction: float = FRACTURE) -> tuple[float, float, float]:
        """Where the area of the neck has shrunk by ``reduction`` (logarithmic): the
        elongation, the engineering stress and the reduction of the width there (not a
        number where the tension ended before)."""
        thinnest = np.maximum.accumulate(self.necking.max(axis=1))
        if thinnest[-1] < reduction:
            return (math.nan,) * 3
        k = np.argmax(self.necking[-1])
        curves = (self.elongation, self.stress, 1.0 - self.widths[:, k])
        return tuple(float(np.interp(reduction, thinnest, y)) for y in curves)


def pull(made: Specimen, strength=None, *, damage=None, elongation: float = 0.4,
         until: float | None = 1.05 * FRACTURE, increments: int = 60, grades: int = 24,
         control=None, solver: str = "auto") -> Pull:  # fmt: skip
    """The tension of a specimen between its ends, which slide without friction, in finite
    strains: ``strength`` by element (:func:`on_elements`, sorted into ``grades``; the metal of
    the bars without it), a ``damage`` for all, up to the ``elongation`` of the whole mesh, or
    to a logarithmic reduction ``until`` of the area of the neck. ``control``: an
    :class:`~morphogen.homogenization.nonlinear.ArcLength`, for a fracture."""
    from morphogen.homogenization import NonlinearFEProblem

    mesh = made.mesh
    if strength is None:
        materials = {0: alloy(damage=damage)}
    else:
        low, high = float(np.min(strength)), float(np.max(strength))
        size = max(high - low, 1e-9) * (1 + 1e-9) / grades
        grade = ((np.asarray(strength) - low) / size).astype(int)
        mesh = replace(mesh, phase=grade)
        materials = {int(g): alloy(low + (g + 0.5) * size, damage) for g in np.unique(grade)}
    problem = NonlinearFEProblem(mesh, materials, "mixed", kinematics="finite",
                                 integration="bbar", solver=solver, newton_tol=1e-5)  # fmt: skip
    measures = [made.measure(np.zeros_like(mesh.nodes))]

    def follow(state) -> bool:
        moved = state.disc.displacement(state.q, state.strain).reshape(-1, 3)
        measures.append(made.measure(moved))
        return until is not None and measures[-1][1].max() >= until

    strain = {"11": elongation, "22": 0.0, "33": 0.0, "23": 0.0, "31": 0.0, "12": 0.0}
    found = problem.run({"times": [0.0, 1.0], "increments": increments, "strain": strain},
                        monitor=follow, control=control)  # fmt: skip
    face = np.prod(np.asarray(mesh.upper)[1:] - np.asarray(mesh.lower)[1:])
    stress = found.stress[: len(measures), 0] * face / made.area
    elongations, necking, widths = (np.array(v) for v in zip(*measures, strict=True))
    return Pull(made.places, elongations, stress, necking, widths, dict(found.info))


def predict(directory, seed: int | None = None, *, cells=(48, 6, 5), grains: bool = True,
            **options) -> Pull:  # fmt: skip
    """The tension of NIST's specimen (:func:`fetch`): its shape, and the strengths of its
    grains, those of the polished face carried through its thickness, or laid over layers
    drawn at random (``seed``), or none (``grains`` false: the metal of the bars)."""
    paths = fetch(directory)
    made = specimen(read_scan(paths["scan"]), cells)
    if not grains:
        return pull(made, **options)
    places, face = strengths(paths["map"])
    return pull(made, on_elements(made, places, interior(face, cells[1], seed)), **options)
