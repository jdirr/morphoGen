"""Seventeen printed steel lattices scanned by X-ray tomography, against the surfaces they were
printed from and against the surfaces as built of :mod:`morphogen.lattices.asbuilt`.

**The lattices.** Cubes of 2 cm by laser powder-bed fusion in 316L and 4340 steels, 4 x 4 x 4
cells of 5 mm: body-centred cubic (BCC) and octet struts, gyroid sheets, drawn at 20, 30 and
35 % (no gyroid at 20 % in 316L). The dataset (Amano 2026, number 2723 of Materials
Commons) holds the reconstructed slices, in 16-bit grey levels with voxels of 30 µm, and the
triangle surfaces that were printed. It says neither how each cube stood on the plate, nor the
powder, the layers and the laser, and holds no mechanical test.

**The measure.** :func:`fetch_scan` downloads the slices of a lattice one by one and keeps
them binned (by 2 by default: voxels of 60 µm, 0.2 to 0.7 GB); :func:`fetch_design` the
surface drawn. :func:`scan_surface` finds where the grey level crosses the middle of the levels
of the metal and of the gas around it, between voxels; :func:`place` lays these points on the
design: the cube found from its largest flat sides, each of its 24 orientations tried, then the
rotation and the translation that bring the surface closest, and last a uniform strain (the
voxel size, the shrinkage and the distortion of the part). :func:`deviations` gives, at each
point, how far the metal goes beyond the design along its normal ``n``.

**The build direction** ``b`` leaves its mark: the surfaces that look down, over loose powder,
hold more metal and are rougher. :func:`slope_profile` averages the deviation by ``u = -n · b``
(1 for a surface that looks down, 0 for a vertical one, -1 up) about each axis of the cube, and
takes for ``b`` the axis whose ``u`` explains most of the variance of the deviation, its sense
the one of a deposit that is positive on the surfaces that look down.

**The law** fitted (:func:`fit_law`) is that of the core and the dross of ``AsBuilt``::

    T(u) = offset + dross · max(u, 0)^p + shift · u

``shift`` is not a property of the surface: the translation of the scan is only known from the
surfaces themselves, and moving it by ``δ`` along ``-b`` adds ``δ u`` to ``T``. A part of the
true law that would be linear in ``u`` is thus lost, whatever the method, for want of a mark of
the plate in the scan; the law takes the rest, for which surfaces that look up are neither
thicker nor thinner than vertical ones.

:func:`measured_lattices` (``data/printed_lattices.json``) holds the results for the seventeen;
:func:`steel_surface` the ``AsBuilt`` of each steel; :func:`moved_image` a design whose surface
moves by a law, for its density and its stiffness (theory notes §387).

The dataset is under the licence CC BY 4.0; cite:

Amano, N. (2026). LatticeAlign (dataset). Materials Commons, doi:10.13011/m3-887d-k621.
"""

from __future__ import annotations

import io
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from importlib import resources
from itertools import permutations, product
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.validation.materials_commons import content, fetch, folder

if TYPE_CHECKING:
    from morphogen.lattices.asbuilt import AsBuilt

__all__ = [
    "DATASET",
    "LATTICES",
    "Design",
    "Deviations",
    "Placement",
    "SlopeProfile",
    "deviations",
    "fetch_design",
    "fetch_scan",
    "fit_law",
    "grey_levels",
    "measure",
    "measured_lattices",
    "moved_image",
    "place",
    "prepare_printed_lattices",
    "read_design",
    "read_scan",
    "scan_surface",
    "scanned_image",
    "slope_profile",
    "steel_surface",
]

#: The number of the dataset on Materials Commons
DATASET = 2723
#: The scans of the dataset: the steel, the lattice and its drawn density (%)
LATTICES = tuple(
    (alloy, cell, density)
    for alloy in ("316L", "4340")
    for cell in ("BCC", "Gyroid", "Octet")
    for density in (20, 30, 35)
    if (alloy, cell, density) != ("316L", "Gyroid", 20)
)
#: The side of the cells of the lattices (mm)
CELL = 5.0
_DATA = "printed_lattices.json"


def measured_lattices() -> dict[tuple[str, str, int], dict]:
    """The measures of the seventeen lattices (:func:`measure` on voxels of 60 µm), by
    :data:`LATTICES`: the ``densities`` in the cube (as built, as drawn), those of its eight
    cells of the middle (``core``), away from its cut sides, the ``build`` direction in the axes
    of the scan (z, y, x), the parts of the variance ``explained`` by the slope about
    the three axes of the cube, the profile by slope (``u``, ``mean_um``, ``scatter_um``,
    ``share``), the ``law`` (lengths in µm), the ``mean_um`` deviation of the whole surface as
    ``deviation_um``, the ``residuals_um`` of the placement without and with a uniform strain,
    the principal strains of the part ``strains_percent`` and the ``sharpness_um``."""
    text = (resources.files("morphogen.validation") / "data" / _DATA).read_text(encoding="utf-8")
    return {tuple(row["lattice"]): row for row in json.loads(text)["lattices"]}


# -- the files --------------------------------------------------------------------------------


def _checked(alloy: str, cell: str, density: int) -> tuple[str, str, int]:
    key = (
        str(alloy),
        str(cell).capitalize() if str(cell).upper() != "BCC" else "BCC",
        int(density),
    )
    if key not in LATTICES:
        raise ValueError(f"no such lattice in the dataset: {alloy}, {cell}, {density} %")
    return key


def _binned(data: bytes, factor: int) -> tuple[np.ndarray, float]:
    """A slice averaged over squares of ``factor`` pixels, and the side of its pixels (mm)."""
    import tifffile

    with tifffile.TiffFile(io.BytesIO(data)) as tif:
        page = tif.pages[0]
        plane = page.asarray()
        dots, inches = page.tags["XResolution"].value
    ny, nx = (k // factor for k in plane.shape)
    blocks = plane[: ny * factor, : nx * factor].reshape(ny, factor, nx, factor)
    return np.rint(blocks.mean(axis=(1, 3))).astype(np.uint16), 25.4 * inches / dots


def fetch_scan(
    directory,
    alloy: str,
    cell: str,
    density: int,
    *,
    step: int = 2,
    workers: int = 3,
    timeout: float = 300.0,
) -> Path:
    """The scan of a lattice (:data:`LATTICES`) in the local ``directory``, downloaded slice by
    slice where it is missing (each checked against its MD5 sum): one slice in ``step``, its
    pixels averaged by ``step``, as an array ``.npy`` (z, y, x) and a ``.json`` with the side of
    its voxels (mm). Its path; :func:`read_scan` reads it. Needs ``tifffile``."""
    alloy, cell, density = _checked(alloy, cell, density)
    target = Path(directory) / f"{alloy}_{cell}_{density}_{step}.npy"
    if target.is_file() and target.with_suffix(".json").is_file():
        return target
    wanted = f"{cell}_{density}".lower()
    # two folders are named "Gryoid" and the octets "OCTET"
    names = {f.name.lower().replace("gryoid", "gyroid"): f for f in folder(DATASET, f"/{alloy}")}
    slices = [
        f
        for f in folder(DATASET, f"{names[wanted].path}/Slices", timeout=timeout)
        if f.name.lower().endswith((".tif", ".tiff"))
    ][::step]
    target.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        planes = pool.map(lambda f: _binned(content(f, timeout=timeout), step), slices)
        first, pixel = next(planes)
        volume = np.empty((len(slices), *first.shape), dtype=np.uint16)
        volume[0] = first
        for k, (plane, _) in enumerate(planes, 1):
            volume[k] = plane
    np.save(target, volume)
    target.with_suffix(".json").write_text(json.dumps({"voxel": pixel * step}), encoding="utf-8")
    return target


def read_scan(path) -> tuple[np.ndarray, float]:
    """The volume (z, y, x; read from the disk as it is used) and the side of the voxels (mm) of
    a file of :func:`fetch_scan`."""
    path = Path(path)
    voxel = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["voxel"]
    return np.load(path, mmap_mode="r"), float(voxel)


def fetch_design(directory, cell: str, density: int, *, timeout: float = 300.0) -> Path:
    """The surface drawn (STL, mm) of a lattice, in the local ``directory``: its path."""
    _, cell, density = _checked("4340", cell, density)
    return fetch(DATASET, f"/stl/binary/{cell}_{density}_1.stl", directory, timeout=timeout)


# -- the design -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Design:
    """A closed surface by its signed ``distance`` (mm, negative inside) on a ``grid`` about the
    centre of its box, of half sides ``half``."""

    distance: np.ndarray = field(repr=False)
    grid: Grid
    half: np.ndarray

    @property
    def spacing(self) -> float:
        return float(self.grid.spacing[0])

    @property
    def volume(self) -> float:
        """The volume inside the surface (mm³), the voxels it cuts counted by their part."""
        h = self.spacing
        return float(np.clip(0.5 - self.distance / h, 0.0, 1.0).sum()) * h**3

    def at(self, points) -> np.ndarray:
        """The distance at ``points`` (n, 3), trilinear between the nodes."""
        index = (np.asarray(points, dtype=float) - self.grid.domain.lower) / self.spacing - 0.5
        return ndimage.map_coordinates(self.distance, index.T, order=1, mode="nearest")

    def normals(self, points) -> np.ndarray:
        """The outward normal of the nearest surface at ``points``: the gradient of the distance
        over one node."""
        points = np.asarray(points, dtype=float)
        half = 0.5 * self.spacing * np.eye(3)
        g = np.stack([self.at(points + e) - self.at(points - e) for e in half], axis=1)
        return g / np.maximum(np.linalg.norm(g, axis=1), 1e-12)[:, None]


def read_design(path, *, spacing: float = 0.08, margin: float = 1.0) -> Design:
    """The :class:`Design` of a surface file (STL...), moved to the centre of its box, on nodes
    ``spacing`` (mm) apart that go ``margin`` beyond it."""
    from morphogen.mesh.distance import read_surface, signed_distance_grid
    from morphogen.mesh.surface import SurfaceMesh

    surface = read_surface(path)
    lower, upper = surface.vertices.min(axis=0), surface.vertices.max(axis=0)
    moved = SurfaceMesh(surface.vertices - 0.5 * (lower + upper), surface.faces)
    shape = np.ceil((upper - lower + 2.0 * margin) / spacing).astype(int)
    size = shape * spacing
    grid = Grid(Domain(size=tuple(size), origin=tuple(-0.5 * size)), tuple(int(n) for n in shape))
    return Design(signed_distance_grid(moved, grid).astype(np.float32), grid, 0.5 * (upper - lower))


# -- the scan ---------------------------------------------------------------------------------


def grey_levels(volume, *, stride: int = 2) -> tuple[float, float]:
    """The grey levels of the gas near the metal and of the metal in a scan, on one voxel in
    ``stride`` along each axis: the threshold of Otsu, then the median of the voxels below it
    within six of the metal, and the mode of those above it."""
    sample = np.asarray(volume[::stride, ::stride, ::stride], dtype=np.float32)
    count, edges = np.histogram(sample, 400)
    level = 0.5 * (edges[1:] + edges[:-1])
    below = np.cumsum(count) / count.sum()
    moment = np.cumsum(count * level) / count.sum()
    between = (moment[-1] * below - moment) ** 2 / np.maximum(below * (1.0 - below), 1e-12)
    otsu = level[int(np.argmax(between))]
    above = level > otsu
    smooth = ndimage.gaussian_filter1d(count[above].astype(float), 4.0)
    metal = sample > otsu
    near = ndimage.binary_dilation(metal, iterations=6) & ~metal
    return float(np.median(sample[near])), float(level[above][int(np.argmax(smooth))])


def _largest(mask: np.ndarray) -> np.ndarray:
    labels, _ = ndimage.label(mask)
    return labels == 1 + int(np.argmax(np.bincount(labels.ravel())[1:]))


def scan_surface(volume, voxel: float,
                 level: float | None = None) -> tuple[np.ndarray, float, np.ndarray]:  # fmt: skip
    """The surface of the part in a scan of cubic voxels of side ``voxel`` (mm): the points
    (n, 3; mm, about their centre, along the axes of the array) where the grey level crosses
    ``level`` between two neighbours along each axis (the middle of :func:`grey_levels` by
    default), the volume inside (mm³), and that centre, from the one of the first voxel (mm).
    Only the largest piece of metal counts, its closed pores filled."""
    if level is None:
        level = 0.5 * sum(grey_levels(volume))
    rough = np.asarray(volume[::2, ::2, ::2]) > level
    box = ndimage.find_objects(_largest(rough).astype(np.int8))[0]
    cut = tuple(
        slice(max(0, 2 * s.start - 6), min(n, 2 * s.stop + 6))
        for s, n in zip(box, volume.shape, strict=True)
    )
    grey = np.asarray(volume[cut], dtype=np.float32)
    solid = ~_largest(~_largest(grey > level))
    points = []
    for axis in range(3):
        one = np.argwhere(np.diff(solid, axis=axis))
        two = one.copy()
        two[:, axis] += 1
        a, b = grey[tuple(one.T)].astype(float), grey[tuple(two.T)].astype(float)
        step = np.where(a == b, 1.0, b - a)
        at = one.astype(float)
        at[:, axis] += np.clip((level - a) / step, 0.0, 1.0)
        points.append(at)
    points = np.concatenate(points) * voxel
    centre = 0.5 * (points.min(axis=0) + points.max(axis=0))
    first = np.array([s.start for s in cut]) * voxel
    return points - centre, float(solid.sum()) * voxel**3, centre + first


# -- the placement ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Placement:
    """Where a scan lies on its design: a point ``x`` of the scan at ``matrix @ x + shift``.
    ``rotation`` is the matrix without the uniform strain; ``residuals`` the root mean square
    distances (mm, those beyond 0.3 counted as 0.3) about their median with the rotation alone
    and with the strain."""

    matrix: np.ndarray
    shift: np.ndarray
    rotation: np.ndarray
    residuals: tuple[float, float]

    def apply(self, points) -> np.ndarray:
        return np.asarray(points, dtype=float) @ self.matrix.T + self.shift

    @property
    def strain(self) -> np.ndarray:
        """The strain that lays the scan on the design, in the axes of the design (its opposite
        is that of the part): symmetric, 3 x 3."""
        f = self.matrix @ self.rotation.T
        return 0.5 * (f + f.T) - np.eye(3)


def _cube_axes(points: np.ndarray) -> np.ndarray:
    """The axes (rows) of the cube that a cloud of points fills, from the facets of its hull:
    the direction that holds the most area within 1.5°, then that of the ones square to it."""
    hull = ConvexHull(points)
    normals = hull.equations[:, :3]
    a, b, c = (points[hull.simplices[:, k]] for k in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    close = math.cos(math.radians(1.5))

    def widest(candidates):
        along = normals @ normals[candidates].T
        held = (area[:, None] * (np.abs(along) > close)).sum(axis=0)
        best = along[:, int(np.argmax(held))]
        part = np.abs(best) > close
        mean = (area[part] * np.sign(best[part])) @ normals[part]
        return mean / np.linalg.norm(mean)

    large = np.flatnonzero(area >= np.median(area))
    first = widest(large)
    square = large[np.abs(normals[large] @ first) < math.sin(math.radians(3.0))]
    second = widest(square)
    second = second - first * (first @ second)
    second /= np.linalg.norm(second)
    return np.stack([first, second, np.cross(first, second)])


def _orientations() -> list[np.ndarray]:
    """The 24 rotations of a cube onto itself."""
    out = []
    for order in permutations(range(3)):
        for signs in product((1.0, -1.0), repeat=3):
            m = np.zeros((3, 3))
            m[range(3), order] = signs
            if np.linalg.det(m) > 0:
                out.append(m)
    return out


def _closer(design: Design, points, matrix, shift, *, strain: bool, steps: int, clip: float = 0.3):
    """Gauss–Newton steps of the rotation (or, with ``strain``, of the whole matrix) and of the
    translation that bring ``points`` to one distance of the design, the ones farther than
    ``clip`` from the median left out: the matrix, the translation and the residual."""
    for _ in range(steps):
        at = points @ matrix.T + shift
        d, n = design.at(at), design.normals(at)
        gap = np.abs(d - np.median(d))
        keep = gap < max(clip, 3.0 * float(np.median(gap)))
        turn = np.einsum("ni,nj->nij", n, at).reshape(-1, 9) if strain else np.cross(at, n)
        rows = np.column_stack([turn, n, -np.ones(len(at))])[keep]
        move = np.linalg.lstsq(rows, -d[keep], rcond=None)[0]
        size = 9 if strain else 3
        if strain:
            step = np.eye(3) + move[:9].reshape(3, 3)
        else:
            step = Rotation.from_rotvec(move[:3]).as_matrix()
        matrix, shift = step @ matrix, step @ shift + move[size : size + 3]
        if 10.0 * np.abs(move[:size]).max() + np.abs(move[size : size + 3]).max() < 1e-5:
            break
    d = design.at(points @ matrix.T + shift)
    gap = np.minimum(np.abs(d - np.median(d)), clip)
    return matrix, shift, float(np.sqrt(np.mean(gap**2)))


def place(points, design: Design, *, sample: int = 40_000, seed: int = 0) -> Placement:
    """The :class:`Placement` of the surface of a scanned cube (:func:`scan_surface`) on its
    ``design``, from ``sample`` of its points: its flat sides laid on those of the design in
    each of the 24 orientations of a cube, the closest kept, then a uniform strain. A design
    with the symmetries of the cube has several placements, equal but for the traces of the
    printing: :func:`slope_profile` finds the build direction in the axes of any of them."""
    points = np.asarray(points, dtype=float)
    rng = np.random.default_rng(seed)
    some = points[rng.choice(len(points), min(sample, len(points)), replace=False)]
    axes = _cube_axes(some)
    along = some @ axes.T
    centre = 0.5 * (along.min(axis=0) + along.max(axis=0))
    tried = []
    for k, turn in enumerate(_orientations()):
        start = turn @ axes
        found = _closer(design, some[:4000], start, -turn @ centre, strain=False, steps=12)
        tried.append((found[2], k, found[0], found[1]))
    _, _, matrix, shift = min(tried, key=lambda row: row[:2])
    rotation, shift, rigid = _closer(design, some, matrix, shift, strain=False, steps=30)
    matrix, shift, strained = _closer(design, some, rotation, shift, strain=True, steps=30)
    return Placement(matrix, shift, rotation, (rigid, strained))


# -- the deviations and the law ---------------------------------------------------------------


@dataclass(frozen=True)
class Deviations:
    """The points of a scan laid on its design: the ``distance`` of the metal beyond the design
    (mm), the outward ``normal`` of the design there (its axes) and the ``weight`` of each point,
    the area of surface it stands for (relative)."""

    distance: np.ndarray = field(repr=False)
    normal: np.ndarray = field(repr=False)
    weight: np.ndarray = field(repr=False)

    @property
    def mean(self) -> float:
        return float(np.average(self.distance, weights=self.weight))


def deviations(
    points,
    design: Design,
    placement: Placement,
    *,
    skin: float = 1.0,
    farthest: float = 0.6,
    sample: int = 600_000,
    seed: int = 1,
) -> Deviations:
    """The :class:`Deviations` of the surface of a scan from its ``design``, at ``sample`` of its
    points; those within ``skin`` (mm) of the sides of the cube, where its struts and sheets are
    cut (and the cubes scanned are some 0.2 mm short at one end), and those ``farthest`` from the
    design are left out. The points of
    :func:`scan_surface` lie on the lines of the voxels, ``|n_x| + |n_y| + |n_z|`` of them per
    unit of area: their weight is its inverse."""
    points = np.asarray(points, dtype=float)
    rng = np.random.default_rng(seed)
    some = points[rng.choice(len(points), min(sample, len(points)), replace=False)]
    at = placement.apply(some)
    d = design.at(at)
    keep = np.all(np.abs(at) < design.half - skin, axis=1) & (np.abs(d) < farthest)
    n = design.normals(at[keep])
    return Deviations(d[keep], n, 1.0 / np.abs(n @ placement.rotation).sum(axis=1))


@dataclass(frozen=True)
class SlopeProfile:
    """The deviation of a surface by its slope ``u = -n · build`` (1 looking down): in bins of
    ``u``, its ``mean`` and its ``scatter`` (mm) and the ``share`` of the area; ``build``, the
    build direction in the axes of the design; ``explained``, the part of the variance of the
    deviation that the slope about each axis explains."""

    build: np.ndarray
    u: np.ndarray
    mean: np.ndarray
    scatter: np.ndarray
    share: np.ndarray
    explained: tuple[float, float, float]


def _by_slope(dev: Deviations, build, bins: int):
    u = -dev.normal @ np.asarray(build, dtype=float)
    k = np.clip(((u + 1.0) * 0.5 * bins).astype(int), 0, bins - 1)
    weight = np.bincount(k, dev.weight, bins)
    safe = np.maximum(weight, 1e-300)
    mean = np.bincount(k, dev.weight * dev.distance, bins) / safe
    spread = np.bincount(k, dev.weight * (dev.distance - mean[k]) ** 2, bins) / safe
    middle = np.where(weight > 0, np.bincount(k, dev.weight * u, bins) / safe,
                      (np.arange(bins) + 0.5) * 2.0 / bins - 1.0)  # fmt: skip
    return middle, mean, np.sqrt(spread), weight / weight.sum()


def slope_profile(dev: Deviations, build=None, *, bins: int = 20) -> SlopeProfile:
    """The :class:`SlopeProfile` of ``dev`` about the direction ``build``, by default the one
    that the surface betrays: the axis of the design that explains most of the variance, in the
    sense whose law (:func:`fit_law`) has a positive dross and the smaller residual."""
    variance = np.average((dev.distance - dev.mean) ** 2, weights=dev.weight)
    explained = []
    for axis in np.eye(3):
        _, mean, _, share = _by_slope(dev, axis, bins)
        explained.append(float(share @ (mean - share @ mean) ** 2 / variance))
    if build is None:
        axis = np.eye(3)[int(np.argmax(explained))]
        choices = []
        for sense in (1.0, -1.0):
            profile = SlopeProfile(sense * axis, *_by_slope(dev, sense * axis, bins),
                                   tuple(explained))  # fmt: skip
            law = fit_law(profile)
            choices.append((law["dross"] <= 0.0, law["residual"], -sense, profile))
        return min(choices, key=lambda row: row[:3])[3]
    build = np.asarray(build, dtype=float)
    build = build / np.linalg.norm(build)
    return SlopeProfile(build, *_by_slope(dev, build, bins), tuple(explained))


def fit_law(profile, *, exponents=None) -> dict:
    """The law ``T(u) = offset + dross · max(u, 0)^exponent + shift · u`` closest to a
    :class:`SlopeProfile` (or to several of one build, a sequence: one law, a ``shift`` for
    each), its bins weighted by their area: ``offset``, ``dross`` (mm), ``exponent`` (the best of
    ``exponents``, 1 to 8 by quarters), ``shift`` (mm, a list for a sequence) and the root mean
    square ``residual`` (mm)."""
    several = isinstance(profile, (list, tuple))
    profiles = list(profile) if several else [profile]
    u = np.concatenate([p.u for p in profiles])
    target = np.concatenate([p.mean for p in profiles])
    weight = np.sqrt(np.concatenate([p.share for p in profiles]) / len(profiles))
    shifts = np.zeros((len(u), len(profiles)))
    start = 0
    for k, p in enumerate(profiles):
        shifts[start : start + len(p.u), k] = p.u
        start += len(p.u)
    best = None
    for exponent in np.arange(1.0, 8.01, 0.25) if exponents is None else np.atleast_1d(exponents):
        basis = np.column_stack([np.ones_like(u), np.maximum(u, 0.0) ** float(exponent), shifts])
        found = np.linalg.lstsq(basis * weight[:, None], target * weight, rcond=None)[0]
        residual = float(np.linalg.norm((basis @ found - target) * weight))
        if best is None or residual < best["residual"]:
            shift = found[2:].tolist() if several else float(found[2])
            best = {"offset": float(found[0]), "dross": float(found[1]),
                    "exponent": float(exponent), "shift": shift, "residual": residual}  # fmt: skip
    return best


def measure(volume, voxel: float, design: Design, *, level: float | None = None) -> dict:
    """The whole measure of a scan against its ``design``: the ``densities`` in the box of
    the design (as built, as drawn), the ``placement``, the ``profile`` by slope and its
    ``law``, the mean deviation (mm), ``sharpness``, how far the surface moves when the
    threshold moves by a tenth of the contrast between the gas and the metal (mm), and the grey
    ``level`` and the ``centre`` that :func:`scanned_image` takes."""
    gas, metal = grey_levels(volume)
    level = 0.5 * (gas + metal) if level is None else float(level)
    tenth = 0.1 * (metal - gas)
    points, inside, centre = scan_surface(volume, voxel, level)
    placement = place(points, design)
    dev = deviations(points, design, placement)
    profile = slope_profile(dev)
    means = [
        deviations(scan_surface(volume, voxel, level + s * tenth)[0], design, placement)
        for s in (-1.0, 1.0)
    ]
    cube = float(np.prod(2.0 * design.half))
    return {
        "densities": (inside / cube, design.volume / cube),
        "placement": placement,
        "level": level,
        "centre": centre,
        "profile": profile,
        "law": fit_law(profile),
        "mean": dev.mean,
        "sharpness": 0.5 * abs(means[0].mean - means[1].mean),
    }


def prepare_printed_lattices(folder, lattices=LATTICES, *, report=None) -> list[dict]:
    """The rows of :func:`measured_lattices` made again from the scans, fetched into ``folder``
    (some 0.7 GB and five minutes for each); ``report`` is called with each row. A row holds the
    ``densities`` in the whole cube (as built, as drawn) and those of its eight cells of the
    middle (``core``), away from the sides, where the cubes are cut; the ``build`` direction in
    the axes of the scan; the profile (``u``, ``mean_um``, ``scatter_um``, ``share``) and what
    the slope about each axis ``explained``; the ``law``; the mean deviation; the residuals of
    the placement, without and with the strain; the principal strains of the part; the
    ``sharpness`` and the side of the voxels. Lengths are in µm."""
    # a sequence of low discrepancy: a grid of points would line up with the struts
    steps = np.array([0.8191725134, 0.6710436067, 0.5497004779])
    core = CELL * (2.0 * np.modf(np.outer(np.arange(1, 2_000_001), steps))[0] - 1.0)
    rows = []
    for alloy, cell, density in lattices:
        volume, voxel = read_scan(fetch_scan(folder, alloy, cell, density))
        design = read_design(fetch_design(folder, cell, density))
        found = measure(volume, voxel, design)
        placement, profile, law = found["placement"], found["profile"], found["law"]
        inside = _grey_at(volume, voxel, placement, found["centre"], core) > found["level"]

        def micrometres(values, digits=1):
            return [round(1e3 * float(v), digits) for v in np.atleast_1d(values)]

        row = {
            "lattice": [alloy, cell, density],
            "densities": [round(v, 4) for v in found["densities"]],
            "core": [round(float(v.mean()), 4) for v in (inside, design.at(core) < 0.0)],
            "build": [round(float(v), 3) for v in placement.rotation.T @ profile.build],
            "explained": [round(v, 3) for v in profile.explained],
            "u": [round(float(v), 3) for v in profile.u],
            "mean_um": micrometres(profile.mean),
            "scatter_um": micrometres(profile.scatter),
            "share": [round(float(v), 4) for v in profile.share],
            "law": {
                name: law[name] if name == "exponent" else micrometres(law[name])[0]
                for name in ("offset", "dross", "exponent", "shift", "residual")
            },
            "deviation_um": micrometres(found["mean"])[0],
            "residuals_um": micrometres(placement.residuals),
            "strains_percent": [
                round(-100.0 * float(v), 3) for v in np.linalg.eigvalsh(placement.strain)[::-1]
            ],
            "sharpness_um": micrometres(found["sharpness"])[0],
            "voxel_um": micrometres(voxel, 2)[0],
        }
        rows.append(row)
        if report is not None:
            report(row)
    return rows


# -- what comes out ---------------------------------------------------------------------------


def _profiles(alloy: str, cells=("BCC", "Gyroid", "Octet")) -> list[SlopeProfile]:
    out = []
    for (steel, cell, _), row in measured_lattices().items():
        if steel == alloy and cell in cells:
            columns = (1e-3 * np.asarray(row[k]) for k in ("mean_um", "scatter_um"))
            out.append(SlopeProfile(np.array([0.0, 0.0, 1.0]), np.asarray(row["u"]), *columns,
                                    np.asarray(row["share"]), tuple(row["explained"])))  # fmt: skip
    return out


def steel_surface(alloy: str, cells=("BCC", "Gyroid", "Octet")) -> AsBuilt:
    """The :class:`~morphogen.lattices.asbuilt.AsBuilt` of a steel of the dataset (``"316L"``,
    ``"4340"``): the law fitted to the profiles of its lattices of ``cells`` together
    (:func:`measured_lattices`). The scans, of 30 µm voxels, tell neither the layers nor the
    particles from the mean surface: no layer, no stuck particle, a dense dross."""
    from morphogen.lattices.asbuilt import AsBuilt

    profiles = _profiles(str(alloy), cells)
    if not profiles:
        raise ValueError(f"no lattice of the dataset in {alloy!r}, {cells}")
    law = fit_law(profiles)
    return AsBuilt(layer=0.0, coverage=(0.0, 0.0, 0.0), beads=0.0, offset=law["offset"],
                   dross=law["dross"], dross_exponent=law["exponent"])  # fmt: skip


def _cells(voxel: float, cells: int) -> tuple[Grid, np.ndarray]:
    """The grid of ``cells`` cells along each axis about the middle of a design, in voxels of
    ``voxel`` rounded to divide them, and the centres of its voxels (n, 3)."""
    count = max(1, round(CELL * cells / voxel))
    side = CELL * cells
    lower = -CELL * (cells // 2) if cells > 1 else 0.0
    grid = Grid(Domain(size=(side,) * 3, origin=(lower,) * 3, periodic=True), (count,) * 3)
    axis = lower + (np.arange(count) + 0.5) * side / count
    at = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    return grid, at


def _grey_at(volume, voxel: float, placement: Placement, centre, at) -> np.ndarray:
    """The grey level of a scan at points of the frame of its design (n, 3; mm)."""
    back = (at - placement.shift) @ np.linalg.inv(placement.matrix).T + np.asarray(centre)
    grey = np.asarray(volume, dtype=np.float32)
    return ndimage.map_coordinates(grey, (back / voxel).T, order=1, mode="nearest")


def scanned_image(volume, voxel: float, placement: Placement, *, level: float, centre,
                  spacing: float, cells: int = 2) -> VoxelImage:  # fmt: skip
    """The same cells as :func:`moved_image`, of the scan: its grey level at each voxel of
    ``spacing`` (mm) of the frame of the design, solid above ``level``. ``placement``, ``level``
    and ``centre`` are those of :func:`measure` (whose placement holds the translation
    ``shift`` of its law, along the build direction). The image is solved as if periodic: its
    opposite sides meet as well as the cells of a print repeat."""
    grid, at = _cells(spacing, cells)
    grey = _grey_at(volume, voxel, placement, centre, at)
    return VoxelImage.from_grid((grey > level).astype(np.uint8).reshape(grid.shape), grid)


def moved_image(design: Design, surface: AsBuilt | None, voxel: float, *, cells: int = 1,
                level_set: bool = False) -> VoxelImage:  # fmt: skip
    """``cells`` cells (5 mm) along each axis about a corner of the middle of the ``design``,
    periodic, in voxels of ``voxel`` (mm, rounded to divide the cell), its surface moved along
    its normal by the offset and the dross of ``surface`` (None: as drawn): solid where the
    distance is below ``T(-n · b)``."""
    grid, at = _cells(voxel, cells)
    distance = design.at(at)
    if surface is not None:
        near = np.abs(distance) < abs(surface.offset) + surface.dross + design.spacing
        u = -design.normals(at[near]) @ surface.direction
        distance[near] -= surface.offset + surface.dross_at(u)
    distance = distance.reshape(grid.shape)
    if level_set:
        return VoxelImage.from_grid(distance.astype(np.float32), grid, name="level_set")
    return VoxelImage.from_grid((distance < 0.0).astype(np.uint8), grid)
