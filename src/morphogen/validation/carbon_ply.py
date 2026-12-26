"""A carbon-fibre ply from its resin and its fibres, whose sections are beans: the ply of a public
programme on the vehicles' composites, seen in the microscope, computed and tested.

**The data.** NIST's Materials Data Repository holds the tests of a unidirectional ply of A42
fibres in an epoxy resin: its resin (hdl:11256/962), the ply at a nominal fibre fraction of one
half (hdl:11256/963 and, for the shear, 11256/664) and micrographs of its section
(hdl:11256/438). None states a licence: :func:`fetch` downloads the micrograph where it is needed,
and nothing of the records is in morphoGen but the few measured constants of :data:`PLY`. Gao et
al. (2020) give the elastic constants of the fibre and of the resin of this ply
(:data:`FIBRE`, :data:`RESIN`) and compute it with round fibres of 7 um, noting that the
sections are bean-shaped and that this does not matter.

**The sections.** :func:`sections` counts the fibres of the micrograph and measures the two
numbers of the kidney (:mod:`morphogen.models.kidney_fibers`) that has the second and third
moments of each. The fibres are 2 to 3 um thick for pixels of 0.3 um, and their edge is dark: the
area above a threshold is not that of the fibre. The count does not depend on it, and gives the
fibre fraction with the area of a filament, :data:`FILAMENT`, from the weight of the tow; the
aspect ratio is corrected as if the outline lost had an even width.

**The ply.** :func:`ply` packs kidneys (:class:`~morphogen.models.kidney_fibers.KidneyFibers`) at
a fraction and computes the constants of the ply on voxels; :func:`round_fibres` gives those of
the composite cylinders. Nothing is fitted.

Gao, J., Shakoor, M., Domel, G., Merzkirch, M., Zhou, G., Zeng, D., Su, X., Liu, W. K. (2020).
Predictive multiscale modeling for Unidirectional Carbon Fiber Reinforced Polymers. *Compos. Sci.
Technol.* 186, 107922.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

#: The micrograph: its address, its size in bytes and its SHA-256 sum
RECORD = ("https://materialsdata.nist.gov/pid/rest/local/cdcs/DowUDPlaque-T25-700x-1-Thickness.tif",
          5885205, "862996e068122987586c58ad05496aa66cf93a12ff115eea777ce964254f527a")  # fmt: skip
#: Its pixel (um): the bar of 297.0 um spans 993 of them; the rows above the bar
PIXEL, ROWS = 297.0 / 993.0, 1085
#: The section of a filament (um2): 1600 g/km for 24 000 filaments of 1.78 g/cm3
FILAMENT = 1600.0 / 24000 / 1.78 * 1000.0
#: The fibre (GPa), transversely isotropic: Table 1 of Gao et al. (2020)
FIBRE = {"axial": 245.0, "transverse": 19.8, "shear": 29.2, "poisson_axial": 0.28,
         "poisson_transverse": 0.32}  # fmt: skip
#: The resin: Young's modulus (GPa) and Poisson's ratio, Table 2 of Gao et al. (2020)
RESIN = (3.803, 0.39)
#: The ply measured (GPa): the mean, the least and the largest value of the batch of August 2015,
#: that of the micrograph (hdl:11256/963: 3 specimens pulled along the fibres, 4 across; a second
#: batch, of 2016, gives 138.2 along them); for the shear the mean and a standard deviation on
#: either side (hdl:11256/664)
PLY = {"young_axial": (125.2, 122.7, 129.6), "young_transverse": (8.89, 8.76, 9.10),
       "shear_axial": (4.82, 4.58, 5.06), "poisson_axial": (0.327, 0.32, 0.33)}  # fmt: skip
#: The shear modulus of the resin measured directly (GPa; that of :data:`RESIN` is 1.37), the
#: mean and the standard deviation: by the torsion of four thin tubes (hdl:11256/962), and as an
#: earlier summary of the programme gives it (hdl:11256/664)
RESIN_SHEAR = {"torsion": (1.46, 0.08), "summary": (1.59, 0.114)}


def fetch(directory, *, timeout: float = 120.0) -> Path:
    """The micrograph in ``directory``, downloaded unless it is there already, checked against its
    size and sum."""
    from morphogen.validation.fibre_scans import _fetch

    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    url, size, digest = RECORD
    return _fetch(url, folder / url.rsplit("/", 1)[1], size, digest, "sha256", timeout)


def micrograph(path) -> np.ndarray:
    """The grey levels of the micrograph, above its scale bar."""
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=float)[:ROWS]


def _moments(points) -> tuple[float, float]:
    """The ratio of the principal second moments of a set of pixels (rows, one apart) and the size
    of their third moment ``<along^2 across>`` over the power 3/2 of their area: both free of
    scale."""
    p = points - points.mean(axis=0)
    values, axes = np.linalg.eigh(p.T @ p / len(p))
    across, along = (p @ axes).T
    return float(values[0] / values[1]), abs(float((along**2 * across).mean())) / len(p) ** 1.5


def _table() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The kidneys (aspect ratio, bend) and their two moments."""
    from morphogen.kernels.shapes import evaluate_arc
    from morphogen.models.kidney_fibers import kidney

    shapes, found = [], []
    axis = np.linspace(-2.6, 2.6, 261)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    grid = np.column_stack([x.ravel(), y.ravel()])
    for aspect in np.arange(1.2, 4.01, 0.1):
        for bend in np.arange(0.0, min(180.0, math.degrees(2.0 * (aspect - 1.0))) + 1e-9, 5.0):
            s = kidney(1.0, aspect, bend)
            row = np.array([-s["centre"], 0.0, s["curvature"], 0.0, s["half_angle"]])
            inside = evaluate_arc(grid, row) < s["thickness"]
            shapes.append((aspect, bend))
            found.append(_moments(grid[inside] / 0.02))
    return np.array(shapes), np.array(found)[:, 0], np.array(found)[:, 1]


def sections(grey, pixel: float = PIXEL, *, threshold: float = 100.0, smallest: float = 3.5,
             largest: float = 42.0, filament: float = FILAMENT) -> dict:  # fmt: skip
    """The fibres of a micrograph ``grey``, of pixels of ``pixel`` um: the parts above ``threshold``
    of more than ``smallest`` um2, holes filled. Their number, ``count``, that per um2,
    ``density``, and the ``fraction`` it gives with the area of a ``filament``; of the larger half
    of those that touch no side and are no larger than ``largest`` (the others: fibres joined, or
    out of focus), the median ``area`` (um2), the kidney (``bright_aspect_ratio``, ``bend``) of
    their median moments, and its ``aspect_ratio`` once widened evenly to the area of a
    filament."""
    from scipy import ndimage

    solid = ndimage.binary_fill_holes(np.asarray(grey) > threshold)
    labels, _ = ndimage.label(solid)
    area, ratio, skew, count = [], [], [], 0
    for k, box in enumerate(ndimage.find_objects(labels), 1):
        points = np.argwhere(labels[box] == k).astype(float)
        a = len(points) * pixel**2
        if a < smallest:
            continue
        count += 1
        inner = all(s.start > 0 and s.stop < n for s, n in zip(box, solid.shape, strict=True))
        if inner and a <= largest:
            area.append(a)
            r, q = _moments(points)
            ratio.append(r)
            skew.append(q)
    density = count / (solid.size * pixel**2)
    big = np.asarray(area) >= np.median(area)
    r, q = np.median(np.asarray(ratio)[big]), np.median(np.asarray(skew)[big])
    shapes, ratios, skews = _table()
    best = int((((ratios - r) / np.ptp(ratios)) ** 2 + ((skews - q) / np.ptp(skews)) ** 2).argmin())
    aspect, bend = shapes[best]
    bright = float(np.median(np.asarray(area)[big]))
    return {"count": count, "density": density, "fraction": density * filament, "area": bright,
            "bright_aspect_ratio": float(aspect), "bend": float(bend),
            "aspect_ratio": widened(float(aspect), bright, filament)}  # fmt: skip


def widened(aspect_ratio: float, area: float, to: float) -> float:
    """The aspect ratio of a kidney of ``area`` thickened evenly up to the area ``to``: its arc
    keeps its length ``l``, and ``2 t l + pi t^2 = to`` gives its half thickness."""
    q = 2.0 * (aspect_ratio - 1.0)
    length = q * math.sqrt(area / (2.0 * q + math.pi))
    t = (math.sqrt(length**2 + math.pi * to) - length) / math.pi
    return 1.0 + length / (2.0 * t)


def fibre():
    """The fibre, its axis along 3."""
    from morphogen.homogenization import Material

    f = FIBRE
    s = np.zeros((6, 6))
    s[0, 0] = s[1, 1] = 1.0 / f["transverse"]
    s[2, 2] = 1.0 / f["axial"]
    s[0, 1] = s[1, 0] = -f["poisson_transverse"] / f["transverse"]
    s[0, 2] = s[1, 2] = s[2, 0] = s[2, 1] = -f["poisson_axial"] / f["axial"]
    s[3, 3] = s[4, 4] = 1.0 / f["shear"]
    s[5, 5] = 2.0 * (1.0 + f["poisson_transverse"]) / f["transverse"]
    c = np.linalg.inv(s)
    return Material.hexagonal(c[0, 0], c[0, 1], c[0, 2], c[2, 2], c[3, 3])


def round_fibres(fraction: float, resin=RESIN) -> dict[str, float]:
    """The constants (GPa) of the ply of round fibres, by the composite cylinders."""
    from morphogen.homogenization import Material
    from morphogen.homogenization.unidirectional import composite_cylinders

    return composite_cylinders(fibre(), Material(*resin), fraction).constants()


def ply(fraction: float, aspect_ratio: float, bend: float, *, seed=0, fibres: int = 80,
        pixels: int = 400, resin=RESIN, tol: float = 1e-5) -> dict[str, float]:  # fmt: skip
    """The constants (GPa) of the ply whose sections are kidneys of ``aspect_ratio`` and ``bend``,
    from about ``fibres`` of them packed at ``fraction`` in a periodic square of ``pixels`` on
    each side: the stiffness computed on the voxels, averaged about the axis of the fibres."""
    from morphogen.domain import Domain
    from morphogen.homogenization import FFTElasticProblem, Loading, Material
    from morphogen.homogenization.elements import tensor_to_voigt
    from morphogen.homogenization.polycrystal import transversely_isotropic
    from morphogen.models.kidney_fibers import KidneyFibers

    side = math.sqrt(fibres * math.pi / fraction)
    model = KidneyFibers(radius=1.0, volume_fraction=fraction, aspect_ratio=aspect_ratio, bend=bend)
    micro = model.generate(Domain((side, side, side / pixels), periodic=True), seed=seed)
    image = micro.voxelize((pixels, pixels, 1))
    problem = FFTElasticProblem(image, {0: Material(*resin), 1: fibre()}, tol=tol)
    c = np.empty((6, 6))
    for k in range(6):
        strain = np.zeros(6)
        strain[k] = 1.0
        stress = np.asarray(problem.solve(Loading("strain", tuple(strain))).stress)
        c[:, k] = tensor_to_voigt(0.5 * (stress + stress.T), strain=False)
    c = transversely_isotropic(0.5 * (c + c.T))
    s = np.linalg.inv(c)
    return {"fraction": float(image.data.mean()), "young_axial": float(1.0 / s[2, 2]),
            "young_transverse": float(1.0 / s[0, 0]), "shear_axial": float(c[3, 3]),
            "shear_transverse": float(c[5, 5]),
            "poisson_axial": float(-s[0, 2] / s[2, 2])}  # fmt: skip


__all__ = [
    "FIBRE",
    "FILAMENT",
    "PIXEL",
    "PLY",
    "RECORD",
    "RESIN",
    "RESIN_SHEAR",
    "fetch",
    "fibre",
    "micrograph",
    "ply",
    "round_fibres",
    "sections",
    "widened",
]
