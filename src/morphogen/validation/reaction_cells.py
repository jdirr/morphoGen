"""Cells grown by reaction and diffusion: 120,000 plane cells of a public database, their
stiffness computed again, and cells grown again from their parameters.

**The data.** Deng et al. (2026) grew plane periodic cells of 200 x 200 pixels by reaction and
diffusion and computed the effective elasticity of each. The record on Zenodo (20658912, CC BY
4.0, 309 MB) holds the cells (1: material, 0: void), the four parameters of each (``Da``,
``Db``, ``f`` and ``k``) and its moduli and Poisson's ratios over those of the material:
:func:`fetch` reads the database out of its archive, :func:`read` some of its cells. The paper
gives the system of equations, the ranges of the parameters and a finite element code on a regular
grid; neither the threshold that makes a cell of a concentration, nor the initial state, nor the
elements. What follows on those was found in the data (:mod:`morphogen` theory notes, §407).

**What the numbers mean.** The cells that are all material (31 % of them) have a Young's modulus
of 1 and a Poisson's ratio of 0.35 (:data:`POISSON`): plane stress. Their shear modulus is 133/135
instead of 1: that of the material was taken with a Poisson's ratio of 0.33. In 40 % of these cells,
and in a fifth of those stiffer than 0.15 along both axes, the shear modulus is divided by the
material's Young's modulus instead (:func:`by_young`). :func:`shear` puts both right. ``x`` runs
along the columns of a cell and ``y`` along its rows, as in an image.

**The stiffness** (:func:`stiffness`): the FFT solver on each pixel divided ``refine`` times, in
plane stress by the plane strain of an equivalent material. The corners of the pixels hold
singular stresses, so that the stiffness converges as the size of the elements to the power
:data:`CORNER`: :func:`converged` extrapolates two refinements. :func:`as_published` computes the
moduli with the elements of the authors and as they define them, and finds the published ones to
a millionth: their shear moduli are 2.4 % above the converged ones, the error of their mesh.

**The growth** (:func:`grow`): the parameters are those of Gray and Scott's system (``Da`` and
``Db`` the diffusion of the two species, ``f`` the feed, ``k`` the kill) on the pixels, with a unit
time step, and the material is where the second species exceeds :data:`THRESHOLD`, a value found on
the densities of 21 sets of parameters. A few sets close to the limits of the patterns grow or
die with their initial state, which is not published.

Deng, H., Zhao, Q., Liu, T., Zhang, Z., Zhu, Z., Zhou, Y., Peng, H.-X., Yang, W., Gao, H., Zhou, H.
(2026). Beyond unit cells: programmable morphogenetic design of irregular architected materials.
*Proc. Natl. Acad. Sci. U.S.A.* 123(27), e2606412123.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

#: The archive of the record: its address, its size in bytes and its SHA-256 sum
RECORD = {
    "cells": ("https://zenodo.org/records/20658912/files/"
              "ReactionDiffusionArchitectedMaterials_Database_120000.zip", 308532153,
              "2b69ee343526689e76c68f7220642db48bf860aec20da5435b932baafd7c46bf"),
}  # fmt: skip
#: The database in the archive, and its SHA-256 sum
DATABASE = ("data/reaction_diffusion_architected_materials_database.h5",
            "4fa3248605dc22aaaae0c53daa24308400a10f51f824cf0cf98a736da71e5d7f")  # fmt: skip
#: The columns of the parameters of the database
PARAMETERS = ("Da", "Db", "f", "k")
#: The columns of the properties of the database
PROPERTIES = ("Ex", "Ey", "Gxy", "E", "nu_xy", "nu_yx", "nu")
#: Poisson's ratio of the material, and that of the shear modulus which divides ``Gxy``
POISSON, SHEAR_POISSON = 0.35, 0.33
#: The second species above which a pixel is material
THRESHOLD = 0.23
#: The order of convergence of the stiffness with the size of the elements: twice the exponent
#: of the displacements at a corner of 270 degrees of material, free on its sides (Williams 1952)
CORNER = 2 * 0.5444837
#: The stiffness of the authors' elements against the mode that their single point does not feel,
#: over the shear modulus: the default of their code
HOURGLASS = 0.005
#: The stiffness of the voids of the authors over that of the material, read on the emptiest cells
FILLER = 1e-8


def fetch(directory, *, timeout: float = 900.0) -> Path:
    """The database of the record in ``directory``: its archive (309 MB) downloaded unless it is
    there, the database read out of it, both checked against their SHA-256 sums."""
    from morphogen.validation._records import fetch_files, sha256

    folder = Path(directory)
    path = folder / Path(DATABASE[0]).name
    if path.is_file() and sha256(path) == DATABASE[1]:
        return path
    archive = fetch_files(RECORD, "cells", folder, timeout=timeout, largest=4e8)["cells"]
    part = path.with_name(f".{path.name}.part")
    with zipfile.ZipFile(archive) as members, members.open(DATABASE[0]) as inside:
        with open(part, "wb") as out:
            for block in iter(lambda: inside.read(1 << 22), b""):
                out.write(block)
    if sha256(part) != DATABASE[1]:
        part.unlink()
        raise OSError(f"{path.name}: its SHA-256 sum is not that of the record")
    part.replace(path)
    return path


def read(path, rows=None) -> dict[str, np.ndarray]:
    """The ``parameters`` (:data:`PARAMETERS`) and ``properties`` (:data:`PROPERTIES`) of the
    cells of the database, and with ``rows`` those of these cells alone with their ``cells``
    (n x 200 x 200)."""
    try:
        import h5py
    except ImportError as error:
        raise ImportError("the database needs h5py (python -m pip install h5py)") from error
    with h5py.File(path, "r") as file:
        out = {"parameters": file["parameters"][:], "properties": file["effective_properties"][:]}
        if rows is not None:
            rows = np.atleast_1d(np.asarray(rows, dtype=int))
            out = {name: table[rows] for name, table in out.items()}
            out["cells"] = np.stack([file["matrices"][int(i)] for i in rows])
    return out


def by_young(properties) -> np.ndarray:
    """Which cells (rows of the properties) have a shear modulus divided by the Young's modulus of
    the material: those whose modulus is less than 0.55 times that of an isotropic solid of the
    same Young's moduli and Poisson's ratio. Asked of the cells stiffer than 0.15 along both axes,
    where this ratio lies between 0.25 and 0.4 or above 0.55 and never between; False elsewhere,
    where it cannot be told."""
    p = np.atleast_2d(np.asarray(properties, dtype=float))
    young = np.sqrt(np.abs(p[:, 0] * p[:, 1]))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = p[:, 2] * (1 + p[:, 6]) / ((1 + SHEAR_POISSON) * young)
    return (np.minimum(p[:, 0], p[:, 1]) > 0.15) & (ratio < 0.55)


def shear(properties) -> np.ndarray:
    """The shear moduli of the database over that of the material, whose Poisson's ratio is
    :data:`POISSON`: the published ones times 135/133, and times 2.66 more for the cells of
    :func:`by_young`."""
    p = np.atleast_2d(np.asarray(properties, dtype=float))
    scale = np.where(by_young(p), 2 * (1 + SHEAR_POISSON), 1.0)
    return p[:, 2] * scale * (1 + POISSON) / (1 + SHEAR_POISSON)


def stiffness(cell, refine: int = 2, *, tol: float = 1e-5, maxiter: int = 5000) -> dict[str, float]:
    """The moduli ``Ex``, ``Ey`` and ``Gxy`` of a cell over those of the material and its ratios
    ``nu_xy`` and ``nu_yx`` in plane stress, by the FFT solver, each pixel divided into ``refine``
    x ``refine`` elements. A cell that does not hold along an axis is not computed: use
    :func:`spans` first."""
    from morphogen.homogenization import Material
    from morphogen.homogenization.core import Loading
    from morphogen.homogenization.fft import FFTElasticProblem
    from morphogen.image import VoxelImage

    # plane stress is the plane strain of the material of these constants
    nu = POISSON
    material = Material(young=(1 + 2 * nu) / (1 + nu) ** 2, poisson=nu / (1 + nu))
    cell = np.asarray(cell, dtype=np.uint8)
    fine = np.repeat(np.repeat(cell, refine, axis=0), refine, axis=1)
    materials = {1: material, 0: Material(void=True)}
    if fine.all():
        materials = {1: material}
    problem = FFTElasticProblem(VoxelImage(fine[:, :, None], periodic=True), materials, tol=tol,
                                maxiter=maxiter)  # fmt: skip
    law = np.zeros((3, 3))
    for column, (i, j) in enumerate(((0, 0), (1, 1), (0, 1))):
        strain = np.zeros((3, 3))
        strain[i, j] = strain[j, i] = 1.0 if i == j else 0.5
        stress = problem.solve(Loading.strain(strain)).stress
        law[:, column] = stress[0, 0], stress[1, 1], stress[0, 1]
    s = np.linalg.inv(law)  # rows then columns: y is the first axis of the array, x the second
    return {"Ex": float(1 / s[1, 1]), "Ey": float(1 / s[0, 0]),
            "Gxy": float(2 * (1 + nu) / s[2, 2]), "nu_xy": float(-s[0, 1] / s[1, 1]),
            "nu_yx": float(-s[0, 1] / s[0, 0])}  # fmt: skip


def _published_law(cell, refine: int = 2) -> np.ndarray:
    """The stiffness (3 x 3) of a cell in plane stress for the strains along x, along y and in
    shear, with the elements of the authors (:func:`as_published`), by a direct solver."""
    from scipy import sparse
    from scipy.sparse.linalg import splu

    nu = POISSON
    elastic = np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]) / (1 - nu**2)
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    slopes = corners - 0.5  # of the shape functions at the centre of a square of unit side
    b = np.zeros((3, 8))
    b[0, 0::2], b[1, 1::2] = slopes.T
    b[2, 0::2], b[2, 1::2] = slopes[:, 1], slopes[:, 0]
    element = b.T @ elastic @ b
    mode = np.array([1.0, -1.0, 1.0, -1.0]) / 4  # that the centre does not feel
    resisting = HOURGLASS * elastic[2, 2] * (slopes**2).sum() * np.outer(mode, mode)
    for axis in (0, 1):
        element[axis::2, axis::2] += resisting

    fine = np.repeat(np.repeat(np.asarray(cell) > 0, refine, axis=0), refine, axis=1)
    weights = np.where(fine.ravel(), 1.0, FILLER)
    n, m = fine.shape
    row, column = np.indices((n, m)).reshape(2, -1)
    nodes = np.stack([(row + y) % n * m + (column + x) % m for x, y in corners], axis=1)
    dofs = np.stack([2 * nodes, 2 * nodes + 1], axis=2).reshape(-1, 8)
    size = 2 * n * m
    matrix = sparse.coo_matrix(
        ((weights[:, None, None] * element).ravel(),
         (np.repeat(dofs, 8, axis=1).ravel(), np.tile(dofs, (1, 8)).ravel())),
        shape=(size, size)).tocsc()  # fmt: skip
    uniform = np.zeros((8, 3))  # the displacements of the corners in the three unit strains
    uniform[0::2, 0], uniform[1::2, 1] = corners.T
    uniform[0::2, 2], uniform[1::2, 2] = corners[:, 1] / 2, corners[:, 0] / 2
    forces = -element @ uniform
    loads = np.stack([np.bincount(dofs.ravel(), np.outer(weights, f).ravel(), size)
                      for f in forces.T], axis=1)  # fmt: skip
    moved = np.zeros((size, 3))
    solver = splu(matrix[2:, 2:], permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                  options={"SymmetricMode": True})  # fmt: skip
    moved[2:] = solver.solve(loads[2:])  # one node held
    total = moved[dofs] + uniform
    return np.einsum("e,eik,ij,ejl->kl", weights, total, element, total, optimize=True) / (n * m)


def as_published(cell, refine: int = 2) -> dict[str, float]:
    """The moduli of a cell as the authors computed them, over those of the material: ``Ex``,
    ``Ey`` and ``Gxy`` are the published ones (:func:`shear`) to a millionth.

    Their paper gives a finite element code, a regular grid and a compliant phase in the voids.
    The rest was found on the cells of the database: each pixel is divided in 2 x 2 elements of
    four nodes integrated at one point, with the stiffness :data:`HOURGLASS` that the code gives by
    default to the mode which that point does not feel; the voids have :data:`FILLER` times the
    stiffness of the material; and the Young's moduli are those of a cell that cannot shear.
    ``nu_xy`` and ``nu_yx`` are the ratios of the same cell; those of the database are not (theory
    notes, §407). A cell of 200 x 200 pixels takes about ten seconds and 1 GB."""
    law = _published_law(cell, refine)
    s = np.linalg.inv(law[:2, :2])  # no shear strain
    return {"Ex": float(1 / s[0, 0]), "Ey": float(1 / s[1, 1]),
            "Gxy": float(2 * (1 + POISSON) / np.linalg.inv(law)[2, 2]),
            "nu_xy": float(-s[0, 1] / s[0, 0]), "nu_yx": float(-s[0, 1] / s[1, 1])}  # fmt: skip


def converged(cell, refine: int = 2, **options) -> dict[str, float]:
    """The stiffness of a cell extrapolated from ``refine`` and twice as many elements along the
    side of a pixel, with the order :data:`CORNER` of the corners of the pixels."""
    coarse = stiffness(cell, refine, **options)
    fine = stiffness(cell, 2 * refine, **options)
    return {name: fine[name] + (fine[name] - coarse[name]) / (2**CORNER - 1) for name in fine}


def spans(cell) -> tuple[bool, bool]:
    """Whether the material of a periodic cell holds along ``x`` and along ``y``: whether one of
    its pieces, pixels joined by their sides, meets its own image one period further."""
    from scipy import ndimage

    cell = np.asarray(cell, dtype=bool)
    out = []
    for axis in (1, 0):
        wide = np.concatenate([cell] * 3, axis=axis)
        wide = np.concatenate([wide] * 3, axis=1 - axis)
        labels, _ = ndimage.label(wide)
        n = cell.shape[axis]
        first = np.take(labels, range(n), axis=axis)
        last = np.take(labels, range(2 * n, 3 * n), axis=axis)
        out.append(bool(((first == last) & (first > 0)).any()))
    return out[0], out[1]


def grow(parameters, seed: int = 0, *, steps: int = 10000, side: int = 200,
         threshold: float = THRESHOLD) -> np.ndarray:  # fmt: skip
    """A cell of ``side`` x ``side`` pixels grown from ``parameters`` (:data:`PARAMETERS`) by
    :func:`morphogen.automata.reaction.gray_scott`: 1 where the second species exceeds
    ``threshold`` after ``steps`` steps from random seeds."""
    from morphogen.automata.reaction import gray_scott

    first, second, feed, kill = (float(value) for value in parameters)
    _, v = gray_scott((side, side, 1), np.random.default_rng(seed), feed=feed, kill=kill,
                      du=first, dv=second, steps=steps)  # fmt: skip
    return (v[:, :, 0] > threshold).astype(np.uint8)


def wavelength(cell) -> float:
    """The mean wavelength (pixels) of a pattern: the inverse of the mean frequency of its power
    spectrum (nan for a cell of one phase)."""
    cell = np.asarray(cell, dtype=float)
    power = np.abs(np.fft.fft2(cell - cell.mean())) ** 2
    if power.sum() < 1e-9:
        return float("nan")
    frequency = np.hypot(*np.meshgrid(*(np.fft.fftfreq(n) for n in cell.shape), indexing="ij"))
    return float(power.sum() / (power * frequency).sum())


def repeated(parameters, least: int = 8) -> list[np.ndarray]:
    """The rows of the database that share their four parameters, for each set of parameters with
    at least ``least`` cells: the scatter that the seeds alone give."""
    _, owner, count = np.unique(np.asarray(parameters), axis=0, return_inverse=True,
                                return_counts=True)  # fmt: skip
    order = np.argsort(owner.ravel(), kind="stable")
    groups = np.split(order, np.cumsum(count)[:-1])
    return [np.sort(group) for group in groups if len(group) >= least]


__all__ = [
    "CORNER",
    "DATABASE",
    "PARAMETERS",
    "POISSON",
    "PROPERTIES",
    "RECORD",
    "SHEAR_POISSON",
    "THRESHOLD",
    "by_young",
    "converged",
    "fetch",
    "grow",
    "read",
    "repeated",
    "shear",
    "spans",
    "stiffness",
    "wavelength",
]
