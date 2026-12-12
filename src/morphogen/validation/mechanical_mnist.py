"""Mechanical MNIST (Lejeune 2020): the uniaxial extension of heterogeneous blocks made of the
digits of MNIST, computed by finite elements, against the sections of pixels of morphoGen.

Each sample is a block of 28 x 28 pixels whose Young's modulus follows the grey level ``b``
(0 to 255) of a handwritten digit, ``E = 1 + 99 b / 255``, Poisson's ratio 0.3, in plane
strain. Its bottom is fixed, its top displaced along ``y`` by ``d`` (0.001 to 14) with no
lateral displacement, and its sides are free. Lejeune solved it with a compressible
neo-Hookean law on quadratic triangles (FEniCS) and published the reaction force of the top
(per unit thickness) and the strain energy at each step, for 60 000 training and 10 000 test
samples (OpenBU, CC BY-SA 4.0). At ``d = 0.01`` (a strain of 3.6e-4) the response is linear;
:func:`uniaxial_reaction` computes it with the sections of pixels of
:mod:`morphogen.fracture.section` (bilinear elements, each pixel divided ``refine`` times
along each side), the phases of the grey levels elastic and unbreakable.

The data, under a share-alike licence, are fetched at run time and never shipped
(:func:`fetch_mechanical_mnist`, the archives checked against their MD5 sums): the bitmaps of
the digits and the reaction forces of the uniaxial extension. :func:`read_bitmaps` and
:func:`read_reactions` read them from the archives without extracting them.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

#: The archives of the benchmark: their names, identifiers at OpenBU and MD5 sums
RAW_FILES = {
    "images": ("MNIST_input_files.zip", "95061d48-ec5c-4e1d-883e-0bd1c398365a",
               "33b10a999fa110c2ac92bd36a25b6cd2"),
    "reactions": ("FEA_rxnforce_results.zip", "1dffc3e1-e767-4eaa-bf00-8fba4dceb633",
                  "f27464af7ea07ffcaabfe21812795f6c"),
}  # fmt: skip
RAW_URL = "https://open.bu.edu/server/api/core/bitstreams/{}/content"
#: The displacements of the top of the steps of the uniaxial extension (step 0 to 12)
DISPLACEMENTS = (0.0, 0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0)
#: The side of the bitmaps (pixels)
SIDE = 28


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def fetch_mechanical_mnist(directory, *, timeout: float = 300.0) -> dict[str, Path]:
    """Download the archives of the bitmaps and of the reaction forces into ``directory``
    (those already there with the right MD5 sum are kept), each checked against its MD5
    sum; their paths by name (21 MB)."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, (file, uuid, md5) in RAW_FILES.items():
        path = folder / file
        if not (path.is_file() and _md5(path) == md5):
            with urllib.request.urlopen(RAW_URL.format(uuid), timeout=timeout) as response:
                path.write_bytes(response.read())
            if _md5(path) != md5:
                path.unlink()
                raise OSError(f"{file}: its MD5 sum is not that of the benchmark")
        out[name] = path
    return out


def _member(archive, ending: str) -> bytes:
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if n.endswith(ending) and "__MACOSX" not in n]
        if not names:
            raise ValueError(f"{archive}: no member ending in {ending}")
        return z.read(names[0])


def read_bitmaps(archive, *, split: str = "test", rows: int | None = None) -> np.ndarray:
    """The bitmaps of the digits (``(n, 28, 28)``, grey levels 0 to 255, rows from the top
    of the image) of the ``split`` (``test`` or ``train``), the first ``rows``."""
    raw = _member(archive, f"mnist_img_{split}.txt")
    data = np.loadtxt(io.BytesIO(raw), max_rows=rows, ndmin=2)
    if data.shape[1] != SIDE * SIDE:
        raise ValueError(f"{archive}: {data.shape[1]} values a sample, not {SIDE * SIDE}")
    return data.reshape(-1, SIDE, SIDE)


def read_reactions(archive, *, split: str = "test", axis: str = "y",
                   rows: int | None = None) -> np.ndarray:  # fmt: skip
    """The reaction forces of the top along ``axis`` (``(n, 13)``, at the displacements of
    :data:`DISPLACEMENTS`, per unit thickness) of the ``split``, the first ``rows``."""
    raw = _member(archive, f"summary_rxn{axis}_{split}_all.txt")
    return np.loadtxt(io.BytesIO(raw), max_rows=rows, ndmin=2)


def moduli(bitmap) -> np.ndarray:
    """The Young's moduli of the pixels of a bitmap, ``1 + 99 b / 255``, on the grid of the
    section (``(x, y)``, ``y`` up)."""
    b = np.asarray(bitmap, dtype=float)
    return (1.0 + 99.0 * b / 255.0)[::-1, :].T


def uniaxial_reaction(bitmap, displacement: float = 0.01, *, refine: int = 4,
                      poisson: float = 0.3) -> float:  # fmt: skip
    """The reaction force of the top (per unit thickness) of the block of a bitmap pulled
    by ``displacement`` (see the module): a section of pixels in plane strain, each pixel
    of its grey level divided ``refine`` times along each side, its top and bottom
    driven (both components)."""
    from morphogen.fracture.bending import SectionSolid
    from morphogen.fracture.section import SectionSpecimen

    b = np.asarray(bitmap)
    grid = np.rint(b).astype(int)[::-1, :].T
    r = int(refine)
    if r < 1:
        raise ValueError("refine: at least 1")
    phases = np.kron(grid, np.ones((r, r), dtype=int))
    materials = {int(v): SectionSolid(young=1.0 + 99.0 * v / 255.0, poisson=float(poisson))
                 for v in np.unique(grid)}  # fmt: skip
    # (nothing breaks: the length of the phase field, two pixels, is moot)
    specimen = SectionSpecimen(phases, 1.0 / r, materials, length=2.0 / r,
                               drives={"top": "top", "bottom": "bottom"}, plane="strain",
                               guard=0.0)  # fmt: skip
    d = float(displacement)
    result = specimen.run({"top": lambda k, x, y: np.array([0.0, d]),
                           "bottom": lambda k, x, y: np.array([0.0, 0.0])}, 1)  # fmt: skip
    return float(np.asarray(result.forces["top"])[-1][1])
