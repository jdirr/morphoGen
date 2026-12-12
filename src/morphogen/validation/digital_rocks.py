"""The digital rock physics benchmark of Andrä et al. (2013): the images, the sphere pack and
the properties that eight codes computed on them.

Andrä, Combaret, Dvorkin, Glatt, Han, Kabel, Keehm, Krzikalla, Lee, Madonna, Marsh, Mukerji,
Saenger, Sain, Saxena, Ricker, Wiegmann and Zhan computed the elastic moduli, the
permeability and the formation factor of segmented micro-tomographies of rocks (a
Fontainebleau sandstone, a Berea sandstone, a Grosmont carbonate) and of a periodic pack of
621 spheres, each with several codes (Fourier and Lippmann–Schwinger, finite elements, finite
differences, lattice Boltzmann, explicit-jump Stokes and diffusion). Their images and results
are public, without a licence: they are fetched at run time, never shipped
(:func:`fetch_digital_rocks`, checked against their MD5 sums), from the supplements of the
paper (``github.com/fkrzikalla/drp-benchmarks``):

* ``fontainebleau``: a Fontainebleau sandstone segmented by ExxonMobil, 288 x 288 x 300
  voxels of 7.5 µm, 0 the pores and 1 the quartz, a porosity of 0.147
  (:func:`fontainebleau`);
* ``sphere_pack``: the centres of 621 grains of radius 3.5 (lengths in 10^-4 m: 350 µm,
  the paper's 100 voxels of 7 µm a diameter) packed by granular dynamics in a periodic box
  of 55.19 x 55.40 x 55.54, which overlap at their contacts (6.225 per grain): a porosity
  of 0.343 (:func:`sphere_pack`, the exact structure, voxelized at any resolution).

:data:`REFERENCES` holds the properties of the paper's summary table (Part II, Table 2):
for each sample and property, the value of each code, their mid-range and half-range (the
paper's measure of their spread); :data:`LABORATORY` what Part I quotes beside them. The
grains are quartz, ``K = 37`` and ``G = 44`` GPa, the pores empty (or filled with a fluid
of unit conductivity for the formation factor, the conductivity of the fluid over that of
the saturated rock).
"""

from __future__ import annotations

import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

#: The files of the supplement, their paths in the repository and MD5 sums
RAW_FILES = {
    "fontainebleau": ("images/fontainebleau/segmented-exxon.raw.gz",
                      "987ae59393d0809d5d590d1faf4e7936"),
    "sphere_centres": ("images/spherepack/final_loc_cn1.dat", "30aa78e0fd810b9f6d4169c2eac1e087"),
    "sphere_box": ("images/spherepack/Box_DIM.dat", "b2c0b6838ba60ad0bc24629e641062cb"),
}  # fmt: skip
RAW_URL = "https://raw.githubusercontent.com/fkrzikalla/drp-benchmarks/master/{}"
#: The Fontainebleau image: voxels along x, y, z and their edge (m)
FONTAINEBLEAU_SHAPE = (288, 288, 300)
FONTAINEBLEAU_VOXEL = 7.5e-6
#: The grains of the sphere pack: their radius (10^-4 m)
SPHERE_RADIUS = 3.5
#: The moduli of quartz (GPa): bulk, shear
QUARTZ = (37.0, 44.0)
#: What Part I quotes beside the images: the Fontainebleau sandstone measured in the
#: laboratory (porosity, permeability in mD, formation factor after Fredrich et al. 1993),
#: and the moduli of the sphere pack from its granular dynamics (GPa, Hertz-Mindlin
#: contacts at 10 MPa: not those of its image, whose grains overlap at their contacts)
LABORATORY = {
    "fontainebleau": {"porosity": 0.152, "permeability": 1100.0, "formation_factor": 32.0},
    "sphere_pack": {"bulk_modulus": 1.15, "shear_modulus": 1.25, "coordination": 6.225},
}

#: The results of the paper (Part II, Table 2: the codes, their mid-range ``M`` and
#: half-range over the mid-range ``spread``); moduli in GPa, permeability in mD. The
#: methods: Lippmann-Schwinger (L-S), finite elements (FEM-C, FEM-F), the propagation of
#: pulses by finite differences (FDM-dyn), explicit jumps (EJ), lattice Boltzmann (LBM)
#: and finite differences (FDM)
REFERENCES = {
    "fontainebleau": {
        "porosity": 0.147,
        "bulk_modulus": {"codes": {"L-S": 22.6, "FEM-C": 24.1, "FEM-F": 24.3,
                                   "FDM-dyn": 23.6}, "M": 23.4, "spread": 0.036},
        "shear_modulus": {"codes": {"L-S": 29.1, "FEM-C": 26.6, "FEM-F": 26.6,
                                    "FDM-dyn": 23.5}, "M": 26.3, "spread": 0.107},
        "permeability": {"codes": {"EJ Stokes": 1914.0, "LBM": 1503.0}, "M": 1708.0,
                         "spread": 0.120},
        "formation_factor": {"codes": {"EJ diffusion": 41.6, "FEM-C": 29.4, "FEM-F": 29.6},
                             "M": 35.5, "spread": 0.171},
    },
    "sphere_pack": {
        "porosity": 0.343,
        "bulk_modulus": {"codes": {"L-S": 5.0, "FEM-C": 3.8, "FEM-F": 3.5}, "M": 4.2,
                         "spread": 0.179},
        "shear_modulus": {"codes": {"L-S": 5.1, "FEM-C": 4.0, "FEM-F": 3.7}, "M": 4.4,
                          "spread": 0.156},
        "permeability": {"codes": {"EJ Stokes": 270220.0, "LBM": 221587.0}, "M": 245903.0,
                         "spread": 0.099},
        "formation_factor": {"codes": {"EJ diffusion": 4.6, "FEM-C": 4.8, "FEM-F": 4.3,
                                       "FDM": 4.7}, "M": 4.5, "spread": 0.048},
    },
}  # fmt: skip


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def fetch_digital_rocks(directory, *, timeout: float = 120.0) -> dict[str, Path]:
    """Download the files of the benchmark into ``directory`` (those already there with the
    right MD5 sum are kept), each checked against its MD5 sum; their paths by name."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, (file, md5) in RAW_FILES.items():
        path = folder / Path(file).name
        if not (path.is_file() and _md5(path) == md5):
            with urllib.request.urlopen(RAW_URL.format(file), timeout=timeout) as response:
                path.write_bytes(response.read())
            if _md5(path) != md5:
                path.unlink()
                raise OSError(f"{file}: its MD5 sum is not that of the benchmark")
        out[name] = path
    return out


def fontainebleau(path, *, voxel: float | None = None):
    """The Fontainebleau sandstone (the gzipped raw bytes of :func:`fetch_digital_rocks`):
    a :class:`~morphogen.image.VoxelImage` of phases, 1 the quartz and 0 the pores, its
    voxels of ``voxel`` (7.5e-6 m by default), not periodic."""
    from morphogen.image import VoxelImage

    raw = Path(path).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    nx, ny, nz = FONTAINEBLEAU_SHAPE
    data = np.frombuffer(raw, dtype=np.uint8)
    if data.size != nx * ny * nz:
        raise ValueError(f"{path}: {data.size} voxels, not {nx} x {ny} x {nz}")
    data = data.reshape(nz, ny, nx).transpose(2, 1, 0)
    h = FONTAINEBLEAU_VOXEL if voxel is None else float(voxel)
    return VoxelImage(np.ascontiguousarray(data), spacing=(h, h, h), periodic=False,
                      name="fontainebleau")  # fmt: skip


def read_box(path) -> tuple[float, float, float]:
    """The periodic box of the sphere pack (its reference state; 10^-4 m)."""
    for line in Path(path).read_text().splitlines():
        if line.startswith("Reference State"):
            parts = dict(item.split(":") for item in line.split(":", 1)[1].split())
            return float(parts["Lx"]), float(parts["Ly"]), float(parts["Lz"])
    raise ValueError(f"{path}: no reference state")


def read_centres(path) -> tuple[np.ndarray, np.ndarray]:
    """The centres of the grains of the sphere pack (10^-4 m) and their coordination
    numbers."""
    table = np.loadtxt(path, ndmin=2)
    if table.shape[1] < 3:
        raise ValueError(f"{path}: three coordinates per grain")
    coordination = table[:, 3].astype(int) if table.shape[1] > 3 else np.zeros(len(table), int)
    return table[:, :3].copy(), coordination


def sphere_pack(centres_path, box_path, *, radius: float = SPHERE_RADIUS):
    """The sphere pack as a microstructure of morphoGen: the union of the grains (spheres of
    ``radius`` at their centres) in its periodic box (lengths in 10^-4 m), phase 1 the
    grains: its implicit functions, voxels and meshes at any resolution."""
    import morphogen as mg
    from morphogen.models.union import PrimitiveUnion
    from morphogen.primitives import Spheres

    centres, _ = read_centres(centres_path)
    box = read_box(box_path)
    domain = mg.Domain(box, periodic=True)
    centres = np.mod(centres, np.asarray(box))
    spheres = Spheres(centres, np.full(len(centres), float(radius)))
    return PrimitiveUnion(domain, spheres)


def spread(values) -> tuple[float, float]:
    """The mid-range and the half-range over it of values (the measures of the paper)."""
    v = np.asarray(list(values), dtype=float)
    mid = 0.5 * (v.max() + v.min())
    return float(mid), float(0.5 * (v.max() - v.min()) / mid)
