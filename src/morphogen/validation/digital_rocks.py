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
paper's measure of their spread); :data:`LABORATORY` what Part I quotes beside them;
:data:`SPECIMEN` the measurements of the specimen of the tomogram (Coker, Torquato &
Dunsmuir 1996); :data:`ARNS` the values of Arns et al. (2001, 2002) extrapolated to the
continuum (:func:`arns`); :data:`LINDQUIST` the pore networks of four Fontainebleau
sandstones (Lindquist et al. 2000). The grains are quartz, ``K = 37`` and ``G = 44`` GPa, the pores
empty (or filled with a fluid of unit conductivity for the formation factor, the
conductivity of the fluid over that of the saturated rock).

:func:`formation_factor` and :func:`dry_moduli` compute them on a rock image by the FFT
solver of trilinear voxels with periodic conditions: the whole Fontainebleau sandstone or
its blocks (:func:`subsamples`), its faces joined across the box, the image mirrored along
the voltage (:func:`mirrored`) or a layer of brine added at its far face, as the codes of
the paper did (``examples/digital_rocks.py``). :func:`permeability` computes the permeability of a
rock image by the lattice Boltzmann solver of :mod:`morphogen.homogenization.flow`, its faces
joined, mirrored or open to layers of fluid and its voxels divided
(``examples/rock_permeability.py``).

**A plug measured in the laboratory.** Esteves Ferreira et al. (2023) scanned 18 plugs of rock at
2.25 µm, three cubes of 2500³ voxels in each, and measured the porosity and the permeability of the
plugs (Figshare+ 21375565, CDLA-Sharing 1.0). :data:`PLUG` is the Castlegate sandstone of the set
(13A): :func:`fetch_plug` gets its middle cube (291 MB) and :func:`read_plug` its first slices, its
voxels gathered in blocks.

Esteves Ferreira, M., Rodrigues Del Grande, M., Neumann Barros Ferreira, R., et al. (2023). Full
scale, microscopically resolved tomographies of sandstone and carbonate rocks augmented by
experimental porosity and permeability values. *Sci. Data* 10, 368.
"""

from __future__ import annotations

import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

#: The millidarcy, in m²
MILLIDARCY = 9.869233e-16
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
#: The specimen of the Exxon tomogram of a Fontainebleau sandstone (7.5 µm, 300 slices of a
#: core of 3 mm, a useful disc of about 420 voxels), as measured: its porosity (Yeong &
#: Torquato 1998, II), the conductivity of the rock saturated with brine over that of the
#: brine, 1/F, and its permeability (µm²), from Schwartz et al. (1994) as Coker, Torquato &
#: Dunsmuir (1996) quote them. The image of the benchmark, 288 x 288 x 300 voxels of the
#: same size, segmented by ExxonMobil, is probably a square cut from that tomogram
SPECIMEN = {"porosity": 0.1484, "conductivity": 0.0265, "permeability": 1.3}
#: The pore networks of four Fontainebleau sandstones (Lindquist, Venkatarangan, Dunsmuir &
#: Wong 2000): the images of 5.7 µm of four blocks that Arns et al. also used, not the
#: tomogram of the benchmark. The networks follow the medial axis of the pores trimmed to
#: its backbone, its vertices within the larger of their inscribed radii merged and those
#: of two channels dissolved (the coordination numbers start at 3). Per block: the
#: laboratory and image porosities, the mean coordination number, channel length (µm),
#: throat area (µm²) and radius of the throats of equal area (µm), and the mean and
#: standard deviation of the log10 of the pore volumes in mm³ (Tables 3 and 7, Figs. 6–8;
#: the paper labels that logarithm ln, its values are those of log10). morphoGen extracts
#: no such networks: these are references, not compared
LINDQUIST = {
    "porosity": (0.075, 0.13, 0.15, 0.22),
    "image_porosity": (0.0835, 0.1307, 0.1800, 0.2132),
    "coordination": (3.37, 3.49, 3.66, 3.75),
    "channel_length": (198.0, 159.0, 154.0, 131.0),
    "throat_area": (1592.0, 2001.0, 2672.0, 2237.0),
    "throat_radius": (18.4, 21.3, 24.7, 22.6),
    "log10_pore_volume": (-3.37, -3.48, -3.42, -3.56),
    "log10_pore_volume_sd": (0.54, 0.48, 0.51, 0.50),
}

#: The Castlegate plug: the archive of its middle cube (address, bytes, SHA-256), the edge of the
#: voxels (m) and their number along the cube, and as measured on the plug its porosity and its
#: permeability to air and extrapolated to a liquid by Klinkenberg's law (mD); the segmented cubes
#: hold less pores (0.172)
PLUG = {
    "file": ("https://ndownloader.figshare.com/files/38022580", 291239808,
             "1d0ad58c39b008a3d72a078bd9a3b0662104d77a5c46084add0a0ea6068b8b0e"),
    "voxel": 2.25e-6, "side": 2500,
    "porosity": 0.2739, "image_porosity": 0.1723, "permeability": 638.56, "klinkenberg": 610.16,
}  # fmt: skip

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


def fetch_plug(directory, *, timeout: float = 900.0) -> Path:
    """The archive of the :data:`PLUG` in ``directory``, checked against its SHA-256 sum."""
    from morphogen.validation._records import fetch_files

    return fetch_files({"plug": PLUG["file"]}, "plug", directory, timeout=timeout,
                       largest=4e8)["plug"]  # fmt: skip


def read_plug(path, *, slices: int = 160, block: int = 4):
    """The first ``slices`` of the :data:`PLUG` along its axis (the first axis of the image), each
    of ``block`` slices of the scan: its voxels are cubes of ``block`` voxels of the scan, pores (0)
    where more than half of these are pores, grains (1) elsewhere. The archive is read as far as
    these slices alone (160 of 4: 4 GB unpacked, about a minute)."""
    import bz2
    import tarfile

    from morphogen.image import VoxelImage

    side = PLUG["side"]
    n = side // block
    out = np.empty((int(slices), n, n), dtype=np.uint8)
    with bz2.open(path) as stream, tarfile.open(fileobj=stream, mode="r|") as archive:
        for member in archive:
            if member.isfile() and member.size == side**3:
                break
        else:
            raise ValueError(f"{path}: no cube of {side} voxels")
        inside = archive.extractfile(member)
        for k in range(len(out)):
            data = np.frombuffer(inside.read(block * side**2), dtype=np.uint8)
            if data.size != block * side**2:
                raise ValueError(f"{path}: fewer than {(k + 1) * block} slices")
            grains = data.reshape(block, side, side)[:, : n * block, : n * block] > 0
            share = grains.reshape(block, n, block, n, block).sum(axis=(0, 2, 4))
            out[k] = 2 * share >= block**3
    return VoxelImage(out, spacing=(block * PLUG["voxel"],) * 3, periodic=False,
                      name="castlegate")  # fmt: skip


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


#: The Fontainebleau sandstones of Arns et al., imaged at 5.7 µm and extrapolated to the
#: continuum (zero voxel), in their bins of porosity around the benchmark's: the
#: conductivity of the rock saturated with brine over that of the brine, 1/F, the quartz
#: insulating (Arns, Knackstedt, Pinczewski & Lindquist 2001, Fig. 2), and the bulk and
#: shear moduli of the dry rock (GPa; Arns, Knackstedt, Pinczewski & Garboczi 2002, Fig. 5),
#: read from the plots (within 0.0003 and 0.1 GPa)
ARNS = {
    "conductivity": {"porosity": (0.1265, 0.150, 0.173), "value": (0.0197, 0.0311, 0.0465)},
    "bulk_modulus": {"porosity": (0.127, 0.150, 0.173), "value": (25.8, 23.56, 21.55)},
    "shear_modulus": {"porosity": (0.127, 0.150, 0.173), "value": (28.24, 25.42, 22.97)},
}


def arns(porosity: float) -> dict[str, float]:
    """The continuum properties of Arns et al. (:data:`ARNS`) at a porosity, interpolated
    linearly between their bins (0.1265 to 0.173): the formation factor (the inverse of
    the conductivity interpolated) and the bulk and shear moduli of the dry rock (GPa)."""
    phi = float(porosity)
    out = {}
    for name, table in ARNS.items():
        lo, hi = table["porosity"][0], table["porosity"][-1]
        if not lo <= phi <= hi:
            raise ValueError(f"porosity: between {lo} and {hi}, got {phi}")
        out[name] = float(np.interp(phi, table["porosity"], table["value"]))
    return {"formation_factor": 1.0 / out["conductivity"],
            "bulk_modulus": out["bulk_modulus"], "shear_modulus": out["shear_modulus"]}  # fmt: skip


def mirrored(image, axis: int):
    """The image followed by its mirror image along ``axis`` (twice as long), periodic: its
    opposite faces along the axis meet themselves, as the finite elements of the benchmark
    (FEM-C, FEM-F) mirror the rocks along the voltage they apply (Andrä et al. 2013, Part
    II, sec. 2.3.2)."""
    from morphogen.image import VoxelImage

    data = np.asarray(image.data)
    both = np.concatenate([data, np.flip(data, axis=axis)], axis=axis)
    return VoxelImage(np.ascontiguousarray(both), spacing=tuple(image.spacing), periodic=True,
                      name=getattr(image, "name", None))  # fmt: skip


def subsamples(image, divisions: int = 2) -> list:
    """The blocks of the image, each axis cut into ``divisions`` parts (``divisions ** 3``
    blocks, the last ones taking the remainder), each a periodic
    :class:`~morphogen.image.VoxelImage` of the same voxels: the variability of the
    properties over the blocks measures the heterogeneity of the rock (Part II, sec. 3)."""
    from morphogen.image import VoxelImage

    n = int(divisions)
    if n < 1:
        raise ValueError(f"divisions: at least 1, got {divisions!r}")
    data = np.asarray(image.data)
    cuts = [np.linspace(0, s, n + 1).round().astype(int) for s in data.shape]
    if any(np.any(np.diff(c) < 1) for c in cuts):
        raise ValueError(f"divisions: {n} blocks along an axis of {min(data.shape)} voxels")
    out = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                block = data[cuts[0][i]:cuts[0][i + 1], cuts[1][j]:cuts[1][j + 1],
                             cuts[2][k]:cuts[2][k + 1]]  # fmt: skip
                out.append(VoxelImage(np.ascontiguousarray(block), spacing=tuple(image.spacing),
                                      periodic=True))  # fmt: skip
    return out


#: The treatments of the faces of a rock image along the voltage (:func:`formation_factor`) or the
#: flow (:func:`permeability`)
BOUNDARIES = ("periodic", "mirrored", "layer")


def formation_factor(
    image,
    *,
    pores: int = 0,
    boundary: str = "mirrored",
    axes=(0, 1, 2),
    tol: float = 1e-6,
    maxiter: int | None = None,
    device: str = "cpu",
):
    """The formation factor ``F = σ_fluid / σ_eff`` of a rock image: its pores (phase
    ``pores``) of unit conductivity, its grains insulating (void), solved by the FFT solver
    of trilinear voxels with periodic conditions (:mod:`morphogen.homogenization.fft`; the
    conjugate gradients converge in about 150 iterations on the whole Fontainebleau
    sandstone, insulating grains included).

    Along each axis of ``axes``, the faces of the image normal to the voltage are treated as
    the codes of the benchmark treated them (Andrä et al. 2013, Part II, sec. 4):

    * ``"periodic"``: as they are, joined across the box (its explicit jumps and finite
      differences): a pore that meets a face continues into whatever the opposite face
      holds;
    * ``"mirrored"``: the image followed by its mirror image along the voltage
      (:func:`mirrored`; its finite elements FEM-F);
    * ``"layer"``: a layer of brine one voxel thick added at the far face, which connects
      the pores of the two faces (its finite elements FEM-C); the layer is then counted as
      one voxel of brine in series over the whole section, ``σ = n / ((n + 1) / σ' - 1)``
      (``σ'`` over the ``n + 1`` voxels), exact for a uniform medium and within ``1/n`` for
      a rock.

    The conductivities are averaged arithmetically over the axes, the paper's "isotropic"
    value, and ``F`` is the inverse of their mean (Part II, sec. 3). A conductivity below
    ``1e-12``, the round-off of a sample whose pores do not span it, is zero (``F``
    infinite).

    Returns a dict: ``porosity``, per axis the ``conductivity``, ``formation_factors`` and
    ``iterations``, and ``formation_factor`` (isotropic)."""
    from morphogen.homogenization import VOID, Material, make_problem
    from morphogen.homogenization.apparent import apparent_conductivity
    from morphogen.image import VoxelImage

    if boundary not in BOUNDARIES:
        raise ValueError(f"boundary: one of {', '.join(BOUNDARIES)}, got {boundary!r}")
    data = np.asarray(image.data)
    pore = data == pores
    spacing = tuple(image.spacing)
    sample = VoxelImage(pore.astype(np.uint8), spacing=spacing, periodic=True)
    materials = {0: VOID, 1: Material(conductivity=1.0)}
    sigma, iterations = [], []
    whole = None
    for axis in (int(a) for a in axes):
        if boundary == "periodic":
            if whole is None:
                whole = make_problem(sample, materials, "thermal", tol=tol, maxiter=maxiter,
                                     device=device)  # fmt: skip
            problem = whole
        elif boundary == "mirrored":
            problem = make_problem(mirrored(sample, axis), materials, "thermal", tol=tol,
                                   maxiter=maxiter, device=device)  # fmt: skip
        else:
            shape = list(pore.shape)
            shape[axis] = 1
            layered = np.concatenate([pore, np.ones(shape, dtype=bool)], axis=axis)
            problem = make_problem(VoxelImage(layered.astype(np.uint8), spacing=spacing,
                                              periodic=True),
                                   materials, "thermal", tol=tol, maxiter=maxiter,
                                   device=device)  # fmt: skip
        result = apparent_conductivity(problem, axis)
        value = float(result.value)
        if boundary == "layer" and value > 0.0:
            n = pore.shape[axis]
            value = n / ((n + 1) / value - 1.0)
        sigma.append(value)
        iterations.append(int(result.solution.info.iterations))
    sigma = np.asarray(sigma)
    sigma[sigma < 1e-12] = 0.0  # the round-off of a sample that does not conduct
    factors = np.where(sigma > 0.0, 1.0 / np.where(sigma > 0.0, sigma, 1.0), np.inf)
    mean = float(sigma.mean())
    return {"porosity": float(pore.mean()), "boundary": boundary,
            "conductivity": sigma.tolist(), "formation_factors": factors.tolist(),
            "iterations": iterations,
            "formation_factor": 1.0 / mean if mean > 0.0 else float("inf")}  # fmt: skip


def permeability(image, *, pores: int = 0, boundary: str = "mirrored", axes=(0, 1, 2),
                 refine: int = 1, layers: int = 15, tol: float = 1e-2,
                 max_steps: int | None = None):  # fmt: skip
    """The permeability of a rock image (mD) along ``axes``, its pores the phase ``pores`` and its
    spacing in metres, by the lattice Boltzmann solver of :mod:`morphogen.homogenization.flow`
    (options ``tol`` and ``max_steps``).

    ``boundary``: the faces along the flow ``"periodic"`` (as they are, joined across the box, a
    pore cut by the opposite face closed; so the explicit jumps of the benchmark, Andrä et al. 2013,
    Part II), ``"mirrored"`` (the image followed by its mirror image, :func:`mirrored`: every pore
    meets itself) or ``"layer"`` (that many ``layers`` of voxels of fluid at each end, as its
    lattice Boltzmann code had: every pore is open at both ends; the fluid resists nothing, and the
    pressure falls in the rock alone). ``refine``: each voxel divided into that
    many along each axis, which leaves the rock as it is and tells the error of the lattice in its
    throats, a few voxels wide. The memory is 304 bytes per voxel, twice that when mirrored.

    Returns a dict: ``porosity``, ``boundary``, ``refine``, the ``permeabilities`` along the axes,
    their mean ``permeability``, the ``steps`` and the largest ``error`` left."""
    from morphogen.homogenization.flow import stokes_flow
    from morphogen.image import VoxelImage

    if boundary not in BOUNDARIES:
        raise ValueError(f"boundary: one of {', '.join(BOUNDARIES)}, got {boundary!r}")
    if int(refine) != refine or refine < 1:
        raise ValueError(f"refine: a whole number, at least 1, got {refine!r}")
    pore = np.asarray(image.data) == pores
    values, steps, error = [], [], 0.0
    for axis in (int(a) for a in axes):
        fine = pore.astype(np.uint8)
        for a in range(3):
            fine = np.repeat(fine, int(refine), axis=a)
        share = 1.0  # of the rock in the length of the box
        if boundary == "layer":
            pad = [(int(layers) * int(refine),) * 2 if a == axis else (0, 0) for a in range(3)]
            share = fine.shape[axis] / (fine.shape[axis] + 2 * pad[axis][0])
            fine = np.pad(fine, pad, constant_values=1)
        sample = VoxelImage(fine, spacing=tuple(h / refine for h in image.spacing), periodic=True)
        if boundary == "mirrored":
            sample = mirrored(sample, axis)
        flow = stokes_flow(sample, np.eye(3)[axis], pores=[1], tol=tol, max_steps=max_steps)
        values.append(share * float(flow.velocity[axis]) / MILLIDARCY)
        steps.append(int(flow.steps))
        error = max(error, float(flow.error))
    return {"porosity": float(pore.mean()), "boundary": boundary, "refine": int(refine),
            "permeabilities": values, "permeability": float(np.mean(values)), "steps": steps,
            "error": error}  # fmt: skip


def dry_moduli(image, *, pores: int = 0, mineral=QUARTZ, tol: float = 1e-6,
               maxiter: int | None = None, device: str = "cpu"):  # fmt: skip
    """The elastic moduli of the dry rock of an image: its pores (phase ``pores``) void,
    its grains of ``mineral`` (bulk and shear moduli, GPa: quartz by default), by the FFT
    solver of trilinear voxels with periodic conditions, the image taken as it is (as the
    finite elements and the Lippmann-Schwinger solver of the benchmark). Returns a dict:
    ``porosity``, the apparent ``stiffness`` (6 x 6, Voigt, GPa), its isotropic projection
    ``bulk_modulus`` and ``shear_modulus`` (the paper's "equivalent isotropic" moduli) and
    the ``iterations`` of the six loadings."""
    from morphogen.homogenization import VOID, Material, make_problem
    from morphogen.homogenization.apparent import isotropic_projection, stiffness_tensor
    from morphogen.image import VoxelImage

    k, g = (float(v) for v in mineral)
    young = 9.0 * k * g / (3.0 * k + g)
    poisson = (3.0 * k - 2.0 * g) / (2.0 * (3.0 * k + g))
    data = np.asarray(image.data)
    solid = data != pores
    sample = VoxelImage(solid.astype(np.uint8), spacing=tuple(image.spacing), periodic=True)
    problem = make_problem(sample, {0: VOID, 1: Material(young=young, poisson=poisson)},
                           "elastic", tol=tol, maxiter=maxiter, device=device)  # fmt: skip
    stiffness, solutions = stiffness_tensor(problem)
    bulk, shear = isotropic_projection(stiffness)
    return {"porosity": float(1.0 - solid.mean()), "stiffness": stiffness.tolist(),
            "bulk_modulus": float(bulk), "shear_modulus": float(shear),
            "iterations": [int(s.info.iterations) for s in solutions]}  # fmt: skip
