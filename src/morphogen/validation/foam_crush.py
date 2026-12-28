"""An open-cell aluminium foam and two printed copies of it, crushed under tomography: the scale
of the record, the likeness of the copies, and the loads at which they first give way.

**The data.** Matheson et al. (2017) scanned a cylinder of investment-cast 6061 foam (5 pores per
inch, 10 mm across and 18.3 mm high), printed two copies of the scan by laser powder bed fusion
(A and B, stress relieved), and crushed the three to 12 mm between scans every 2 mm. The record on
NIST's Materials Data Repository (hdl:11256/949, CC0) holds the surfaces of the 21 scans, in one
archive of 973 MB: :func:`fetch` reads the three that have not been crushed out of it (117 MB), and
:data:`FOAMS` holds what the paper gives of each foam.

**The scale.** The surfaces are smaller than the foams, which neither the record nor the paper
says: 8.3 to 9.5 mm across, 15.0 to 17.1 mm high. :func:`scales` measures the factor three ways,
from the height, the diameter and the density of the paper (a volume of metal over that of the
nominal cylinder), and :func:`foam` gives a foam on voxels at the scale of its density.

**The copies.** :func:`register` finds the turn, the shift and the change of size that lay a copy
on the original; :func:`likeness` how much of the metal of the two then coincides.

**The first collapse.** :func:`crush` presses a foam between two rough platens (a stiff layer that
closes the periodic cell of its axis, nothing around it) with an elastic and perfectly plastic
metal, in small strains, up to its limit load. The paper gives no strength of the metal: that of
the wrought alloy in its peak-aged temper (:data:`METAL`) is taken for the cast foam, which was
solution treated and aged. The load is in proportion to the strength, so that the measured load of
a printed copy gives the strength that its metal would have if it did not break.

Matheson, K. E., Cross, K. K., Nowell, M. M., Spear, A. D. (2017). A multiscale comparison of
stochastic open-cell aluminum foam produced via conventional and additive-manufacturing routes.
*Mater. Sci. Eng. A* 707, 181-192.
"""

from __future__ import annotations

import math
import zlib
from pathlib import Path

import numpy as np

#: The archive of the record: its address and its size in bytes
RECORD = ("https://materialsdata.nist.gov/pid/rest/local/cdcs/Reconstructed_foam_data.zip",
          972696832)  # fmt: skip
#: The diameter and the height of the foams (mm)
DIAMETER, HEIGHT = 10.0, 18.3
#: For each foam: the member of the archive before crushing, its CRC; the density that the paper
#: computed on the nominal cylinder; the load (N) and the displacement (mm) of its first failure,
#: read on the paper's Fig. 4
FOAMS = {
    "cast": {"member": "Reconstructed foam data/Original Investment Cast/0mm displacement/"
             "Investment_cast_0mm.stl", "crc": 2991283299, "density": 0.125, "load": 335.0,
             "displacement": 0.85},
    "copy A": {"member": "Reconstructed foam data/LPBF copy A/0mm displacement/"
               "LPBF_copy A_0mm.stl", "crc": 3959819308, "density": 0.136, "load": 200.0,
               "displacement": 0.85},
    "copy B": {"member": "Reconstructed foam data/LPBF copy B/0mm displacement/"
               "LPBF_copy B_0mm.stl", "crc": 373999034, "density": 0.139, "load": 200.0,
               "displacement": 0.9},
}  # fmt: skip
#: The metal, 6061-T6: Young's modulus (MPa), Poisson's ratio, yield strength (MPa)
METAL = {"young": 68900.0, "poisson": 0.33, "yield": 276.0}


def fetch(directory, *, timeout: float = 600.0) -> dict[str, Path]:
    """The surfaces of the three foams before crushing in ``directory``, read out of the archive
    of the record by range requests unless they are there already, each checked against the CRC
    of the archive."""
    from morphogen.validation._remote import opened
    from morphogen.validation.alsi_foam import RemoteFile

    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    out = {name: folder / foam["member"].rsplit("/", 1)[1] for name, foam in FOAMS.items()}
    left = [
        name
        for name, path in out.items()
        if not path.is_file() or zlib.crc32(path.read_bytes()) != FOAMS[name]["crc"]
    ]
    if left:
        with opened(RemoteFile(*RECORD, block=1 << 20, timeout=timeout)) as archive:
            for name in left:
                raw = archive.read(FOAMS[name]["member"])  # checks the CRC of the archive
                if zlib.crc32(raw) != FOAMS[name]["crc"]:
                    raise OSError(f"fetch: {out[name].name} is not the file known")
                out[name].write_bytes(raw)
    return out


def scales(surface, density: float) -> dict[str, float]:
    """The factors from a surface of the record to the foam, by its ``height``, its ``diameter``
    (the mean of the two sides of its box) and its ``density`` (its volume against that share of
    the nominal cylinder)."""
    size = np.ptp(surface.vertices, axis=0)
    metal = density * math.pi * DIAMETER**2 / 4 * HEIGHT
    return {"height": HEIGHT / float(size[2]), "diameter": DIAMETER / float(size[:2].mean()),
            "density": (metal / abs(surface.volume())) ** (1 / 3)}  # fmt: skip


def foam(surface, factor: float, voxel: float, *, margin: int = 1):
    """The surface scaled by ``factor`` on voxels of ``voxel`` mm (1: metal), its box centred on
    the origin."""
    from morphogen.mesh.surface import SurfaceMesh

    v = surface.vertices * factor
    centre = 0.5 * (v.min(axis=0) + v.max(axis=0))
    return SurfaceMesh(v - centre, surface.faces).voxelize(voxel, margin=margin)


def _smoothed(image, width: float) -> np.ndarray:
    from scipy import ndimage

    return ndimage.gaussian_filter(image.data.astype(np.float32), width / image.spacing[0])


def _sample(field, image, points) -> np.ndarray:
    """A field on the voxels of an image at points of space (nothing outside)."""
    from scipy import ndimage

    index = (points - np.array(image.origin)) / np.array(image.spacing) - 0.5
    return ndimage.map_coordinates(field, index.reshape(-1, 3).T, order=1).reshape(
        points.shape[:-1]
    )


def _correlation(a, b) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum()))


def _turn(angles) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler("zyx", angles).as_matrix()


def register(copy, original, *, step: float = 0.2, blur: float = 0.25,
             turns: int = 90) -> dict:  # fmt: skip
    """The motion that lays ``copy`` on ``original`` (images of :func:`foam`): the turn about the
    axis, among ``turns`` angles and both ends up, and the shift of the best correlation, then a
    descent on the turns, the shift and a factor of size. The ``correlation`` of the two foams
    blurred over ``blur`` mm on points ``step`` apart, the matrix ``turn``, the ``shift`` (mm) and
    the ``size`` such that the point ``x`` of the original is ``(turn (x + shift)) / size`` in the
    copy: above one, the copy is to be made larger."""
    from scipy.optimize import minimize

    extent = np.array(original.data.shape) * original.spacing[0]
    n = np.ceil(extent / step).astype(int)
    grid = np.stack(np.meshgrid(*[(np.arange(m) - 0.5 * (m - 1)) * step for m in n],
                                indexing="ij"), axis=-1)  # fmt: skip
    a, b = _smoothed(original, blur), _smoothed(copy, blur)
    fixed = _sample(a, original, grid)
    spectrum = np.conj(np.fft.fftn(fixed - fixed.mean()))
    best = (-np.inf, 0.0, 0.0, np.zeros(3))
    for flip in (0.0, math.pi):
        for angle in 2 * math.pi * np.arange(turns) / turns:
            moved = _sample(b, copy, grid @ _turn((angle, 0.0, flip)).T)
            moved = moved - moved.mean()
            score = np.fft.ifftn(np.fft.fftn(moved) * spectrum).real / np.linalg.norm(moved)
            k = np.array(np.unravel_index(score.argmax(), score.shape))
            if score.max() > best[0]:
                best = (score.max(), angle, flip, step * np.where(k < n / 2, k, k - n))
    _, angle, flip, shift = best

    def moved_points(p):
        turn = _turn((angle + p[0], p[1], flip + p[2]))
        return turn, shift + p[3:6], math.exp(p[6])

    def loss(p):
        turn, by, size = moved_points(p)
        return -_correlation(fixed, _sample(b, copy, (grid + by) @ turn.T / size))

    wide = 1.5 * 2 * math.pi / turns
    bounds = [(-wide, wide)] * 3 + [(-3 * step, 3 * step)] * 3 + [(-0.08, 0.08)]
    found = minimize(loss, np.zeros(7), method="Powell", bounds=bounds,
                     options={"maxiter": 6, "xtol": 1e-3, "ftol": 1e-5})  # fmt: skip
    turn, by, size = moved_points(found.x)
    return {"correlation": -float(found.fun), "turn": turn, "shift": by, "size": size}


def likeness(copy, original, motion: dict) -> dict[str, float]:
    """The metal of ``copy``, moved by :func:`register`, against that of ``original``, on the
    voxels of the latter: the ``overlap`` (twice the metal common to both over the sum of the
    two), the ``ratio`` of their volumes, and the distance (mm) from the surface of the original
    to that of the copy, positive where the copy is thicker: the share of the surface where it is
    ``beyond`` 0.5 mm (metal that one of the two lacks), and its mean ``apart`` and standard
    deviation ``spread`` over the rest."""
    from scipy import ndimage

    h = original.spacing[0]
    axes = [
        original.origin[a] + h * (np.arange(m) + 0.5) for a, m in enumerate(original.data.shape)
    ]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    points = (points + motion["shift"]) @ motion["turn"].T / motion["size"]
    b = _sample(copy.data.astype(np.float32), copy, points) > 0.5
    a = original.data == 1

    def distance(solid):  # to the surface, positive in the metal
        return h * (ndimage.distance_transform_edt(solid) - ndimage.distance_transform_edt(~solid))

    skin = a & ~ndimage.binary_erosion(a)
    thicker = distance(b)[skin] - distance(a)[skin]
    near = np.abs(thicker) <= 0.5
    return {"overlap": 2.0 * float((a & b).sum()) / float(a.sum() + b.sum()),
            "ratio": float(b.sum() / a.sum()), "apart": float(thicker[near].mean()),
            "spread": float(thicker[near].std()), "beyond": float(1.0 - near.mean())}  # fmt: skip


def contact(image, depth: float) -> tuple[float, float]:
    """The section of metal (mm2) that a flat platen has met when it has gone ``depth`` mm into
    the lower and into the upper end of a foam."""
    metal = image.data == 1
    ends = np.flatnonzero(metal.any(axis=(0, 1)))
    m = max(round(depth / image.spacing[2]), 1)
    area = image.spacing[0] * image.spacing[1]
    low = metal[:, :, ends[0] : ends[0] + m].any(axis=2).sum()
    high = metal[:, :, ends[-1] + 1 - m : ends[-1] + 1].any(axis=2).sum()
    return float(low * area), float(high * area)


def crush(image, strain: float = 0.012, *, seat: float = 0.5, steps: int = 5,
          strength: float | None = None, platen: int = 2, tol: float = 1e-4) -> dict:  # fmt: skip
    """A foam (an image of :func:`foam`) pressed along its axis between rough and stiff platens to
    the nominal ``strain``: the ``displacement`` (mm) and the ``load`` (N) at each step, positive in
    compression, the initial ``stiffness`` (N/mm) and the largest load, ``peak``. The platens hold
    the foam at the depth ``seat`` (mm) of each of its ends, which are uneven (:func:`contact`):
    what stands beyond is flattened before the foam gives way, and is left out. The metal is that
    of :data:`METAL`, elastic and perfectly plastic at ``strength`` (MPa)."""
    from morphogen.homogenization import Material
    from morphogen.homogenization.behaviours import Plasticity
    from morphogen.homogenization.fft_nonlinear import NonlinearFFTProblem
    from morphogen.homogenization.paths import LoadingPath
    from morphogen.image import VoxelImage

    metal = image.data == 1
    ends = np.flatnonzero(metal.any(axis=(0, 1)))
    h = image.spacing[0]
    cut = round(seat / h)
    metal = metal[:, :, ends[0] + cut : ends[-1] + 1 - cut]
    data = np.full((*metal.shape[:2], metal.shape[2] + platen), 2, dtype=np.uint8)
    data[:, :, : metal.shape[2]] = np.where(metal, 1, 0)
    height = data.shape[2] * h
    young, poisson = METAL["young"], METAL["poisson"]
    strength = METAL["yield"] if strength is None else float(strength)
    materials = {0: Material(void=True), 2: Material(100.0 * young, poisson),
                 1: Material(young, poisson, plasticity=Plasticity(strength))}  # fmt: skip
    problem = NonlinearFFTProblem(VoxelImage(data, spacing=(h,) * 3, periodic=True), materials,
                                  tol=tol, newton_tol=10 * tol,
                                  preconditioner="factorized")  # fmt: skip
    goal = -strain * metal.shape[2] * h / height
    # a first step in the elastic range, then even ones
    times = np.r_[0.0, 0.02, np.linspace(0.0, 1.0, steps + 1)[1:]]
    values = np.zeros((len(times), 6))
    values[:, 2] = goal * times
    controls = (False, False, True, False, False, False)
    result = problem.run(LoadingPath(tuple(times), tuple(map(tuple, values)), controls,
                                     increments=(1,)))  # fmt: skip
    load = -result.stress[:, 2] * data.shape[0] * data.shape[1] * h * h
    displacement = -result.strain[:, 2] * height
    return {"displacement": displacement, "load": load, "peak": float(load.max()),
            "stiffness": float(load[1] / displacement[1])}  # fmt: skip


__all__ = [
    "DIAMETER",
    "FOAMS",
    "HEIGHT",
    "METAL",
    "RECORD",
    "contact",
    "crush",
    "fetch",
    "foam",
    "likeness",
    "register",
    "scales",
]
