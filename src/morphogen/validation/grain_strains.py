"""The elastic strain of each grain of a titanium alloy under load, measured by high-energy
X-ray diffraction, against the polycrystal computed on the same grains.

**The data.** Turner et al. (2016) pulled a specimen of Ti-7Al (one phase, hexagonal, grains of
about 100 µm, a section of 1 x 1 mm) along its axis ``y`` and measured, at 23, 181, 340 and
496 MPa, the centroid, the orientation and the mean elastic strain of the 605 grains of 0.6 mm of
its length (far-field diffraction microscopy), and at the first load the shape of 69 grains in the
middle of them (near-field, points about 6 µm apart). One HDF5 file of 316 MB on NIST's Materials
Data Repository (hdl:11256/599, CC0) holds them with the constants of the crystal:
:func:`fetch` downloads it, :func:`read` reads it (``python -m pip install h5py``).

**What the file is not.** The grains of its "Load 2" (340 MPa) are a copy of those of "Load 3":
:data:`LOADS` leaves it out. The near-field points are shifted from the far-field centroids by
about 33 µm (the median over the 69 grains): :func:`read` takes it off, which leaves 17 µm between
the centroids of a grain, the 16.3 µm of the paper. The resolution of the strains is about 1e-4.

**The model.** :func:`cell` makes the specimen of the length measured: each voxel the grain that
the near-field map gives it, elsewhere the grain of the nearest centroid (as the mesh of the
paper), nothing beyond its four free sides, periodic along ``y``. :func:`elastic` gives the mean
elastic strain of each grain per unit of axial stress, from the constants of the file alone.
:func:`uniform_stress` gives what it would be without neighbours, under the same stress in every
grain: the effect of its own orientation. :func:`compare` measures both against the change of the
measured strains between two loads (the strains left by the processing cancel in it).

**Slip.** The curve of the specimen bends between the last two loads, and it was taken about 10 %
beyond each load, then unloaded to it. :func:`plastic` follows this path with the slip of the
grains, of the strengths that Pagan et al. (2017) identified on another specimen of Ti-7Al from the
stresses of its grains (:data:`SLIP`: a power law of the rate, their resistances before any strain):
nothing is fitted here.

Pagan, D. C., Shade, P. A., Barton, N. R., Park, J.-S., Kenesei, P., Menasche, D. B., Bernier, J.
V. (2017). Modeling slip system strength evolution in Ti-7Al informed by in-situ grain stress
measurements. *Acta Mater.* 128, 406-417.

Turner, T. J., Shade, P. A., Bernier, J. V., Li, S. F., Schuren, J. C., Lind, J., Lienert, U.,
Kenesei, P., Suter, R. M., Blank, B., Almer, J. (2016). Combined near- and far-field high-energy
diffraction microscopy dataset for Ti-7Al tensile specimen elastically loaded in situ. *Integr.
Mater. Manuf. Innov.* 5, 94-102.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

#: The file of the record hdl:11256/599: its address, its size in bytes and its SHA-256 sum (of
#: 2026-12-25; the record gives an MD5 sum only)
RECORD = ("https://materialsdata.nist.gov/pid/rest/local/cdcs/Ti7AL.h5", 315765804,
          "23a21b1767962ca6e057326903b9a9a9ed34ec405dc6cda99b4b914acba53d73")  # fmt: skip
#: The loads whose grains the file holds (its "Load 2" is a copy of its "Load 3")
LOADS = (0, 1, 3)
#: The share of a load by which the specimen was unloaded before its grains were measured
UNLOADING = 0.1
#: The slip of Ti-7Al (Pagan et al. 2017, Tables 2 and 3): the rate ``1e6 (tau / g)^50`` per
#: second, and for each family of systems its resistance ``g0`` (MPa); to it are added ``11
#: sqrt(M : n n)`` (MPa) of the precipitates, ``M`` = diag(35, 35, 90) in the axes of the crystal,
#: and for the systems <c+a> 20 MPa of the forest at its initial density
SLIP = {"rate": 1e6, "exponent": 50.0, "precipitates": (11.0, 35.0, 90.0), "forest": 20.0,
        "basal": 328.0, "prismatic": 342.0, "pyramidal_a": 417.0,
        "pyramidal_ca": 349.0}  # fmt: skip
#: The ratio c/a of the lattice (that of titanium, 1.587; the file gives none)
RATIO = 1.587

_VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1))


@dataclass(frozen=True)
class GrainStrains:
    """The grains of the record (:func:`read`), lengths in mm, stresses in MPa."""

    #: Bunge Euler angles at the first load (degrees), ``(n, 3)``
    orientations: np.ndarray
    #: Centroids at the first load, ``(n, 3)``
    centroids: np.ndarray
    #: Mean elastic strains by load, ``(n, 6)``: 11, 22, 33, 23, 31, 12, engineering shears
    strains: dict[int, np.ndarray]
    #: Mean stresses by load, as the file gives them, ``(n, 6)``
    stresses: dict[int, np.ndarray]
    #: The confidence of the orientations, from 0 to 1
    confidence: np.ndarray
    #: The axial stress and strain of the specimen at the four loads
    macro_stress: np.ndarray
    macro_strain: np.ndarray
    #: C11, C12, C13, C33 and C44 of the crystal (GPa)
    constants: tuple[float, ...]
    #: The near-field points, on the centroids, and the grain of each
    points: np.ndarray = field(repr=False)
    point_grains: np.ndarray = field(repr=False)
    #: The shift of the near-field points taken off
    shift: np.ndarray

    @property
    def count(self) -> int:
        return len(self.orientations)

    @property
    def mapped(self) -> np.ndarray:
        """Whether the near-field map gives the shape of each grain."""
        out = np.zeros(self.count, dtype=bool)
        out[np.unique(self.point_grains)] = True
        return out


def fetch(directory, *, timeout: float = 600.0) -> Path:
    """The file of the record in ``directory``, downloaded (316 MB) unless it is there already,
    and checked against its size and SHA-256 sum."""
    from morphogen.validation.fibre_scans import _fetch

    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    url, size, sha = RECORD
    return _fetch(url, folder / url.rsplit("/", 1)[1], size, sha, "sha256", timeout)


def _matrices(quaternions) -> np.ndarray:
    """The matrices of unit quaternions, scalar first: from the crystal to the sample."""
    w, x, y, z = np.asarray(quaternions, float).T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
                    axis=-1).reshape(-1, 3, 3)  # fmt: skip


def read(path) -> GrainStrains:
    """The grains of the file of Turner et al. (2016) (``h5py`` needed). Its strains are tensors
    in the order 11, 22, 33, 23, 13, 12; those returned have engineering shears."""
    import h5py

    from morphogen.orientations import matrix_to_euler

    double = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    with h5py.File(path, "r") as f:
        far = f["Farfield"]
        ids = far["Grain ID"][:, 0]
        first = far["Load 0"]
        centroids = first["Centroid"][:]
        points, of = f["Nearfield/Location"][:], f["Nearfield/Grain ID"][:, 0]
        point_grains = np.searchsorted(ids, of)
        if np.any(ids[np.minimum(point_grains, len(ids) - 1)] != of):
            raise ValueError("read: near-field points of a grain that the far field does not have")
        counts = np.bincount(point_grains, minlength=len(ids))
        seen = np.flatnonzero(counts)
        means = np.stack([np.bincount(point_grains, points[:, k], len(ids))[seen] / counts[seen]
                          for k in range(3)], axis=1)  # fmt: skip
        shift = np.median(means - centroids[seen], axis=0)
        # g of morphoGen takes the axes of the sample to those of the crystal
        g = _matrices(first["Quaternions"][:]).transpose(0, 2, 1)
        return GrainStrains(
            orientations=matrix_to_euler(g),
            centroids=centroids,
            strains={k: far[f"Load {k}/Grain Mean Strain"][:] * double for k in LOADS},
            stresses={k: far[f"Load {k}/Grain Mean Stress"][:] for k in LOADS},
            confidence=far["Confidence Index"][:, 0],
            macro_stress=f["Sample/Macro Stress"][:, 0],
            macro_strain=f["Sample/Macro Strain"][:, 0],
            constants=tuple(1e-3 * float(c) for c in far["Elastic Constants"][:, 0]),
            points=points - shift,
            point_grains=point_grains,
            shift=shift,
        )


def cell(data: GrainStrains, spacing: float = 0.02, *, near: bool = True, sides: int = 3):
    """The specimen on voxels of ``spacing`` (mm): its image (0 the metal, 1 the void beyond its
    sides, ``sides`` voxels thick), and the grain of each voxel. The box is that of the centroids
    and of the near-field points; ``near=False`` gives every voxel the grain of the nearest
    centroid."""
    from scipy.spatial import cKDTree

    from morphogen.image import VoxelImage

    low = np.minimum(data.centroids.min(0), np.percentile(data.points, 0.05, axis=0))
    high = np.maximum(data.centroids.max(0), np.percentile(data.points, 99.95, axis=0))
    n = np.maximum(np.round((high - low) / spacing).astype(int), 1)
    axes = [low[a] + spacing * (np.arange(n[a]) + 0.5) for a in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    labels = cKDTree(data.centroids).query(grid)[1]
    if near:
        # the map: its points are 2 um apart along y and about 6 um across it
        apart, i = cKDTree(data.points).query(grid, distance_upper_bound=0.006)
        there = np.isfinite(apart)
        labels[there] = data.point_grains[i[there]]
    whole = np.zeros((n[0] + 2 * sides, n[1], n[2] + 2 * sides), dtype=np.int64)
    metal = np.zeros(whole.shape, dtype=bool)
    inside = (slice(sides, sides + n[0]), slice(None), slice(sides, sides + n[2]))
    whole[inside], metal[inside] = labels.reshape(n), True
    return VoxelImage((~metal).astype(np.uint8), spacing=(spacing,) * 3, periodic=True), whole


def _compliances(data: GrainStrains) -> np.ndarray:
    """The compliances of the grains in the axes of the sample (1/MPa), ``(n, 6, 6)``."""
    from morphogen.homogenization.materials import Material, rotate_stiffness

    crystal = Material.hexagonal(*(1e3 * c for c in data.constants))
    return np.linalg.inv(rotate_stiffness(crystal.matrix("elastic"), data.orientations))


def _by_grain(values, labels, count: int) -> np.ndarray:
    """The means of ``values`` (m, 6) over the grains; NaN for those without a voxel."""
    size = np.bincount(labels, minlength=count).astype(float)
    size[size == 0] = np.nan
    return np.stack([np.bincount(labels, values[:, k], count) / size for k in range(6)], axis=1)


def elastic(data: GrainStrains, spacing: float = 0.02, *, near: bool = True,
            tol: float = 1e-5) -> dict:  # fmt: skip
    """The linear elastic polycrystal of :func:`cell` pulled along ``y``: the mean ``strain`` of
    each grain per MPa of axial stress of the specimen, ``(n, 6)`` (NaN for a grain without a
    voxel), its Young's ``modulus`` (GPa) and the number of ``voxels`` of each grain."""
    from morphogen.homogenization import FFTElasticProblem, Loading, Material

    image, labels = cell(data, spacing, near=near)
    crystal = Material.hexagonal(*(1e3 * c for c in data.constants))
    problem = FFTElasticProblem(image, {0: crystal, 1: Material(void=True)}, grains=labels,
                                orientations=data.orientations, tol=tol)  # fmt: skip
    solved = problem.solve(Loading("strain", (0.0, 1e-3, 0.0, 0.0, 0.0, 0.0)), fields=True)
    metal = image.data == 0
    # the fields hold the components of the tensors
    strain = solved.fields["strain"][metal] * np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    stress = solved.fields["stress"][metal]
    axial = float(stress[:, 1].mean())
    of = labels[metal]
    return {"strain": _by_grain(strain, of, data.count) / axial,
            "modulus": 1e-3 * axial / float(strain[:, 1].mean()),
            "voxels": np.bincount(of, minlength=data.count)}  # fmt: skip


def uniform_stress(data: GrainStrains) -> np.ndarray:
    """The elastic strain of each grain per MPa of axial stress, if every grain carried the
    stress of the specimen, ``(n, 6)``."""
    return _compliances(data)[:, :, 1]


def slip_strengths(rate: float = 1e-6) -> dict[str, float]:
    """The resolved shear stress (MPa) that shears each family of :data:`SLIP` at ``rate``
    (1/s), before any strain."""
    from morphogen.homogenization.crystal import slip_systems

    scale, basal_plane, c_axis = SLIP["precipitates"]
    out = {}
    for family in ("basal", "prismatic", "pyramidal_a", "pyramidal_ca"):
        normal = slip_systems(family, RATIO)[0][0]
        spacing = basal_plane * (normal[0] ** 2 + normal[1] ** 2) + c_axis * normal[2] ** 2
        g = SLIP[family] + scale * math.sqrt(spacing)
        g += SLIP["forest"] if family == "pyramidal_ca" else 0.0
        out[family] = g * (rate / SLIP["rate"]) ** (1.0 / SLIP["exponent"])
    return out


def plastic(data: GrainStrains, load: int = 3, spacing: float = 0.03, *, rate: float = 1e-6,
            increments: int = 6, scale: float = 1.0) -> dict:  # fmt: skip
    """The polycrystal of :func:`cell` with the slip of :data:`SLIP`, taken along ``y`` beyond
    the stress of ``load`` and unloaded to it by :data:`UNLOADING` of the highest stress, at a
    strain rate of about ``rate`` (1/s): the mean elastic ``strain`` of each grain at the end,
    ``(n, 6)``, that of its mean stress; the axial ``strains`` and ``stresses`` of the specimen
    along the path, and the axial ``plastic`` strain it keeps. ``scale`` multiplies the
    strengths: :func:`plastic_strain` tells what the specimen kept."""
    from morphogen.homogenization import Material
    from morphogen.homogenization.crystal import CrystalPlasticity
    from morphogen.homogenization.fft_nonlinear import NonlinearFFTProblem
    from morphogen.homogenization.paths import LoadingPath

    image, labels = cell(data, spacing)
    # rate (tau / K)^n = 1e6 (tau / g)^50, K in MPa for times in seconds
    exponent = SLIP["exponent"]
    families = tuple((name, (0.0, 0.0, 0.0, 0.0, 0.0, scale * tau * rate ** (-1.0 / exponent),
                             exponent)) for name, tau in slip_strengths(rate).items())  # fmt: skip
    crystal = replace(Material.hexagonal(*(1e3 * c for c in data.constants)),
                      crystal_plasticity=CrystalPlasticity(families, c_over_a=RATIO))  # fmt: skip
    metal = image.data == 0
    share = float(metal.mean())
    target = float(data.macro_stress[load])
    top = target / (1.0 - UNLOADING)
    modulus = 1e5  # MPa, for the times alone
    times = (0.0, 0.8 * top / modulus / rate, top / modulus / rate,
             (2.0 * top - target) / modulus / rate)  # fmt: skip
    values = [(0.0, s * share, 0.0, 0.0, 0.0, 0.0) for s in (0.0, 0.8 * top, top, target)]
    path = LoadingPath(times, values, (False,) * 6, increments=(2, increments, 2))
    problem = NonlinearFFTProblem(image, {0: crystal, 1: Material(void=True)}, grains=labels,
                                  orientations=data.orientations, tol=1e-5,
                                  newton_tol=1e-4)  # fmt: skip
    result = problem.run(path, fields=True)
    stress = result.fields[max(result.fields)]["stress"].reshape(*image.data.shape, 6)
    of = labels[metal]
    means = _by_grain(stress[metal], of, data.count)
    strain = np.einsum("nij,nj->ni", _compliances(data), means)
    kept = result.fields[max(result.fields)]["plastic_strain"].reshape(*image.data.shape, 6)
    return {"strain": strain, "voxels": np.bincount(of, minlength=data.count),
            "strains": result.strain[:, 1], "stresses": result.stress[:, 1] / share,
            "plastic": float(kept[metal][:, 1].mean())}  # fmt: skip


def plastic_strain(data: GrainStrains, load: int = 3) -> tuple[float, float]:
    """The axial strain of the specimen at ``load`` beyond the elastic one, whose modulus is the
    slope from the first load to the second and to the third: the two values."""
    s, e = data.macro_stress, data.macro_strain
    out = [e[load] - e[0] - (s[load] - s[0]) * (e[k] - e[0]) / (s[k] - s[0]) for k in (1, 2)]
    return float(out[0]), float(out[1])


def measured(data: GrainStrains, load: int, component: int = 1) -> np.ndarray:
    """The change of a component of the elastic strain of each grain from the first load."""
    return data.strains[load][:, component] - data.strains[0][:, component]


def compare(predicted, found, select=None, *, against=None, samples: int = 2000,
            seed: int = 0) -> dict:  # fmt: skip
    """Predicted strains of the grains against those ``found``, over the grains ``select``:
    Pearson's ``correlation``, Spearman's ``rank`` correlation, the slope of the measured strains
    on the predicted ones, the means and the root mean square of their difference; with
    ``against``, another prediction, the 95 % interval of the gain of rank correlation over it
    (``gain``), by ``samples`` draws of the grains with replacement."""
    from scipy.stats import spearmanr

    a, b = np.asarray(predicted, float), np.asarray(found, float)
    keep = np.isfinite(a) & np.isfinite(b)
    if select is not None:
        keep &= np.asarray(select)
    x, y = a[keep], b[keep]
    out = {"grains": int(keep.sum()), "correlation": float(np.corrcoef(x, y)[0, 1]),
           "rank": float(spearmanr(x, y)[0]), "slope": float(np.polyfit(x, y, 1)[0]),
           "predicted": float(x.mean()), "measured": float(y.mean()),
           "rms": float(np.sqrt(np.mean((x - y) ** 2)))}  # fmt: skip
    if against is not None:
        z = np.asarray(against, float)[keep]
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(x), (samples, len(x)))
        gains = [spearmanr(x[i], y[i])[0] - spearmanr(z[i], y[i])[0] for i in draws]
        out["gain"] = tuple(float(q) for q in np.percentile(gains, [2.5, 97.5]))
    return out


__all__ = [
    "LOADS",
    "RATIO",
    "RECORD",
    "SLIP",
    "UNLOADING",
    "GrainStrains",
    "cell",
    "compare",
    "elastic",
    "fetch",
    "measured",
    "plastic",
    "plastic_strain",
    "read",
    "slip_strengths",
    "uniform_stress",
]
