"""Porous polycrystalline ice in creep: a published volume element computed again, from its image to
its flow stress at three strain rates.

**The data.** Védrine et al. (2025) computed the viscoplastic flow of periodic polycrystals of ice
with pores, solid fractions from 0.26 to 1 and four sizes of crystals to pores, by the FFT solver
AMITEX with a behaviour written for MFront. Their record on Zenodo (15131640, CC BY 4.0) holds the
results of the 64 cells (their geometry, the mean strain rates and stresses in uniaxial compression
or tension at 10⁻⁵, 10⁻⁶ and 10⁻⁷ per second, and the exponent ``n`` and the stress ``s0`` fitted to
them), and the input of one cell: the image of the ice, that of its crystals (150 x 150 x 150
voxels, a solid fraction of 0.503) and the material of each crystal. :func:`fetch` gets them,
:func:`read_table` and :func:`read_cell` read them.

**The law** (:func:`ice`): anisotropic elasticity and slip on the basal, prismatic and pyramidal
⟨11-23⟩{11-22} systems at the rate ``(|τ| / K)ⁿ`` per second, without threshold nor hardening
(:data:`SLIP`), the ratio c/a of close-packed spheres (:data:`RATIO`, the default of MFront). The
paper (table B.2) runs two other laws besides, those of :data:`OTHER_LAWS`, all three calibrated to
give dense ice the same law of Glen (:func:`glen_stress`).

**Which results are those of the cell.** The record does not say which of the four rows of that
solid fraction the cell is. The surface between crystals over the surface of the pores, counted on
the faces of the voxels (:func:`surface_ratio`), tells: 0.502 in the image, and 0.503, 1.12, 1.54
and 1.97 in the four rows.

**The computation** (:func:`flow_stress`): the FFT solver of trilinear voxels
(:mod:`morphogen.homogenization.fft_nonlinear`) along a path of constant strain rates, one after the
other, each held until the stress is steady. A cell of fewer voxels takes the image at the centres
of its voxels (:func:`sampled`). :func:`polycrystal` makes the dense polycrystal (the rows without
pores) from random points and orientations, and :func:`uniform_strain` bounds its stress from above
without any mesh.

Védrine, L., Hagenmuller, P., Gélébart, L., Montagnat, M., Löwe, H. (2025). Sensitivity of the
viscoplasticity of polycrystals to porosity and pore-to-crystal size ratio. *Acta Mater.* 301,
121507.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_RECORD = "https://zenodo.org/records/15131640/files/"
#: The files of the record used here: their addresses, sizes in bytes and SHA-256 sums
FILES = {
    "table": (_RECORD + "geo_properties_simulations_voronoi.csv", 59524,
              "4fb7397ffe230096aa714605c50bca68f4448aec522ce9cd7994b6191fb79d7b"),
    "ice": (_RECORD + "voronoi_N150_r10_5_ice_50.vtk", 13500177,
            "d4ee651d1aeb746b09074e078e502690911f4e2f943138ac0a9455a7878b0bb2"),
    "crystals": (_RECORD + "voronoi_N150_r10_5_zone_50_N1.00.vtk", 13500181,
                 "6fc6d518a402e15f2dfc98f807cd14768bc24c0e47acdef5772d466e581d8598"),
    "materials": (_RECORD + "mat.xml", 643023,
                  "ed32c4d27a66b650a925352f169abbf5e0cdef6faaada28d3c71f1a77f9ebd77"),
}  # fmt: skip
#: The strain rates of the record (per second)
RATES = (1e-5, 1e-6, 1e-7)
#: The elastic constants of ice in the record: C11, C12, C13, C33, C44 (MPa)
ELASTICITY = (13930.0, 7080.0, 5760.0, 15010.0, 3010.0)
#: The slip systems: the stress ``K`` (MPa) at which they slip at 1 per second, and the exponent
SLIP = {"basal": (20.6, 2.0), "prismatic": (114.4, 2.85), "pyramidal2_ca": (75.2, 4.0)}
#: The two other laws of the paper (its table B.2), named by their three exponents
OTHER_LAWS = {
    "3, 3, 3": {"basal": (12.6, 3.0), "prismatic": (252.0, 3.0), "pyramidal2_ca": (252.0, 3.0)},
    "2, 3, 3": {"basal": (10.7, 2.0), "prismatic": (228.0, 3.0), "pyramidal2_ca": (228.0, 3.0)},
}
#: Glen's law of dense ice at -10 °C, on which the three are calibrated: ``rate = A stressⁿ``, with
#: ``A`` (per second, MPa) and ``n``
GLEN = (7.8e-8, 2.94)
#: The ratio c/a
RATIO = float(np.sqrt(8 / 3))


@dataclass
class IceCell:
    """A periodic cell: where the ice is (``solid``), the ``crystal`` of each voxel (from 0) and the
    ``axes`` of the crystals (n x 3 x 3, their rows a, b and c in the axes of the cell)."""

    solid: np.ndarray
    crystal: np.ndarray
    axes: np.ndarray


def fetch(directory, names=None, *, timeout: float = 120.0) -> dict[str, Path]:
    """The files ``names`` of the record (None: all of :data:`FILES`) in ``directory``, checked
    against their SHA-256 sums; their paths by name."""
    from morphogen.validation._records import fetch_files

    return fetch_files(FILES, list(names or FILES), directory, timeout=timeout, largest=5e7)


def read_table(path) -> list[dict]:
    """The results of the record, one dict per cell: ``solid_fraction``, ``coordination``,
    ``surface_ratio``, ``contiguity``, ``exponent``, ``reference_stress`` (MPa), and for the three
    :data:`RATES` the ``strain_rates`` and the ``stresses`` (MPa; xx, yy, zz, xy, xz, yz)."""
    with open(path, newline="") as file:
        rows = list(csv.reader(file))[1:]
    names = ("solid_fraction", "coordination", "surface_ratio", "contiguity", "exponent",
             "reference_stress")  # fmt: skip
    out = []
    for row in rows:
        values = np.array([float(v) for v in row])
        cell = dict(zip(names, values[:6].tolist(), strict=True))
        cell["strain_rates"] = values[6:24].reshape(3, 6)
        cell["stresses"] = values[24:42].reshape(3, 6)
        out.append(cell)
    return out


def _voxels(path) -> np.ndarray:
    """The integers of a legacy VTK file of voxels (binary, big endian), x first."""
    data = Path(path).read_bytes()
    header, table, values = data.partition(b"LOOKUP_TABLE default\n")
    size = re.search(rb"DIMENSIONS (\d+) (\d+) (\d+)", header)
    if not table or size is None or b"BINARY" not in header:
        raise ValueError(f"{path}: not a binary legacy VTK file of voxels")
    nx, ny, nz = (int(v) - 1 for v in size.groups())
    out = np.frombuffer(values[: 4 * nx * ny * nz], ">i4")
    return out.reshape(nz, ny, nx).transpose(2, 1, 0).astype(np.int32)


def read_cell(files) -> IceCell:
    """The cell of the record from its ``files`` (:func:`fetch`): the ice is the phase 2 of the
    image, and the crystals take their axes from the coefficients 10 to 15 of the material."""
    ice, crystal = _voxels(files["ice"]), _voxels(files["crystals"])
    text = Path(files["materials"]).read_text()
    text = text[text.index('<Material numM="2"') :]
    columns = []
    for index in range(10, 16):
        block = re.search(rf'Index="{index}" Type="Constant_Zone">(.*?)</Coeff>', text, re.S)
        columns.append([float(v) for v in re.findall(r'Value="([^"]+)"', block.group(1))])
    a, b = np.array(columns[:3]).T, np.array(columns[3:]).T
    return IceCell(ice == ice.max(), crystal - 1, np.stack([a, b, np.cross(a, b)], axis=1))


def surface_ratio(cell: IceCell) -> float:
    """The faces of voxels between two crystals over those between ice and pore, in the periodic
    cell: the ``surface_ratio`` of the record."""
    inner = outer = 0
    for axis in range(3):
        solid, crystal = (np.roll(a, -1, axis=axis) for a in (cell.solid, cell.crystal))
        outer += int((solid != cell.solid).sum())
        inner += int((solid & cell.solid & (crystal != cell.crystal)).sum())
    return inner / outer if outer else float("inf")


def sampled(cell: IceCell, side: int) -> IceCell:
    """The cell in ``side`` voxels along each axis, each taking the image at its centre."""
    at = [np.floor((np.arange(side) + 0.5) * n / side).astype(int) for n in cell.solid.shape]
    pick = np.ix_(*at)
    return IceCell(cell.solid[pick], cell.crystal[pick], cell.axes)


def polycrystal(crystals: int, side: int, seed: int = 0) -> IceCell:
    """A dense periodic polycrystal: the Voronoi cells of random points, their orientations
    uniform."""
    from scipy.spatial import cKDTree

    from morphogen.orientations import euler_to_matrix, random_orientations

    rng = np.random.default_rng(seed)
    points = rng.random((crystals, 3))
    x = (np.arange(side) + 0.5) / side
    grid = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1)
    crystal = cKDTree(points, boxsize=1.0).query(grid)[1].astype(np.int32)
    axes = euler_to_matrix(random_orientations(rng, crystals))
    return IceCell(np.ones((side,) * 3, dtype=bool), crystal, axes)


def glen_stress(rate: float) -> float:
    """The stress (MPa) of dense ice at a strain ``rate`` by Glen's law (:data:`GLEN`)."""
    return (abs(rate) / GLEN[0]) ** (1 / GLEN[1])


def ice(slip=None):
    """The material of the record (:data:`ELASTICITY`, :data:`SLIP`; MPa and seconds), or that of
    another ``slip`` (as :data:`SLIP`: one of :data:`OTHER_LAWS`)."""
    from dataclasses import replace

    from morphogen.homogenization import Material
    from morphogen.homogenization.crystal import CrystalPlasticity

    families = tuple((name, (0, 0, 0, 0, 0, k, n)) for name, (k, n) in (slip or SLIP).items())
    return replace(Material.hexagonal(*ELASTICITY),
                   crystal_plasticity=CrystalPlasticity(families, c_over_a=RATIO))  # fmt: skip


def flow_stress(cell: IceCell, rates=RATES, *, strain: float = 4e-3, increments: int = 8,
                tol: float = 1e-3, newton_tol: float = 1e-3, monitor=None, slip=None,
                **options) -> dict:  # fmt: skip
    """The mean stress of a cell pulled along z at the strain ``rates`` in turn, free of mean stress
    along its other components, each rate held over ``strain`` in ``increments`` steps, shorter at
    first. Returns the ``stresses`` (MPa, one per rate: the last of each), the ``path`` (the strains
    and stresses of every step) and the ``drift`` of the stress over the last step of each rate.
    ``slip``: another law (:func:`ice`).
    ``options``: those of :class:`~morphogen.homogenization.fft_nonlinear.NonlinearFFTProblem`."""
    from morphogen.homogenization import Material
    from morphogen.homogenization.fft_nonlinear import NonlinearFFTProblem
    from morphogen.homogenization.paths import LoadingPath
    from morphogen.image import VoxelImage
    from morphogen.orientations import matrix_to_euler

    share = (np.arange(1, increments + 1) / increments) ** 2  # the steps grow linearly
    times, strains = [0.0], [0.0]
    for rate in rates:
        times += (times[-1] + share * strain / rate).tolist()
        strains += (strains[-1] + share * strain).tolist()
    values = np.zeros((len(times), 6))
    values[:, 2] = strains
    path = LoadingPath(tuple(times), values, (False, False, True, False, False, False),
                       increments=(1,))  # fmt: skip
    materials = {0: ice(slip), 1: Material(void=True)}
    if cell.solid.all():
        del materials[1]
    image = VoxelImage(np.where(cell.solid, 0, 1).astype(np.uint8), periodic=True)
    grains = np.where(cell.solid, cell.crystal, 0).astype(np.int32)
    problem = NonlinearFFTProblem(image, materials, grains=grains,
                                  orientations=matrix_to_euler(cell.axes), tol=tol,
                                  newton_tol=newton_tol, **options)  # fmt: skip
    result = problem.run(path, monitor=monitor)
    stress = np.asarray(result.stress)[:, 2]
    # the solver may divide a step: the ends of the rates are found by their strains
    along = np.asarray(result.strain)[:, 2]
    last = [int(np.argmin(np.abs(along - (k + 1) * strain))) for k in range(len(rates))]
    return {"rates": list(rates), "stresses": stress[last].tolist(),
            "drift": [float(stress[i] / stress[i - 1] - 1) for i in last],
            "path": {"strain": along.tolist(), "stress": stress.tolist()}}  # fmt: skip


def uniform_strain(axes, strain_rate, slip=None) -> dict[str, float]:
    """A dense polycrystal of crystals of ``axes`` (n x 3 x 3, equal volumes) whose crystals would
    all flow at the ``strain_rate`` of the whole (3 x 3, no change of volume), after Taylor: the
    ``stress`` that this takes along z when the polycrystal bears no other (the power of the slips
    over the strain rate along z), and the ``bound`` that no stress of the polycrystal can pass.

    The potential of a polycrystal is at most the mean ``W`` of those of its crystals at the uniform
    strain rate, and the power of a law whose exponents are at least ``n`` is at most ``(1 + 1/n)``
    times its potential: the stress is at most ``(1 + 1/n) W`` over the strain rate along z.
    ``slip``: another law (:func:`ice`)."""
    from morphogen.homogenization.crystal import slip_systems

    schmid, strength, power = [], [], []
    for family, (k, n) in (slip or SLIP).items():
        for a, b in zip(*slip_systems(family, RATIO), strict=True):
            schmid.append(0.5 * (np.outer(a, b) + np.outer(b, a)))
            strength.append(k)
            power.append(n)
    r2, r6 = np.sqrt(2.0), np.sqrt(6.0)
    basis = np.zeros((5, 3, 3))  # orthonormal, of the symmetric tensors without trace
    basis[0] = np.diag([1, -1, 0]) / r2
    basis[1] = np.diag([-1, -1, 2]) / r6
    for k, (i, j) in enumerate(((0, 1), (0, 2), (1, 2)), start=2):
        basis[k, i, j] = basis[k, j, i] = 1 / r2
    p = np.einsum("aij,sij->sa", basis, np.array(schmid))
    k, n = np.array(strength), np.array(power)
    rate = np.asarray(strain_rate, dtype=float)
    axes = np.asarray(axes, dtype=float)
    e = np.einsum("aij,gik,kl,gjl->ga", basis, axes, rate, axes)

    def dual(s):  # the potential of the stress less its power, to be least
        return (k / (n + 1) * np.abs(s @ p.T / k) ** (n + 1)).sum(axis=1) - (s * e).sum(axis=1)

    s = e / np.linalg.norm(e, axis=1)[:, None]
    for _ in range(200):
        x = s @ p.T / k
        gradient = (np.sign(x) * np.abs(x) ** n) @ p - e
        if np.abs(gradient).max() <= 1e-9 * np.abs(e).max():
            break
        stiff = np.einsum("gs,sa,sb->gab", n / k * np.abs(x) ** (n - 1), p, p)
        stiff += 1e-12 * np.trace(stiff, axis1=1, axis2=2)[:, None, None] * np.eye(5)
        step = -np.linalg.solve(stiff, gradient[..., None])[..., 0]
        size, slope, now = np.ones(len(s)), (gradient * step).sum(axis=1), dual(s)
        for _ in range(40):
            far = dual(s + size[:, None] * step) > now + 1e-4 * size * slope + 1e-13 * np.abs(now)
            if not far.any():
                break
            size[far] *= 0.5
        s = s + size[:, None] * step
    potential = float(-dual(s).mean())
    return {"stress": float((s * e).sum(axis=1).mean() / rate[2, 2]),
            "bound": float((1 + 1 / n.min()) * potential / rate[2, 2])}  # fmt: skip


def exponent(rates, stresses) -> float:
    """The exponent ``n`` of ``rate = (stress / s0)ⁿ``, fitted to the logarithms."""
    return float(np.polyfit(np.log(stresses), np.log(rates), 1)[0])


__all__ = [
    "ELASTICITY",
    "FILES",
    "GLEN",
    "OTHER_LAWS",
    "RATES",
    "RATIO",
    "SLIP",
    "IceCell",
    "exponent",
    "fetch",
    "flow_stress",
    "glen_stress",
    "ice",
    "polycrystal",
    "read_cell",
    "read_table",
    "sampled",
    "surface_ratio",
    "uniform_strain",
]
