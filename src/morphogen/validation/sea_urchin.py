"""The stereom of a sea urchin: the 24 samples of Jessop et al. (2024) and their scan, against
which :mod:`morphogen.models.stereom` is set.

Jessop et al. (2024) imaged an interambulacral plate of *Cidaris rugosa* by X-ray microscopy and
measured cubes of 160 um of its three stereoms, eight of each: solid fraction, cell, sizes
of the trabeculae and of the pores, area and mean curvature of the interface (their Table 1,
:data:`TABLE`):

* A.-L. Jessop, P. F. W. Millsteed, J. J. K. Kirkensgaard, J. Shaw, P. L. Clode and G. E.
  Schröder-Turk, *Composite material in the sea urchin Cidaris rugosa: ordered and disordered
  micrometre-scale bicontinuous geometries*, J. R. Soc. Interface 21, 20230597 (2024),
  doi:10.1098/rsif.2023.0597;
* the scans: Dryad, doi:10.5061/dryad.wdbrv15vf, CC0, mirrored by Zenodo (:data:`SCAN`: the
  plate at 1.69 um, 2 GB). Download it by hand; :func:`window` reads a part of it in place.

:func:`measures` takes the same quantities on an image, of the scan or of the model: the
largest inscribed radius (their ``m_EDM``) and the mean and the deviation of the covering
radius (``D_CRT``: at each point, the radius of the largest ball of the phase that holds it,
half the local thickness); the area of the interface by Crofton's formula, where the paper fits
Steiner's; the mean curvature, half the difference of those of the two phases, in
which the bias of the voxels cancels. :func:`order` measures how much of a crystal is left: the
share of the power of its spectrum in its strongest peaks, which stays the same in larger
cubes of a crystal, and falls as their volume where the order is of short range.
:func:`connections` counts the struts that meet at the nodes of a network, six in the Primitive
and four in the Diamond one.

:data:`WINDOWS` are cubes of 94 voxels (160 um) of the scan in each stereom, chosen by what
the stereoms are: three (Primitive) or four (Diamond) strong peaks at the angles of their
lattices, or a coarse network without them. They are not the samples of the paper, whose
positions are not given.
"""

from __future__ import annotations

import numpy as np

from morphogen.domain import Domain
from morphogen.image import VoxelImage
from morphogen.models.stereom import Stereom

#: The scan of the plate (name, address, size in bytes, SHA-256 sum)
SCAN = {
    "name": "1_69_inner_interambulacral_plate.tif",
    "url": "https://zenodo.org/records/10549062/files/1_69_inner_interambulacral_plate.tif",
    "size": 1979230022,
    "sha256": "6afe0c615263bc1d9672198c7447a0891f4762d24310cf49b212e22aaa33aeec",
}
#: The size of the voxels of the scan (um)
VOXEL = 1.69
#: The grey level between the two peaks of the histogram of the scan
THRESHOLD = 33124
#: The columns of the tables of the paper (um)
COLUMNS = ("volume_fraction", "cell", "solid_largest", "solid_radius", "solid_deviation",
           "pore_largest", "pore_radius", "pore_deviation", "surface", "curvature")  # fmt: skip
_NAN = float("nan")
#: The eight samples of each stereom, Table 1 of Jessop et al. (2024)
TABLE = {
    "diamond": np.array([
        (0.30, 39, 8.45, 5.43, 1.07, 12.65, 10.07, 1.27, 0.09, 0.0209),
        (0.28, 38, 7.17, 4.79, 0.84, 14.04, 10.07, 1.38, 0.10, 0.0376),
        (0.29, 37, 7.37, 4.80, 0.84, 12.98, 9.66, 1.27, 0.10, 0.0484),
        (0.40, 38, 9.71, 6.48, 1.11, 12.42, 8.82, 1.21, 0.10, 0.0158),
        (0.31, 39, 8.45, 5.46, 1.00, 13.62, 10.00, 1.46, 0.09, 0.0252),
        (0.28, 35, 6.97, 4.52, 0.81, 12.65, 9.04, 1.35, 0.11, 0.0509),
        (0.28, 33, 6.76, 4.36, 0.79, 11.95, 8.69, 1.25, 0.11, 0.0277),
        (0.36, 37, 8.45, 6.03, 1.01, 13.94, 8.99, 1.43, 0.11, 0.0090),
    ]),
    "primitive": np.array([
        (0.37, 23, 9.71, 7.25, 1.22, 13.52, 10.29, 1.44, 0.09, 0.0199),
        (0.38, 25, 10.82, 7.70, 1.40, 15.67, 10.98, 1.78, 0.08, 0.0200),
        (0.45, 24, 11.08, 8.44, 1.37, 12.76, 10.17, 1.50, 0.09, 0.0056),
        (0.35, 29, 10.14, 6.98, 1.28, 16.30, 11.63, 2.08, 0.08, 0.0170),
        (0.35, 27, 9.85, 6.82, 1.22, 14.44, 10.76, 1.55, 0.09, 0.0219),
        (0.36, 25, 9.26, 6.68, 1.21, 13.62, 10.35, 1.51, 0.09, 0.0243),
        (0.40, 28, 10.01, 6.31, 1.17, 13.62, 8.80, 1.57, 0.10, 0.0062),
        (0.41, 27, 10.42, 6.91, 1.32, 14.54, 9.31, 1.72, 0.11, 0.0058),
    ]),
    "disordered": np.array([
        (0.45, _NAN, 14.64, 10.64, 1.85, 17.96, 12.53, 2.45, 0.07, 0.0062),
        (0.44, _NAN, 14.64, 10.41, 1.77, 17.48, 12.42, 2.24, 0.07, 0.0049),
        (0.47, _NAN, 14.64, 10.80, 1.96, 16.39, 12.27, 2.28, 0.07, 0.0080),
        (0.51, _NAN, 15.21, 11.43, 1.84, 15.48, 11.10, 2.19, 0.07, 0.0003),
        (0.47, _NAN, 14.93, 10.91, 2.00, 18.89, 11.17, 2.36, 0.07, 0.0024),
        (0.48, _NAN, 15.30, 11.19, 1.96, 14.83, 11.04, 1.91, 0.07, 0.0013),
        (0.49, _NAN, 15.11, 10.94, 1.87, 16.81, 11.75, 2.37, 0.07, 0.0005),
        (0.51, _NAN, 16.29, 11.47, 1.94, 16.98, 11.80, 2.31, 0.07, 0.0039),
    ]),
}  # fmt: skip
#: First voxels (page, row and column of the scan) of cubes of 94 voxels in each stereom
WINDOWS = {
    "primitive": ((0, 564, 852), (94, 846, 664), (282, 846, 476), (564, 658, 476),
                  (658, 752, 476)),
    "diamond": ((94, 658, 288), (282, 564, 852), (752, 282, 852), (752, 564, 288)),
    "disordered": ((0, 282, 664), (94, 376, 664), (282, 376, 288), (470, 282, 476),
                   (658, 188, 288)),
}  # fmt: skip
#: Peaks of the spectrum of each stereom (pairs of opposite ones)
PEAKS = {"primitive": 3, "diamond": 4, "disordered": 4}


def window(path, start, size=94) -> VoxelImage:
    """The calcite (1) of a part of the scan, from its voxel ``start`` (page, row, column),
    ``size`` voxels wide (one number or three): the largest piece of what is brighter than
    :data:`THRESHOLD`, its closed voids filled (specks of noise). The axes of the image are
    those pages, rows and columns. Needs Pillow (it comes with ``morphogen[plot]``)."""
    from PIL import Image
    from scipy import ndimage

    z, y, x = (int(v) for v in start)
    nz, ny, nx = (int(v) for v in np.broadcast_to(size, 3))
    solid = np.empty((nz, ny, nx), dtype=bool)
    with Image.open(path) as stack:
        width, height = stack.size
        if min(z, y, x) < 0 or z + nz > stack.n_frames or y + ny > height or x + nx > width:
            raise ValueError(f"window: beyond the scan ({stack.n_frames}, {height}, {width})")
        for k in range(nz):
            stack.seek(z + k)
            solid[k] = np.asarray(stack.crop((x, y, x + nx, y + ny))) > THRESHOLD
    pieces, _ = ndimage.label(solid)
    solid = pieces == 1 + np.argmax(np.bincount(pieces.ravel())[1:])
    pieces, _ = ndimage.label(~solid, np.ones((3, 3, 3)))
    solid = pieces != 1 + np.argmax(np.bincount(pieces.ravel())[1:])
    return VoxelImage(solid.astype(np.uint8), spacing=(VOXEL,) * 3, periodic=False)


def sample(kind: str, seed: int, size: int = 94, voxel: float = VOXEL, **layer) -> VoxelImage:
    """A cube of ``size`` voxels of the model of one stereom (``primitive``, ``diamond`` or
    ``disordered``), with other parameters of its layer if any."""
    domain = Domain.cube(size * voxel, periodic=False, unit="um")
    return Stereom(layers=({"type": kind, **layer},)).generate(domain, seed).voxelize(size)


def measures(image: VoxelImage, *, conduction: bool = False) -> dict[str, float]:
    """The quantities of :data:`TABLE` on an image (but the cell), the Euler characteristic
    per unit volume and, with ``conduction``, the conductivity of the calcite and of the pores
    alone over that of their material (means of the three axes)."""
    from morphogen.analysis.morphology import euler_characteristic, granulometry
    from morphogen.analysis.surface import specific_surface
    from morphogen.analysis.topology import mean_curvature_density
    from morphogen.homogenization.tortuosity import tortuosity_factor

    data = np.asarray(image.data)
    out = {"volume_fraction": float((data == 1).mean())}
    for phase, name in ((1, "solid"), (0, "pore")):
        radius = 0.5 * granulometry(image, phase).thickness[data == phase]
        out |= {f"{name}_largest": float(radius.max()), f"{name}_radius": float(radius.mean()),
                f"{name}_deviation": float(radius.std())}  # fmt: skip
    surface = specific_surface(image, 1)
    bend = [mean_curvature_density(image, phase) for phase in (1, 0)]
    volume = float(np.prod(np.multiply(data.shape, image.spacing)))
    out |= {"surface": surface, "curvature": 0.5 * (bend[0] - bend[1]) / surface,
            "euler": euler_characteristic(image, 1) / volume}  # fmt: skip
    if conduction:
        for phase, name in ((1, "solid"), (0, "pore")):
            along = tortuosity_factor(image, {phase: 1.0}).diffusivity
            out[f"{name}_conduction"] = float(np.mean(list(along.values())))
    return out


def order(image: VoxelImage, peaks: int) -> float:
    """The share of the power of the spectrum of a cube (between wavelengths of 8 and 83 um,
    through a Hann window) in its ``peaks`` strongest pairs of opposite peaks (between 13 and
    67 um; each 5 wave numbers of the cube wide)."""
    data = np.asarray(image.data, dtype=float)
    n = data.shape[0]
    if data.shape != (n, n, n):
        raise ValueError("order: a cube of voxels")
    taper = np.hanning(n + 2)[1:-1]
    taper = taper[:, None, None] * taper[None, :, None] * taper[None, None, :]
    power = np.abs(np.fft.fftn((data - data.mean()) * taper)) ** 2
    wave = np.fft.fftfreq(n, image.spacing[0])
    size = np.sqrt(wave[:, None, None] ** 2 + wave[None, :, None] ** 2 + wave[None, None, :] ** 2)
    total = power[(size > 0.012) & (size < 0.12)].sum()
    left = np.where((size > 0.015) & (size < 0.075), power, 0.0)
    near = np.stack(np.meshgrid(*[np.arange(-4, 5)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    core = near[np.abs(near).max(axis=1) <= 2]
    found = 0.0
    for _ in range(peaks):
        top = np.array(np.unravel_index(int(left.argmax()), left.shape))
        found += 2.0 * power[tuple(((top + core) % n).T)].sum()
        for sign in (1, -1):
            left[tuple(((sign * top + near) % n).T)] = 0.0
    return float(found / total)


def connections(image: VoxelImage, phase: int = 1, margin: int = 8) -> dict[str, float]:
    """The struts that meet at the nodes of the network of a phase, on its skeleton: their mean
    number (``struts``), the shares of the nodes of 3, 4, 5, and 6 struts or more (``three``,
    ``four``, ``five``, ``more``) and the nodes per unit volume (``nodes``). The junctions of
    the skeleton closer than the largest ball centred on one of them are one node; the nodes less
    than ``margin`` voxels from the faces are left out. Needs scikit-image
    (``morphogen[surface]``)."""
    from collections import Counter

    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    from skimage.morphology import skeletonize

    mask = np.asarray(image.data) == phase
    voxel = np.asarray(image.spacing, dtype=float)
    around = np.ones((3, 3, 3), dtype=int)
    radius = ndimage.distance_transform_edt(mask, sampling=voxel)
    skeleton = skeletonize(mask).astype(bool)
    neighbours = ndimage.convolve(skeleton.astype(int), around, mode="constant") - 1
    junction = skeleton & (neighbours >= 3)
    label, n = ndimage.label(junction, around)
    if n == 0:
        raise ValueError("connections: the skeleton of the phase has no junction")
    center = np.array(ndimage.center_of_mass(junction, label, np.arange(1, n + 1)))
    size = radius[tuple(center.round().astype(int).T)]
    pairs = cKDTree(center * voxel).query_pairs(size.max(), output_type="ndarray")
    apart = np.linalg.norm((center[pairs[:, 0]] - center[pairs[:, 1]]) * voxel, axis=1)
    pairs = pairs[apart < size[pairs].max(axis=1)]
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    n_nodes, node = connected_components(graph, directed=False)
    node_at = np.concatenate([[0], node + 1])[label]
    # the struts: what is left of the skeleton, by the nodes that each touches
    strut, n_struts = ndimage.label(skeleton & ~junction, around)
    length = np.bincount(strut.ravel(), minlength=n_struts + 1) * voxel.mean()
    inner = np.zeros(mask.shape, dtype=bool)
    inner[1:-1, 1:-1, 1:-1] = True
    leaving = set(np.unique(strut[~inner]).tolist())
    ends: dict[int, set] = {}
    for at in np.argwhere(ndimage.binary_dilation(junction, around) & (strut > 0)):
        near = node_at[tuple(slice(max(a - 1, 0), a + 2) for a in at)]
        ends.setdefault(int(strut[tuple(at)]), set()).update(near[near > 0].tolist())
    count: Counter = Counter()
    for k, touched in ends.items():
        # one node only: a strut cut by a face or a blind one, not a loop within the node
        if len(touched) > 1 or k in leaving or length[k] > size.mean():
            count.update(touched)
    place = np.stack([np.bincount(node, c) for c in center.T], axis=1)
    place /= np.bincount(node)[:, None]
    kept = ((place > margin) & (place < np.array(mask.shape) - margin)).all(axis=1)
    struts = np.array([count[k + 1] for k in range(n_nodes)])[kept]
    volume = float(np.prod((np.array(mask.shape) - 2 * margin) * voxel))
    struts = struts[struts >= 3]
    return {
        "struts": float(struts.mean()),
        "three": float((struts == 3).mean()),
        "four": float((struts == 4).mean()),
        "five": float((struts == 5).mean()),
        "more": float((struts > 5).mean()),
        "nodes": len(struts) / volume,
    }
