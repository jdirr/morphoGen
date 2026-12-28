"""A polyurethane foam scanned while it is compressed: its struts found in the scan, compressed as a
frame, and set against the load measured and the later scans.

**The data.** Ruf & Steeb (2023, DaRUS-3010, CC BY 4.0) scanned a cylinder of open-cell reticulated
polyurethane foam (10 pores per inch, 52 mm across, 50 mm high, its ends glued) at 0, 5, 10, 15, 20
and 25 mm of compression and back at 0, in voxels of 74.8 µm, and then compressed it to 30 mm while
they recorded the force. The record holds the images of each step, gray and segmented (44.4 mm of
the height at rest, without the glued ends), and the curve. :func:`fetch` gets them,
:func:`read_scan` and :func:`read_gray` read the images, :func:`load_curve` the curve.

**The polymer in the scan.** The segmented image at rest holds 4.7 % of solid, but a foam of 25
kg/m³ (its data sheet) of a polymer of 1200 kg/m³ holds 2.1 %: the struts, about three voxels wide,
are blurred, and the threshold keeps their blur. The gray levels settle it: their sum above the
level of the air, over the rise from the air to the solid, does not depend on the blur
(:func:`solid_content`, :data:`AIR`, :data:`SOLID`), and gives 2.07 %. The struts are measured on it
(:func:`network`, :mod:`morphogen.analysis.strut_network`).

**The compression** (:func:`compress`): the struts between the two end faces of the image, each in a
few beams of the section found along it, in large rotations
(:mod:`morphogen.lattices.nonlinear`), one face held and the other brought down. The polymer is
elastic, and the struts do not touch: the comparison ends where the foam densifies. The record does
not give the Young's modulus of the polymer. The load is proportional to it, so that it is the one
number to be fitted: the shape of the curve, and where along its height the foam crushes
(:func:`solid_profile` of the scans, :func:`strut_profile` of the frame), are predicted.

**Another foam of the same kind.** Gong, Kyriakides & Jang (2005) measured polyester urethane foams
of 3 to 100 pores per inch and a ligament of one of them: :data:`LIGAMENT`, its Young's modulus.
Their ligaments have a three-pointed section and thicken towards the nodes, where the beams cross:
:func:`core_frame` takes their shape in place of that of the scan (``crossing``), and
:func:`kelvin_modulus` is the modulus of their model.

Gong, L., Kyriakides, S., Jang, W.-Y. (2005). Compressive response of open-cell foams. Part I:
Morphology and elastic properties. *Int. J. Solids Struct.* 42, 1355–1379.

Ruf, M., Steeb, H. (2023). In situ micro-XRCT data set of an open-cell polyurethane foam sample
under uniaxial compression load. DaRUS, doi:10.18419/darus-3010.
"""

from __future__ import annotations

import io
import re
import tarfile

import numpy as np

_FILE = "https://darus.uni-stuttgart.de/api/access/datafile/{}?file=/{}"
#: The files of the record used here: their addresses, sizes in bytes and SHA-256 sums
FILES = {
    "t0": (_FILE.format(135843, "t0_segmented.tar.gz"), 6027010,
           "f17a0ab2df884d3b68b21bc932b8476ba57e794493cb0e97248eb66be5be09f9"),
    "t1": (_FILE.format(135844, "t1_segmented.tar.gz"), 5700694,
           "3e732786663ba36dff14ea32f4a6fab1d56a47222e60aaa82b934ff41d864f7e"),
    "t2": (_FILE.format(135846, "t2_segmented.tar.gz"), 5568111,
           "699b09ac5a61308652e7e67b38a3f21b0e3ac8aab4cb16be7d69c95dc028e3c1"),
    "t3": (_FILE.format(135845, "t3_segmented.tar.gz"), 5346722,
           "18335a1d784bd3f3d577e5ec74ed4d70717bfafcb391be067fb10cfb930f4798"),
    "t4": (_FILE.format(135847, "t4_segmented.tar.gz"), 5254809,
           "de70607675b491d6d0a3b08de4827c337dbffe65c58386cca3fa627b7a24b09a"),
    "t5": (_FILE.format(135842, "t5_segmented.tar.gz"), 5177878,
           "f03e215db9cd11bd67dd65407e6f0145c1960b94d947129220e51943fc0dfd04"),
    "t6": (_FILE.format(135848, "t6_segmented.tar.gz"), 5983273,
           "49616ccd30bb75e892912b4dc1db57c3f23b8761477c0b0047e74e1b86f7be8f"),
    "gray": (_FILE.format(134577, "t0_reconstructed.tar.gz"), 818714380,
             "d5371cce00d941fd79555dab268dc1b27769af3d5e94960a633ae9bdbfbd7330"),
    "curve": (_FILE.format(134563, "utm_data_compression_test.tab"), 8553599,
              "9fa18c9d321d65c1ba8521d2cb3901f60d20c9d34671ca3afe11819ff1148273"),
}  # fmt: skip
#: The compression of each scan (mm)
SCANS = {"t0": 0.0, "t1": 5.0, "t2": 10.0, "t3": 15.0, "t4": 20.0, "t5": 25.0, "t6": 0.0}
#: The specimen (mm): its diameter and its height between its glued ends
DIAMETER, HEIGHT = 52.0, 50.0
#: The edge of the voxels (mm)
VOXEL = 0.074803
#: The first slice, row and column of the gray image that the segmented one keeps (found by
#: sliding one over the other)
OFFSET = (70, 110, 110)
#: The gray levels of the air (the median away from the struts) and of the polymer (the voxels
#: four voxels deep in the thickest nodes)
AIR, SOLID = 9070.0, 17200.0
#: The densities (kg/m³) of the foam (its data sheet) and of polyurethane
DENSITY = {"foam": 25.0, "polyurethane": 1200.0}
#: Gong et al. (2005): the Young's modulus (MPa) of a ligament of a polyester urethane foam, "of
#: qualitative value"; the bending stiffness of their three-pointed section over that of the disc
#: of the same area; the volume of the beams of their model, which cross in the nodes, over that
#: of a foam of 2.07 % of solid
LIGAMENT, THREE_POINTED, CROSSING = 69.0, 0.1338 * 4 * np.pi, 1.48


def fetch(names, directory, *, timeout: float = 600.0, largest: float = 5e7) -> dict:
    """The files ``names`` of the record (:data:`FILES`) in ``directory``, checked against their
    SHA-256 sums; their paths by name. The gray image (819 MB) needs a larger ``largest``."""
    from morphogen.validation._records import fetch_files

    return fetch_files(FILES, names, directory, timeout=timeout, largest=largest)


def _slices(path, crop=(slice(None), slice(None))):
    """The slices of an archive of TIFF files in the order of their numbers."""
    from morphogen.io.tiff import _tifffile

    tifffile = _tifffile()
    slices = {}
    with tarfile.open(path) as archive:
        for member in archive:
            number = re.search(r"(\d+)\.tiff?$", member.name)
            if member.isfile() and number:
                data = tifffile.imread(io.BytesIO(archive.extractfile(member).read()))
                slices[int(number.group(1))] = data[crop].copy()
    if not slices:
        raise ValueError(f"{path}: no TIFF slice")
    return [slices[number] for number in sorted(slices)]


def read_scan(path) -> np.ndarray:
    """A segmented scan: True in the foam, its slices along the height first (the compression
    brings its last slices towards the first). Needs ``tifffile``."""
    data = np.stack(_slices(path))
    return data == data.max()


def read_gray(path, shape=(593, 751, 751)) -> np.ndarray:
    """The gray image at rest, cut to the ``shape`` of the segmented one (:data:`OFFSET`)."""
    crop = tuple(slice(o, o + n) for o, n in zip(OFFSET[1:], shape[1:], strict=True))
    data = _slices(path, crop)[OFFSET[0] : OFFSET[0] + shape[0]]
    return np.stack(data)


def solid_content(gray, *, air: float = AIR, solid: float = SOLID) -> np.ndarray:
    """The share of polymer in each voxel, from its gray level: 0 at the level of the air, 1 at
    that of the polymer, linear between them and beyond (the noise averages out in sums)."""
    out = np.asarray(gray, dtype=np.float32) - np.float32(air)
    out /= np.float32(solid - air)
    return out


def _disc(shape, radius: float) -> np.ndarray:
    y, x = np.indices(shape)
    return np.hypot(y - (shape[0] - 1) / 2, x - (shape[1] - 1) / 2) <= radius


def solid_profile(image, *, radius: float | None = None) -> np.ndarray:
    """The share of solid in each slice of a scan (segmented, or :func:`solid_content`), within
    ``radius`` voxels of the axis (None: 0.93 of the half-width, inside the foam)."""
    image = np.asarray(image)
    inside = _disc(image.shape[1:], 0.465 * image.shape[1] if radius is None else radius)
    return np.array([float(part[inside].mean(dtype=float)) for part in image])


def load_curve(path) -> dict[str, np.ndarray]:
    """The compression test: the ``time`` (s), the ``displacement`` (mm) and ``force`` (N), the
    nominal ``strain`` and ``stress`` (kPa) while the foam is compressed (to 30 mm in an hour)."""
    table = np.loadtxt(path, skiprows=1, usecols=(0, 1, 2))
    table = table[: int(np.argmax(table[:, 1])) + 1]
    area = np.pi * DIAMETER**2 / 4
    return {"time": table[:, 0], "displacement": table[:, 1], "force": table[:, 2],
            "strain": table[:, 1] / HEIGHT, "stress": 1e3 * table[:, 2] / area}  # fmt: skip


def network(scan, content=None, *, merge: float = 0.5):
    """The struts of a scan (:func:`~morphogen.analysis.strut_network.strut_network`), in mm, the
    height first: their sections measured on the ``content`` of the voxels (None: on the segmented
    image), the free ends kept on the two end faces, the nodes closer than ``merge`` one node."""
    from morphogen.analysis.strut_network import strut_network

    return strut_network(np.asarray(scan).astype(np.uint8), content=content, reach=4, merge=merge,
                         keep=("x-", "x+"), spacing=VOXEL)  # fmt: skip


def flare(position) -> np.ndarray:
    """The area of the section of a ligament over that at its middle, at a ``position`` from the
    middle over the length between the nodes (-0.5 to 0.5): 6.6 at the nodes (Gong et al. 2005)."""
    x = np.asarray(position, dtype=float) ** 2
    return 86.0 * x**2 + x + 1.0


def kelvin_modulus(density: float, elongation: float = 1.0, *, poisson: float = 0.49) -> float:
    """The Young's modulus of a foam along its rise over that of its polymer, by the model of Gong
    et al. (2005): Kelvin's cells ``elongation`` times as high as they are wide (1 to 1.3, where
    their fit of the ``density`` gives the values of their Table 6 within 2 %), their ligaments
    beams of three-pointed section that thicken as :func:`flare`, sheared as well as bent."""
    if not 1.0 <= elongation <= 1.3:
        raise ValueError(f"elongation: 1 to 1.3, got {elongation!r}")
    if not 0.0 < density < 0.1:
        raise ValueError(f"density: the share of solid of a foam, below 0.1, got {density!r}")
    fits = (1.0, 1.1, 1.2, 1.3)  # density = scale * (radius at the middle over length) ** power
    power = np.interp(elongation, fits, (1.7392, 1.7426, 1.7433, 1.7449))
    scale = np.interp(elongation, fits, (0.1803, 0.1791, 0.1637, 0.1580))
    square = (density / scale) ** (2 / power)
    area, inertia = np.sqrt(3) - np.pi / 2, 0.1338  # over the radius squared, the area squared
    bending, axial, shear = 0.0168241, 0.654375, 2 * 1.24 * (1 + poisson)
    rise = np.arctan(elongation)
    stretch = axial * (np.sin(rise) ** 2 + shear * np.cos(rise) ** 2)
    return float(inertia * area**2 * np.sin(rise) * square**2
                 / (bending + 2 * inertia * area * stretch * square))  # fmt: skip


def core_frame(struts, *, radius: float | None = None, height=None, pieces: int = 2,
               thinnest: float = 0.03, young: float = 1.0, poisson: float = 0.45,
               crossing: float | None = None):  # fmt: skip
    """The frame of the struts of a :func:`network` between two platens: those within ``radius``
    (mm) of the axis (None: all) and between the ``height`` (mm: two numbers; None: the end faces),
    each cut in ``pieces``, no beam thinner than ``thinnest`` (mm: a third of a voxel), the parts
    that do not carry left out. The height is the third axis of the frame; its ``metadata`` hold
    the nodes at the ``bottom`` and at the ``top``.

    ``crossing``: None for the sections of the scan, where the struts that meet in a node share its
    volume. A number for the shape that Gong et al. (2005) measured along the ligaments of such
    foams, :func:`flare`, the beams of a strut holding that many times its volume, since they
    cross in the nodes (:data:`CROSSING`); it needs several ``pieces``."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from morphogen.lattices.buckling import StrutFrame

    points, beams, radii, owner = struts.pieces(pieces)
    if crossing is not None:
        lengths = np.linalg.norm(points[beams[:, 1]] - points[beams[:, 0]], axis=1)
        whole = np.bincount(owner, lengths)[owner]
        ahead = np.cumsum(lengths) - lengths  # the pieces of a strut follow one another
        first = np.flatnonzero(np.r_[True, np.diff(owner) != 0])
        along = ahead - np.repeat(ahead[first], np.diff(np.r_[first, len(owner)]))
        shape = flare((along + 0.5 * lengths) / whole - 0.5)
        volume = np.bincount(owner, np.pi * radii**2 * lengths)[owner]
        shape *= crossing * volume / np.bincount(owner, shape * lengths)[owner]
        radii = np.sqrt(shape / np.pi)
    z = points[:, 0]
    low, high = (z.min(), z.max()) if height is None else height
    if height is None:  # the ends of the struts on the faces lie within a voxel of them
        low, high = low + VOXEL, high - VOXEL
    centre = 0.5 * (points[:, 1:].min(axis=0) + points[:, 1:].max(axis=0))
    from_axis = np.hypot(*(points[:, 1:] - centre).T)
    inside = (z > low) & (z < high)
    keep = inside[beams].any(axis=1)
    if radius is not None:
        keep &= (from_axis[beams] <= radius).all(axis=1)
    beams, radii = beams[keep], radii[keep]
    while len(beams):  # the loose ends, then the parts apart from the largest
        loose = (np.bincount(beams.ravel(), minlength=len(points)) == 1) & inside
        keep = ~loose[beams].any(axis=1)
        if keep.all():
            break
        beams, radii = beams[keep], radii[keep]
    if not len(beams):
        raise ValueError("core_frame: no strut between the platens")
    links = coo_matrix((np.ones(len(beams)), (beams[:, 0], beams[:, 1])), shape=(len(points),) * 2)
    label = connected_components(links, directed=False)[1][beams[:, 0]]
    keep = label == np.bincount(label).argmax()
    beams, radii = beams[keep], radii[keep]
    used, beams = np.unique(beams, return_inverse=True)
    nodes = points[used][:, [1, 2, 0]]
    ends = {"bottom": np.flatnonzero(nodes[:, 2] <= low),
            "top": np.flatnonzero(nodes[:, 2] >= high), "height": float(high - low),
            "radius": float(radius if radius is not None else from_axis[used].max())}  # fmt: skip
    if not len(ends["bottom"]) or not len(ends["top"]):
        raise ValueError("core_frame: no strut reaches the two platens")
    return StrutFrame(nodes, beams.reshape(-1, 2), np.maximum(radii, thinnest), young, poisson, 1.0,
                      metadata=ends)  # fmt: skip


def compress(frame, strain: float, *, steps: int = 20, area: float | None = None, monitor=None,
             **options) -> dict:  # fmt: skip
    """The compression of a :func:`core_frame` to a nominal ``strain``: the nodes of its bottom
    held, those of its top brought down without turning. Returns the ``strain`` and the ``stress``
    of the steps (the force over ``area``, by default that of the disc of its radius, for its
    Young's modulus), the ``path`` (:class:`~morphogen.lattices.nonlinear.FramePath`) and the
    ``solver``. ``options``: those of :meth:`~morphogen.lattices.nonlinear.NonlinearFrame.path`."""
    from morphogen.lattices.nonlinear import NonlinearFrame

    solver = NonlinearFrame(frame, elements=1, joints="none")
    ends = frame.metadata
    fixed = {solver.dof(i, c): 0.0 for i in ends["bottom"] for c in range(6)}
    fixed.update({solver.dof(i, c): 0.0 for i in ends["top"] for c in (0, 1, 3, 4, 5)})
    driven = {solver.dof(i, 2): -ends["height"] for i in ends["top"]}
    area = np.pi * ends["radius"] ** 2 if area is None else float(area)
    options = {"tol": 1e-6, **options}
    path = solver.path(fixed, driven, strain, steps=steps, monitor=monitor, **options)
    return {"strain": path.lam, "stress": path.force / ends["height"] / area, "path": path,
            "solver": solver}  # fmt: skip


def strut_profile(frame, translations, bins: int = 10) -> np.ndarray:
    """The volume of the struts in ``bins`` equal parts of the height between the platens, once its
    nodes have moved by ``translations`` (nodes x 3), over the volume of each part (of the disc
    of the radius of the frame): the profile of a scan, from the first slice to the last."""
    x = frame.nodes + np.asarray(translations)
    ends = frame.metadata
    low, high = x[ends["bottom"], 2].max(), x[ends["top"], 2].min()
    volume = np.pi * frame.radii**2 * frame.lengths()
    cuts = np.linspace(low, high, bins + 1)
    out = np.zeros(bins)
    for t in (np.arange(8) + 0.5) / 8:  # each beam spread over eight points of its length
        z = (1 - t) * x[frame.struts[:, 0], 2] + t * x[frame.struts[:, 1], 2]
        out += np.histogram(z, cuts, weights=volume / 8)[0]
    return out / (np.pi * ends["radius"] ** 2 * (high - low) / bins)


__all__ = [
    "AIR",
    "DENSITY",
    "DIAMETER",
    "FILES",
    "HEIGHT",
    "OFFSET",
    "SCANS",
    "SOLID",
    "VOXEL",
    "compress",
    "core_frame",
    "fetch",
    "load_curve",
    "network",
    "read_gray",
    "read_scan",
    "solid_content",
    "solid_profile",
    "strut_profile",
]
