"""Thin walls of 316L stainless steel built by laser directed energy deposition: thirteen
coupons of one shape, their toolpaths and their tomographies (Gonzalez-Val et al. 2021),
fetched at run time from Zenodo, and the cracks that morphoGen measures in them, shipped.

**The record.** Zenodo record 5031586 (doi:10.5281/zenodo.5031586, CC BY 4.0), the Metal
Additive Manufacturing Open Repository of the European project INTEGRADDE, holds coupons
built by four partners and scanned by CEA. morphoGen reads the thirteen of AIMEN, in
``CC-Coupons-AIMEN.zip`` (11.9 GB): of each, its toolpath (``Path planning/Cc_<n>.aml``,
AutomationML) and its tomography (``Testing/Cc_<n>.raw``, unsigned 16-bit integers, the
slices along the height the slowest axis, 100 or 105 µm per voxel as the picture beside it
says). :func:`fetch` reads the members that it needs out of the archive by HTTP range
requests (0.3 to 0.4 GB per coupon), checked against their SHA-256 sums.

**The coupons.** A wall one bead thick, 50 mm high, closed on itself: an arc of 180° on a
radius of 41 mm, closed by a side with a notch, 233.6 mm around, deposited at 850 W and
6 mm/s in 72 layers of 0.70 mm or at 650 W and 10 mm/s in 109 layers of 0.46 mm (coupon 2:
650 W, 6 mm/s, 72 layers). What differs between them (:data:`COUPONS`): the direction of
travel, reversed at each layer or always the same; the places where the layers start,
stacked at mid-arc or scattered around the loop; and, for coupons 2 and 3, a laser power
driven by a controller. The record reports neither cracks nor mechanical tests.

**The measurements.** :func:`wall` lays the toolpath of a coupon on its tomography and
straightens the wall (:mod:`morphogen.analysis.wall_scans`); :func:`cracks` averages the
grey levels over the middle 1.2 mm of its thickness and finds the dark lines of this sheet
over the arc (:mod:`morphogen.analysis.crack_maps`), from 2 mm above its foot to 2.5 mm
below its top (:data:`WINDOW`), without the 12 mm about mid-arc where the starts are
stacked, and the bright lines found by the same search, the false ones to expect;
:func:`depths` then finds how far each crack goes through the wall. :func:`crack_map` and
:func:`crack_depths` return what was found so, shipped (``data/ded_cracks.csv``).

**The process logs.** Four of the coupons (:data:`LOGS`) have a log (HDF5, 0.4 to 0.6 GB, most
of it images of the melt pool) with the position of the laser, its power and four
thermocouples on the plate, whose places the record does not give. :func:`read_log` reads one
(h5py needed); :func:`first_layers` and :func:`plate_temperatures` return what morphoGen keeps
of them, shipped (``data/ded_first_layers.csv``, ``data/ded_plate.csv``): the path and the
rises of the thermocouples during the first layers, every 0.5 s, and their medians over
each layer of the whole build. :mod:`morphogen.laser.deposition_heat` finds where they were.

Gonzalez-Val, C., Lodeiro, B., Diez, M. (2021). Metal Additive Manufacturing Open
Repository, version 2.0. Zenodo, doi:10.5281/zenodo.5031586 (CC BY 4.0).
"""

from __future__ import annotations

import csv
import struct
import urllib.request
import zipfile
import zlib
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

from morphogen.validation._remote import opened
from morphogen.validation.alsi_foam import RangesRefused, RemoteFile, _digest, _request

#: The Zenodo record, its DOI and its licence
RECORD = 5031586
DOI = "10.5281/zenodo.5031586"
LICENCE = "CC BY 4.0"
#: The archive of the coupons and its size in bytes
ARCHIVE = "CC-Coupons-AIMEN.zip"
ARCHIVE_SIZE = 11892069156
URL = "https://zenodo.org/api/records/5031586/files/{}/content"
SOURCE = (
    "C. Gonzalez-Val, B. Lodeiro, M. Diez (2021), Metal Additive Manufacturing Open "
    "Repository, version 2.0, Zenodo, doi:10.5281/zenodo.5031586, CC BY 4.0"
)


@dataclass(frozen=True)
class Coupon:
    """A coupon: the laser ``power`` (W), the ``speed`` (mm/s), the number of ``layers`` and
    their height ``layer`` (mm) of its toolpath; ``alternate``: the travel reversed at each
    layer; ``stacked``: the layers started above each other; ``controlled``: the power driven
    by a controller; ``cracked``: whether its wall is cracked (measured by morphoGen); the
    voxels of its tomography and their size (mm); the SHA-256 sums of its tomography and of
    its toolpath."""

    power: float
    speed: float
    layers: int
    layer: float
    alternate: bool
    stacked: bool
    controlled: bool
    cracked: bool
    voxels: tuple[int, int, int]
    voxel: float
    scan_sum: str
    path_sum: str


#: The thirteen coupons
COUPONS = {
    1: Coupon(
        850.0,
        6.0,
        72,
        0.7,
        True,
        True,
        False,
        False,
        (845, 464, 476),
        0.105,
        "99467f9b3b1f3f30174c7e47efb5df39b6c7c53a3f2a539e0317ccdca89cb918",
        "b56df5954d58f99984c3d688ad21dc57ea505c0892421feb3114b1f4fc0a8d23",
    ),
    2: Coupon(
        650.0,
        6.0,
        72,
        0.7,
        True,
        True,
        True,
        False,
        (832, 447, 498),
        0.105,
        "cbfaa2bb1485cfb7659d29f8612dfacf9b7734170dcaf898c9d7893f8cd86cbd",
        "495f90323763787a8d9e39be9c3ccbdcabf2a91c98d94c347d44d4f67c84fcb9",
    ),
    3: Coupon(
        650.0,
        10.0,
        109,
        0.46,
        True,
        True,
        True,
        False,
        (833, 454, 468),
        0.105,
        "275b67aec35c8d6302af81d27064a3fe4dbfbe24fa34711845f9eeae3dcfa2de",
        "db64451bdb27ad541246929f02580634daec40a5d25ad637364856b2293f7914",
    ),
    4: Coupon(
        850.0,
        6.0,
        72,
        0.7,
        True,
        False,
        False,
        False,
        (898, 504, 518),
        0.1,
        "0d96600a3cb4cb7f64b45d008d440a32ce7bbe1cf974ed2885bed06f52fc848f",
        "4cdeee008f9c157f7c4aec6c1ee707bd418095859f3176ce2b609012d3658483",
    ),
    5: Coupon(
        650.0,
        10.0,
        109,
        0.46,
        True,
        False,
        False,
        False,
        (909, 472, 505),
        0.1,
        "3c7a140fdb6804d92cfac99cf75df2ead15487da70a6ccac14262a3d61f50773",
        "92080b397d0598e9fe848f92ee5ba8a3430e69d4760d3cd6c8997808147aa69e",
    ),
    6: Coupon(
        850.0,
        6.0,
        72,
        0.7,
        True,
        True,
        False,
        False,
        (904, 501, 509),
        0.1,
        "e34ae21c9148ad17eff4c1417c9198bf8ea3aaa74d06f4252ae0254d990d3bca",
        "be4d5219c4f8824adadde05f486624e6bc1580b83f75702bf50a60c3e6ef4d3b",
    ),
    7: Coupon(
        850.0,
        6.0,
        72,
        0.7,
        True,
        True,
        False,
        True,
        (888, 464, 481),
        0.1,
        "ccb7870af59006d05664ad817a3526db66704285940ad7b97492852ca67b3a51",
        "202237e920e0cc45940a19915a29d4a6d9371c5d2328c592f46c77cb91fdb4cd",
    ),
    8: Coupon(
        650.0,
        10.0,
        109,
        0.46,
        True,
        True,
        False,
        True,
        (883, 478, 529),
        0.1,
        "9e4cb41df231db713855d9d3c62ffe95b445de8b04a26ab0755389a278a1c480",
        "4cf6ac19e231ff46688fbfff6a22d5f0be44d534c6d970d26885eecaf74bb5d6",
    ),
    9: Coupon(
        850.0,
        6.0,
        72,
        0.7,
        True,
        False,
        False,
        False,
        (860, 455, 498),
        0.1,
        "5cba0a6cac4215a124ac75b2070bc16660441701c0d23f7fd2ed7b8584cb620c",
        "541f41f2b2c755f1181cb4721105ab15154a99a80f30d41553224e417a6f4c71",
    ),
    10: Coupon(
        850.0,
        6.0,
        72,
        0.7,
        True,
        False,
        False,
        True,
        (894, 461, 477),
        0.1,
        "da1857c5bbca8eb5c9f50f710a55a33c549bb3e22d14abddd227bd22bb836054",
        "ad0502594a5827f55d4ede7c987223987e6d657069c18ae89797c9f2cfe5b193",
    ),
    11: Coupon(
        650.0,
        10.0,
        109,
        0.46,
        True,
        False,
        False,
        True,
        (913, 475, 489),
        0.1,
        "cbc3a2316fc49b40ea65d522fa7e761798405c7bbab46f5963e4070d3d636233",
        "bd249e7213d7a8575be27776e175aee5a8d5e2d1c65d421d187517422b139b4d",
    ),
    12: Coupon(
        850.0,
        6.0,
        72,
        0.7,
        False,
        True,
        False,
        True,
        (895, 477, 517),
        0.1,
        "0812183e88c1dc51dac0e98ae4b0bd36eb6f7496a5156ead9c852181235c871b",
        "81e92f6f9b1de57b447b3498ef8502a8e1ba86b2133f54e4c75e319a3b9c0a20",
    ),
    13: Coupon(
        850.0,
        6.0,
        72,
        0.7,
        False,
        False,
        False,
        True,
        (889, 497, 503),
        0.1,
        "5cc4c3f5e784ec1992643c0e27e344ccc7dac3afae9d29c5588709f2c56d8376",
        "7d39a937b8613e851da236546dbdb3dfc2a59b4746c13fd076eefc37650e2222",
    ),
}

#: The coupons whose process logs hold thermocouples: the SHA-256 sums of these logs
LOGS = {
    4: "63c6d1741ae1bbaf03f8467dc3af1498de061dc2236d51f34303aa0c428a4dac",
    5: "66498948a18d2899098cd28be5e3bab13a7a5850b3f1e35ade7dd5dc5906f9f6",
    10: "10157171f2fed820d76f0ec9afc914a88a19e3b500decd3ca09f756a5da6a859",
    11: "59361e36ba77bb417594136e54274a4de2005115bae3068e32383a58682eaa1a",
}
#: The thermocouples of the coupons of :data:`LOGS` that read during the build (one of coupon 5
#: does not follow it)
THERMOCOUPLES = {4: (1, 2, 3, 4), 5: (2, 3, 4), 10: (1, 2, 3, 4), 11: (1, 2, 3, 4)}

#: The part of the wall searched (mm): along the path from the end of the arc, up from its
#: foot and down from its top; the depths averaged, about the path; the deviation of the
#: Gaussian that levels the grey; the middle of the band where the starts are stacked, and
#: its half-width
WINDOW = {"along": (5.0, 124.0), "foot": 2.0, "top": 2.5, "band": (-0.6, 0.6), "flatten": 2.0,
          "seam": (64.6, 6.0)}  # fmt: skip

#: Pairs of coupons of the same toolpath, power and speed, the first sound, the second cracked
TWINS = ((1, 7), (4, 10), (5, 11), (6, 7), (9, 10))


def _coupon(n: int) -> Coupon:
    if n not in COUPONS:
        raise ValueError(f"coupon {n}: one of 1 to {max(COUPONS)}")
    return COUPONS[n]


def fetch(directory, coupons=None, *, scans: bool = True, logs: bool = False, workers: int = 4,
          timeout: float = 120.0) -> dict[int, dict[str, Path]]:  # fmt: skip
    """The toolpaths (``"path"``), with ``scans`` the tomographies (``"scan"``) and with ``logs``
    the process logs that hold thermocouples (``"log"``, :data:`LOGS`) of the ``coupons`` (all by
    default) in ``directory``, fetched where they are missing: each member read out of the archive
    by ``workers`` parallel range requests, inflated and checked. Their paths by coupon."""
    folder = Path(directory)
    coupons = list(COUPONS) if coupons is None else [int(n) for n in np.atleast_1d(coupons)]
    out, missing = {}, []
    for n in coupons:
        c = _coupon(n)
        size = 2 * int(np.prod(c.voxels))
        out[n] = {"path": folder / f"Cc_{n}.aml"}
        members = [("Path planning", out[n]["path"], None, c.path_sum)]
        if scans:
            out[n]["scan"] = folder / f"Cc_{n}.raw"
            members.append(("Testing", out[n]["scan"], size, c.scan_sum))
        if logs and n in LOGS:
            out[n]["log"] = folder / f"Cc_coupon_{n}.hdf5"
            members.append(("Process data", out[n]["log"], None, LOGS[n]))
        for part, path, size_of, total in members:
            there = path.is_file() and (size_of is None or path.stat().st_size == size_of)
            if not (there and _digest(path) == total):
                missing.append((f"Raw/CC-Coupons-AIMEN/{part}/{path.name}", path, total))
    if missing:
        remote = RemoteFile(URL.format(ARCHIVE), ARCHIVE_SIZE, timeout=timeout)
        with opened(remote) as archive:
            for member, path, total in missing:
                _extract(remote, archive.getinfo(member), path, total, workers, timeout)
    return out


def _extract(remote: RemoteFile, info: zipfile.ZipInfo, path: Path, total: str, workers: int,
             timeout: float, chunk: int = 1 << 24) -> Path:  # fmt: skip
    """A deflated member of a remote archive, its bytes requested in parallel ``chunk`` by
    ``chunk`` and inflated in order, so that no more than a few chunks are held."""
    import concurrent.futures
    import time

    remote.seek(info.header_offset)
    head = remote.read(30)
    name, extra = struct.unpack("<HH", head[26:30])
    start = info.header_offset + 30 + name + extra
    stop = start + info.compress_size

    def piece(low: int) -> bytes:
        high = min(low + chunk, stop)
        for attempt in range(6):
            try:
                request = _request(remote.url, start=low, stop=high)
                with urllib.request.urlopen(request, timeout=timeout) as reply:
                    status, data = getattr(reply, "status", None), reply.read()
                if status != 206:
                    raise RangesRefused(f"{remote.url}: no range in the answer")
                if len(data) == high - low:
                    return data
                raise OSError(f"{path.name}: an answer cut short")
            except OSError:  # 5xx of a gateway, a reset, a timeout
                if attempt == 5:
                    raise
                time.sleep(2.0 * (attempt + 1))
        raise AssertionError  # unreachable

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    inflate = zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED else None
    lows = list(range(start, stop, chunk))
    workers = max(1, int(workers))
    with open(tmp, "wb") as handle, concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for k in range(0, len(lows), workers):
            for data in pool.map(piece, lows[k : k + workers]):
                handle.write(inflate.decompress(data) if inflate else data)
        if inflate:
            handle.write(inflate.flush())
    if _digest(tmp) != total:
        tmp.unlink()
        raise OSError(f"{path.name}: its SHA-256 sum is not that of the record")
    return tmp.replace(path)


def toolpath(directory, coupon: int) -> dict:
    """The toolpath of a coupon, as :func:`morphogen.io.read_automationml` reads it."""
    from morphogen.io import read_automationml

    _coupon(coupon)
    return read_automationml(Path(directory) / f"Cc_{coupon}.aml")


def loop(directory, coupon: int) -> np.ndarray:
    """The loop of the first layer of a coupon (mm), from the end (41, 0) of its arc and along
    the arc first, whatever the start and the direction of the layer: the lengths along it are
    the same for every coupon, and those below 128.8 mm on the arc."""
    p = np.asarray(toolpath(directory, coupon)["layers"][0]["paths"][0], dtype=float)[:, :2]
    p = p[:-1] if np.allclose(p[0], p[-1]) else p
    x, y = p.T
    turning = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    p = p if turning > 0 else p[::-1]
    return np.roll(p, -int(np.argmin(np.hypot(p[:, 0] - 41.0, p[:, 1]))), axis=0)


def scan(directory, coupon: int) -> tuple[np.ndarray, float]:
    """The tomography of a coupon, a view ``(x, y, z)`` of its file, and its voxel (mm)."""
    c = _coupon(coupon)
    grey = np.memmap(Path(directory) / f"Cc_{coupon}.raw", "<u2", "r", shape=c.voxels[::-1])
    return grey.transpose(2, 1, 0), c.voxel


def wall(directory, coupon: int):
    """The straightened wall of a coupon (:class:`~morphogen.analysis.wall_scans.StraightenedWall`),
    2.4 mm on each side of its toolpath, and how the toolpath lies in the scan
    (:class:`~morphogen.analysis.wall_scans.PathFit`)."""
    from morphogen.analysis.wall_scans import register_wall, straighten_wall

    grey, voxel = scan(directory, coupon)
    fit = register_wall(grey, loop(directory, coupon), spacing=voxel, half_width=2.4, core=0.8)
    return straighten_wall(grey, fit, spacing=voxel, half_width=2.4), fit


def sheet(straight, coupon: int):
    """The sheet of the arc of a straightened wall (its middle, averaged through and levelled:
    :data:`WINDOW`): ``(sheet, spacing, origin, skip)``, the grey levels ``(along, up)``, the
    size of their samples and the position of the first one (mm), and the points of the band
    where the starts are stacked."""
    c = _coupon(coupon)
    grey = straight.sheet(band=WINDOW["band"], flatten=WINDOW["flatten"])
    ds, _, dz = straight.spacing
    low, high = WINDOW["along"]
    i = np.flatnonzero((straight.along >= low) & (straight.along <= high))
    seen = np.flatnonzero(np.isfinite(grey[i]).mean(axis=0) > 0.9)
    if not len(seen):
        raise ValueError(f"coupon {coupon}: no metal in the window")
    j = slice(seen[0] + round(WINDOW["foot"] / dz), seen[-1] - round(WINDOW["top"] / dz))
    grey = grey[i, j]
    along = straight.along[i]
    middle, half = WINDOW["seam"]
    skip = np.zeros(grey.shape, dtype=bool)
    skip[np.abs(along - middle) < (half if c.stacked else 0.0)] = True
    return grey, (ds, dz), (float(along[0]), float(straight.up[j][0])), skip


def cracks(straight, coupon: int):
    """The cracks of the arc of a straightened wall and the bright lines found by the same
    search (:class:`~morphogen.analysis.crack_maps.CrackMap`), their positions along the path
    and up the scan."""
    from morphogen.analysis.crack_maps import CrackMap, false_cracks, find_cracks

    grey, spacing, origin, skip = sheet(straight, coupon)
    found = find_cracks(grey, spacing, skip=skip, lean=45.0)
    false = false_cracks(np.where(skip, np.nan, grey), spacing, found, lean=45.0)
    return tuple(CrackMap(m.ends + np.asarray(origin), m.area, m.size, m.openings, m.contrast,
                          m.noise, origin) for m in (found, false))  # fmt: skip


#: Of each coupon: the window searched (mm along, mm up), the position of its corner, its area
#: without the seam (mm²), the bright lines of the control and its area (mm²), the noise, and
#: the median thickness of the wall (mm)
MEASURED: dict[int, dict] = {
    1: {
        "size": (117.49, 42.42),
        "origin": (5.04, 2.42),
        "area": 4476.1,
        "false": 1,
        "false_area": 4403.2,
        "noise": 0.0037,
        "thickness": 2.87,
    },
    2: {
        "size": (117.49, 44.41),
        "origin": (5.04, 2.52),
        "area": 4686.6,
        "false": 10,
        "false_area": 4338.0,
        "noise": 0.0038,
        "thickness": 2.68,
    },
    3: {
        "size": (117.49, 41.48),
        "origin": (5.04, 2.73),
        "area": 4376.4,
        "false": 48,
        "false_area": 4075.1,
        "noise": 0.0076,
        "thickness": 3.09,
    },
    4: {
        "size": (117.61, 43.6),
        "origin": (5.0, 3.1),
        "area": 5127.6,
        "false": 5,
        "false_area": 4970.7,
        "noise": 0.0041,
        "thickness": 2.8,
    },
    5: {
        "size": (117.61, 42.1),
        "origin": (5.0, 2.8),
        "area": 4951.2,
        "false": 29,
        "false_area": 4827.3,
        "noise": 0.0091,
        "thickness": 3.04,
    },
    6: {
        "size": (117.61, 41.5),
        "origin": (5.0, 2.8),
        "area": 4382.6,
        "false": 3,
        "false_area": 4114.6,
        "noise": 0.004,
        "thickness": 2.89,
    },
    7: {
        "size": (117.61, 39.9),
        "origin": (5.0, 2.8),
        "area": 4213.6,
        "false": 7,
        "false_area": 2765.7,
        "noise": 0.0067,
        "thickness": 3.07,
    },
    8: {
        "size": (117.61, 44.2),
        "origin": (5.0, 2.3),
        "area": 4667.7,
        "false": 15,
        "false_area": 2718.4,
        "noise": 0.0144,
        "thickness": 3.09,
    },
    9: {
        "size": (117.61, 41.8),
        "origin": (5.0, 2.4),
        "area": 4915.9,
        "false": 8,
        "false_area": 4834.6,
        "noise": 0.0038,
        "thickness": 2.65,
    },
    10: {
        "size": (117.61, 40.6),
        "origin": (5.0, 2.1),
        "area": 4774.8,
        "false": 16,
        "false_area": 3016.3,
        "noise": 0.0067,
        "thickness": 2.69,
    },
    11: {
        "size": (117.61, 41.9),
        "origin": (5.0, 2.1),
        "area": 4927.7,
        "false": 22,
        "false_area": 3051.3,
        "noise": 0.0164,
        "thickness": 2.99,
    },
    12: {
        "size": (117.61, 38.6),
        "origin": (5.0, 3.1),
        "area": 4058.8,
        "false": 24,
        "false_area": 2430.6,
        "noise": 0.0085,
        "thickness": 3.02,
    },
    13: {
        "size": (117.61, 39.5),
        "origin": (5.0, 2.5),
        "area": 4645.4,
        "false": 22,
        "false_area": 2983.7,
        "noise": 0.0076,
        "thickness": 3.0,
    },
}


def _shipped(name: str) -> np.ndarray:
    """The numbers of a table shipped, without its comments and its header; NaN where empty."""
    text = resources.files("morphogen.validation").joinpath(f"data/{name}.csv").read_text("utf-8")
    rows = list(csv.reader(line for line in text.splitlines() if not line.startswith("#")))
    return np.array([[float(v) if v else np.nan for v in r] for r in rows[1:]])


def crack_map(coupon: int, *, joined: bool = False):
    """The cracks measured by :func:`cracks` in a coupon, shipped with morphoGen
    (:class:`~morphogen.analysis.crack_maps.CrackMap`; mm). ``joined``: the band where the
    starts are stacked, not searched, cut out of the window and its two sides joined, so that
    the window holds nothing but the wall searched (for its stiffness)."""
    from morphogen.analysis.crack_maps import CrackMap

    c, m = _coupon(coupon), MEASURED[coupon]
    q = _shipped("ded_cracks")
    q = q[q[:, 0] == coupon, 1:]
    ends, size, origin = q[:, :4].reshape(-1, 2, 2), m["size"], m["origin"]
    if joined and c.stacked:
        middle, half = WINDOW["seam"]
        ends = ends.copy()
        ends[ends[:, :, 0].mean(axis=1) > middle, :, 0] -= 2.0 * half
        size = (size[0] - 2.0 * half, size[1])
    return CrackMap(ends, m["area"], size, 1e-3 * q[:, 4], q[:, 5], m["noise"], origin)


def depths(straight, coupon: int, found) -> tuple[np.ndarray, float]:
    """How far the cracks ``found`` in a straightened wall go through it: the limits
    ``(cracks, 2)`` of each from the middle of the wall, positive towards the inside of the loop
    (mm), and the median thickness of the wall about them
    (:func:`~morphogen.analysis.crack_maps.crack_limits`)."""
    from morphogen.analysis.crack_maps import crack_limits, openings_through

    low, high = straight.faces(core=0.8)
    (start, stop), (middle, half) = WINDOW["along"], WINDOW["seam"]
    along = straight.along
    here = (along > start + 3) & (along < stop - 3) & (np.abs(along - middle) > half)
    a, b = float(np.nanmedian(low[here])), float(np.nanmedian(high[here]))
    if not len(found):
        return np.zeros((0, 2)), b - a
    x, openings = openings_through(straight, found, flatten=WINDOW["flatten"], reach=2.0)
    return crack_limits(x, openings, low=a, high=b) - 0.5 * (a + b), b - a


def crack_depths(coupon: int) -> tuple[np.ndarray, float]:
    """The depths of the cracks of :func:`crack_map` and the thickness of the wall, measured by
    :func:`depths`, shipped with morphoGen: what
    :meth:`~morphogen.analysis.crack_maps.CrackMap.stiffness` takes as ``depths`` and
    ``thickness``."""
    _coupon(coupon)
    q = _shipped("ded_cracks")
    return q[q[:, 0] == coupon, 7:9], MEASURED[coupon]["thickness"]


# -- the process logs ----------------------------------------------------------------------


def _logged(coupon: int) -> None:
    if coupon not in LOGS:
        raise ValueError(f"coupon {coupon}: logs with thermocouples of {sorted(LOGS)}")


def read_log(directory, coupon: int) -> dict[str, np.ndarray]:
    """The process log of a coupon, its times (s) counted from the first instant of the laser:
    ``time``, ``x``, ``y``, ``z`` (mm, those of the machine), ``power`` (W) and ``on``, whether
    the laser is on, and ``temperature`` ``(4, times)``, the thermocouples (°C), NaN where one
    loses contact."""
    import h5py

    _logged(coupon)
    with h5py.File(Path(directory) / f"Cc_coupon_{coupon}.hdf5", "r") as f:
        q = f["data0"][()]
    on = q["process_status"] > 0.5
    start = q["timestamp"][np.flatnonzero(on)[0]]
    heat = np.array([q[f"thermocouple{k}"] for k in range(1, 5)])
    return {"time": q["timestamp"] - start, "x": q["x"], "y": q["y"], "z": q["z"],
            "power": q["laser_power"], "on": on,
            "temperature": np.where((heat < 0) | (heat > 1000), np.nan, heat)}  # fmt: skip


def period(coupon: int) -> float:
    """The time (s) from a layer of a coupon to the next one, as its log gives it."""
    _logged(coupon)
    return {850.0: 39.65, 650.0: 24.47}[COUPONS[coupon].power]


def _digest_log(log: dict, coupon: int, layers: int, step: float = 0.5):
    """What is kept of a log: the rows ``(t, x, y, on, rises)`` of its first ``layers``, each
    reading the median over ``step``, and the rows ``(t, temperatures)`` of each layer."""
    t, heat = log["time"], log["temperature"]

    def median(low, high):
        q = heat[:, (t >= low) & (t < high)]
        full = np.isfinite(q).sum(axis=1) > 0.5 * q.shape[1]
        out = np.full(4, np.nan)
        out[full] = np.nanmedian(q[full], axis=1)
        return out

    each, ambient = period(coupon), median(-20.0, -2.0)
    g = np.arange(0.0, layers * each + step / 2, step)
    x, y, on = (np.interp(g, t, np.asarray(log[k], dtype=float)) for k in ("x", "y", "on"))
    rises = [median(v - step / 2, v + step / 2) - ambient for v in g]
    ends = each * np.arange(COUPONS[coupon].layers + 1)
    whole = [ambient] + [median(v - each, v) for v in ends[1:]]
    return np.column_stack([g, x, y, on, rises]), np.column_stack([ends, whole])


def first_layers(coupon: int) -> dict[str, np.ndarray]:
    """The first layers of a coupon out of its log, shipped with morphoGen: ``path``, the rows
    ``(t, x, y, on)`` of the laser every 0.5 s from its first instant (s; mm), and ``rises``
    ``(sensors, times)`` of its thermocouples (:data:`THERMOCOUPLES`) above their start (K):
    what :func:`~morphogen.laser.deposition_heat.locate_sensors` takes. Four layers of coupons 4
    and 10, five of coupons 5 and 11."""
    _logged(coupon)
    q = _shipped("ded_first_layers")
    q = q[q[:, 0] == coupon, 1:]
    return {"path": q[:, :4], "rises": q[:, [3 + k for k in THERMOCOUPLES[coupon]]].T}


def plate_temperatures(coupon: int) -> tuple[np.ndarray, np.ndarray]:
    """The thermocouples of a coupon during its whole build, shipped with morphoGen: the ends of
    its layers (s), the first of them 0, the start, and the medians ``(sensors, layers + 1)``
    of the readings (°C) of :data:`THERMOCOUPLES` over each, NaN where one is lost."""
    _logged(coupon)
    q = _shipped("ded_plate")
    q = q[q[:, 0] == coupon, 1:]
    return q[:, 0], q[:, list(THERMOCOUPLES[coupon])].T
