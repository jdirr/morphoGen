"""Fibres measured in three public sets of scans, against what their authors published.

**Jeppesen et al. (2021)** measured the orientation of the fibres of three unidirectional
composites by the structure tensor, in scans of a Zeiss Xradia 520 at 2.87 µm: a
pultruded carbon fibre profile and a carbon fibre pre-preg laminate (and a glass fibre
non-crimp fabric, not used here). Their scans (TXM files of 2 GB), their notebooks and
their code are on Zenodo (doi:10.5281/zenodo.4446499, CC BY 4.0). Their notebooks give the
crop of each scan, the scales ``sigma = 1.275`` and ``rho = 2.55`` voxels, the mask (the
reconstructed voxels eroded by the filters' reach, 25 voxels off every face, above Otsu's
threshold) and the angles: ``theta`` to the axis of the slices ``X``, and the angles
``Theta_XY = arctan(v_Y / v_X)`` and ``Theta_XZ = arctan(v_Z / v_X)`` of the projections
(their eq. 6). :data:`JEPPESEN` holds these settings and the paper's results (section 4):
the median ``theta``, the means and standard deviations of the projections, the
orientation efficiency ``eta_o``, the mean of ``cos^4 theta`` (their eq. 5).
:func:`jeppesen_orientation` measures the same with :func:`~morphogen.analysis.
fibre_orientation.fibre_orientation`, block by block.

**Emerson et al. (2017)** tracked the individual fibres of a glass and a carbon fibre
composite in scans of a Zeiss Xradia 410 (carbon: 0.964 µm, about 7 pixels across a fibre
of 7 µm). Their scans, their labelled training and test images and their centre lines are
on the page of A. B. Dahl at DTU (http://www2.compute.dtu.dk/~abda/fibre/; the scans'
archive there ends before its directory, after 708 of its glass fibre slices:
:func:`streamed_members` reads its entries one by one). Their centre lines are those of
their reference frame, after their processing (gaps of more than 5 slices split, fibres
shorter than 10 dropped, trajectories smoothed over 30 slices, the volume turned onto the
mean fibre direction ``theta_MF``, then about it by ``phi_PC`` so that the largest spread
lies along ``x``); their Table 2 gives the means of the angles of the local orientation
over ``D`` = 30 slices: ``theta`` to the axis, ``|theta_x|`` and ``|theta_y|`` of its
projections. :func:`emerson_orientation` computes these from centre lines, theirs or
morphoGen's (:func:`~morphogen.morphology.fibre_tracking.track_fibres`), processed and
turned the same way; :func:`detection_rate` compares centres found in their test slice with
their 1184 marks.

**Creveling et al. (2019)** made scans whose truth is known: twelve stacks of synthetic
images of fibre composites, 4.1, 8.8, 14.4 and 17.0 pixels across a fibre on average, the
plies along the axis of the slices, at +/-45 degrees and at +45/-60 degrees to it
(:data:`CREVELING`), with the centre and the size of every fibre in every slice. They are on
NIST's Materials Data Repository (hdl:11256/988, 360 MB; the record states no licence).
:func:`creveling_stack` reads a stack and its truth, and :func:`compare_tracks` measures what
:func:`~morphogen.morphology.fibre_tracking.track_fibres` finds in it: the sections found, the
detections that are no fibre, the fibres followed whole by one track, the errors of the
centres and of the radii.

The files are never shipped with morphoGen: :func:`fetch_jeppesen`, :func:`fetch_emerson` and
:func:`fetch_creveling` download them (2 GB a scan of Jeppesen et al., 1.2 GB for Emerson et
al.) and check them against their sums; ``examples/fibre_scans.py`` runs the comparisons.

Jeppesen, N., Mikkelsen, L. P., Dahl, A. B., Christensen, A. N., Dahl, V. A. (2021).
Quantifying effects of manufacturing methods on fiber orientation in unidirectional
composites using structure tensor analysis. *Compos. Part A* 149, 106541.

Emerson, M. J., Jespersen, K. M., Dahl, A. B., Conradsen, K., Mikkelsen, L. P. (2017).
Individual fibre segmentation from 3D X-ray computed tomography for characterising the
fibre orientation in unidirectional composite materials. *Compos. Part A* 97, 83-92.

Creveling, P. J., Whitacre, W. W., Czabaj, M. W. (2019). A fiber-segmentation algorithm for
composites imaged using X-ray microtomography: development and validation. *Compos. Part A*
126, 105606.
"""

from __future__ import annotations

import binascii
import hashlib
import io
import math
import re
import struct
import urllib.parse
import urllib.request
import zlib
from collections.abc import Iterator
from pathlib import Path

import numpy as np

#: The record of the scans of Jeppesen et al. (2021): a file of it is ``record + name``
JEPPESEN_RECORD = "https://zenodo.org/records/4446499/files/"

#: Their scans of carbon fibres: the file, its size in bytes and its MD5 sum (the record's)
JEPPESEN_FILES = {
    "pultruded": ("HyFiSynCF2-01_FoV2.9 B2_recon EV rotate 1 degrees.txm", 2038120448,
                  "6ce91feb29b28b06631bdadfeaa0bc92"),
    "prepreg": ("DY06_FoV2.9 B2_recon EV rotate 6.5 degrees.txm", 2038120448,
                "1ab9d52bd320ccee0cba139a72bb6ac5"),
}  # fmt: skip

#: The settings of their notebooks and the results of the paper (section 4): the crop of
#: the images, rows and columns (the pre-preg's then turned by ``np.rot90(k=1, axes=(1,
#: 2))``), the voxel (µm), the scales of the structure tensor (voxels), Otsu's threshold of
#: the notebook, and the median ``theta``, the means and standard deviations of
#: ``Theta_XY`` and ``Theta_XZ`` and ``eta_o`` of the paper (degrees); ``None`` where the
#: paper gives none
JEPPESEN = {
    "pultruded": {"crop": ((75, 928), (180, 838), (175, 812)), "turned": False,
                  "voxel": 2.8659, "noise_scale": 1.275, "integration_scale": 2.55,
                  "threshold": 25181, "median_theta": 1.3, "mean_xy": 0.19, "mean_xz": -0.46,
                  "sd_xy": 1.75, "sd_xz": 1.18, "efficiency": 0.9973},
    "prepreg": {"crop": ((75, 928), (255, 858), (155, 737)), "turned": True,
                "voxel": 2.8664, "noise_scale": 1.275, "integration_scale": 2.55,
                "threshold": 14463, "median_theta": 1.9, "mean_xy": None, "mean_xz": None,
                "sd_xy": 3.42, "sd_xz": 2.75, "efficiency": None},
}  # fmt: skip
#: The voxels off every face of the crop, and the reach of the filters eroded from the
#: reconstructed voxels (``int(4 rho + 0.5)``), in their notebooks
JEPPESEN_MARGIN = 25
JEPPESEN_REACH = 10

#: The page of the data of Emerson et al. (2017): a file of it is ``url + name``
EMERSON_URL = "http://www2.compute.dtu.dk/~abda/fibreData/"
#: Its archives: the file, its size in bytes and its SHA-256 sum (of 2026-12-22; the page
#: gives none)
EMERSON_FILES = {
    "scans": ("Scans.zip", 1079099392,
              "5ee97794de0252ed71db89892dc443b9082ac54bf58397349bdff1635c8e6c10"),
    "centre_lines": ("CentreLines.zip", 152708457,
                     "631a16b20c42e9db2a94862bad56a286680ffe1b9b9b9b310fe5aec0b85e3cc2"),
}  # fmt: skip
#: The carbon fibre scan of Emerson et al. (2017): the voxel (µm, Table 1), the fibre
#: diameter (µm), the analysed slices, rows and columns (``InformationCFRP.rtf``), their
#: processing (slices) and their results: the mean fibre direction ``theta_MF`` and
#: ``phi_MF`` and the turn ``phi_PC`` (section 5), the means of Table 2 (degrees), their
#: rate of detection of the test slice (Fig. 10) and its 1184 marks
EMERSON = {"voxel": 0.964, "diameter": 7.0, "slices": (50, 950), "rows": (200, 800),
           "columns": (200, 800), "split": 5, "shortest": 10, "smoothing": 30,
           "difference": 30, "theta_mf": 2.14, "phi_mf": 18.85, "phi_pc": 16.60,
           "theta": 1.61, "theta_x": 1.23, "theta_y": 0.79, "detection_rate": 1.0,
           "marks": 1184}  # fmt: skip

#: The synthetic images of Creveling et al. (2019), hdl:11256/988: their archive, its size in
#: bytes and its SHA-256 sum (of 2026-12-25; the record gives none)
CREVELING_FILE = (
    "https://materialsdata.nist.gov/pid/rest/local/cdcs/SyntheticData.zip",
    360217866,
    "3ef7cd4f80dd151871307c049833d298d3df049288290e9eaf70b0251c04607f",
)
#: Its stacks: the mean number of pixels across a fibre and the largest angle of the fibres to
#: the axis of the slices (degrees)
CREVELING = {f"{d}_pixelsDavg_{lay}": (d, tilt) for d in (4.1, 8.8, 14.4, 17.0)
             for lay, tilt in (("0", 0.0), ("+-45", 45.0), ("+45-60", 60.0))}  # fmt: skip
#: Their own results on these stacks, in the order of :data:`CREVELING` (4.1, 8.8, 14.4 and 17
#: pixels, and for each 0, +/-45 and +45/-60 degrees), all in per cent: the mean error of the
#: ``position`` of the tracks over the diameter (Fig. 12), of their ``length`` (Table 1), of
#: their ``area`` (Fig. 13) and of their ``orientation`` (Table 2), and the fibres ``found``
#: over the true ones (Fig. 14); and the sections ``detected`` in single images at 0, 45 and
#: 60 degrees (Fig. 8). The figures are measured on the bars of the paper, to 0.1.
CREVELING_RESULTS = {
    "position": (5.9, 7.4, 8.5, 4.4, 5.2, 5.2, 4.2, 5.0, 5.6, 0.4, 1.2, 1.8),
    "length": (0.1, 7.4, 6.2, 0.0, 7.5, 7.6, 0.2, 6.7, 6.6, 0.0, 6.2, 5.9),
    "area": (63.3, 64.3, 48.3, 48.0, 35.1, 24.0, 39.3, 34.4, 25.4, 34.8, 34.8, 26.4),
    "orientation": (0.01, 0.79, 0.53, 0.01, 1.04, 0.17, 0.01, 0.05, 0.03, 0.0, 0.06, 0.04),
    "found": (100.0, 93.9, 94.2, 99.5, 96.3, 94.4, 100.0, 95.7, 96.2, 100.0, 96.1, 96.5),
    "detected": (99.6, 100.0, 100.0, 100.0, 100.0, 100.0, 99.8, 100.0, 100.0, 100.0, 100.0, 100.0),
}


# -- fetching ---------------------------------------------------------------------------------


def _digest(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm, usedforsecurity=False)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url: str, path: Path, size: int, digest: str, algorithm: str,
           timeout: float) -> Path:  # fmt: skip
    if path.is_file() and path.stat().st_size == size and _digest(path, algorithm) == digest:
        return path
    part = path.with_name(path.name + ".part")
    with urllib.request.urlopen(url, timeout=timeout) as response, open(part, "wb") as out:
        for chunk in iter(lambda: response.read(1 << 22), b""):
            out.write(chunk)
    if part.stat().st_size != size or _digest(part, algorithm) != digest:
        part.unlink()
        raise OSError(f"{path.name}: its size or sum is not that of the record")
    part.replace(path)
    return path


def fetch_jeppesen(directory, samples=("pultruded", "prepreg"), *,
                   timeout: float = 600.0) -> dict[str, Path]:  # fmt: skip
    """Download the scans ``samples`` of Jeppesen et al. (2021) into ``directory`` (those
    already there with the right MD5 sum are kept), each checked against the record's
    size and MD5 sum; their paths by sample."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for sample in samples:
        name, size, md5 = JEPPESEN_FILES[sample]
        url = JEPPESEN_RECORD + urllib.parse.quote(name) + "?download=1"
        out[sample] = _fetch(url, folder / f"{sample}.txm", size, md5, "md5", timeout)
    return out


def fetch_emerson(directory, *, timeout: float = 600.0) -> dict[str, Path]:
    """Download the archives of Emerson et al. (2017) into ``directory`` (those already
    there with the right sum are kept), checked against their sizes and SHA-256 sums;
    their paths by name (``scans``, ``centre_lines``)."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    return {key: _fetch(EMERSON_URL + name, folder / name, size, sha, "sha256", timeout)
            for key, (name, size, sha) in EMERSON_FILES.items()}  # fmt: skip


def fetch_creveling(directory, *, timeout: float = 600.0) -> Path:
    """Download the synthetic images of Creveling et al. (2019) into ``directory`` (kept when
    already there with the right sum), checked against their size and SHA-256 sum; the path of
    their archive."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    url, size, sha = CREVELING_FILE
    return _fetch(url, folder / url.rsplit("/", 1)[1], size, sha, "sha256", timeout)


# -- Jeppesen et al. (2021) -------------------------------------------------------------------

_TXM_TYPES = {5: np.dtype("<u2"), 10: np.dtype("<f4")}


def read_txm(path, *, images=None, rows=None, columns=None) -> tuple[np.ndarray, float]:
    """The images of a Zeiss TXM file (an OLE compound file; ``olefile`` needed): an array
    ``[image, row, column]`` of the ``images``, ``rows`` and ``columns`` asked (slices or
    ``(start, stop)``, all by default) and the pixel size (µm)."""
    try:
        import olefile
    except ImportError as exc:  # pragma: no cover - the extra
        raise ImportError("read_txm: the olefile package is needed (pip install olefile)") from exc

    def cut(s, n):
        if s is None:
            return slice(0, n)
        return s if isinstance(s, slice) else slice(int(s[0]), int(s[1]))

    ole = olefile.OleFileIO(str(path))
    try:

        def number(key, fmt):
            return struct.unpack("<" + fmt, ole.openstream(key).read()[: struct.calcsize(fmt)])[0]

        width = number("ImageInfo/ImageWidth", "I")
        height = number("ImageInfo/ImageHeight", "I")
        count = number("ImageInfo/NoOfImages", "I")
        dtype = _TXM_TYPES[number("ImageInfo/DataType", "I")]
        pixel = number("ImageInfo/PixelSize", "f")
        ii, rr, cc = cut(images, count), cut(rows, height), cut(columns, width)
        index = range(count)[ii]
        out = np.empty((len(index), len(range(height)[rr]), len(range(width)[cc])), dtype)
        for q, i in enumerate(index):
            raw = ole.openstream(f"ImageData{i // 100 + 1}/Image{i + 1}").read()
            out[q] = np.frombuffer(raw, dtype=dtype).reshape(height, width)[rr, cc]
    finally:
        ole.close()
    return out, float(pixel)


def jeppesen_volume(path, sample: str) -> np.ndarray:
    """The crop of a scan of Jeppesen et al. (2021) that their notebook analyses, turned as
    it turns it: an array ``[X, Y, Z]``, the fibres along ``X``."""
    s = JEPPESEN[sample]
    data, _ = read_txm(path, images=s["crop"][0], rows=s["crop"][1], columns=s["crop"][2])
    return np.ascontiguousarray(np.rot90(data, k=1, axes=(1, 2))) if s["turned"] else data


def jeppesen_mask(volume: np.ndarray, *, threshold: float | None = None,
                  bins: int = 1024) -> tuple[np.ndarray, float]:  # fmt: skip
    """The voxels their notebooks measure: those reconstructed (not 0), eroded by the reach
    of the filters, :data:`JEPPESEN_MARGIN` voxels off every face, above ``threshold``
    (by default Otsu's of the voxels off the faces, on ``bins`` bins as theirs); the mask
    and the threshold."""
    from scipy import ndimage

    m = JEPPESEN_MARGIN
    if threshold is None:
        inner = volume[m:-m, m:-m, m:-m].ravel()
        hist, edges = np.histogram(inner, bins=bins)
        centres = 0.5 * (edges[:-1] + edges[1:])
        w0 = np.cumsum(hist)
        w1 = w0[-1] - w0
        s0 = np.cumsum(hist * centres)
        mu0 = s0 / np.maximum(w0, 1)
        mu1 = (s0[-1] - s0) / np.maximum(w1, 1)
        threshold = float(centres[int(np.argmax(w0 * w1 * (mu0 - mu1) ** 2))])
    keep = ndimage.binary_erosion(volume != 0, iterations=JEPPESEN_REACH)
    face = np.zeros(volume.shape, dtype=bool)
    face[m:-m, m:-m, m:-m] = True
    return keep & face & (volume > threshold), float(threshold)


def jeppesen_orientation(volume: np.ndarray, mask: np.ndarray, sample: str, *,
                         block: int = 64, step: int = 1) -> dict:  # fmt: skip
    """The orientation of the voxels of ``mask`` measured as Jeppesen et al. (2021) measure
    it, block of ``block`` images by block (each with the filters' reach of the images
    about it), every ``step`` voxel along each axis: the median ``theta`` (degrees, also
    as their histogram of 0.1 degree reads it: the left edge of the bin where the
    cumulative share passes 0.5), the means and standard deviations of ``Theta_XY`` and
    ``Theta_XZ``, ``eta_o``, the voxels, and ``paper``: their values."""
    from morphogen.analysis.fibre_orientation import fibre_orientation

    s = JEPPESEN[sample]
    halo = math.ceil(4.0 * s["noise_scale"]) + math.ceil(4.0 * s["integration_scale"]) + 1
    bins = np.zeros(9001, dtype=np.int64)  # theta in bins of 0.01 degree
    n = 0
    sums = np.zeros(5)  # xy, xy^2, xz, xz^2, cos^4
    sub = np.zeros(mask.shape, dtype=bool)
    sub[::step, ::step, ::step] = True
    for k0 in range(0, volume.shape[0], block):
        k1 = min(volume.shape[0], k0 + block)
        sel = mask[k0:k1] & sub[k0:k1]
        if not sel.any():
            continue
        a, b = max(0, k0 - halo), min(volume.shape[0], k1 + halo)
        keep = np.zeros((b - a, *volume.shape[1:]), dtype=bool)
        keep[k0 - a : k1 - a] = sel
        o = fibre_orientation(volume[a:b].astype(np.float32), mask=keep,
                              noise_scale=s["noise_scale"],
                              integration_scale=s["integration_scale"], periodic=False)  # fmt: skip
        v = o.directions * np.sign(o.directions[:, :1] + 1e-300)
        theta = np.degrees(np.arccos(np.clip(v[:, 0], 0.0, 1.0)))
        xy = np.degrees(np.arctan(v[:, 1] / v[:, 0]))
        xz = np.degrees(np.arctan(v[:, 2] / v[:, 0]))
        np.add.at(bins, np.minimum((theta * 100.0).astype(np.int64), 9000), 1)
        sums += [xy.sum(), (xy * xy).sum(), xz.sum(), (xz * xz).sum(), (v[:, 0] ** 4).sum()]
        n += len(v)
    if not n:
        raise ValueError("jeppesen_orientation: the mask selects no voxel")
    cdf = np.cumsum(bins) / n
    median = (int(np.argmax(cdf >= 0.5)) + 0.5) / 100.0
    coarse = np.add.reduceat(bins, np.arange(0, 9001, 10))
    binned = int(np.argmax(np.cumsum(coarse) / n > 0.5)) / 10.0
    mxy, mxz = sums[0] / n, sums[2] / n
    return {
        "voxels": n,
        "median_theta": median,
        "median_theta_binned": binned,
        "mean_xy": mxy,
        "mean_xz": mxz,
        "sd_xy": math.sqrt(max(sums[1] / n - mxy * mxy, 0.0)),
        "sd_xz": math.sqrt(max(sums[3] / n - mxz * mxz, 0.0)),
        "efficiency": sums[4] / n,
        "paper": {k: s[k] for k in ("median_theta", "mean_xy", "mean_xz", "sd_xy", "sd_xz",
                                    "efficiency")},
    }  # fmt: skip


# -- Emerson et al. (2017) --------------------------------------------------------------------


def streamed_members(path, prefixes=("",)) -> Iterator[tuple[str, bytes]]:
    """The entries of a zip archive read from their local headers, as streamed archives
    without a usable directory need (the scans' archive of Emerson et al. 2017 ends before
    its directory): their names and contents, for the names starting with one of
    ``prefixes``; an entry cut short by the end of the archive, or whose CRC does not
    match, is left out."""
    buf = Path(path).read_bytes()
    view = memoryview(buf)
    for m in re.finditer(re.escape(b"PK\x03\x04"), buf):
        p = m.start()
        if p + 30 > len(buf):
            break
        flag, method = struct.unpack("<HH", buf[p + 6 : p + 10])
        crc, csize = struct.unpack("<II", buf[p + 14 : p + 22])
        nlen, xlen = struct.unpack("<HH", buf[p + 26 : p + 30])
        name = buf[p + 30 : p + 30 + nlen].decode("cp437", "replace").replace("\\", "/")
        name = name.lstrip("/")
        if not name or name.endswith("/") or not name.startswith(tuple(prefixes)):
            continue
        start = p + 30 + nlen + xlen
        if method == 0:
            if flag & 0x08:
                continue
            data = buf[start : start + csize]
        elif method == 8:
            d = zlib.decompressobj(-15)
            parts, at = [], start
            while not d.eof and at < len(view):  # in pieces, without copying the archive
                parts.append(d.decompress(view[at : at + (1 << 22)]))
                at += 1 << 22
            if not d.eof:
                continue
            data = b"".join(parts)
            if flag & 0x08:  # the CRC in the descriptor after the data
                end = min(at, len(buf)) - len(d.unused_data)
                desc = buf[end : end + 16]
                signed = desc[:4] == b"PK\x07\x08"
                if len(desc) < (8 if signed else 4):
                    continue  # cut short by the end of the archive
                crc = struct.unpack("<I", desc[4:8] if signed else desc[:4])[0]
        else:
            continue
        if binascii.crc32(data) & 0xFFFFFFFF != crc:
            continue
        yield name, data


def emerson_scan(path, *, region: bool = True):
    """The carbon fibre scan of Emerson et al. (2017) from their archive (``tifffile``
    needed): a :class:`~morphogen.image.VoxelImage` ``[row, column, slice]`` of the slices
    (the fibres along the third axis), of their analysed region (``region``) or whole,
    voxels of :data:`EMERSON` ``["voxel"]`` µm."""
    import tifffile

    from morphogen.image import VoxelImage

    pages = {}
    for name, data in streamed_members(path, ("CFRP/Tiff",)):
        pages[int(re.findall(r"(\d+)\.tif$", name)[0])] = data
    if not pages:
        raise ValueError("emerson_scan: no slice of the carbon fibre scan in the archive")
    e = EMERSON
    ks = range(*e["slices"]) if region else range(max(pages) + 1)
    rows = slice(*e["rows"]) if region else slice(None)
    cols = slice(*e["columns"]) if region else slice(None)
    first = tifffile.imread(io.BytesIO(pages[ks[0]]))[rows, cols]
    out = np.empty((*first.shape, len(ks)), dtype=first.dtype)
    for q, k in enumerate(ks):
        out[:, :, q] = tifffile.imread(io.BytesIO(pages[k]))[rows, cols]
    v = e["voxel"]
    return VoxelImage(out, spacing=(v, v, v))


def emerson_test_slice(path) -> tuple[np.ndarray, np.ndarray]:
    """The test image of the carbon fibre scan of Emerson et al. (2017) (300 x 300 pixels,
    not used to train their method; Pillow needed) and the centres of its 1184 marks
    (pixels, ``[row, column]``)."""
    from PIL import Image
    from scipy import ndimage

    members = dict(streamed_members(path, ("cfrp/Annotations/imTest", "cfrp/Annotations/imMask")))
    image = np.asarray(Image.open(io.BytesIO(members["cfrp/Annotations/imTest.png"])))
    marks = np.asarray(Image.open(io.BytesIO(members["cfrp/Annotations/imMaskTest.png"])))
    image = image[..., 0] if image.ndim == 3 else image
    marks = (marks[..., 0] if marks.ndim == 3 else marks) > 0
    lab, n = ndimage.label(marks)
    centres = np.array(ndimage.center_of_mass(marks, lab, np.arange(1, n + 1))).reshape(-1, 2)
    return image.astype(float), centres


def emerson_centre_lines(path) -> np.ndarray:
    """The centre lines of the carbon fibre scan of Emerson et al. (2017): a row per point,
    ``x``, ``y``, ``z`` (pixels, in their reference frame) and the fibre."""
    import scipy.io

    data = dict(streamed_members(path, ("centreLines_CFRP.mat",)))
    if not data:
        import zipfile

        with zipfile.ZipFile(path) as z:
            data = {"centreLines_CFRP.mat": z.read("centreLines_CFRP.mat")}
    return np.asarray(scipy.io.loadmat(io.BytesIO(data["centreLines_CFRP.mat"]))["cAll"], float)


def detection_rate(found, reference, *, tolerance: float, margin: float = 0.0,
                   shape=None) -> dict:  # fmt: skip
    """The marks of ``reference`` (n x 2) with a centre of ``found`` within ``tolerance``
    (the rate, Emerson et al.'s true positive rate), the centres of ``found`` with no mark
    within ``tolerance`` (``false``) and the mean distance of the pairs; marks and centres
    within ``margin`` of the sides of an image of ``shape`` left out."""
    from scipy import spatial

    found, reference = np.asarray(found, float), np.asarray(reference, float)

    def inner(p):
        if shape is None or not margin:
            return p
        return p[np.all((p >= margin) & (p <= np.asarray(shape, float) - 1.0 - margin), axis=1)]

    ref, got = inner(reference), inner(found)
    d = spatial.cKDTree(found).query(ref)[0] if len(found) else np.full(len(ref), np.inf)
    back = spatial.cKDTree(reference).query(got)[0] if len(got) else np.zeros(0)
    hit = d <= tolerance
    return {"rate": float(hit.mean()) if len(ref) else float("nan"), "marks": len(ref),
            "found": len(got), "false": int(np.sum(back > tolerance)),
            "distance": float(d[hit].mean()) if hit.any() else float("nan")}  # fmt: skip


def _process(points: list[np.ndarray], split: int, shortest: int,
             smoothing: int) -> list[np.ndarray]:  # fmt: skip
    """Emerson et al.'s processing of fibres observed slice by slice (rows ``k, x, y``):
    split where more than ``split`` slices are missed, those of fewer than ``shortest``
    slices dropped, the slices missed interpolated, smoothed by a moving mean of
    ``smoothing`` slices; lines ``x, y, z`` with ``z`` the slice."""
    from scipy import ndimage

    out = []
    for p in points:
        p = p[np.argsort(p[:, 0])]
        cuts = np.nonzero(np.diff(p[:, 0]) > split + 1)[0] + 1
        for q in np.split(p, cuts):
            if q[-1, 0] - q[0, 0] + 1 < shortest:
                continue
            k = np.arange(q[0, 0], q[-1, 0] + 1)
            xy = np.stack([np.interp(k, q[:, 0], q[:, 1]), np.interp(k, q[:, 0], q[:, 2])], 1)
            if smoothing > 1:
                xy = ndimage.uniform_filter1d(xy, smoothing, axis=0, mode="nearest")
            out.append(np.column_stack([xy, k]))
    return out


def _turn(lines: list[np.ndarray], depth: int) -> tuple[list[np.ndarray], dict]:
    """Emerson et al.'s reference frame: the mean of the end-to-end slopes ``r`` of the
    fibres through the whole depth turned onto ``z`` (``theta_MF``, ``phi_MF``), then the
    frame turned about ``z`` by ``phi_PC`` so that the principal axis of the slopes lies
    along ``x``."""
    whole = [p for p in lines if p[-1, 2] - p[0, 2] + 1 >= depth]
    if len(whole) < 2:
        raise ValueError("emerson_orientation: fewer than two fibres span the depth")
    r = np.array([(p[-1, :2] - p[0, :2]) / (p[-1, 2] - p[0, 2]) for p in whole])
    m = r.mean(axis=0)
    theta = math.atan(float(np.hypot(*m)))
    phi = math.atan2(float(m[1]), float(m[0]))
    d = np.array([m[0], m[1], 1.0])
    d /= np.linalg.norm(d)
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(d, z)
    s, c = float(np.linalg.norm(axis)), float(d @ z)
    if s > 0.0:
        k = axis / s
        kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
        rot = np.eye(3) + s * kx + (1.0 - c) * kx @ kx
    else:
        rot = np.eye(3)
    turned = [p @ rot.T for p in lines]
    rw = []
    for p in (q @ rot.T for q in whole):
        rw.append((p[-1, :2] - p[0, :2]) / (p[-1, 2] - p[0, 2]))
    rw = np.asarray(rw)
    v = np.linalg.eigh(np.cov(rw.T))[1]
    pc = v[:, 1]
    phi_pc = math.atan2(float(pc[1]), float(pc[0]))
    cz, sz = math.cos(-phi_pc), math.sin(-phi_pc)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    turned = [p @ rz.T for p in turned]
    return turned, {"theta_mf": math.degrees(theta), "phi_mf": math.degrees(phi) % 360.0,
                    "phi_pc": math.degrees(phi_pc) % 180.0, "whole": len(whole)}  # fmt: skip


def emerson_orientation(lines, *, processed: bool = False, depth: int | None = None,
                        difference: int | None = None) -> dict:  # fmt: skip
    """The angles of Table 2 of Emerson et al. (2017) from centre lines: an array of rows
    ``x, y, z, fibre`` (pixels, one point per slice; theirs, ``processed`` and in their
    frame) or a :class:`~morphogen.morphology.fibre_tracking.FibreTracks` (their processing
    and frame applied, ``depth`` the slices a fibre must span to set the frame, by default
    all). The means of ``theta``, ``|theta_x|`` and ``|theta_y|`` of the differences of
    ``difference`` slices (degrees), the fibres, and the frame (``theta_mf``, ``phi_mf``,
    ``phi_pc``) unless ``processed``; ``paper``: their values."""
    e = EMERSON
    dd = int(e["difference"] if difference is None else difference)
    frame = {}
    if processed:
        arr = np.asarray(lines, float)
        order = np.lexsort((arr[:, 2], arr[:, 3]))
        arr = arr[order]
        _, starts = np.unique(arr[:, 3], return_index=True)
        pts = np.split(arr[:, :3], starts[1:])
    else:
        tracks = lines
        u, v = tracks.plane_axes
        h = np.array([tracks.spacing[u], tracks.spacing[v]])
        o = np.array([tracks.origin[u], tracks.origin[v]])
        obs = []
        for i in range(tracks.count):
            idx = tracks._of(i, clean=True)
            c = (tracks.centre[idx] - o) / h - 0.5
            obs.append(np.column_stack([tracks.slice[idx], c]))
        pts = _process(obs, e["split"], e["shortest"], e["smoothing"])
        n = tracks.shape[tracks.axis] if depth is None else int(depth)
        pts, frame = _turn(pts, n)
    th, tx, ty = [], [], []
    for p in pts:
        if len(p) <= dd:
            continue
        v = p[dd:] - p[:-dd]
        th.append(np.degrees(np.arctan(np.hypot(v[:, 0], v[:, 1]) / v[:, 2])))
        tx.append(np.degrees(np.arctan(np.abs(v[:, 0]) / v[:, 2])))
        ty.append(np.degrees(np.arctan(np.abs(v[:, 1]) / v[:, 2])))
    if not th:
        raise ValueError("emerson_orientation: no fibre longer than the difference")
    out = {"theta": float(np.concatenate(th).mean()), "theta_x": float(np.concatenate(tx).mean()),
           "theta_y": float(np.concatenate(ty).mean()), "fibres": len(th), **frame,
           "paper": {k: e[k] for k in ("theta", "theta_x", "theta_y", "theta_mf", "phi_mf",
                                        "phi_pc")}}  # fmt: skip
    return out


# -- Creveling et al. (2019) ------------------------------------------------------------------


def creveling_stack(path, name: str, *, slices: int | None = None):
    """A stack of synthetic images of Creveling et al. (2019) from their archive (``tifffile``
    needed) and its truth, whole or its first ``slices``; ``name`` is one of
    :data:`CREVELING`. The image is a :class:`~morphogen.image.VoxelImage` ``[row, column,
    slice]`` of unit voxels. The truth is a mapping of arrays, a row for each fibre of each
    slice: its ``fibre`` and ``slice`` (from 0), its ``centre`` (row and column, in the axes of
    the image) and its ``radius``, in voxels. In the stacks coarser than 17 pixels these centres
    are off the fibres of the images by a constant, half a pixel of the finest images on each
    axis (0.03 of a diameter): the ``offset`` of :func:`compare_tracks`.

    Their tables count the rows and columns of the pixels from 1. Their notes call the last
    column the minor diameter; its values are the radii (their mean is half the number of
    pixels that names the stack)."""
    import zipfile

    import tifffile

    from morphogen.image import VoxelImage

    if name not in CREVELING:
        raise ValueError(f"creveling_stack: one of {', '.join(CREVELING)}, got {name!r}")
    with zipfile.ZipFile(path) as archive:
        prefix = f"SyntheticData/Images/{name}/img"
        pages = sorted(n for n in archive.namelist() if n.startswith(prefix))[:slices]
        image = np.stack([tifffile.imread(io.BytesIO(archive.read(n))) for n in pages], axis=2)
        table = np.loadtxt(io.BytesIO(archive.read(f"SyntheticData/Locations/{name}.txt")))
    table = table[table[:, 1] <= len(pages)]
    truth = {"fibre": table[:, 0].astype(np.int64) - 1, "slice": table[:, 1].astype(np.int64) - 1,
             "centre": table[:, 2:4] - 0.5, "radius": table[:, 4]}  # fmt: skip
    return VoxelImage(image), truth


def compare_tracks(tracks, truth: dict, *, tolerance: float = 0.5, margin: float = 2.0,
                   min_slices: int = 10, share: float = 0.95) -> dict:  # fmt: skip
    """The fibres found (:class:`~morphogen.morphology.fibre_tracking.FibreTracks`) against
    their ``truth`` (as :func:`creveling_stack` gives it), in voxels of the plane.

    A section is found when a centre lies within ``tolerance`` radii of its own; sections and
    centres within ``margin`` mean radii of the frame are left out. ``rate`` is the share of
    the ``sections`` found, ``false`` the share of the centres found that are the nearest of no
    section (a second centre in a fibre included) and ``distance`` the mean distance of the
    pairs, ``offset`` their mean shift along the two axes of the plane (from the truth to the
    centre found) and ``scatter`` the mean distance once it is taken off. Of the ``fibres``
    seen in the frame over ``min_slices`` slices, ``whole`` is the share found in ``share`` of
    their slices by one track; ``mixed`` is the share of the tracks that follow two fibres (more
    than ``1 - share`` of their sections on another than their own).
    ``radius`` is the mean ratio of the radii found to the true ones, ``radius_error`` the root
    mean square of the relative errors, over the fibres followed whole."""
    from scipy import spatial

    h = np.asarray(tracks.spacing, float)[list(tracks.plane_axes)]
    o = np.asarray(tracks.origin, float)[list(tracks.plane_axes)]
    side = np.asarray(tracks.shape)[list(tracks.plane_axes)]
    found = (tracks.centre - o) / h
    r = truth["radius"]
    lost = margin * float(r.mean())

    def inner(p):
        return np.all((p >= lost) & (p <= side - lost), axis=1)

    pair = np.full(len(r), -1, dtype=np.int64)  # the centre found of each section
    apart = np.full(len(r), np.inf)
    taken = np.zeros(len(found), dtype=bool)
    for k in range(tracks.shape[tracks.axis]):
        ref = np.flatnonzero(truth["slice"] == k)
        got = np.flatnonzero(tracks.slice == k)
        if not len(ref) or not len(got):
            continue
        d, j = spatial.cKDTree(found[got]).query(truth["centre"][ref])
        close = d <= tolerance * r[ref]
        pair[ref[close]], apart[ref[close]] = got[j[close]], d[close]
        taken[got[j[close]]] = True
    seen, hit = inner(truth["centre"]), pair >= 0
    kept = inner(found)
    followed, own = [], []
    for f in np.unique(truth["fibre"][seen]):
        rows = np.flatnonzero(seen & (truth["fibre"] == f))
        if len(rows) < min_slices:
            continue
        ids = tracks.fibre[pair[rows[hit[rows]]]]
        best = np.bincount(ids).max() if len(ids) else 0
        followed.append(best >= share * len(rows))
        if followed[-1]:
            own.append((int(np.bincount(ids).argmax()), float(r[rows].mean())))
    # the fibres that each track follows
    of = np.full(len(found), -1, dtype=np.int64)
    of[pair[hit]] = truth["fibre"][hit]
    mixed = []
    for t in np.unique(tracks.fibre):
        ids = of[(tracks.fibre == t) & (of >= 0)]
        if len(ids) >= min_slices:
            mixed.append(np.bincount(ids).max() < share * len(ids))
    radii = tracks.radii() / math.sqrt(h[0] * h[1])
    ratio = np.array([radii[t] / true for t, true in own])
    both = seen & hit
    shifts = found[pair[both]] - truth["centre"][both]
    offset = shifts.mean(axis=0) if len(shifts) else np.full(2, np.nan)
    scatter = np.linalg.norm(shifts - offset, axis=1)
    return {"sections": int(seen.sum()), "rate": float(hit[seen].mean()),
            "false": float(np.mean(~taken[kept])) if kept.any() else float("nan"),
            "distance": float(apart[both].mean()) if both.any() else float("nan"),
            "offset": tuple(float(v) for v in offset),
            "scatter": float(scatter.mean()) if len(scatter) else float("nan"),
            "fibres": len(followed), "whole": float(np.mean(followed)),
            "tracks": int(tracks.count), "mixed": float(np.mean(mixed)) if mixed else 0.0,
            "radius": float(ratio.mean()) if len(ratio) else float("nan"),
            "radius_error": float(np.sqrt(np.mean((ratio - 1.0) ** 2)))
            if len(ratio) else float("nan")}  # fmt: skip


def track_errors(tracks, truth: dict, *, shortest: int = 11, tolerance: float = 1.0) -> dict:
    """The measures by which Creveling et al. (2019) judge their tracks
    (:data:`CREVELING_RESULTS`), over the whole field, the fibres cut by the frame included, in
    per cent: ``tracks`` (:class:`~morphogen.morphology.fibre_tracking.FibreTracks`) against
    the ``truth`` that :func:`creveling_stack` gives, in voxels of the plane.

    Tracks of fewer than ``shortest`` slices are dropped. A section belongs to the fibre whose
    centre is the nearest, within ``tolerance`` radii, and a track to the fibre of most of its
    sections. The truth lists a fibre as long as its centre is in the image: the centres of
    the tracks out of it (those of sections that the frame cuts beyond their middle) are left
    out. ``found`` is the share of all the true fibres that have a track, however short,
    ``extra`` the further tracks of the same fibres and ``false`` the tracks of no fibre, over
    the number of true fibres. ``position`` is the mean distance of the centres over the true
    diameter, ``centred`` the same once the constant shift of the stack is taken off (its
    ``offset``, the mean over the sections clear of the frame; see :func:`creveling_stack`) and
    ``clear`` the latter over the sections clear of the frame. Over the fibres found, by their
    longest track: ``length`` is the mean error of its length from its first to its last centre,
    ``area`` that of the section normal to the fibre, and ``angle`` the mean angle between the
    straight lines that fit the track and the fibre, in degrees (``angle_median`` its median).
    Each mean comes with its standard deviation (``_sd``)."""
    from scipy import spatial

    h = np.asarray(tracks.spacing, float)[list(tracks.plane_axes)]
    o = np.asarray(tracks.origin, float)[list(tracks.plane_axes)]
    centre = (tracks.centre - o) / h
    side = np.asarray(tracks.shape)[list(tracks.plane_axes)]
    seen = np.all((centre >= 0.0) & (centre <= side), axis=1)
    kept = np.bincount(tracks.fibre, minlength=tracks.count) >= shortest
    of = np.full(len(centre), -1, dtype=np.int64)  # the row of the truth of each section
    apart = np.full(len(centre), np.inf)
    for k in range(tracks.shape[tracks.axis]):
        ref = np.flatnonzero(truth["slice"] == k)
        got = np.flatnonzero((tracks.slice == k) & kept[tracks.fibre] & seen)
        if not len(ref) or not len(got):
            continue
        d, j = spatial.cKDTree(truth["centre"][ref]).query(centre[got])
        close = d <= tolerance * truth["radius"][ref[j]]
        of[got[close]], apart[got[close]] = ref[j[close]], d[close]
    paired = of >= 0
    if not paired.any():
        raise ValueError("track_errors: no section lies on a fibre of the truth")
    size = 2.0 * truth["radius"][of[paired]]
    shift = centre[paired] - truth["centre"][of[paired]]
    inside = ~tracks.cut[paired]
    off = shift[inside].mean(axis=0) if inside.any() else np.full(2, np.nan)
    rows_of = {}  # the rows of each fibre and the sections of each track, along the axis
    listed = np.ones(len(truth["fibre"]), dtype=bool)
    for key, ids, level, used in (("truth", truth["fibre"], truth["slice"], listed),
                                  ("tracks", tracks.fibre, tracks.slice, seen)):  # fmt: skip
        order = np.lexsort((level, ids))
        order = order[used[order]]
        at, starts = np.unique(ids[order], return_index=True)
        rows_of[key] = dict(zip(at.tolist(), np.split(order, starts[1:]), strict=True))

    def line(points, level):
        """The length from end to end of a line of centres and its direction."""
        z = level - level.mean()
        slope = z @ (points - points.mean(axis=0)) / (z @ z) if len(z) > 1 else np.zeros(2)
        reach = np.append(points[-1] - points[0], level[-1] - level[0])
        return float(np.linalg.norm(reach)), np.append(slope, 1.0) / math.hypot(*slope, 1.0)

    longest: dict[int, int] = {}
    owned = false = 0
    for t in np.flatnonzero(kept).tolist():
        if t not in rows_of["tracks"]:  # never in the image
            continue
        rows = rows_of["tracks"][t]
        rows = rows[paired[rows]]
        if 2 * len(rows) < len(rows_of["tracks"][t]):
            false += 1
            continue
        owned += 1
        f = int(np.bincount(truth["fibre"][of[rows]]).argmax())
        if f not in longest or len(rows_of["tracks"][longest[f]]) < len(rows_of["tracks"][t]):
            longest[f] = t
    radii = tracks.radii() / math.sqrt(h[0] * h[1])
    length, area, angle = [], [], []
    for f, t in longest.items():
        own, ref = rows_of["tracks"][t], rows_of["truth"][f]
        ours, along = line(centre[own], tracks.slice[own].astype(float))
        true, axis = line(truth["centre"][ref], truth["slice"][ref].astype(float))
        length.append(abs(ours - true) / true if true else 0.0)
        area.append(abs((radii[t] / truth["radius"][ref].mean()) ** 2 - 1.0))
        angle.append(math.degrees(math.atan2(np.linalg.norm(np.cross(along, axis)), along @ axis)))
    count = len(rows_of["truth"])
    centred = 100.0 * np.linalg.norm(shift - off, axis=1) / size
    out = {"fibres": count, "found": 100.0 * len(longest) / count,
           "extra": 100.0 * (owned - len(longest)) / count, "false": 100.0 * false / count,
           "offset": tuple(float(v) for v in off),
           "angle_median": float(np.median(angle))}  # fmt: skip
    for key, values in (("position", 100.0 * apart[paired] / size), ("centred", centred),
                        ("clear", centred[inside] if inside.any() else np.full(1, np.nan)),
                        ("length", 100.0 * np.array(length)), ("area", 100.0 * np.array(area)),
                        ("angle", np.array(angle))):  # fmt: skip
        out[key], out[f"{key}_sd"] = float(np.mean(values)), float(np.std(values))
    return out


__all__ = [
    "CREVELING",
    "CREVELING_FILE",
    "CREVELING_RESULTS",
    "EMERSON",
    "EMERSON_FILES",
    "EMERSON_URL",
    "JEPPESEN",
    "JEPPESEN_FILES",
    "JEPPESEN_MARGIN",
    "JEPPESEN_REACH",
    "JEPPESEN_RECORD",
    "compare_tracks",
    "creveling_stack",
    "detection_rate",
    "emerson_centre_lines",
    "emerson_orientation",
    "emerson_scan",
    "emerson_test_slice",
    "fetch_creveling",
    "fetch_emerson",
    "fetch_jeppesen",
    "jeppesen_mask",
    "jeppesen_orientation",
    "jeppesen_volume",
    "read_txm",
    "streamed_members",
    "track_errors",
]
