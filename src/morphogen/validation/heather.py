"""Diggle's heather (Diggle 1981): the mosaic of the heather plant (*Calluna vulgaris*) in a
plot of 10 x 20 m in Sweden, a binary image of the plane, the classic test of the Boolean
models of discs.

Diggle recorded where the heather covers the ground in a plot near Jädraås and fitted a
Boolean model of random discs to it. Ripley (1988) argued from its openings and closings
that a Boolean model of discs does not fit; Cressie (1991) tried more general grains. The
data are distributed with the R package spatstat.data (GPL >= 2), in three versions:

* ``coarse``: Diggle's own digitization, 100 x 200 pixels of 0.1 m, entered by hand as
  run lengths (a few single columns of it are known to be wrong);
* ``medium``: 256 x 512 pixels, the version of Diggle's website;
* ``fine``: 778 x 1570 pixels, scanned from the original map in 1994.

They are fetched at run time from CRAN, never shipped (:func:`fetch_heather`, the archive
checked against its MD5 sum), and read without R (:func:`heather`): the archive holds them
as an R data file, which :func:`read_rdata` reads (R's serialization of vectors, lists,
pairlists and attributes, the subset that spatstat's windows need).
"""

from __future__ import annotations

import bz2
import gzip
import hashlib
import lzma
import struct
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

#: The archive of spatstat.data that holds the data, its URLs (the current one, then that
#: of CRAN's archive once a newer version replaces it) and its MD5 sum
ARCHIVE = "spatstat.data_3.1-9.tar.gz"
URLS = (
    "https://cran.r-project.org/src/contrib/spatstat.data_3.1-9.tar.gz",
    "https://cran.r-project.org/src/contrib/Archive/spatstat.data/spatstat.data_3.1-9.tar.gz",
)
MD5 = "8bedb3fa5ce929975e512386122d580f"
MEMBER = "spatstat.data/data/heather.rda"
#: The three versions of the data
RESOLUTIONS = ("coarse", "medium", "fine")


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def fetch_heather(directory, *, timeout: float = 120.0) -> Path:
    """Download the archive of spatstat.data into ``directory`` (kept if already there
    with the right MD5 sum), checked against its MD5 sum; its path."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ARCHIVE
    if path.is_file() and _md5(path) == MD5:
        return path
    errors = []
    for url in URLS:
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                path.write_bytes(response.read())
        except OSError as exc:
            errors.append(f"{url}: {exc}")
            continue
        if _md5(path) == MD5:
            return path
        path.unlink()
        errors.append(f"{url}: not the MD5 sum of {ARCHIVE}")
    raise OSError("the heather data could not be fetched: " + "; ".join(errors))


# -- R's serialization ----------------------------------------------------------------------

# the types of R's objects read: nothing, a reference, a symbol, a pairlist, a string, and
# vectors of logicals, integers, reals and strings, and lists
_NIL, _REF, _SYM, _LIST, _CHAR = 254, 255, 1, 2, 9
_LGL, _INT, _REAL, _STR, _VEC = 10, 13, 14, 16, 19
_SPECIAL = {253, 252, 251, 250, 242, 241}  # environments and markers, read as None


class _Reader:
    """R's XDR serialization (formats 2 and 3), the types of data: vectors, lists,
    pairlists, symbols, strings and attributes."""

    def __init__(self, data: bytes):
        self.data, self.pos, self.refs = data, 0, []

    def int(self) -> int:
        (v,) = struct.unpack_from(">i", self.data, self.pos)
        self.pos += 4
        return v

    def length(self) -> int:
        n = self.int()
        if n == -1:
            hi, lo = self.int(), self.int()
            n = (hi << 32) + lo
        return n

    def ints(self, n: int) -> np.ndarray:
        v = np.frombuffer(self.data, dtype=">i4", count=n, offset=self.pos).astype(np.int64)
        self.pos += 4 * n
        return v

    def item(self):
        flags = self.int()
        kind = flags & 0xFF
        has_attr, has_tag = bool(flags & (1 << 9)), bool(flags & (1 << 10))
        if kind == _NIL or kind in _SPECIAL:
            return None
        if kind == _REF:
            index = flags >> 8
            return self.refs[(index or self.int()) - 1]
        if kind == _SYM:
            name = self.item()
            self.refs.append(name)
            return name
        if kind == _LIST:  # a pairlist: (tag, value) pairs, as a dict when tagged
            out, untagged = {}, []
            while True:
                attrs = self.item() if has_attr else None
                tag = self.item() if has_tag else None
                value = self.item()
                if tag is None:
                    untagged.append(value)
                else:
                    out[tag] = value
                del attrs
                flags = self.int()
                kind = flags & 0xFF
                if kind != _LIST:
                    self.pos -= 4
                    self.item()  # the end of the pairlist
                    break
                has_attr, has_tag = bool(flags & (1 << 9)), bool(flags & (1 << 10))
            return out if out or not untagged else untagged
        if kind == _CHAR:
            n = self.int()
            if n == -1:
                return None
            text = self.data[self.pos : self.pos + n].decode("utf-8", "replace")
            self.pos += n
            return text
        if kind in (_LGL, _INT):
            v = self.ints(self.length())
            out = v.astype(bool) if kind == _LGL else v
            if kind == _LGL:
                out = np.where(v == -(2**31), False, out)
        elif kind == _REAL:
            n = self.length()
            out = np.frombuffer(self.data, dtype=">f8", count=n, offset=self.pos).astype(float)
            self.pos += 8 * n
        elif kind == _STR:
            out = [self.item() for _ in range(self.length())]
        elif kind == _VEC:
            out = [self.item() for _ in range(self.length())]
        else:
            raise ValueError(f"R data: the type {kind} is not read")
        if has_attr:
            attrs = self.item() or {}
            if isinstance(out, np.ndarray) and "dim" in attrs:
                dim = [int(d) for d in np.atleast_1d(attrs["dim"])]
                out = out.reshape(dim[::-1]).T  # R stores matrices by columns
            if isinstance(out, list) and "names" in attrs:
                out = dict(zip(attrs["names"], out, strict=False))
        return out


def read_rdata(raw: bytes) -> dict:
    """The objects of an R data file (``save()``: ``RDX2`` or ``RDX3``, compressed by gzip,
    bzip2 or xz or not) by name: vectors as arrays (matrices with their dimensions), lists
    with names as dicts, strings as str."""
    for magic, unpack in ((b"\x1f\x8b", gzip.decompress), (b"BZh", bz2.decompress),
                          (b"\xfd7zXZ", lzma.decompress)):  # fmt: skip
        if raw.startswith(magic):
            raw = unpack(raw)
            break
    if raw[:5] not in (b"RDX2\n", b"RDX3\n") or raw[5:7] != b"X\n":
        raise ValueError("R data: not an R data file in XDR form")
    reader = _Reader(raw)
    reader.pos = 7
    version = reader.int()
    reader.int(), reader.int()  # the versions of R that wrote it and can read it
    if version == 3:
        n = reader.int()
        reader.pos += n  # the native encoding
    out = reader.item()
    if not isinstance(out, dict):
        raise ValueError("R data: no named objects")
    return out


def heather(path, resolution: str = "coarse"):
    """One version of the heather data (``coarse``, ``medium`` or ``fine``) from the archive
    of :func:`fetch_heather`: a :class:`~morphogen.image.VoxelImage` one voxel thick along
    z, 1 where the heather grows and 0 elsewhere, along x the short side of the plot (10 m)
    and along y its long side (20 m), as in spatstat, its pixels in metres, not
    periodic."""
    from morphogen.image import VoxelImage

    if resolution not in RESOLUTIONS:
        raise ValueError(f"resolution: one of {RESOLUTIONS}")
    with tarfile.open(path, "r:gz") as tar:
        member = tar.extractfile(MEMBER)
        if member is None:
            raise ValueError(f"{path}: no {MEMBER}")
        objects = read_rdata(member.read())
    window = objects["heather"][resolution]
    mask = np.asarray(window["m"], dtype=bool)  # rows along y, columns along x
    dx, dy = float(np.ravel(window["xstep"])[0]), float(np.ravel(window["ystep"])[0])
    x0, y0 = float(np.ravel(window["xrange"])[0]), float(np.ravel(window["yrange"])[0])
    data = mask.T[:, :, None].astype(np.uint8)
    return VoxelImage(np.ascontiguousarray(data), spacing=(dx, dy, min(dx, dy)),
                      origin=(x0, y0, 0.0), periodic=False,
                      name=f"heather ({resolution})")  # fmt: skip
