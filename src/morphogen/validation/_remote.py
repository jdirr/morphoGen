"""Files of public repositories read over HTTP: whole, by ranges of bytes, and from inside
archives of many gigabytes without downloading them.

The NIST Public Data Repository answers requests for a range of bytes. A zip archive lists
its members at its end, so that one member costs the bytes of that list and its own
(:func:`archive`; :func:`members` for many at once); an archive stored without compression
inside another one is read in the same way (:func:`nested`)."""

from __future__ import annotations

import hashlib
import http.client
import io
import struct
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from morphogen.validation.alsi_foam import USER_AGENT

#: The answers of a server that may serve the same request a little later
BUSY = (429, 502, 503, 504)


def request(url: str, *, timeout: float = 120.0, span: tuple[int, int] | None = None):
    """The answer to a request for ``url``, or for its bytes ``span`` (first, last); a server
    that is busy, asks for fewer requests or is not reached behind its gateway (:data:`BUSY`) is
    asked again, up to four times, after the time that it gives or 2, 4, 8 and 16 s."""
    headers = {"User-Agent": USER_AGENT}
    if span is not None:
        headers["Range"] = f"bytes={span[0]}-{span[1]}"
    asked = urllib.request.Request(url, headers=headers)
    for wait in (2.0, 4.0, 8.0, 16.0):
        try:
            return urllib.request.urlopen(asked, timeout=timeout)
        except urllib.error.HTTPError as error:
            if error.code not in BUSY:
                raise
            after = (error.headers or {}).get("Retry-After", "")
            time.sleep(min(float(after), 60.0) if after.isdigit() else wait)
    return urllib.request.urlopen(asked, timeout=timeout)


class RemoteFile(io.RawIOBase):
    """A file of a server that answers ranges of bytes, read as a local one; ``start`` and
    ``size`` keep a part of it. A transfer cut on the way goes on, up to four times."""

    def __init__(
        self, url: str, *, start: int = 0, size: int | None = None, timeout: float = 120.0
    ) -> None:
        super().__init__()
        self.url, self.start, self.timeout, self.place = url, start, timeout, 0
        if size is None:
            with request(url, timeout=timeout, span=(0, 0)) as answer:
                span = answer.headers.get("Content-Range")
            if span is None:
                raise OSError(f"{url}: the server does not serve ranges of bytes")
            size = int(span.rsplit("/", 1)[1]) - start
        self.size = size

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.place

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.place = (0, self.place, self.size)[whence] + offset
        return self.place

    def readinto(self, buffer) -> int:
        count = min(len(buffer), self.size - self.place)
        if count <= 0:
            return 0
        first = self.start + self.place
        last, data = first + count - 1, b""
        for left in reversed(range(5)):  # a transfer that is cut goes on from where it was
            try:
                with request(self.url, timeout=self.timeout, span=(first, last)) as answer:
                    data += answer.read()
                break
            except urllib.error.HTTPError:
                raise
            except (http.client.IncompleteRead, OSError) as error:
                part = getattr(error, "partial", b"")
                data, first = data + part, first + len(part)
                if left == 0:
                    raise
        if len(data) != count:
            raise OSError(f"{self.url}: {len(data)} bytes received of {count}")
        buffer[:count] = data
        self.place += count
        return count


def opened(remote) -> zipfile.ZipFile:
    """The zip archive of a remote file open for reading. Its end, where an archive lists its
    members, is read first: :mod:`zipfile` reports an error of the server there as a file that
    is not an archive."""
    remote.seek(max(remote.seek(0, io.SEEK_END) - (1 << 16), 0))
    remote.read()
    return zipfile.ZipFile(remote)


def archive(url: str, *, block: int = 1 << 20) -> zipfile.ZipFile:
    """The zip archive at ``url``, its members read by ranges of bytes (``block``: the least
    number asked for at once)."""
    return zipfile.ZipFile(io.BufferedReader(RemoteFile(url), block))


def nested(url: str, member: str, *, block: int = 1 << 22) -> zipfile.ZipFile:
    """The zip archive ``member``, stored without compression in the archive at ``url``."""
    with archive(url) as outer:
        info = outer.getinfo(member)
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{member} is compressed in {url}: extract it first")
    whole = RemoteFile(url)
    whole.seek(info.header_offset)
    header = bytearray(30)
    whole.readinto(header)
    name, extra = struct.unpack("<HH", header[26:30])
    start = info.header_offset + 30 + name + extra
    part = RemoteFile(url, start=start, size=info.file_size)
    return zipfile.ZipFile(io.BufferedReader(part, block))


def members(url: str, names, *, workers: int = 4, timeout: float = 15.0) -> list[bytes]:
    """The contents of several members ``names`` of the zip archive at ``url``, asked for
    ``workers`` at a time, one request each: a server far away takes longer to answer than to
    send a small member. A request that stays without an answer for ``timeout`` (s) is made
    again. Their sums are checked."""
    with archive(url) as whole:
        found = [whole.getinfo(name) for name in names]
        size = whole.fp.seek(0, io.SEEK_END)

    def read(info) -> bytes:
        # the header of the member, whose length is only known once read, then its data
        length = 30 + len(info.filename.encode()) + 1024 + info.compress_size
        length = min(length, size - info.header_offset)
        part = RemoteFile(url, start=info.header_offset, size=length, timeout=timeout)
        data = bytearray(length)
        part.readinto(data)
        name, extra = struct.unpack("<HH", data[26:30])
        start = 30 + name + extra
        body = bytes(data[start : start + info.compress_size])
        if info.compress_type == zipfile.ZIP_DEFLATED:
            body = zlib.decompress(body, -15)
        elif info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"{info.filename}: a compression that is not read here")
        if zlib.crc32(body) != info.CRC:
            raise OSError(f"{url}: {info.filename} is not the one expected (its sum)")
        return body

    with ThreadPoolExecutor(int(workers)) as pool:
        return list(pool.map(read, found))


def sha256(path) -> str:
    """The SHA-256 sum of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for piece in iter(lambda: handle.read(1 << 20), b""):
            digest.update(piece)
    return digest.hexdigest()


def fetch(
    path, size: int, checksum: str, url: str, member: str | None = None, *, timeout: float = 120.0
) -> Path:
    """The file ``path``, downloaded from ``url`` (or from its ``member``, where ``url`` is an
    archive) unless it is already there with its ``size`` and its SHA-256 ``checksum``."""
    path = Path(path)
    if path.is_file() and path.stat().st_size == size and sha256(path) == checksum:
        return path
    if member is None:
        with request(url, timeout=timeout) as answer:
            data = answer.read()
    else:
        with archive(url) as whole:
            data = whole.read(member)
    if hashlib.sha256(data).hexdigest() != checksum:
        raise OSError(f"{url}: the file received is not the one expected (SHA-256 sum)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path
