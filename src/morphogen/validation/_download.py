"""The downloads of the validations: the files of published records, asked for under the name of
morphoGen, asked for again when the network fails, written aside and put in place once their
size and their sum are those of the record."""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable
from http.client import HTTPException
from pathlib import Path
from ssl import SSLError
from urllib.error import URLError
from urllib.request import Request, urlopen

from morphogen._version import __version__

log = logging.getLogger("morphogen")

#: The User-Agent of the requests: some servers refuse the default one of a client (in 2026
#: Zenodo curl's and NLR's catalogue Python's, HTTP 403)
USER_AGENT = f"morphoGen/{__version__} (scientific data)"
#: The pause (s) before the second attempt, twice as long before each of the next ones
PAUSE = 1.0
#: The bytes read at once
BLOCK = 1 << 22


def digest(data: bytes | Path, kind: str = "sha256") -> str:
    """The sum of bytes or of a file, by the algorithm ``kind`` of :mod:`hashlib`."""
    out = hashlib.new(kind, usedforsecurity=False)
    if isinstance(data, Path):
        with open(data, "rb") as handle:
            for block in iter(lambda: handle.read(BLOCK), b""):
                out.update(block)
    else:
        out.update(data)
    return out.hexdigest()


def opened(url: str, *, timeout: float, start: int | None = None, stop: int | None = None):
    """The answer of a server (to use in a ``with``), of the bytes ``start:stop`` of the file
    alone if they are given."""
    headers = {"User-Agent": USER_AGENT}
    if start is not None:
        headers["Range"] = f"bytes={start}-{stop - 1}"
    return urlopen(Request(url, headers=headers), timeout=timeout)


def again(ask: Callable, url: str, *, attempts: int = 4):
    """What ``ask()``, a request of ``url``, returns; called again while the network or the
    server fails, up to ``attempts`` times. A refusal (403, 404...) is an answer: it is raised
    at once."""
    for k in range(attempts):
        try:
            return ask()
        except (URLError, ConnectionError, TimeoutError, SSLError, HTTPException) as error:
            code = getattr(error, "code", None)
            refused = code is not None and code < 500 and code not in (408, 429)
            if refused or k == attempts - 1:
                if isinstance(error, OSError):
                    raise
                raise ConnectionError(f"{url}: {error!r}") from error
            log.warning("%s: %r; asked again in %g s", url, error, PAUSE * 2**k)
            time.sleep(PAUSE * 2**k)


def _receive(url: str, path: Path, timeout: float) -> None:
    """The answer to ``url`` written to ``path``: as many bytes as the server announces."""
    with opened(url, timeout=timeout) as reply, open(path, "wb") as handle:
        announced = (getattr(reply, "headers", None) or {}).get("Content-Length")
        for block in iter(lambda: reply.read(BLOCK), b""):
            handle.write(block)
        received = handle.tell()
    if announced is not None and received < int(announced):
        raise ConnectionError(f"{url}: {received} bytes received of {announced}")


def fetched(
    url: str,
    path: Path,
    total: str,
    *,
    kind: str = "sha256",
    size: int | None = None,
    timeout: float,
    wrong: str,
) -> Path:
    """The file of a record at ``path``: kept if it is there with the sum ``total`` (by the
    algorithm ``kind``) and the ``size`` of the record (if given), downloaded from ``url``
    otherwise. A download with another sum or size is an ``OSError`` of the message
    ``wrong``, and no file is left."""

    def right(file: Path) -> bool:
        known = file.is_file() and (size is None or file.stat().st_size == size)
        return known and digest(file, kind) == total

    if right(path):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    aside = path.with_name(f".{path.name}.download")
    try:
        again(lambda: _receive(url, aside, timeout), url)
        if not right(aside):
            path.unlink(missing_ok=True)
            raise OSError(wrong)
        return aside.replace(path)
    finally:
        aside.unlink(missing_ok=True)
