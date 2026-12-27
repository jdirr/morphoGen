"""Files of open records fetched at run time and checked against their SHA-256 sums."""

from __future__ import annotations

import hashlib
import urllib.parse
import urllib.request
from pathlib import Path

from morphogen.validation.alsi_foam import USER_AGENT


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_files(files: dict, names, directory, *, timeout: float, largest: float) -> dict:
    """The files ``names`` of ``files`` (``name: (url, size, sha256)``) in ``directory``,
    downloaded where they are missing or their sum is not the record's; their paths by name.
    Files larger than ``largest`` bytes are refused unless it is raised."""
    folder = Path(directory)
    names = [names] if isinstance(names, str) else list(names)
    for name in names:
        if name not in files:
            raise ValueError(f"{name}: not a file of the record ({', '.join(files)})")
        if files[name][1] > largest:
            size = files[name][1] / 1e6
            raise ValueError(f"{name}: {size:.0f} MB; raise 'largest' to fetch it")
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in names:
        url, _, sha = files[name]
        path = folder / urllib.parse.unquote(url.rsplit("/", 1)[-1])
        if not (path.is_file() and sha256(path) == sha):
            tmp = path.with_name(f".{path.name}.part")
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                with open(tmp, "wb") as handle:
                    for block in iter(lambda: reply.read(1 << 22), b""):
                        handle.write(block)
            if sha256(tmp) != sha:
                tmp.unlink()
                raise OSError(
                    f"{path.name}: its SHA-256 sum is not that of the record (a page of the "
                    "server in its place?)"
                )
            tmp.replace(path)
        out[name] = path
    return out
