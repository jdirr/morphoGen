"""The published datasets of Materials Commons, the repository of the PRISMS Center (University
of Michigan), read file by file.

The site offers a dataset as one archive, of tens of gigabytes for a set of tomographies. Its
interface for programs lists the folders of a published dataset and serves each of its files
alone, without an account::

    from morphogen.validation.materials_commons import fetch, folder

    folder(106)                                 # what the dataset holds at its root
    folder(106, "/Autocorrelations")            # name, size and MD5 sum of each file
    fetch(106, "/Autocorrelations/readme.txt", "coarsening")

:func:`fetch` checks each file against the size and the MD5 sum that the dataset publishes, or
against the ones given to it. The licence of a dataset is that of its page
(``https://materialscommons.org/public/datasets/<number>``, :func:`licence`); some state none.

The files belong to their authors: cite the dataset by its DOI."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from morphogen.validation.alsi_foam import USER_AGENT

__all__ = ["PublishedFile", "content", "fetch", "folder", "licence"]

#: The published datasets of the site, for programs
URL = "https://materialscommons.org/api/published/datasets/{}"


@dataclass(frozen=True)
class PublishedFile:
    """A file of a published dataset, or one of its folders (``is_folder``): its ``path`` in the
    ``dataset``, its ``identifier`` there, its ``size`` (bytes) and its ``md5`` sum."""

    dataset: int
    path: str
    identifier: int
    size: int = 0
    md5: str = ""

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[1]

    @property
    def is_folder(self) -> bool:
        return not self.md5


def _answer(url: str, timeout: float) -> bytes:
    """What the site answers at ``url``; asked again, up to three times, when it is busy (429,
    502, 503, 504) or when the transfer is cut."""
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
    )
    for wait in (1.0, 3.0, 9.0):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                return reply.read()
        except urllib.error.HTTPError as error:
            if error.code not in (429, 502, 503, 504):
                raise
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(wait)
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return reply.read()


def folder(dataset: int, path: str = "/", *, timeout: float = 120.0) -> list[PublishedFile]:
    """The files and the folders of the folder ``path`` of a published ``dataset`` (its root by
    default), in the order of their names; an empty list where there is no such folder."""
    path = "/" + path.strip("/")
    url = f"{URL.format(int(dataset))}/directories_by_path?" + urllib.parse.urlencode(
        {"path": path}
    )
    found = json.loads(_answer(url, timeout))["data"]
    root = path.rstrip("/")
    entries = [
        PublishedFile(
            int(dataset),
            f"{root}/{entry['name']}",
            int(entry["id"]),
            int(entry["size"] or 0),
            str(entry["checksum"] or ""),
        )
        for entry in found
    ]
    return sorted(entries, key=lambda entry: entry.name)


def licence(dataset: int, *, timeout: float = 120.0) -> str:
    """The licence that the page of a ``dataset`` states ("" where it states none)."""
    return str(json.loads(_answer(URL.format(int(dataset)), timeout))["data"].get("license") or "")


def _md5(data: bytes) -> str:
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def content(file: PublishedFile, *, timeout: float = 300.0) -> bytes:
    """The bytes of a published ``file``, whose size and MD5 sum are checked."""
    if file.is_folder:
        raise ValueError(f"{file.path}: a folder of dataset {file.dataset}, not a file")
    url = f"{URL.format(file.dataset)}/files/{file.identifier}/download"
    data = _answer(url, timeout)
    if len(data) != file.size or _md5(data) != file.md5:
        raise OSError(f"{file.path}: its size or MD5 sum is not the one the dataset publishes")
    return data


def fetch(dataset: int, path, directory, *, timeout: float = 300.0) -> Path:
    """The file ``path`` of a published ``dataset`` (its path there, or a
    :class:`PublishedFile`, whose size and MD5 sum then hold) in the local ``directory``,
    downloaded where it is missing or not the one published: its path."""
    if isinstance(path, PublishedFile):
        file = path
    else:
        parent, _, name = ("/" + str(path).strip("/")).rpartition("/")
        matching = [f for f in folder(dataset, parent or "/", timeout=timeout) if f.name == name]
        if not matching or matching[0].is_folder:
            raise FileNotFoundError(f"{path}: no such file in dataset {dataset}")
        file = matching[0]
    target = Path(directory) / file.name
    if target.is_file() and target.stat().st_size == file.size:
        if _md5(target.read_bytes()) == file.md5:
            return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.download")
    partial.write_bytes(content(file, timeout=timeout))
    return partial.replace(target)
