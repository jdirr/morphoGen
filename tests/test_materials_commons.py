"""The reader of the published datasets of Materials Commons, against answers written here."""

import hashlib
import io
import json
import urllib.error

import pytest

from morphogen.validation import materials_commons
from morphogen.validation.materials_commons import PublishedFile, content, fetch, folder, licence

TABLE = b"time,size\n0,1\n"


@pytest.fixture
def site(monkeypatch):
    """A site of one dataset, 7: a file and a folder at its root; the requests it received."""
    asked, busy, md5 = [], [], hashlib.md5(TABLE).hexdigest()
    entries = [
        {"id": 12, "name": "table.csv", "size": len(TABLE), "checksum": md5},
        {"id": 11, "name": "Slices", "size": 0, "checksum": ""},
    ]

    def urlopen(request, timeout):
        asked.append(request.full_url)
        if busy:
            raise urllib.error.HTTPError(request.full_url, busy.pop(), "busy", {}, io.BytesIO())
        place = request.full_url.split("/datasets/")[1]
        answers = {
            "7": json.dumps({"data": {"license": "CC BY 4.0"}}).encode(),
            "8": json.dumps({"data": {}}).encode(),
            "7/directories_by_path?path=%2F": json.dumps({"data": entries}).encode(),
            "7/directories_by_path?path=%2FSlices": b'{"data": []}',
            "7/files/12/download": TABLE,
        }
        if place not in answers:
            raise urllib.error.HTTPError(request.full_url, 400, "No such file", {}, io.BytesIO())
        return io.BytesIO(answers[place])

    monkeypatch.setattr(materials_commons.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(materials_commons.time, "sleep", lambda seconds: None)
    return asked, busy


def test_the_folders_of_a_dataset(site):
    slices, table = folder(7)
    assert (slices.path, slices.is_folder) == ("/Slices", True)
    assert (table.path, table.name, table.size, table.is_folder) == (
        "/table.csv", "table.csv", len(TABLE), False,
    )  # fmt: skip
    assert folder(7, "Slices/") == []
    assert (licence(7), licence(8)) == ("CC BY 4.0", "")


def test_a_file_is_fetched_once_and_checked(site, tmp_path):
    asked, busy = site
    busy.append(503)  # the first request finds the site busy, and is made again
    path = fetch(7, "table.csv", tmp_path / "new")
    assert path.read_bytes() == TABLE and not list(path.parent.glob(".*"))
    fetch(7, "/table.csv", tmp_path / "new")
    assert sum(url.endswith("/download") for url in asked) == 1
    path.write_bytes(b"x" * len(TABLE))  # damaged: the size alone does not tell
    assert fetch(7, folder(7)[1], tmp_path / "new").read_bytes() == TABLE


def test_what_is_refused(site, tmp_path):
    with pytest.raises(FileNotFoundError, match="no such file"):
        fetch(7, "/absent.csv", tmp_path)
    with pytest.raises(FileNotFoundError):
        fetch(7, "/Slices", tmp_path)
    with pytest.raises(ValueError, match="a folder"):
        content(folder(7)[0])
    with pytest.raises(OSError, match="MD5"):
        fetch(7, PublishedFile(7, "/table.csv", 12, len(TABLE), "0" * 32), tmp_path)
    assert not list(tmp_path.iterdir())
    with pytest.raises(urllib.error.HTTPError):
        content(PublishedFile(7, "/table.csv", 99, 1, "0" * 32))
