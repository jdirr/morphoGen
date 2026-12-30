"""The reader of the fatigue benchmark of AM Bench 2025
(:mod:`morphogen.validation.ambench_fatigue`), from small files of its form, and the reading
of remote archives by ranges of bytes, from a server on this machine."""

import hashlib
import http.client
import http.server
import io
import re
import threading
import urllib.error
import zipfile
import zlib

import numpy as np
import pytest

from morphogen.validation import _remote
from morphogen.validation import ambench_fatigue as af
from test_alsi_foam import _xlsx


@pytest.fixture
def server():
    """A server of the files of a table, that answers ranges of bytes and logs them."""
    files, asked = {}, []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            data = files[self.path[1:]]
            span = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
            first, last = map(int, span.groups()) if span else (0, len(data) - 1)
            last = min(last, len(data) - 1)
            asked.append((self.path[1:], last + 1 - first))
            self.send_response(206 if span else 200)
            self.send_header("Content-Length", str(last + 1 - first))
            if span:
                self.send_header("Content-Range", f"bytes {first}-{last}/{len(data)}")
            self.end_headers()
            self.wfile.write(data[first : last + 1])

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/", files, asked
    httpd.shutdown()
    httpd.server_close()


def _zip(members, compression=zipfile.ZIP_DEFLATED) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return out.getvalue()


def test_a_member_of_a_remote_archive_costs_its_own_bytes(server, tmp_path, monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    url, files, asked = server
    noise = np.random.default_rng(0).bytes(6 << 20)
    inner = _zip({"deep.csv": b"4,5\n" * 50})
    files["big.zip"] = _zip(
        {"noise.bin": noise, "a/small.csv": b"1,2\n" * 100, "in.zip": inner},
        zipfile.ZIP_STORED,
    )
    data = b"1,2\n" * 100
    target = tmp_path / "new" / "small.csv"
    arguments = (len(data), hashlib.sha256(data).hexdigest(), url + "big.zip", "a/small.csv")
    assert _remote.fetch(target, *arguments).read_bytes() == data
    assert sum(count for _, count in asked) < len(noise) / 2
    before = len(asked)
    _remote.fetch(target, *arguments)
    assert len(asked) == before  # kept
    with pytest.raises(OSError, match="SHA-256"):
        _remote.fetch(tmp_path / "bad.csv", 1, "0" * 64, url + "big.zip")
    assert not (tmp_path / "bad.csv").exists()
    with _remote.nested(url + "big.zip", "in.zip") as archive:
        assert archive.read("deep.csv") == b"4,5\n" * 50
    # many members at once, a request each, their sums checked
    count = len(asked)
    texts = {f"{k}.txt": bytes(str(k), "ascii") * (50 + k) for k in range(5)}
    files["many.zip"] = _zip(texts)
    names = ["3.txt", "0.txt", "4.txt"]
    assert _remote.members(url + "many.zip", names) == [texts[n] for n in names]
    assert len(asked) <= count + 8
    assert _remote.members(url + "big.zip", ["a/small.csv", "in.zip"]) == [data, inner]
    broken = bytearray(files["many.zip"])
    broken[broken.index(b"0.txt") + 5 + 4] ^= 0xFF
    files["broken.zip"] = bytes(broken)
    with pytest.raises((OSError, zlib.error)):
        _remote.members(url + "broken.zip", ["0.txt"])
    files["packed.zip"] = _zip({"in.zip": inner})
    with pytest.raises(ValueError, match="compressed"):
        _remote.nested(url + "packed.zip", "in.zip")


def _workbook() -> bytes:
    """The two tables side by side of the workbook of the answers: the porous bars from the
    first column, the pressed ones from the fifteenth."""

    def row(vac=(), hip=()):
        return [*vac, *[None] * (14 - len(vac)), *hip]

    limit = 1.43 * 701.8 / 100 ** (1 / 6), 1.56 * 701.8 / 100 ** (1 / 6)
    return _xlsx({
        "data": [
            row(("800VAC",), ("800HIP",)),
            row(("Test #", "specimen ID #"), ("Test #", "specimen ID #")),
            row((1.0, "77", "a", "4.1", 700.0, 90.0, None, None, 2e5, 100.0, limit[0], None, ""),
                (1.0, "18", "a", "4.1", 750.0, 90.0, None, None, None, "who", "10M runout")),
            row((2.0, "XCT-5 a", "a", "4.1", 600.0, 90.0, None, 590.0, 3e6, 100.0, limit[1], None,
                 ""), (2.0, "94", "a", "4.1", 800.0, 90.0, None, None, None, "who",
                       "runout 10,023,253")),
            row((3.0, "9", "a", "4.1", 500.0, 90.0, None, None, 1e7, None, None, None,
                 "runout 24,475,126"),
                (3.0, "46", "a", "4.1", 1000.0, 90.0, 99428.0, 4.15, 992.0, "who", "")),
            row((4.0, "61", "a", "4.1", 500.0, 90.0, None, None, 1e4, 50.0, 1.0, None,
                 "invalid test"),
                (4.0, "6", "a", "4.1", 1100.0, 90.0, 87313.0, None, None, "who", "")),
        ]
    })  # fmt: skip


def test_the_tests_of_the_workbook(tmp_path):
    path = tmp_path / "answers.xlsx"
    path.write_bytes(_workbook())
    found = {(t.condition, t.specimen): t for t in af.tests(path)}
    assert len(found) == 7 and ("VAC", "61") not in found  # the invalid test
    first = found["VAC", "77"]
    assert (first.stress, first.cycles, first.runout) == (700.0, 2e5, False)
    assert (first.root_area, first.location) == (100.0, "surface")
    scanned = found["VAC", "5"]
    assert (scanned.stress, scanned.location) == (590.0, "internal")  # the corrected stress
    kept = found["VAC", "9"]
    assert (kept.runout, kept.cycles, kept.root_area) == (True, 24475126.0, None)
    assert found["HIP", "18"].cycles == 10e6 and found["HIP", "94"].cycles == 10023253.0
    assert found["HIP", "46"].stress == 992.0 and not found["HIP", "6"].runout


def _images() -> dict[str, bytes]:
    """The archive of a scan of 40 images: a bar of radius 30 voxels, its axis off the middle
    of the images and tilted, and three pores: a ball, an oblique plate seen thinner than it
    is along the bar, and two voxels one above the other under the surface."""
    tifffile = pytest.importorskip("tifffile")
    y, x = np.mgrid[:80, :90]
    members = {}
    for k in range(40):
        away = np.hypot(x - 45.0 - 0.1 * k, y - 38.0 + 0.05 * k)
        pores = np.zeros((80, 90), dtype=np.uint16)
        pores[(x - 47) ** 2 + (y - 36) ** 2 + (k - 20) ** 2 < 36.5] = 1
        if 5 <= k < 15:
            pores[20 + k, 30:36] = 7
        if k in (30, 31):
            pores[36, 76] = 9
        metal = np.where((away < 30.0) & (pores == 0), 255, 0).astype(np.uint8)
        for folder, image in (("2_labeled_pores", pores), ("2_binary_solid/closed_surf", metal)):
            out = io.BytesIO()
            tifffile.imwrite(out, image)
            members[f"RBF_09/{folder}/rbf_09_{k + 61:04d}.tif"] = out.getvalue()
        members[f"RBF_09/2_binary_solid/default_surf/rbf_09_{k + 61:04d}.tif"] = b"not read"
    return members


def test_the_pores_measured_on_the_images_of_a_scan(tmp_path):
    with zipfile.ZipFile(io.BytesIO(_zip(_images()))) as archive:
        table = af.measure(archive, voxel=5.0)
    label, across, down, height, radius, sizes, ligament = table.T
    assert list(label) == [1, 7, 9]
    assert radius == pytest.approx(np.full(3, 150.0), rel=0.01)
    # the axis at the height of each pore, within a third of a voxel
    z = np.array([20.0, 9.5, 30.5])
    assert height == pytest.approx(5 * z)
    assert across == pytest.approx(5 * (np.array([47, 32.5, 76]) - 45 - 0.1 * z), abs=1.6)
    assert down == pytest.approx(5 * (np.array([36, 29.5, 36]) - 38 + 0.05 * z), abs=1.6)
    # the plate covers 10 rows of 6 pixels, the two voxels one pixel
    assert sizes[1:] == pytest.approx([5 * np.sqrt(60), 5.0])
    assert sizes[0] == pytest.approx(5 * np.sqrt(np.pi * 36.5), rel=0.02)
    # the last: 76 - 45 - 3.1 voxels from the axis, half a voxel for its edge
    assert ligament[2] == pytest.approx(5 * (30 - np.hypot(27.9, 0.45) - 0.5), abs=1.6)
    with (
        zipfile.ZipFile(io.BytesIO(_zip({"a.txt": b""}))) as archive,
        pytest.raises(ValueError, match="as many images"),
    ):
        af.measure(archive)


def test_a_scan_fetched_once_and_read(server, tmp_path, monkeypatch):
    """The files of a record of this machine: kept once made, and the pores of the scan."""
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    url, files, asked = server
    book = _workbook()
    files["book.xlsx"], files["RBF_09.zip"] = book, _zip(_images())
    monkeypatch.setattr(af, "RECORD", url)
    monkeypatch.setattr(af, "WORKBOOK", ("book.xlsx", len(book), hashlib.sha256(book).hexdigest()))
    monkeypatch.setattr(af, "ARCHIVE", url + "RBF_{specimen:02d}.zip")
    monkeypatch.setattr(af, "KILLERS", {"9": 7})
    paths = af.fetch(tmp_path)
    assert sorted(paths) == ["book.xlsx", "rbf_09_pores.csv"]
    count = len(asked)
    af.fetch(tmp_path)
    assert len(asked) == count and count < 12
    found = af.scan(tmp_path, "9")
    # the ball is the largest, but close to the axis, where the bending leaves no stress
    assert list(found.pores.labels) == [1, 7, 9] and found.pores.rank(found.killer) == 1
    assert found.pores.stress[0] < 0.05 and found.pores.root_area.argmax() == 0
    assert set(found.pores.location) == {"internal"}  # 1.6 voxels above the last, 1.1 wide
    sizes = found.pores.equivalent()
    halves = found.maxima(found.length / 2)
    assert halves == pytest.approx([sizes[1], max(sizes[0], sizes[2])])
    with pytest.raises(ValueError, match="a specimen of"):
        af.scan(tmp_path, "10")


def test_a_busy_server_is_asked_again(monkeypatch):
    waits, answers = [], [429, 503, None]

    def urlopen(asked, timeout):
        code = answers.pop(0)
        if code is None:
            return "answer"
        raise urllib.error.HTTPError("u", code, "busy", {"Retry-After": "7"}, None)

    monkeypatch.setattr(_remote.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(_remote.time, "sleep", waits.append)
    assert _remote.request("https://example.org/") == "answer" and waits == [7.0, 7.0]
    answers[:] = [404]
    with pytest.raises(urllib.error.HTTPError):
        _remote.request("https://example.org/")


def test_the_curve_of_the_porous_bars_from_the_pressed_ones(tmp_path):
    """Tests drawn about a known curve: the porous curve meets Murakami's limit at 1e7."""
    rng = np.random.default_rng(4)
    stress = np.repeat([950.0, 1000.0, 1050.0, 1100.0], 8)
    lives = 1e7 * (900.0 / stress) ** 30 * 10 ** rng.normal(0, 0.1, len(stress))
    made = [
        af.Test("HIP", str(k), s, n, False, None, "surface", "")
        for k, (s, n) in enumerate(zip(stress, lives, strict=True))
    ]
    curve = af.porous_curve(af.sound_curve(made, draws=500))
    assert curve.law.plain == pytest.approx(900.0, rel=0.01)
    limit = 1.43 * (900 / 1.6 + 120) / 100 ** (1 / 6)
    assert curve.stress(1e7, 100.0) == pytest.approx(limit, rel=0.01)
    assert curve.stress(1.0, 100.0) == af.TENSILE["HIP"]


def test_a_transfer_that_is_cut_goes_on(monkeypatch):
    data, spans = bytes(range(200)), []

    class Answer(io.BytesIO):
        def __init__(self, sent):
            super().__init__(sent)
            self.headers = {"Content-Range": f"bytes 0-0/{len(data)}"}

        def read(self):
            whole = super().read()
            if len(whole) > 60:
                raise http.client.IncompleteRead(whole[:60], len(whole) - 60)
            return whole

    def request(url, *, timeout, span):
        spans.append(span)
        return Answer(data[span[0] : span[1] + 1])

    monkeypatch.setattr(_remote, "request", request)
    file = _remote.RemoteFile("https://somewhere/file")
    file.seek(10)
    assert file.read(150) == data[10:160]
    assert spans == [(0, 0), (10, 159), (70, 159), (130, 159)]
    monkeypatch.setattr(Answer, "read", lambda self: (_ for _ in ()).throw(ConnectionResetError()))
    with pytest.raises(ConnectionResetError):
        file.read(20)
    assert len(spans) == 4 + 5
