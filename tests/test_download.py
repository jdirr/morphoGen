"""The downloads of the validations, on a server of this machine: a file fetched once and
checked, refused when it is not that of the record, asked for again when the network fails;
and every fetch function, which does so by the same few lines."""

from __future__ import annotations

import ast
import hashlib
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from helpers import serve
from morphogen import validation
from morphogen.validation import (
    _download,
    alsi_foam,
    am_coupons,
    battery_electrodes,
    digital_rocks,
    dvc_challenge,
    heather,
    mechanical_mnist,
    mixed_mode,
    mortar,
    multiaxial_fatigue,
    opensg_cases,
    patchy_assembly,
    polyurethane,
    wing_box,
)

DATA = bytes(range(256)) * 40


@pytest.fixture
def server(monkeypatch):
    """A server on this machine: its address, the answers it gives in turn to any request
    (a status, a body and the length it announces; the last one again and again) and the
    clients that asked. No pause between two attempts."""
    monkeypatch.setattr(_download, "PAUSE", 0.0)
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)

    state = SimpleNamespace(answers=[], clients=[])

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state.clients.append(self.headers["User-Agent"])
            status, body, length = state.answers[min(len(state.clients), len(state.answers)) - 1]
            if status is None:  # the connection closed without an answer
                return
            self.send_response(status)
            self.send_header("Content-Length", str(length))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            """Nothing written."""

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as running:
        thread = threading.Thread(target=running.serve_forever, daemon=True)
        thread.start()
        state.url = f"http://127.0.0.1:{running.server_address[1]}/file.bin"
        yield state
        running.shutdown()
        thread.join()


def _ask(server, folder: Path, **options) -> Path:
    options = {"total": hashlib.sha256(DATA).hexdigest(), "timeout": 10.0} | options
    return _download.fetched(
        server.url, folder / "new" / "file.bin", wrong="not the file of the record", **options
    )


def _files(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.rglob("*") if p.is_file())


GOOD = (200, DATA, len(DATA))
SHORT = (200, DATA[:5000], len(DATA))


def test_a_file_fetched_once(server, tmp_path):
    """The file asked for under the name of the library and kept; one of another content at
    its place replaced; its size and an MD5 sum as well."""
    server.answers = [GOOD]
    path = _ask(server, tmp_path)
    assert path.read_bytes() == DATA and server.clients == [_download.USER_AGENT]
    assert _download.USER_AGENT.startswith("morphoGen/")
    assert _ask(server, tmp_path) == path and len(server.clients) == 1
    path.write_bytes(DATA[:-1])
    assert _ask(server, tmp_path).read_bytes() == DATA and len(server.clients) == 2
    md5 = hashlib.md5(DATA, usedforsecurity=False).hexdigest()
    _ask(server, tmp_path, total=md5, kind="md5", size=len(DATA))
    assert len(server.clients) == 2 and _files(tmp_path) == ["file.bin"]


@pytest.mark.parametrize("options", [{"total": "0" * 64}, {"size": len(DATA) + 1}])
def test_another_file_refused(server, tmp_path, options):
    """A wrong sum or size: the message of the caller, one request, no file left."""
    server.answers = [GOOD]
    with pytest.raises(OSError, match=r"^not the file of the record$"):
        _ask(server, tmp_path, **options)
    assert len(server.clients) == 1 and _files(tmp_path) == []


@pytest.mark.parametrize("failure", [(503, b"", 0), (429, b"", 0), SHORT, (None, b"", 0)])
def test_asked_again_after_a_failure(server, tmp_path, failure):
    """An error of the server, an answer cut short or none at all: asked for again, to the
    end; the error of the last attempt when all fail, and no file left."""
    server.answers = [failure, failure, GOOD]
    assert _ask(server, tmp_path).read_bytes() == DATA and len(server.clients) == 3
    server.clients.clear()
    server.answers = [failure]
    with pytest.raises(OSError):
        _ask(server, tmp_path / "other")
    assert len(server.clients) == 4 and _files(tmp_path / "other") == []


@pytest.mark.parametrize("status", [403, 404])
def test_a_refusal_is_an_answer(server, tmp_path, status):
    server.answers = [(status, b"", 0), GOOD]
    with pytest.raises(urllib.error.HTTPError, match=str(status)):
        _ask(server, tmp_path)
    assert len(server.clients) == 1 and _files(tmp_path) == []


FETCH = {
    "alsi_foam": lambda d: alsi_foam.fetch(
        d, next(n for n in alsi_foam.FILES if alsi_foam.source(n)[1] is None)
    ),
    "am_coupons": am_coupons.fetch,
    "battery_electrodes": lambda d: battery_electrodes.fetch("1-CAL", d, omegas=0.99),
    "digital_rocks": digital_rocks.fetch_digital_rocks,
    "dvc_challenge": lambda d: dvc_challenge.fetch("Chen_Birch_S2", d),
    "heather": heather.fetch_heather,
    "mechanical_mnist": mechanical_mnist.fetch_mechanical_mnist,
    "mixed_mode": mixed_mode.fetch_mixed_mode_tests,
    "mortar": mortar.fetch_mortar_beams,
    "multiaxial_fatigue cost": lambda d: multiaxial_fatigue.fetch_cost(
        d, next(iter(multiaxial_fatigue.COST_FILES))
    ),
    "multiaxial_fatigue chen": multiaxial_fatigue.fetch_chen,
    "multiaxial_fatigue karolczuk": multiaxial_fatigue.fetch_karolczuk,
    "opensg_cases": opensg_cases.fetch,
    "patchy_assembly": lambda d: patchy_assembly.fetch("targets", d),
    "polyurethane": polyurethane.fetch_polyurethane_curves,
    "wing_box": wing_box.fetch_wing_box_report,
}


@pytest.mark.parametrize("name", FETCH)
def test_every_fetch_function(monkeypatch, tmp_path, name):
    """A gateway that fails once, then a page of the server in place of the file: every
    function asks again, refuses the page by its sum and leaves no file."""
    monkeypatch.setattr(_download, "PAUSE", 0.0)
    failed = set()

    def answer(url):
        if url in failed:
            return b"<html>a page of the server</html>"
        failed.add(url)
        return urllib.error.HTTPError(url, 502, "Bad Gateway", None, None)

    asked = serve(monkeypatch, answer)
    with pytest.raises(OSError, match=r"MD5|SHA-256"):
        FETCH[name](tmp_path)
    assert asked == [url for url in dict.fromkeys(asked) for _ in range(2)]
    assert _files(tmp_path) == []


def test_one_place_for_the_downloads():
    """No other module of the validations opens an address or sums a file by itself."""
    found = set()
    for path in Path(validation.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            name = getattr(node, "attr", getattr(node, "id", None))
            if name in ("urlopen", "urlretrieve", "hashlib"):
                found.add(path.stem)
    assert found == {"_download"}
