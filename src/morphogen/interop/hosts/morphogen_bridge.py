"""The bridge of the programs that call morphoGen from their own Python: the add-in of
Autodesk Fusion and the script of Rhino (``morphogen cad install`` copies it beside them).

It does not import morphoGen: it runs in the Python of the program (Rhino 8 runs CPython
3.9) and starts morphoGen in the Python where it is installed, recorded in
``settings.json`` beside this file, on a request (JSON) written in a folder of its own with
the body the program exported; it follows the lines ``progress <fraction> <text>`` that
morphoGen prints and reads ``result.json`` back (see :mod:`morphogen.interop.cad`).
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tempfile
import threading

#: The architectures offered by name: (name, label)
ARCHITECTURES = (
    ("gyroid", "Gyroid (TPMS)"),
    ("schwarz_p", "Schwarz P (TPMS)"),
    ("schwarz_d", "Schwarz D, diamond (TPMS)"),
    ("neovius", "Neovius (TPMS)"),
    ("schoen_iwp", "Schoen I-WP (TPMS)"),
    ("schoen_frd", "Schoen F-RD (TPMS)"),
    ("fischer_koch_s", "Fischer-Koch S (TPMS)"),
    ("lidinoid", "Lidinoid (TPMS)"),
    ("octet", "Octet truss (struts)"),
    ("bcc", "Body-centred cubic (struts)"),
    ("fcc", "Face-centred cubic (struts)"),
    ("cubic", "Cubic (struts)"),
    ("kelvin", "Kelvin cell (struts)"),
    ("diamond", "Diamond (struts)"),
    ("octahedral", "Octahedral (struts)"),
    ("rhombic_dodecahedron", "Rhombic dodecahedron (struts)"),
    ("fluorite", "Fluorite (struts)"),
    ("truncated_cube", "Truncated cube (struts)"),
    ("isotruss", "Isotruss (struts)"),
    ("weaire_phelan", "Weaire-Phelan foam (struts)"),
    ("spinodoid", "Spinodoid"),
)
#: The solids of TPMS and spinodoids: (name, label)
VARIANTS = (("sheet", "Sheet"), ("network", "Network"), ("upper_network", "Other network"))
#: The formats of the part that morphoGen writes back
FORMATS = ("stl", "3mf", "step", "3dm")


class MorphogenError(RuntimeError):
    """morphoGen failed on a request: its error and the last lines of its output."""


class Cancelled(MorphogenError):
    """The run stopped by the user."""


def here() -> str:
    """The folder of this file (that of the add-in or of the script)."""
    return os.path.dirname(os.path.abspath(__file__))


def read_settings(folder: str | None = None) -> dict:
    """The settings written by ``morphogen cad install`` (``python``: the Python of
    morphoGen), or none."""
    path = os.path.join(folder or here(), "settings.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def command(settings: dict | None = None) -> list:
    """The command that runs morphoGen: its Python with ``-m morphogen``, or the program
    ``morphogen`` found on the PATH."""
    settings = read_settings() if settings is None else settings
    python = settings.get("python")
    if python:
        return [python, "-m", "morphogen"]
    return ["morphogen"]


def request(body: str, architecture: str = "gyroid", cell_size: float = 5.0,
            volume_fraction: float = 0.2, variant: str = "sheet", shell: float = 0.0,
            resolution: int = 128, formats=("stl",), unit: str = "millimeter", box=None,
            printability: dict | None = None) -> dict:  # fmt: skip
    """A request (see :mod:`morphogen.interop.cad`): the body file (relative to the
    folder of the request), the architecture, its cell size and volume fraction, the shell,
    the resolution, the formats of the part, the unit of lengths and the box of the body in
    that unit (with which morphoGen puts back a body written in another unit)."""
    out = {
        "body": body,
        "architecture": architecture,
        "variant": variant,
        "cell_size": float(cell_size),
        "volume_fraction": float(volume_fraction),
        "shell": float(shell),
        "resolution": int(resolution),
        "formats": list(formats),
        "unit": unit,
    }
    if box is not None:
        out["box"] = [[float(v) for v in box[0]], [float(v) for v in box[1]]]
    if printability is not None:
        out["printability"] = dict(printability)
    return out


def new_folder(prefix: str = "morphogen_") -> str:
    """A new folder for a request and its files."""
    return tempfile.mkdtemp(prefix=prefix)


def write_request(folder: str, data: dict) -> str:
    """The request written in its folder; its path."""
    path = os.path.join(folder, "request.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return path


def start(request_path: str, settings: dict | None = None) -> subprocess.Popen:
    """morphoGen started on a request (``morphogen cad run``), its output piped; on
    Windows, without a console window."""
    flags = 0
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.Popen(
        [*command(settings), "cad", "run", request_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        cwd=os.path.dirname(request_path),
        creationflags=flags,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def parse_progress(line: str):
    """The fraction and the text of a line ``progress <fraction> <text>``, or None."""
    words = line.strip().split(" ", 2)
    if len(words) >= 2 and words[0] == "progress":
        try:
            return float(words[1]), words[2] if len(words) > 2 else ""
        except ValueError:
            return None
    return None


def read_result(request_path: str) -> dict:
    """The result written beside a request (``result.json``)."""
    path = os.path.join(os.path.dirname(request_path), "result.json")
    if not os.path.exists(path):
        return {"error": "morphoGen wrote no result"}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run(request_path: str, settings: dict | None = None, progress=None, cancelled=None,
        poll: float = 0.1) -> dict:  # fmt: skip
    """morphoGen run on a request, its progress reported to ``progress(fraction, text)``
    every ``poll`` seconds, a line of morphoGen or not, so that the program stays
    responsive (and ``cancelled()`` asked as often: True stops it, :class:`Cancelled`);
    the result, or :class:`MorphogenError` with morphoGen's error and the last lines of
    its output."""
    process = start(request_path, settings)
    found = queue.Queue()

    def read():
        for text in process.stdout:
            found.put(text)
        found.put(None)

    threading.Thread(target=read, daemon=True).start()
    lines = []
    last = (0.0, "starting morphoGen")
    while True:
        try:
            line = found.get(timeout=poll)
        except queue.Empty:
            line = ""
        if line is None:
            break
        if line:
            lines.append(line.rstrip())
            step = parse_progress(line)
            if step is not None:
                last = step
        if progress is not None:
            progress(*last)
        if cancelled is not None and cancelled():
            process.terminate()
            process.wait()
            raise Cancelled("cancelled")
    code = process.wait()
    result = read_result(request_path)
    if code != 0 or "error" in result:
        tail = "\n".join(lines[-12:])
        raise MorphogenError(f"{result.get('error', 'morphoGen failed')}\n{tail}".strip())
    return result


def summary(result: dict) -> str:
    """A few lines on a result: the volume fraction of the part in the body, its faces, its
    printability."""
    unit = {"millimeter": "mm", "centimeter": "cm", "meter": "m", "inch": "in"}.get(
        result.get("unit", ""), result.get("unit", ""))  # fmt: skip
    lines = [
        f"Volume fraction of the part in the body: {100.0 * result['volume_fraction']:.1f} %",
        f"Volume of the part: {result['part_volume']:.6g} {unit}3, "
        f"of the body: {result['body_volume']:.6g} {unit}3",
        f"Faces: {result['faces']}",
    ]
    report = result.get("printability")
    if report:
        verdict = "printable" if report.get("printable") else "not printable as it is"
        if report.get("needs_supports"):
            verdict += " (with supports)"
        lines.append(f"Printability, built along {report.get('build', '+z')}: {verdict}")
        for warning in report.get("warnings", [])[:4]:
            lines.append(f"  - {warning}")
        best = report.get("best_build")
        if best and best != report.get("build"):
            share = 100.0 * report.get("orientations", {}).get(best, 0.0)
            lines.append(f"  best direction: {best} (overhangs {share:.1f} %)")
    return "\n".join(lines)
