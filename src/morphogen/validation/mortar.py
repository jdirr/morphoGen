"""Measured curves shipped with morphoGen to validate its models, with their source, their
licence and how they were processed.

**The notched beams of mortar** (:func:`mortar_beams`). Six beams of one batch of mortar
(cement 611, sand 0/4 mm 1235, effective water 319 and plasticizer 5.25 kg/m³) broken in
three-point bending to measure the fracture energy by the recommendation of RILEM (1985):
70 × 70 × 284 mm, a notch 5 mm wide sawn to half the depth at the middle, a span of 210 mm,
the force on the loading nose and the deflection of the middle of the span measured along
the neutral axis relative to the supports, until the beam is broken in two. Three beams left
their water basin 7 days before the test, three 12 hours before. They belong to the CARPIUC
benchmark of mixed-mode fracture of the LMT (Carpiuc 2015, Appendix D; Poncelet 2018), whose
description gives the properties of the mortar (:data:`MORTAR_BEAMS`): its Young's modulus
and its "tensile strength" from three-point bending of 40 × 40 × 160 mm prisms by EN 196-1
(a flexural strength, the modulus of rupture of an unnotched prism over a span of 100 mm),
its compressive strength from their halves, and the fracture energy of these six beams.

The raw files (Zenodo, doi:10.5281/zenodo.3233491, licence CC BY 4.0) hold the time, the
displacement of the crosshead, the force and the reading of the displacement sensor at 10 Hz,
and the mass of the beam. morphoGen ships them processed (``data/mortar_beams.csv``): the
deflection is the change of the sensor's reading from its first, the force as recorded; the
curve of ``ep3`` ends before its sensor fell off at the end of the test; the samples are
averaged two by two until the force falls below 30 % of its peak after it, ten by ten in the
tail, the first, the peak and the last kept as recorded. The work, the peak and the stiffness
of the processed curves are within 0.3 % of those of the raw ones.
:func:`fetch_mortar_beams` downloads the raw files (their MD5 sums checked against those that
Zenodo publishes) and :func:`prepare_mortar_beams` processes them again.
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

#: The notched beams of mortar of the CARPIUC benchmark: their geometry and that of the prisms
#: of EN 196-1 (mm), the properties of the mortar (mean and standard deviation: MPa, the
#: fracture energy in N/mm, 1000 times N/m), the fracture energies of the six beams by
#: Carpiuc (2015, Table D.1, N/mm) and the sources.
MORTAR_BEAMS = {
    "beam": {"length": 284.0, "depth": 70.0, "thickness": 70.0, "notch": 35.0,
             "notch_width": 5.0, "span": 210.0},
    "prism": {"length": 160.0, "depth": 40.0, "thickness": 40.0, "span": 100.0},
    "mortar": {
        "young": (20.03e3, 0.005e3),
        "flexural_strength": (4.1, 0.4),
        "compressive_strength": (79.94, 2.9),
        "fracture_energy": (114.6e-3, 18.8e-3),
    },
    "fracture_energies": {1: 88.26e-3, 2: 129.89e-3, 3: 124.73e-3, 4: 94.96e-3,
                          5: 133.42e-3, 6: 116.48e-3},
    "sources": (
        "A. Carpiuc (2015), Innovative tests for characterizing mixed-mode fracture of "
        "concrete: from pre-defined to interactive and hybrid tests, PhD thesis, Université "
        "Paris-Saclay (ENS Cachan), HAL tel-01272985, Chapter 2 and Appendix D",
        "M. Poncelet (2018), Data for mixed mode fracture test 1 (CARPIUC Benchmark), Zenodo, "
        "doi:10.5281/zenodo.3233491, CC BY 4.0",
    ),
}  # fmt: skip

#: The raw files of the six beams on Zenodo and their MD5 sums
RAW_FILES = {
    "ep3": ("Specimen_RawData_ep3.csv", "9bdd826395ebb9f68cc177aac2ce1e7e"),
    "ep4": ("Specimen_RawData_ep4.csv", "2e409eb87a02f050b314aec0c0bada63"),
    "ep5": ("Specimen_RawData_ep5.csv", "1192f771288a5daa92af65f16dbca5fc"),
    "ep6": ("Specimen_RawData_ep6.csv", "6cc838b07416781c086b2a84cabc2894"),
    "ep7": ("Specimen_RawData_ep7.csv", "602540978650f6bb61a9e4fe4815ea61"),
    "ep20": ("Specimen_RawData_ep20.csv", "35ef7f53949b56eecad73be8c7fad46d"),
}
RAW_URL = "https://zenodo.org/api/records/3233491/files/{}/content"
#: The number of each beam among the tests of Carpiuc (2015, Table D.1), matched by their
#: fracture energies and peaks, and the hours it spent out of water before its test
TESTS = {"ep4": (1, 168.0), "ep6": (2, 168.0), "ep20": (3, 168.0), "ep5": (4, 12.0),
         "ep3": (5, 12.0), "ep7": (6, 12.0)}  # fmt: skip
_DATA = "mortar_beams.csv"
_JUMP = 0.05  # mm: a jump of the sensor between two samples, its fall


def loading_stiffness(deflection, force, low: float = 0.2, high: float = 0.6) -> float:
    """The slope of the first loading of a curve: the least squares line through its points
    from the last below ``low`` of the peak force to the first above ``high`` of it, so that
    the same part of a measured and of a computed curve gives the stiffness."""
    d = np.asarray(deflection, dtype=float)
    f = np.asarray(force, dtype=float)
    if d.shape != f.shape or d.ndim != 1:
        raise ValueError("loading_stiffness: two curves of the same length")
    if not 0.0 <= low < high <= 1.0:
        raise ValueError("loading_stiffness: 0 <= low < high <= 1")
    peak = float(f.max())
    top = int(np.flatnonzero(f >= high * peak)[0])
    under = np.flatnonzero(f[:top] < low * peak)
    start = int(under[-1]) + 1 if under.size else 0
    if top - start < 1:
        raise ValueError("loading_stiffness: fewer than two points between the bounds")
    return float(np.polyfit(d[start : top + 1], f[start : top + 1], 1)[0])


@dataclass(frozen=True)
class Beam:
    """A notched beam of mortar broken in three-point bending (:func:`mortar_beams`): its
    ``name`` (that of its raw file), its number among the ``test``\\ s of Carpiuc (2015), the
    ``hours`` it spent out of water before its test, its ``mass`` (kg), and its curve: the
    ``deflection`` (mm) and the ``force`` (N)."""

    name: str
    test: int
    hours: float
    mass: float
    deflection: np.ndarray
    force: np.ndarray

    @property
    def peak(self) -> float:
        """The largest force (N)."""
        return float(np.max(self.force))

    @property
    def peak_deflection(self) -> float:
        return float(self.deflection[int(np.argmax(self.force))])

    def stiffness(self, low: float = 0.2, high: float = 0.6) -> float:
        """The slope of the first loading (N/mm), before the cycles of unloading that some
        beams went through before their peak (:func:`loading_stiffness`)."""
        return loading_stiffness(self.deflection, self.force, low, high)

    def work(self) -> float:
        """The work of the force along the whole curve (N mm)."""
        f, d = self.force, self.deflection
        return float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(d)))

    def fracture_energy(self, gravity: float = 9.81) -> float:
        """The fracture energy by RILEM (1985), ``(W_0 + m g delta_0) / A_lig`` (N/mm), ``m``
        the mass of the beam between the supports, ``delta_0`` its last deflection and
        ``A_lig`` the area of its ligament."""
        from morphogen.fracture.bending import rilem_fracture_energy

        geo = MORTAR_BEAMS["beam"]
        weight = self.mass * geo["span"] / geo["length"] * float(gravity)
        ligament = (geo["depth"] - geo["notch"]) * geo["thickness"]
        return rilem_fracture_energy(self.deflection, self.force, ligament, weight=weight)


def mortar_beams() -> list[Beam]:
    """The six notched beams of mortar (see the module), in the order of the tests of Carpiuc
    (2015)."""
    text = (resources.files("morphogen.validation") / "data" / _DATA).read_text(encoding="utf-8")
    return _parse(text)


def _parse(text: str) -> list[Beam]:
    meta: dict[str, tuple[int, float, float]] = {}
    rows: dict[str, list[tuple[float, float]]] = {}
    for line in text.splitlines():
        if line.startswith("# ep"):
            name, test, hours, mass = (s.strip() for s in line[2:].split(","))
            meta[name] = (int(test), float(hours), float(mass))
        elif line and not line.startswith(("#", "specimen")):
            name, d, f = line.split(",")
            rows.setdefault(name, []).append((float(d), float(f)))
    if set(meta) != set(rows):
        raise ValueError("mortar beams: the specimens of the header and of the rows differ")
    beams = []
    for name, (test, hours, mass) in meta.items():
        curve = np.asarray(rows[name])
        beams.append(Beam(name, test, hours, mass, curve[:, 0], curve[:, 1]))
    return sorted(beams, key=lambda b: b.test)


# -- the raw files ------------------------------------------------------------------------------


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def fetch_mortar_beams(directory, *, timeout: float = 60.0) -> list[Path]:
    """Download the raw files of the six beams from Zenodo into ``directory`` (those already
    there with the right MD5 sum are kept), each checked against the MD5 sum that Zenodo
    publishes; their paths."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for file, md5 in RAW_FILES.values():
        path = folder / file
        if not (path.is_file() and _md5(path) == md5):
            with urllib.request.urlopen(RAW_URL.format(file), timeout=timeout) as response:
                path.write_bytes(response.read())
            if _md5(path) != md5:
                path.unlink()
                raise OSError(f"{file}: its MD5 sum is not the one Zenodo publishes")
        paths.append(path)
    return paths


def read_raw_beam(path) -> dict:
    """A raw file of a beam (Latin-1, fields separated by semicolons): its ``name``
    (``ep`` and its number), ``mass`` (kg), the date it left the water (``out_of_water``,
    ddmmyy) and its columns ``time`` (s), ``crosshead`` (mm), ``force`` (N) and ``sensor``
    (the reading of the displacement sensor, mm, downwards negative)."""
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    columns, extra = [], None
    for line in lines[2:]:
        fields = line.split(";")
        try:
            values = [float(v) for v in fields[:4]]
        except ValueError:
            continue
        columns.append(values)
        if extra is None:
            extra = [v.strip() for v in fields[4:7]]
    if not columns or extra is None or len(extra) < 3:
        raise ValueError(f"{path}: not a raw file of a beam (time; crosshead; force; sensor)")
    data = np.asarray(columns)
    return {"name": f"ep{int(float(extra[2]))}", "mass": float(extra[0]),
            "out_of_water": extra[1], "time": data[:, 0], "crosshead": data[:, 1],
            "force": data[:, 2], "sensor": data[:, 3]}  # fmt: skip


def _blocks(x: np.ndarray, k: int) -> np.ndarray:
    """The means of the successive blocks of ``k`` values (the last block shorter)."""
    n = len(x) // k * k
    out = x[:n].reshape(-1, k).mean(axis=1)
    return np.append(out, x[n:].mean()) if n < len(x) else out


def _process(raw: dict, head: int = 2, tail: int = 10, split: float = 0.3):
    """The deflection and force of a raw beam, processed as the module says."""
    sensor, force = raw["sensor"], raw["force"]
    deflection = -(sensor - sensor[0])
    fall = np.flatnonzero(np.abs(np.diff(sensor)) > _JUMP)
    end = int(fall[0]) + 1 if fall.size else len(sensor)
    d, f = deflection[:end], force[:end]
    peak = int(np.argmax(f))
    below = np.flatnonzero(f[peak:] < split * f[peak])
    cut = peak + (int(below[0]) if below.size else len(f) - peak)
    parts = []
    for x in (d, f):
        parts.append(np.concatenate([x[:1], _blocks(x[1:peak], head) if peak > 1 else [],
                                     x[peak:peak + 1], _blocks(x[peak + 1:cut], head)
                                     if cut > peak + 1 else [],
                                     _blocks(x[cut:-1], tail) if len(x) - 1 > cut else [],
                                     x[-1:] if end > peak + 1 else []]))  # fmt: skip
    return parts[0], parts[1]


def prepare_mortar_beams(directory, output=None) -> str:
    """The processed curves of the six beams (the text of ``data/mortar_beams.csv``) from their
    raw files in ``directory`` (:func:`fetch_mortar_beams`), written to ``output`` if given."""
    folder = Path(directory)
    lines = [
        "# Three-point bending of six notched beams of mortar (RILEM 1985): the force on the",
        "# loading nose (N) and the deflection of the middle of the span along the neutral axis",
        "# relative to the supports (mm). Beams 70 x 70 x 284 mm, a notch 5 mm wide and 35 mm",
        "# deep at the middle, a span of 210 mm.",
        f"# Source: {MORTAR_BEAMS['sources'][1]}, files Specimen_RawData_ep*.csv;",
        f"# {MORTAR_BEAMS['sources'][0]}.",
        "# Processed by morphoGen (morphogen.validation.mortar.prepare_mortar_beams): the",
        "# deflection is the change of the sensor's reading from its first; the curve of ep3 ends",
        "# before its sensor fell off; the samples are averaged two by two until the force falls",
        "# below 30 % of its peak after it, ten by ten in the tail, the first, the peak and the",
        "# last kept as recorded.",
        "# specimen, test (Carpiuc 2015, Table D.1), hours out of water, mass (kg)",
    ]
    curves = []
    for name, (file, _) in sorted(RAW_FILES.items(), key=lambda item: TESTS[item[0]][0]):
        raw = read_raw_beam(folder / file)
        if raw["name"] != name:
            raise ValueError(f"{file}: the file of {raw['name']}, not of {name}")
        test, hours = TESTS[name]
        lines.append(f"# {name}, {test}, {hours:g}, {raw['mass']:.3f}")
        curves.append((name, *_process(raw)))
    lines.append("specimen,deflection_mm,force_N")
    for name, d, f in curves:
        lines += [f"{name},{x:.5f},{y:.2f}" for x, y in zip(d, f, strict=True)]
    text = "\n".join(lines) + "\n"
    if output is not None:
        Path(output).write_text(text, encoding="utf-8", newline="\n")
    return text


__all__ = [
    "MORTAR_BEAMS",
    "RAW_FILES",
    "TESTS",
    "Beam",
    "fetch_mortar_beams",
    "loading_stiffness",
    "mortar_beams",
    "prepare_mortar_beams",
    "read_raw_beam",
]
