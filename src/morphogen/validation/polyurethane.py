"""The uniaxial tension of a polyurethane adhesive: eighteen dumb-bells at three strain rates.

The material is PS, a solvent-free two-component polyurethane adhesive (FlexAndRobust
Systems, Poland; components A and B mixed 100:11 by weight), cured 21 days at 20 °C and
65 % relative humidity. Nowak et al. (2026) identified its hyperelastic behaviour by the
virtual fields method on a T-shaped specimen, and set it against uniaxial tension tests
on dumb-bells of ISO 527 type 1A, pulled on a Zwick/Roell 1455 machine at three strain
rates: 0.1, 1 and 10 per minute, six dumb-bells each. The three rates gave the same
curves: the adhesive shows no sensitivity to the rate in this range. The dumb-bells broke
at engineering strains of 18 % to 37 % at the slowest rate, 30 % to 50 % at the middle one
and 41 % to 61 % at the fastest (the authors give 28 % as the mean of the slowest).

The curves are those published by the authors with the paper, on Zenodo (record 18617429,
CC BY 4.0): ``e1.npz``, ``e2.npz`` and ``e3.npz``, the three rates in that order, each
with six arrays ``e1`` to ``e6`` of two rows, the strain and the stress (MPa). The stress
is the Cauchy stress and the strain the engineering strain: so does the paper compare
them with its model (its eq. 25), and with this reading the parameters of the virtual
fields method fall within the curves up to 30 % of strain, as the paper says. Each curve
ends at its largest stress, where its dumb-bell broke.

:func:`polyurethane_curves` gives the curves that the package holds: each curve averaged
over blocks of 4 points (its first and last points kept), which changes the errors of the
fits of the case study by less than a tenth of a point and their parameters by less than
2.5 %; :func:`fetch_polyurethane_curves` downloads the three files and checks their MD5
sums, and :func:`prepare_polyurethane_curves` processes them again.

The same record holds the test on the T-shaped specimen (:data:`T_SPECIMEN`): its
displacements measured by digital image correlation at 30 425 points in 63 images, and its
force. :func:`fetch_polyurethane_fields` downloads them (125 MB) and
:func:`polyurethane_field_test` reads them as a
:class:`~morphogen.behaviours.virtual_fields.FieldTest`, from which
:func:`~morphogen.behaviours.virtual_fields.identify_fields` finds the law again.
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

from morphogen.behaviours.virtual_fields import FieldTest

#: The tests, the material and the parameters of the virtual fields method (MPa)
POLYURETHANE = {
    "material": "PS, a two-component polyurethane adhesive (FlexAndRobust Systems), "
    "cured 21 days at 20 °C and 65 % relative humidity",
    "specimen": "dumb-bells of ISO 527 type 1A, pulled on a Zwick/Roell 1455",
    "rates": {1: 0.1, 2: 1.0, 3: 10.0},  # 1/min: the files e1, e2 and e3
    "measures": "Cauchy stress (MPa) against engineering strain",
    "virtual_fields": {"c10": -5.023, "c01": 9.103},  # Mooney–Rivlin, T-shaped specimen
    "sources": (
        "M. Nowak, P. Szeptyński, S. Musiał, K. Śliwa-Wieczorek, M. Maj (2026), "
        "Finite-strain identification of hyperelastic polyurethane adhesive using the "
        "virtual fields method, Computers and Structures 330, 108356, "
        "doi:10.1016/j.compstruc.2026.108356",
        "M. Nowak, P. Szeptyński, S. Musiał, M. Maj (2026), Dataset for hyperelastic "
        "material parameter identification of a polymer using the virtual fields method "
        "and uniaxial tensile tests, Zenodo, doi:10.5281/zenodo.18617429, CC BY 4.0",
    ),
}
#: The files of Zenodo and their MD5 sums
POLYURETHANE_FILES = {
    "e1.npz": "67e1454b7cd913add9c5a338fa25d355",
    "e2.npz": "75774876ee1770a76cdca4e7c98a77c8",
    "e3.npz": "6d1a51396af02edc8edf70ae40cf121e",
}
POLYURETHANE_URL = "https://zenodo.org/api/records/18617429/files/{}/content"
#: The T-shaped specimen (Nowak et al. 2026, Fig. 3 and Table 3): cut from a sheet of 2.3 mm,
#: held at the end of its leg and at its lower end, pulled by its upper end. The displacements
#: are in pixels of ``pixel`` (mm). Three lengths of the specimen, each in the images, give it:
#: the outline of the points, fitted to the dimensions of the drawing (681 points of the edge
#: within 0.18 mm; 32.2 to 32.5 µm with any side left out); the leg, 12 mm wide, that covers
#: about 370 pixels; the travel of the grip, 11.1 mm in Fig. 13 for some 340 pixels, which owes
#: nothing to the drawing. The "pixel size" of Table 3, ``pixel_table``, does not fit these
#: images: the 55.77 mm between the grips, seen whole, would not enter their height (2560
#: pixels, 53.8 mm), and the table gives another width of image (1810 pixels) than the file
#: (1988). The stresses found go as the inverse of the scale.
T_SPECIMEN = {
    "thickness": 2.3,
    "pixel": 0.0325,
    "pixel_table": 0.021,
    "spacing": 5,  # pixels between two points of the correlation
}
#: The files of its test and their MD5 sums
T_SPECIMEN_FILES = {
    "TPS_2.hdf5": "0cf4cefa4475d0b1d87ae40eabb1888e",
    "force_vfm.csv": "68c4ebb1bc6464367b133c7d2c675a61",
}
#: The points of a raw curve averaged into one point of the curves shipped
BLOCK = 4


@dataclass(frozen=True)
class TensileCurve:
    """The uniaxial tension of one dumb-bell: its ``name`` (``"e3-2"``: the file and the
    array), its ``batch`` (1 to 3, the file) and strain ``rate`` (1/min), and the
    engineering ``strain`` and the Cauchy ``stress`` (MPa) up to its break."""

    name: str
    batch: int
    rate: float
    strain: np.ndarray
    stress: np.ndarray

    @property
    def stretch(self) -> np.ndarray:
        """The stretch ``1 + strain``."""
        return 1.0 + self.strain

    @property
    def nominal(self) -> np.ndarray:
        """The nominal stress (force over the initial area) of the incompressible
        dumb-bell: the Cauchy stress over the stretch."""
        return self.stress / self.stretch

    @property
    def break_strain(self) -> float:
        """The engineering strain at the break (the last point)."""
        return float(self.strain[-1])


def polyurethane_curves() -> list[TensileCurve]:
    """The eighteen curves shipped with morphoGen, by batch (the strain rates 0.1, 1 and
    10 per minute) and by dumb-bell."""
    path = resources.files("morphogen.validation") / "data" / "polyurethane_tension.csv"
    return _parse(path.read_text(encoding="utf-8"))


def _parse(text: str) -> list[TensileCurve]:
    rows: dict[str, list] = {}
    for line in text.splitlines():
        if not line.strip() or line.startswith("#") or line.startswith("name"):
            continue
        name, strain, stress = line.split(",")
        rows.setdefault(name, []).append((float(strain), float(stress)))
    curves = []
    for name, points in rows.items():
        batch = int(name[1])
        values = np.array(points)
        curves.append(
            TensileCurve(name, batch, POLYURETHANE["rates"][batch], values[:, 0], values[:, 1])
        )
    return curves


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def fetch_polyurethane_curves(directory, *, timeout: float = 60.0) -> list[Path]:
    """Download the three files of the curves from Zenodo into ``directory`` (those
    already there with the right MD5 sum are kept), each checked against the MD5 sum that
    Zenodo publishes; their paths."""
    return _fetch(directory, POLYURETHANE_FILES, timeout)


def fetch_polyurethane_fields(directory, *, timeout: float = 600.0) -> list[Path]:
    """Download the test of the T-shaped specimen (:data:`T_SPECIMEN_FILES`, 125 MB) in the
    same way; the paths of its displacements and of its force."""
    return _fetch(directory, T_SPECIMEN_FILES, timeout)


def _fetch(directory, files: dict[str, str], timeout: float) -> list[Path]:
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for file, md5 in files.items():
        path = folder / file
        if not (path.is_file() and _md5(path) == md5):
            with urllib.request.urlopen(POLYURETHANE_URL.format(file), timeout=timeout) as reply:
                path.write_bytes(reply.read())
            if _md5(path) != md5:
                path.unlink()
                raise OSError(f"{file}: its MD5 sum is not the one Zenodo publishes")
        paths.append(path)
    return paths


def polyurethane_field_test(
    directory, *, pixel: float | None = None, window: float = 60.0, every: int = 1, **options
) -> FieldTest:
    """The test of the T-shaped specimen from its files in ``directory``
    (:func:`fetch_polyurethane_fields`; h5py), one image out of ``every``: ``pixel``: the
    scale of the images (mm, by default that of the specimen in them, not that of the table of
    the paper: see :data:`T_SPECIMEN`),
    ``window``: that of the gradients, in pixels; ``options``: those of
    :meth:`~morphogen.behaviours.virtual_fields.FieldTest.from_displacements`. The y axis
    points to the end pulled; the virtual displacements are zero at the lower end and at the
    end of the leg, whose force was not measured."""
    import h5py

    folder = Path(directory)
    scale = T_SPECIMEN["pixel"] if pixel is None else float(pixel)
    force = np.loadtxt(folder / "force_vfm.csv", skiprows=1, ndmin=1)
    steps = np.arange(len(force), 0, -int(every))[::-1]  # the image 0 is undeformed
    up = np.array([1.0, -1.0])  # the rows of an image count downwards
    with h5py.File(folder / "TPS_2.hdf5", "r") as file:
        points = file["region/nodes"][:, :2] * up
        moves = np.stack([file[f"output/u/{k:05d}"][:, :2] * up for k in steps])
    options = {"axis": 1, "held": (True, False), "name": "T-shaped specimen", **options}
    return FieldTest.from_displacements(
        points * scale, moves * scale, force[steps - 1], (T_SPECIMEN["spacing"] * scale) ** 2,
        T_SPECIMEN["thickness"], window=window * scale, **options,
    )  # fmt: skip


def _thin(x: np.ndarray, block: int) -> np.ndarray:
    """Means of blocks of ``block`` points, the first and last points kept as they are."""
    inner = x[1:-1]
    n = len(inner) // block * block
    means = inner[:n].reshape(-1, block).mean(axis=1)
    return np.concatenate([x[:1], means, inner[n:].mean(keepdims=True) if len(inner) > n
                           else np.empty(0), x[-1:]])  # fmt: skip


def prepare_polyurethane_curves(directory, output=None, *, block: int = BLOCK) -> str:
    """The curves that the package holds, made again from the three files of Zenodo in
    ``directory``: each array's points of positive strain, up to its largest stress,
    averaged over blocks of ``block`` points; written to ``output`` if given."""
    lines = [
        "# The uniaxial tension of the PS polyurethane adhesive: 18 dumb-bells of ISO 527",
        "# type 1A at the strain rates 0.1, 1 and 10 /min (files e1, e2, e3).",
        "# Nowak, Szeptyński, Musiał, Maj (2026), Zenodo, doi:10.5281/zenodo.18617429,",
        "# CC BY 4.0. Engineering strain, Cauchy stress (MPa). Processed by morphoGen",
        f"# (morphogen.validation.polyurethane.prepare_polyurethane_curves, block={block}).",
        "name,strain,stress",
    ]
    for batch, file in enumerate(POLYURETHANE_FILES, start=1):
        with np.load(Path(directory) / file, allow_pickle=False) as arrays:
            for key in sorted(arrays.files):
                strain, stress = np.asarray(arrays[key], dtype=float)
                top = int(np.argmax(stress)) + 1
                keep = strain[:top] > 0.0
                x, y = _thin(strain[:top][keep], block), _thin(stress[:top][keep], block)
                name = f"e{batch}-{key[1:]}"
                lines.extend(f"{name},{a:.6f},{b:.5f}" for a, b in zip(x, y, strict=True))
    text = "\n".join(lines) + "\n"
    if output is not None:
        Path(output).write_text(text, encoding="utf-8")
    return text


__all__ = [
    "BLOCK",
    "POLYURETHANE",
    "POLYURETHANE_FILES",
    "POLYURETHANE_URL",
    "T_SPECIMEN",
    "T_SPECIMEN_FILES",
    "TensileCurve",
    "fetch_polyurethane_curves",
    "fetch_polyurethane_fields",
    "polyurethane_curves",
    "polyurethane_field_test",
    "prepare_polyurethane_curves",
]
