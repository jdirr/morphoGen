"""The fatigue benchmark of AM Bench 2025 (AMB2025-03): rotating bending of Ti-6Al-4V built by
laser powder bed fusion, with its pores and with its pores closed, fetched at run time from
the NIST Public Data Repository, and the predictions of
:mod:`morphogen.homogenization.pore_fatigue` against it.

**The data** (Benzing et al. 2025, doi:10.18434/mds2-3734; described by Benzing et al. 2026,
doi:10.1007/s40192-026-00491-0). Two sets of 24 machined and polished bars of 4.1 mm, built
upright, were tested in four-point rotating bending (R = -1). Both went through the same
thermal cycle, 2 h at 800 °C: one under 200 MPa of argon (``"HIP"``: its pores are closed),
the other in vacuum (``"VAC"``: they stay). The record gives every test, the
``√area`` of the pore that broke each bar, measured by NIST on its fracture surface, and, for
four bars scanned by X-ray tomography at 5.5 µm before their tests, the list of their pores
and the number of the one that broke them. NIST asked for that number, for the S–N curve of
the ``"VAC"`` bars and for the stress of the four scanned bars at their lives, from the
``"HIP"`` tests and the scans.

:func:`fetch` downloads the workbook of the tests (25 kB) and checks its SHA-256 sum, that of
the file read on 2026-12-25, for which the record states none; then it measures the pores of
the four scans on NIST's own segmentation (:func:`measure`): the images of the numbered pores
and of the metal, about 24 MB for each bar out of an archive of 6 GB, read by ranges of bytes,
each image checked by the CRC-32 sum of its archive. Nothing of the record is shipped with
morphoGen.

:func:`tests` reads the 45 valid tests, :func:`scan` the pores of a scanned bar with their true
projected areas, their distances to the surface and their stresses.
:func:`sound_curve` fits the ``"HIP"`` tests, :func:`porous_curve` gives the curve of the
``"VAC"`` bars from it without any of their tests, and :func:`compare` sets the predictions
against the answers of NIST (theory notes §352).
"""

from __future__ import annotations

import io
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from morphogen.homogenization.pore_fatigue import (
    NEAR,
    MurakamiLimit,
    Pores,
    PorousCurve,
    fit_largest,
    growth_life,
)
from morphogen.homogenization.sn_curves import SNFit, fit_sn
from morphogen.validation import _remote
from morphogen.validation.alsi_foam import read_xlsx

#: The record of the data and the paper that describes it
DOI = "10.18434/mds2-3734"
PAPER_DOI = "10.1007/s40192-026-00491-0"
#: A file of the record is ``RECORD + path``
RECORD = "https://data.nist.gov/od/ds/ark:/88434/mds2-3734/"
#: The workbook of the tests: its path in the record, its size in bytes and its SHA-256 sum
WORKBOOK = (
    "answers_data/fatigue_both_conditions.xlsx",
    25018,
    "b5a963ef01055c9ecd02b3ed08f712513517918162d0eb3b918562aea6e28e09",
)
#: The archive of the scan of a bar, and the folders of its segmented images
ARCHIVE = RECORD + (
    "calibration_data/x-ray_computed_tomography/xct_analysis/RBF_{specimen:02d}_VAC.zip"
)
IMAGES = {"pores": "/2_labeled_pores/", "metal": "/2_binary_solid/closed_surf/"}
#: The edge of the voxels of the scans (µm)
VOXEL = 5.4994
#: The paper and the data
SOURCES = (
    "J. Benzing et al. (2025), AMB2025-03 High-Cycle Rotating Bending Fatigue Tests of PBF-L "
    "Ti-6Al-4V, National Institute of Standards and Technology, doi:10.18434/mds2-3734",
    "J. Benzing et al. (2026), AM Bench 2025 PBF-LB Ti-6Al-4V High-Cycle Rotating Bending "
    "Fatigue Challenge (AMB2025-03), Part 1: Measurements and Challenge, Integrating Materials "
    "and Manufacturing Innovation, doi:10.1007/s40192-026-00491-0",
)
#: The scanned bars, and the number of the pore that broke each in the list of its pores
KILLERS = {"9": 2840, "5": 3023, "21": 1245, "105": 422}
#: The answer of NIST for the median S–N curve of the ``"VAC"`` bars: the lives and the
#: nominal stresses (MPa) of its Basquin fit
ANSWER = (
    (1e4, 808.64),
    (2e4, 780.07),
    (5e4, 743.85),
    (1e5, 717.57),
    (2e5, 692.21),
    (5e5, 660.07),
    (1e6, 636.75),
    (2e6, 614.25),
    (5e6, 585.73),
    (1e7, 565.03),
)
#: The mean tensile strength (MPa) of each condition (``tensile_properties.xlsx``)
TENSILE = {"HIP": 1089.5, "VAC": 1082.6}


def fetch(directory, *, timeout: float = 120.0) -> dict[str, Path]:
    """The workbook of the tests and the measured pores of the four scanned bars in
    ``directory``, taken from NIST where they are missing (about 100 MB read, one to two
    minutes): their paths by name."""
    folder = Path(directory)
    path, size, checksum = WORKBOOK
    name = Path(path).name
    found = {name: _remote.fetch(folder / name, size, checksum, RECORD + path, timeout=timeout)}

    def one(specimen: str) -> Path:
        target = folder / _PORES.format(int(specimen))
        if not target.is_file():
            with _remote.archive(ARCHIVE.format(specimen=int(specimen)), block=1 << 22) as whole:
                table = measure(whole)
            part = target.with_name(f".{target.name}.part")
            np.savetxt(part, table, delimiter=",", header=",".join(COLUMNS), fmt="%.10g")
            part.replace(target)
        return target

    with ThreadPoolExecutor(len(KILLERS)) as pool:
        paths = list(pool.map(one, KILLERS))
    return found | {path.name: path for path in paths}


#: The file of the measured pores of a bar
_PORES = "rbf_{:02d}_pores.csv"
#: The columns of the measured pores of a bar (µm but the label)
COLUMNS = ("label", "x", "y", "z", "radius", "root_area", "ligament")


def measure(archive, voxel: float = VOXEL) -> np.ndarray:
    """The pores of a scanned bar from the images of its ``archive`` (a
    :class:`zipfile.ZipFile`), a row per pore (:data:`COLUMNS`): its label, its centre from the
    axis (``x`` along the columns, ``y`` along the rows, ``z`` along the bar), the radius of the
    bar there, the ``√area`` of its projection on the section and the shortest distance from
    its edge to the surface. The axis and the radius are those of the disc of the area and the
    centroid of the metal, image by image."""
    import tifffile

    names = sorted(archive.namelist())
    kept = {
        kind: [n for n in names if folder in n and n.endswith(".tif")]
        for kind, folder in IMAGES.items()
    }
    if not kept["pores"] or len(kept["pores"]) != len(kept["metal"]):
        raise ValueError("measure: as many images of the pores as of the metal, one at least")

    def images(kind: str):
        for name in kept[kind]:
            yield tifffile.imread(io.BytesIO(archive.read(name)))

    # one folder after the other: each is a run of bytes of the archive
    pores = []
    for image in images("pores"):
        flat = np.flatnonzero(image)
        pores.append((flat, image.ravel()[flat]))
    found = []
    for level, ((flat, labels), metal) in enumerate(zip(pores, images("metal"), strict=True)):
        inside = metal > 0
        inside.ravel()[flat] = True
        rows, columns = inside.sum(axis=1), inside.sum(axis=0)
        total = rows.sum()
        y0, x0 = rows @ np.arange(len(rows)) / total, columns @ np.arange(len(columns)) / total
        y, x = np.divmod(flat, inside.shape[1])
        same = np.ones(len(flat))
        radius = np.sqrt(total / np.pi)
        found.append(np.stack([labels, flat, x - x0, y - y0, level * same, radius * same]))
    label, pixel, x, y, z, radius = np.concatenate(found, axis=1)
    labels, index = np.unique(label, return_inverse=True)
    count = np.bincount(index)
    centres = [np.bincount(index, values) / count for values in (x, y, z, radius)]
    seen = np.unique(np.stack([index, pixel.astype(np.int64)]), axis=1)[0]
    ligament = np.full(len(labels), np.inf)
    np.minimum.at(ligament, index, radius - np.hypot(x, y) - 0.5)
    lengths = [*centres, np.sqrt(np.bincount(seen)), np.maximum(ligament, 0.0)]
    return np.stack([labels, *(voxel * np.array(lengths))], axis=1)


# -- the tests ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Test:
    """A test: the ``condition`` (``"HIP"`` or ``"VAC"``), the ``specimen``, the largest
    ``stress`` (MPa) at the section that broke, the ``cycles`` it lasted, whether it is a
    ``runout``, the ``root_area`` (µm) of the pore that broke it, on its fracture surface (None
    for the run-outs and the ``"HIP"`` bars), its ``location``, and the ``note`` of NIST."""

    condition: str
    specimen: str
    stress: float
    cycles: float
    runout: bool
    root_area: float | None
    location: str
    note: str


#: The first column of each condition in the workbook, and its columns from that one
_COLUMNS = {
    "VAC": (0, {"specimen": 1, "stress": 4, "corrected": 7, "cycles": 8, "size": 9,
                "limit": 10, "note": 12}),
    "HIP": (14, {"specimen": 1, "stress": 4, "corrected": 8, "cycles": 6, "note": 10}),
}  # fmt: skip


def tests(path) -> list[Test]:
    """The valid tests of the workbook ``fatigue_both_conditions.xlsx``. The life of a run-out
    is the one that the note of the workbook states, the stress of a bar that broke outside
    its gauge the one that NIST corrected for the section that broke. The location of a pore
    is read from the constant with which NIST computed its fatigue limit (1.43 at the surface,
    1.56 inside)."""
    rows = next(iter(read_xlsx(path).values()))
    out = []
    for condition, (first, columns) in _COLUMNS.items():
        for row in rows[2:]:
            cells = [*row, *[None] * (first + 16 - len(row))]
            if not isinstance(cells[first], float) or cells[first + 1] is None:
                continue
            values = {key: cells[first + shift] for key, shift in columns.items()}
            note = str(values["note"] or "")
            if "invalid" in note:
                continue
            runout = "runout" in note
            if runout:
                count = re.search(r"([\d,]+)(M?)", note.replace("runout", " ").strip())
                cycles = float(count.group(1).replace(",", "")) * (1e6 if count.group(2) else 1.0)
            else:
                cycles = float(values["cycles"])
            size = None if runout else values.get("size")
            location = "surface"
            if size is not None:
                constant = values["limit"] * size ** (1 / 6)
                # the limits of NIST share one hardness: 1.43 (HV + 120) is 1003.6 MPa
                location = "internal" if constant > 1050 else "surface"
            out.append(
                Test(
                    condition,
                    re.sub(r"^XCT-|\s.*$", "", str(values["specimen"])),
                    float(values["corrected"] or values["stress"]),
                    cycles,
                    runout,
                    None if size is None else float(size),
                    location,
                    note,
                )
            )
    return out


# -- the scanned bars --------------------------------------------------------------------------


@dataclass(frozen=True)
class Scan:
    """A scanned bar: its ``pores``, their ``height`` (µm) along the axis, and the ``length``
    scanned (µm)."""

    specimen: str
    pores: Pores
    height: np.ndarray
    length: float

    @property
    def killer(self) -> int:
        """The number of the pore that broke the bar, as NIST found it."""
        return KILLERS[self.specimen]

    def maxima(self, height: float) -> np.ndarray:
        """The largest equivalent ``√area`` (µm) of the pores of each slice of the bar of
        ``height`` (µm), the slices without a pore left out."""
        count = max(int(self.length / height), 1)
        slices = np.minimum((self.height / self.length * count).astype(int), count - 1)
        sizes = self.pores.equivalent()
        return np.array([sizes[slices == k].max() for k in range(count) if np.any(slices == k)])


def scan(directory, specimen: str, *, near: str = "ligament", ratio: float = NEAR) -> Scan:
    """The pores of the scanned bar ``specimen`` (``"9"``, ``"5"``, ``"21"`` or ``"105"``) from
    the files of :func:`fetch`. ``near``, ``ratio``: the rule of the pores close to the surface
    (:mod:`morphogen.homogenization.pore_fatigue`)."""
    if specimen not in KILLERS:
        raise ValueError(f"scan: a specimen of {', '.join(KILLERS)}, got {specimen!r}")
    path = Path(directory) / _PORES.format(int(specimen))
    label, x, y, z, radius, sizes, ligament = np.loadtxt(path, delimiter=",", ndmin=2).T
    pores = Pores.round_bar(
        np.stack([x, y], axis=1),
        sizes,
        radius,
        near=near,
        ratio=ratio,
        ligament=ligament,
        labels=label.astype(int),
    )
    return Scan(specimen, pores, z, float(z.max()))


# -- the predictions ---------------------------------------------------------------------------


def sound_curve(found: list[Test], *, draws: int = 4000, seed: int = 0) -> SNFit:
    """Basquin's law of the ``"HIP"`` tests, their run-outs kept."""
    kept = [t for t in found if t.condition == "HIP"]
    return fit_sn(
        [t.stress for t in kept],
        [t.cycles for t in kept],
        [t.runout for t in kept],
        draws=draws,
        seed=seed,
    )


def porous_curve(sound: SNFit, *, cycles: float = 1e7) -> PorousCurve:
    """The curve of the bars with pores from that of the ``"HIP"`` ones: Murakami's law through
    their median strength at ``cycles``, capped by their tensile strength."""
    curve = sound.median
    law = MurakamiLimit.from_plain(float(curve.stress(cycles)))
    return PorousCurve(curve, law, tensile=TENSILE["HIP"], cycles=cycles)


@dataclass(frozen=True)
class Comparison:
    """The predictions against the answers of NIST:

    * ``ranks``: the rank, by the stress intensity factor, of the pore that broke each scanned
      bar among those of its scan;
    * ``broken``: for each bar broken from a pore, its specimen, its stress and the stress
      predicted at its life from the pore measured on its fracture surface;
    * ``scanned``: the same for the scanned bars, from the most severe pore of their scans;
    * ``curve``: the lives of the answer of NIST, its stresses, and the median ones predicted
      from the largest pores of the four scans (Gumbel's law of the slices of the bars);
    * ``fracture``: the same from the pores measured on the fracture surfaces;
    * ``growth``: for each of ``broken``, the life by Paris' law from the pore over that of the
      test (:func:`~morphogen.homogenization.pore_fatigue.growth_life`)."""

    ranks: dict[str, int]
    broken: list[tuple[str, float, float]]
    scanned: list[tuple[str, float, float]]
    curve: np.ndarray
    fracture: np.ndarray
    growth: np.ndarray


#: Paris' law of titanium without crack closure (m/cycle, MPa√m), estimated after Hertzberg
#: (1995) from the Burgers vector b = 0.295 nm and Young's modulus E = 114 GPa: da/dN = b
#: (ΔK / (E √b))³
PARIS = (0.295e-9 * (1.0 / (114e3 * 0.295e-9**0.5)) ** 3, 3.0)


def compare(directory, *, near: str = "ligament", height: float = 2000.0) -> Comparison:
    """The predictions from the files of :func:`fetch` (see :class:`Comparison`). ``near``: the
    rule of the pores close to the surface; ``height``: that of the slices of the scanned
    bars (µm) whose largest pores give the law of the largest of a bar."""
    found = tests(Path(directory) / "fatigue_both_conditions.xlsx")
    curve = porous_curve(sound_curve(found))
    broken = [t for t in found if t.condition == "VAC" and t.root_area is not None]
    by_name = {t.specimen: t for t in broken}
    scans = [scan(directory, name, near=near) for name in KILLERS]
    # the median of the largest equivalent pore of a bar, from those of the slices
    largest = fit_largest(np.concatenate([s.maxima(height) for s in scans]))
    slices = float(np.mean([s.length for s in scans])) / height
    median = largest.over(slices).quantile(0.5)
    # the pores of the fracture surfaces as surface ones, by the law
    sizes = [curve.law.size(curve.law.limit(t.root_area, t.location)) for t in broken]
    lives = np.array([life for life, _ in ANSWER])
    given = np.array([stress for _, stress in ANSWER])
    worst = {s.specimen: s.pores.equivalent(curve.law).max() for s in scans}
    return Comparison(
        ranks={s.specimen: s.pores.rank(s.killer) for s in scans},
        broken=[
            (t.specimen, t.stress, curve.stress(t.cycles, t.root_area, t.location)) for t in broken
        ],
        scanned=[
            (name, by_name[name].stress, curve.stress(by_name[name].cycles, size))
            for name, size in worst.items()
        ],
        curve=np.stack([lives, given, curve.stress(lives, median)], axis=1),
        fracture=np.stack([lives, given, curve.quantile(lives, sizes)], axis=1),
        growth=np.array(
            [
                growth_life(t.stress, t.root_area, *PARIS, location=t.location) / t.cycles
                for t in broken
            ]
        ),
    )
